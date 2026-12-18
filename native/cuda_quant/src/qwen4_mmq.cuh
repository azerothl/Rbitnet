// SPDX-License-Identifier: MIT
// Experimental IQ x symmetric Q8 matrix product for routed Qwen4 prefill.
// One warp computes one output row across an expert's token tile.
namespace {
struct Qwen4Q8Block {
    int packed[8];
    float scale;
};

enum class Qwen4Q8Mode { Off, Gate, Down, Both };

Qwen4Q8Mode qwen4_q8_mode() {
    static const auto mode = [] {
        const char *v = std::getenv("RBITNET_QWEN4_CUDA_MMQ");
        if (v && !std::strcmp(v, "1")) return Qwen4Q8Mode::Both;
        if (v && !std::strcmp(v, "gate")) return Qwen4Q8Mode::Gate;
        if (v && !std::strcmp(v, "down")) return Qwen4Q8Mode::Down;
        return Qwen4Q8Mode::Off;
    }();
    return mode;
}

bool qwen4_use_q8(const RbitnetQwen4JointFfnConfig &c, Qwen4GroupedMode mode) {
    return qwen4_q8_mode() != Qwen4Q8Mode::Off && mode.tile == 8 && mode.gate && mode.down
        && c.width == 2048 && c.routed_hidden == 512 && c.selected == 8 && c.experts == 256;
}

// Reuse the gate buffer for down after gate/up has finished on the same stream.
size_t qwen4_q8_cells(const RbitnetQwen4JointFfnConfig &c, Qwen4GroupedMode mode, unsigned tokens) {
    static_assert(sizeof(Qwen4Q8Block) == 9 * sizeof(float));
    return qwen4_use_q8(c, mode) ? size_t(tokens) * c.selected * (c.routed_hidden / 32) * 9 : 0;
}

template<bool Gate>
__global__ void qwen4_pack_q8(const float *inputs, JointBatchWorkspace ws, Qwen4Q8Block *output) {
    constexpr unsigned groups = Gate ? 64 : 128;
    const unsigned group = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned token = group / groups;
    const unsigned lane = threadIdx.x % 32;
    const float *row = Gate ? inputs + token * 2048 : ws.activation(token);
    const float x = row[(group % groups) * 32 + lane];
    float peak = fabsf(x);
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, i));
    const float d = peak / 127.f;
    const int q = d > 0 ? __float2int_rn(x / d) : 0;
    reinterpret_cast<signed char *>(output[group].packed)[lane] = static_cast<signed char>(q);
    if (!lane) output[group].scale = d;
}

// Each byte of an IQ grid is a positive magnitude. Apply the sign bits
// independently, without carrying across adjacent signed bytes.
__device__ __forceinline__ int qwen4_signed_grid(unsigned grid, unsigned signs) {
    const unsigned mask = __vcmpne4((signs * 0x01010101u) & 0x08040201u, 0u);
    return int(__vsub4(grid ^ mask, mask));
}

template<unsigned Type, bool Gate, unsigned N>
__device__ __forceinline__ void qwen4_q8_row(const RbitnetIqCodebooks &tables,
    const uint8_t *weights, const uint8_t *up, const Qwen4Q8Block *packed,
    const Qwen4WideExpertTile &tile, unsigned row, JointBatchWorkspace ws) {
    const unsigned lane = threadIdx.x % 32;
    constexpr unsigned blocks = Gate ? 8 : 2;
    float sums[N]{}, ups[N]{};
    const Qwen4Q8Block *cols[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const unsigned col = Gate ? tile.assignments[i] / 8 : tile.assignments[i];
        cols[i] = packed + col * blocks * 8 + lane / 4;
    }
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned off = b * iq_block_bytes(Type);
        const auto w = iq_coefficients<Type>(tables, weights + off, lane / 4, lane % 4);
        const int lo = qwen4_signed_grid(unsigned(w.grid), w.signs);
        const int hi = qwen4_signed_grid(unsigned(w.grid >> 32), w.signs >> 4);
        int ulo = 0, uhi = 0;
        float uscale = 0;
        if constexpr (Gate) {
            const auto u = iq_coefficients<Type>(tables, up + off, lane / 4, lane % 4);
            ulo = qwen4_signed_grid(unsigned(u.grid), u.signs);
            uhi = qwen4_signed_grid(unsigned(u.grid >> 32), u.signs >> 4);
            uscale = u.scale;
        }
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            const auto &x = cols[i][b * 8];
            const int a = x.packed[2 * (lane % 4)], h = x.packed[2 * (lane % 4) + 1];
            const int dot = __dp4a(hi, h, __dp4a(lo, a, 0));
            sums[i] = fmaf(float(dot), w.scale * x.scale, sums[i]);
            if constexpr (Gate) {
                const int udot = __dp4a(uhi, h, __dp4a(ulo, a, 0));
                ups[i] = fmaf(float(udot), uscale * x.scale, ups[i]);
            }
        }
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            sums[i] += __shfl_down_sync(0xffffffffu, sums[i], step);
            if constexpr (Gate) ups[i] += __shfl_down_sync(0xffffffffu, ups[i], step);
        }
    }
    if (lane) return;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        if (i >= tile.count) break;
        const unsigned token = tile.assignments[i] / 8, slot = tile.assignments[i] % 8;
        if constexpr (Gate)
            ws.activation(token)[slot * 512 + row] = (sums[i] / (1.f + expf(-sums[i]))) * ups[i];
        else
            ws.activation(token)[4096 + slot * 2048 + row] = ws.probabilities(token)[slot] * sums[i];
    }
}

template<unsigned Type, bool Gate>
__global__ void qwen4_mmq(const RbitnetIqCodebooks *tables, const uint8_t *weights,
    const uint8_t *up, const Qwen4Q8Block *packed, JointBatchWorkspace ws,
    const unsigned *count, const Qwen4WideExpertTile *tiles) {
    constexpr unsigned rows = Gate ? 512 : 2048;
    constexpr unsigned bytes = (Gate ? 8 : 2) * iq_block_bytes(Type);
    constexpr unsigned row_tiles = rows / 4;
    for (unsigned work = blockIdx.x; work < *count * row_tiles; work += gridDim.x) {
        const auto tile = tiles[work / row_tiles];
        const unsigned row = (work % row_tiles) * 4 + threadIdx.x / 32;
        const size_t off = (size_t(tile.expert) * rows + row) * bytes;
        const auto *u = Gate ? up + off : nullptr;
        if (tile.count <= 2)
            qwen4_q8_row<Type, Gate, 2>(*tables, weights + off, u, packed, tile, row, ws);
        else if (tile.count <= 4)
            qwen4_q8_row<Type, Gate, 4>(*tables, weights + off, u, packed, tile, row, ws);
        else
            qwen4_q8_row<Type, Gate, 8>(*tables, weights + off, u, packed, tile, row, ws);
    }
}
}
