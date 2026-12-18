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
    #pragma unroll 2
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

// The IQ2_XS and IQ2_S sub-scale can change every 16 columns.
// Each four-lane group supplies one row fragment of 16 signed bytes.
template<unsigned Type>
__device__ __forceinline__ void qwen4_iq_mma_step(const RbitnetIqCodebooks &tables,
    const uint8_t *w, size_t stride, unsigned k, int x, float d0, float d1, float (&sum)[4]) {
#if __CUDA_ARCH__ >= 800
    const unsigned sub = threadIdx.x % 4;
    const unsigned group = k / 2, index = 2 * (k % 2) + sub / 2;
    const auto a = iq_coefficients<Type>(tables, w, group, index);
    const auto b = iq_coefficients<Type>(tables, w + 8 * stride, group, index);
    const unsigned shift = 32 * (sub % 2);
    const int lo = qwen4_signed_grid(unsigned(a.grid >> shift), a.signs >> (shift / 8));
    const int hi = qwen4_signed_grid(unsigned(b.grid >> shift), b.signs >> (shift / 8));
    int dot[4];
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(lo), "r"(hi), "r"(x));
    sum[0] = fmaf(float(dot[0]), a.scale * d0, sum[0]);
    sum[1] = fmaf(float(dot[1]), a.scale * d1, sum[1]);
    sum[2] = fmaf(float(dot[2]), b.scale * d0, sum[2]);
    sum[3] = fmaf(float(dot[3]), b.scale * d1, sum[3]);
#endif
}

template<unsigned Type, bool Gate>
__global__ void qwen4_expert_mma(const RbitnetIqCodebooks *tables, const uint8_t *weights,
    const uint8_t *up, const Qwen4Q8Block *packed, JointBatchWorkspace ws,
    const unsigned *count, const Qwen4WideExpertTile *tiles) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows = Gate ? 512 : 2048, blocks = Gate ? 8 : 2;
    constexpr unsigned stride = blocks * iq_block_bytes(Type);
    const unsigned lane = threadIdx.x % 32, sub = lane % 4;
    for (unsigned work = blockIdx.x; work < *count * (rows / 64); work += gridDim.x) {
        const auto tile = tiles[work / (rows / 64)];
        const unsigned row = (work % (rows / 64)) * 64 + threadIdx.x / 32 * 16 + lane / 4;
        const size_t off = (size_t(tile.expert) * rows + row) * stride;
        const unsigned col = tile.assignments[lane / 4] / (Gate ? 8 : 1);
        const auto *q = packed + col * blocks * 8;
        float g[4]{}, u[4]{};
        for (unsigned block = 0; block < blocks; ++block) {
            const size_t offset = off + block * iq_block_bytes(Type);
            #pragma unroll 2
            for (unsigned k = 0; k < 16; ++k) {
                const auto &v = q[block * 8 + k / 2];
                const int x = v.packed[sub + 4 * (k % 2)];
                const float d0 = __shfl_sync(0xffffffffu, v.scale, sub * 8);
                const float d1 = __shfl_sync(0xffffffffu, v.scale, sub * 8 + 4);
                qwen4_iq_mma_step<Type>(*tables, weights + offset, stride, k, x, d0, d1, g);
                if constexpr (Gate)
                    qwen4_iq_mma_step<Type>(*tables, up + offset, stride, k, x, d0, d1, u);
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned j = sub * 2 + i % 2;
            if (j >= tile.count) continue;
            const unsigned token = tile.assignments[j] / 8, slot = tile.assignments[j] % 8;
            const unsigned r = row + 8 * (i / 2);
            if constexpr (Gate)
                ws.activation(token)[slot * 512 + r] = (g[i] / (1.f + expf(-g[i]))) * u[i];
            else
                ws.activation(token)[4096 + slot * 2048 + r] = ws.probabilities(token)[slot] * g[i];
        }
    }
#endif
}
}
