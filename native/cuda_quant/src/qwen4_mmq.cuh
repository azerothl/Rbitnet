// SPDX-License-Identifier: MIT
// Experimental IQ x symmetric Q8 matrix product for routed Qwen4 prefill.
// One warp computes one output row across an expert's token tile.
#include <mutex>

namespace {
struct Qwen4Q8Block {
    int packed[8];
    float scale;
};

// Match one 256-weight IQ superblock per warp. Keep scales out of the
// packed lanes so adjacent threads read adjacent aligned pairs of words.
struct Qwen4Q8Tile {
    int2 words[32];
    float scales[8];
};
static_assert(sizeof(Qwen4Q8Tile) == 8 * sizeof(Qwen4Q8Block));

enum class Qwen4Q8Mode { Off, Gate, Down, Both };

Qwen4Q8Mode qwen4_q8_mode() {
    static const auto mode = [] {
        const char *v = std::getenv("RBITNET_QWEN4_CUDA_MMQ");
        if (v && !std::strcmp(v, "1")) return Qwen4Q8Mode::Both;
        if (v && !std::strcmp(v, "gate")) return Qwen4Q8Mode::Gate;
        if (v && !std::strcmp(v, "down")) return Qwen4Q8Mode::Down;
        return Qwen4Q8Mode::Off;
    }();
    return qwen4_auto_mma ? Qwen4Q8Mode::Both : mode;
}

bool qwen4_use_q8(const RbitnetQwen4JointFfnConfig &c, Qwen4GroupedMode mode) {
    return qwen4_q8_mode() != Qwen4Q8Mode::Off && mode.tile == 8 && mode.gate && mode.down
        && c.width == 2048 && c.routed_hidden == 512 && c.selected == 8 && c.experts == 256;
}

// Reuse the gate buffer for down after gate/up has finished on the same stream.
size_t qwen4_q8_cells(const RbitnetQwen4JointFfnConfig &c, Qwen4GroupedMode mode, unsigned tokens) {
    static_assert(sizeof(Qwen4Q8Block) == 9 * sizeof(float));
    return qwen4_use_q8(c, mode) ? size_t(tokens) * c.selected * (c.routed_hidden / 32) * 9 + 1 : 0;
}

template<bool Gate, bool Tiled>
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
    if constexpr (Tiled) {
        auto &tile = reinterpret_cast<Qwen4Q8Tile *>(output)[blockIdx.x];
        reinterpret_cast<signed char *>(tile.words)[threadIdx.x] = static_cast<signed char>(q);
        if (!lane) tile.scales[threadIdx.x / 32] = d;
    } else {
        reinterpret_cast<signed char *>(output[group].packed)[lane] = static_cast<signed char>(q);
        if (!lane) output[group].scale = d;
    }
}

// At each level pair two columns and exchange only the partials
// needed by the other half. Lane groups finish separate tokens using
// the same 16,8,4,2,1 summation tree as the single-output reduction.
template<unsigned Active, unsigned Step = 16, unsigned N>
__device__ __forceinline__ float qwen4_tile_sum(float (&values)[N]) {
    if constexpr (Active > 1) {
        const bool upper = (threadIdx.x & Step) != 0;
        #pragma unroll
        for (unsigned j = 0; j < Active / 2; ++j) {
            const float a = values[j], b = values[j + Active / 2];
            const float other = __shfl_xor_sync(0xffffffffu, upper ? a : b, Step);
            values[j] = (upper ? b : a) + other;
        }
        return qwen4_tile_sum<Active / 2, Step / 2>(values);
    } else {
        float sum = values[0];
        #pragma unroll
        for (unsigned step = Step; step; step >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, step);
        return sum;
    }
}

template<unsigned Type, bool Gate, unsigned N, typename Tile>
__device__ __forceinline__ void qwen4_q8_row(const RbitnetIqCodebooks &tables,
    const uint8_t *weights, const uint8_t *up, const Qwen4Q8Block *packed,
    const Tile &tile, unsigned row, JointBatchWorkspace ws) {
    const unsigned lane = threadIdx.x % 32;
    constexpr unsigned blocks = Gate ? 8 : 2;
    float sums[N]{}, ups[N]{};
    const Qwen4Q8Tile *cols[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const unsigned col = Gate ? tile.assignments[i] / 8 : tile.assignments[i];
        cols[i] = reinterpret_cast<const Qwen4Q8Tile *>(packed) + col * blocks;
    }
    #pragma unroll 2
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned off = b * iq_block_bytes(Type);
        const auto w = iq_coefficients<Type, true>(tables, weights + off, lane / 4, lane % 4);
        const int lo = qwen4_signed_grid(unsigned(w.grid), w.signs);
        const int hi = qwen4_signed_grid(unsigned(w.grid >> 32), w.signs >> 4);
        int ulo = 0, uhi = 0;
        float uscale = 0;
        if constexpr (Gate) {
            const auto u = iq_coefficients<Type, true>(tables, up + off, lane / 4, lane % 4);
            ulo = qwen4_signed_grid(unsigned(u.grid), u.signs);
            uhi = qwen4_signed_grid(unsigned(u.grid >> 32), u.signs >> 4);
            uscale = u.scale;
        }
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            const auto &x = cols[i][b];
            const int2 pair = x.words[lane];
            const float scale = x.scales[lane / 4];
            const int a = pair.x, h = pair.y;
            const int dot = __dp4a(hi, h, __dp4a(lo, a, 0));
            sums[i] = fmaf(float(dot), w.scale * scale, sums[i]);
            if constexpr (Gate) {
                const int udot = __dp4a(uhi, h, __dp4a(ulo, a, 0));
                ups[i] = fmaf(float(udot), uscale * scale, ups[i]);
            }
        }
    }
    const float value = qwen4_tile_sum<N>(sums);
    float u = 0;
    if constexpr (Gate) u = qwen4_tile_sum<N>(ups);
    const unsigned i = lane / (32 / N);
    if (lane % (32 / N) || i >= tile.count) return;
    const unsigned token = tile.assignments[i] / 8, slot = tile.assignments[i] % 8;
    if constexpr (Gate)
        ws.activation(token)[slot * 512 + row] = (value / (1.f + expf(-value))) * u;
    else
        ws.activation(token)[4096 + slot * 2048 + row] = ws.probabilities(token)[slot] * value;
}

// SoA keeps each lane's signed IQ words and scale in separate banks.
struct Qwen4DecodedIQ {
    int lo[32], hi[32];
    float scale[32];
};

template<unsigned Type>
__device__ __forceinline__ void qwen4_stage_iq(Qwen4DecodedIQ &dst,
    const RbitnetIqCodebooks &tables, const uint8_t *weights, unsigned lane) {
    const auto w = iq_coefficients<Type, true>(tables, weights, lane / 4, lane % 4);
    dst.lo[lane] = qwen4_signed_grid(unsigned(w.grid), w.signs);
    dst.hi[lane] = qwen4_signed_grid(unsigned(w.grid >> 32), w.signs >> 4);
    dst.scale[lane] = w.scale;
}

// Two output rows x two groups of eight assignments. Each warp decodes
// one row. Both warps consume both rows, reusing each Q8 load twice.
template<unsigned Type>
__global__ void __launch_bounds__(64, 6) qwen4_mmq_shared_down(
    const RbitnetIqCodebooks *tables, const uint8_t *weights,
    const Qwen4Q8Block *packed, JointBatchWorkspace ws, const unsigned *count,
    const Qwen4MmqTile *tiles) {
    constexpr unsigned rows = 2048;
    constexpr unsigned blocks = 2;
    constexpr unsigned bytes = blocks * iq_block_bytes(Type);
    __shared__ Qwen4DecodedIQ decoded[2][blocks];
    const unsigned warp = threadIdx.y, lane = threadIdx.x;
    for (unsigned work = blockIdx.x; work < *count * (rows / 2); work += gridDim.x) {
        const auto &tile = tiles[work / (rows / 2)];
        const unsigned base = (work % (rows / 2)) * 2;
        const unsigned row = base + warp;
        const size_t off = (size_t(tile.expert) * rows + row) * bytes;
        if (tile.count <= 8) {
            if (tile.count <= 2)
                qwen4_q8_row<Type, false, 2>(*tables, weights + off, nullptr, packed, tile, row, ws);
            else if (tile.count <= 4)
                qwen4_q8_row<Type, false, 4>(*tables, weights + off, nullptr, packed, tile, row, ws);
            else
                qwen4_q8_row<Type, false, 8>(*tables, weights + off, nullptr, packed, tile, row, ws);
            continue;
        }
        #pragma unroll 2
        for (unsigned b = 0; b < blocks; ++b) {
            const size_t pos = off + b * iq_block_bytes(Type);
            qwen4_stage_iq<Type>(decoded[warp][b], *tables, weights + pos, lane);
        }
        __syncthreads();
        float sums[2][8]{};
        #pragma unroll 2
        for (unsigned b = 0; b < blocks; ++b) {
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned col = tile.assignments[warp * 8 + j];
                const auto &x = reinterpret_cast<const Qwen4Q8Tile *>(packed)[col * blocks + b];
                const int2 q = x.words[lane];
                const float scale = x.scales[lane / 4];
                #pragma unroll
                for (unsigned r = 0; r < 2; ++r) {
                    const auto &w = decoded[r][b];
                    const int dot = __dp4a(w.hi[lane], q.y, __dp4a(w.lo[lane], q.x, 0));
                    sums[r][j] = fmaf(float(dot), w.scale[lane] * scale, sums[r][j]);
                }
            }
        }
        __syncthreads(); // Both consumers finished before reusing decoded.
        const unsigned i = warp * 8 + lane / 4;
        const unsigned id = tile.assignments[i], token = id / 8, slot = id % 8;
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            const float g = qwen4_tile_sum<8>(sums[r]);
            if (lane % 4 == 0 && i < tile.count)
                ws.activation(token)[4096 + slot * 2048 + base + r] = ws.probabilities(token)[slot] * g;
        }
    }
}

// The paired 16-column gate/up holds 32 accumulators per lane.
template<unsigned Type, bool Gate, unsigned Capacity = 8, typename Tile>
__global__ void __launch_bounds__(128, (Capacity == 16 ? 3 : 5)) qwen4_mmq(const RbitnetIqCodebooks *tables, const uint8_t *weights,
    const uint8_t *up, const Qwen4Q8Block *packed, JointBatchWorkspace ws,
    const unsigned *count, const Tile *tiles) {
    constexpr unsigned rows = Gate ? 512 : 2048;
    constexpr unsigned bytes = (Gate ? 8 : 2) * iq_block_bytes(Type);
    constexpr unsigned row_tiles = rows / 4;
    for (unsigned work = blockIdx.x; work < *count * row_tiles; work += gridDim.x) {
        const auto tile = tiles[work / row_tiles];
        const unsigned row = (work % row_tiles) * 4 + threadIdx.x / 32;
        const size_t off = (size_t(tile.expert) * rows + row) * bytes;
        const auto *u = Gate ? up + off : nullptr;
        if constexpr (Capacity == 16) {
            if (tile.count > 8) {
                qwen4_q8_row<Type, Gate, 16>(*tables, weights + off, u, packed, tile, row, ws);
                continue;
            }
        }
        if (tile.count <= 2)
            qwen4_q8_row<Type, Gate, 2>(*tables, weights + off, u, packed, tile, row, ws);
        else if (tile.count <= 4)
            qwen4_q8_row<Type, Gate, 4>(*tables, weights + off, u, packed, tile, row, ws);
        else
            qwen4_q8_row<Type, Gate, 8>(*tables, weights + off, u, packed, tile, row, ws);
    }
}

// Each codebook word represents four adjacent INT8 weights in MMA operand
// order. Precompute every sign nibble once, keeping the original GGUF indices.
struct Qwen4SignedIQ {
    int words[3840][16];
};
static_assert(sizeof(Qwen4SignedIQ) == 240 * 1024);

__global__ void qwen4_prepare_iq(const RbitnetIqCodebooks *tables, Qwen4SignedIQ *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned word = i / 16;
    const unsigned grid = word / 2;
    const unsigned shift = 32 * (word % 2);
    const unsigned value = grid < 256 ? unsigned(tables->iq2_xxs[grid] >> shift)
        : grid < 768 ? unsigned(tables->iq2_xs[grid - 256] >> shift)
        : grid < 1792 ? unsigned(tables->iq2_s[grid - 768] >> shift)
        : tables->iq3_xxs[word - 3584];
    out->words[word][i % 16] = qwen4_signed_grid(value, i % 16);
}

// Keep the public GGUF codebook ABI unchanged. A runtime unregisters before
// releasing its device buffers. An unregistered caller uses the original MMA.
struct Qwen4IqBinding {
    const RbitnetIqCodebooks *tables;
    Qwen4SignedIQ *packed;
};
std::mutex qwen4_iq_lock;
Qwen4IqBinding qwen4_iq_bindings[16]{};

const Qwen4SignedIQ *qwen4_lookup_iq(const RbitnetIqCodebooks *tables) {
    std::lock_guard<std::mutex> guard(qwen4_iq_lock);
    for (auto &entry : qwen4_iq_bindings)
        if (entry.tables == tables) return entry.packed;
    return nullptr;
}
}

extern "C" RBITNET_CUDA_API int rbitnet_cuda_qwen4_pack_iq_v1(
    const RbitnetIqCodebooks *tables, void *storage, size_t bytes) {
    if (!tables) return 1;
    std::lock_guard<std::mutex> guard(qwen4_iq_lock);
    if (!storage) {
        for (auto &entry : qwen4_iq_bindings)
            if (entry.tables == tables) entry = {};
        return 0;
    }
    if (!tf32_prefill_supported() || bytes != sizeof(Qwen4SignedIQ)) return 1;
    auto *packed = static_cast<Qwen4SignedIQ *>(storage);
    for (auto &entry : qwen4_iq_bindings) {
        if (entry.tables) continue;
        qwen4_prepare_iq<<<240, 256>>>(tables, packed);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess)
            return 2;
        entry = {tables, packed};
        return 0;
    }
    return 1;
}

namespace {
struct Qwen4MmaWord { int value; float scale; };

template<unsigned Type>
__device__ __forceinline__ Qwen4MmaWord qwen4_packed_word(
    const RbitnetIqCodebooks &tables, const Qwen4SignedIQ &packed,
    const uint8_t *block, unsigned k, unsigned sub) {
    const unsigned group = k / 2, index = k * 2 + sub / 2, half = sub % 2;
    unsigned word, signs, scale;
    if constexpr (Type == 16 || Type == 18) {
        const auto *aux = block + (Type == 16 ? 6 + group * 8 : 66 + group * 4);
        const unsigned bits = iq_halfword<true>(aux) | (unsigned(iq_halfword<true>(aux + 2)) << 16);
        scale = bits >> 28;
        signs = tables.signs[(bits >> (7 * (index % 4))) & 127];
        if constexpr (Type == 16)
            word = 2 * block[2 + group * 8 + index % 4] + half;
        else
            word = 3584 + block[2 + 2 * index + half];
    } else if constexpr (Type == 17) {
        const unsigned v = iq_halfword<true>(block + 2 + 2 * index);
        word = 512 + 2 * (v & 511) + half;
        signs = tables.signs[v >> 9];
        scale = (block[66 + group] >> (4 * (k % 2))) & 15;
    } else {
        static_assert(Type == 22);
        const unsigned high = (block[66 + group] >> (2 * (index % 4))) & 3;
        word = 1536 + 2 * (block[2 + index] + high * 256) + half;
        signs = block[34 + index];
        scale = (block[74 + group] >> (4 * (k % 2))) & 15;
    }
    const float d = fp16_bits_to_f32(iq_halfword<true>(block));
    return {packed.words[word][(signs >> (4 * half)) & 15],
        d * (0.5f + float(scale)) * (Type == 18 ? 0.5f : 0.25f)};
}

// Precondition 32 weights into two consecutive k16 operands. A lane
// expands one eight-byte grid. Exchange the inner words with its neighbor
// to put signed bytes in MMA order without a full model-sized INT8 copy.
struct Qwen4MmaPair {
    int code[2];
    float scale[2];
};

template<unsigned Type>
__device__ __forceinline__ Qwen4MmaPair qwen4_mma_pair(
    const RbitnetIqCodebooks &tables, const uint8_t *w, unsigned group) {
    const unsigned sub = threadIdx.x % 4;
    const auto c = iq_coefficients<Type, true>(tables, w, group, (sub / 2) + (sub % 2) * 2);
    const int lo = qwen4_signed_grid(unsigned(c.grid), c.signs);
    const int hi = qwen4_signed_grid(unsigned(c.grid >> 32), c.signs >> 4);
    const bool odd = sub % 2;
    const int exchanged = __shfl_xor_sync(0xffffffff, odd ? lo : hi, 1);
    float d0 = c.scale, d1 = c.scale;
    if constexpr (Type == 17 || Type == 22) {
        const float other = __shfl_xor_sync(0xffffffff, c.scale, 1);
        if (odd) d0 = other;
        else d1 = other;
    }
    return {{odd ? exchanged : lo, odd ? hi : exchanged}, {d0, d1}};
}

// The IQ2_XS and IQ2_S sub-scale can change every 16 columns.
// Each four-lane group supplies one row fragment of 16 signed bytes.
template<unsigned Type, bool Prepack, unsigned Groups, bool Pair>
__device__ __forceinline__ void qwen4_iq_mma_step(const RbitnetIqCodebooks &tables,
    const Qwen4SignedIQ *lut,
    const uint8_t *w, size_t stride, unsigned k,
    const int *xs, const float *scales0, const float *scales1, float *sums, Qwen4MmaPair *pairs) {
#if __CUDA_ARCH__ >= 800
    const unsigned sub = threadIdx.x % 4;
    int lo, hi;
    float da, db;
    if constexpr (Pair) {
        if (!(k % 2)) {
            pairs[0] = qwen4_mma_pair<Type>(tables, w, k / 2);
            pairs[1] = qwen4_mma_pair<Type>(tables, w + 8 * stride, k / 2);
        }
        lo = pairs[0].code[k % 2];
        hi = pairs[1].code[k % 2];
        da = pairs[0].scale[k % 2];
        db = pairs[1].scale[k % 2];
    } else if constexpr (Prepack) {
        const auto a = qwen4_packed_word<Type>(tables, *lut, w, k, sub);
        const auto b = qwen4_packed_word<Type>(tables, *lut, w + 8 * stride, k, sub);
        lo = a.value;
        hi = b.value;
        da = a.scale;
        db = b.scale;
    } else {
        const unsigned group = k / 2, index = 2 * (k % 2) + sub / 2;
        const auto a = iq_coefficients<Type>(tables, w, group, index);
        const auto b = iq_coefficients<Type>(tables, w + 8 * stride, group, index);
        const unsigned shift = 32 * (sub % 2);
        lo = qwen4_signed_grid(unsigned(a.grid >> shift), a.signs >> (shift / 8));
        hi = qwen4_signed_grid(unsigned(b.grid >> shift), b.signs >> (shift / 8));
        da = a.scale;
        db = b.scale;
    }
    // Two MMA instructions share the same signed operand pair.
    #pragma unroll
    for (unsigned n = 0; n < Groups; ++n) {
        const int x = xs[n];
        const float d0 = scales0[n], d1 = scales1[n];
        float *sum = sums + n * 4;
        int dot[4];
        asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
            : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
            : "r"(lo), "r"(hi), "r"(x));
        sum[0] = fmaf(float(dot[0]), da * d0, sum[0]);
        sum[1] = fmaf(float(dot[1]), da * d1, sum[1]);
        sum[2] = fmaf(float(dot[2]), db * d0, sum[2]);
        sum[3] = fmaf(float(dot[3]), db * d1, sum[3]);
    }
#endif
}

template<unsigned Type, bool Gate, bool Prepack = false, bool Pipeline = false, typename Tile>
__global__ void qwen4_expert_mma(const RbitnetIqCodebooks *tables, const uint8_t *weights,
    const uint8_t *up, const Qwen4Q8Block *packed, JointBatchWorkspace ws,
    const unsigned *count, const Tile *tiles, const Qwen4SignedIQ *lut = nullptr) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows = Gate ? 512 : 2048, blocks = Gate ? 8 : 2;
    constexpr unsigned stride = blocks * iq_block_bytes(Type);
    const unsigned lane = threadIdx.x % 32, sub = lane % 4;
    constexpr unsigned groups = sizeof(tiles->assignments) / sizeof(tiles->assignments[0]) / 8;
    constexpr unsigned bytes = iq_block_bytes(Type);
    // Each GGUF block starts on alternating 4-byte and 2-byte boundaries.
    // Read the adjacent halfword within the same pair for aligned copies.
    static_assert(bytes % 4 == 2 && blocks % 2 == 0);
    constexpr unsigned pitch = Gate ? bytes + 2 : stride;
    // Padding shifts successive Down tokens by 12 banks instead of 8.
    constexpr unsigned activation_pitch = Gate ? 72 : 76;
    constexpr unsigned bank = 64 * pitch;
    struct Stage {
        int activation[groups * 8][activation_pitch];
        uint8_t iq[Gate ? bank * 2 : 16];
    };
    __shared__ __align__(16) uint8_t storage[Pipeline ? 2 * sizeof(Stage) + (Gate ? 0 : bank) : 1];
    auto *stages = reinterpret_cast<Stage *>(storage);
    for (unsigned work = blockIdx.x; work < *count * (rows / 64); work += gridDim.x) {
        const auto tile = tiles[work / (rows / 64)];
        const unsigned row = (work % (rows / 64)) * 64 + threadIdx.x / 32 * 16 + lane / 4;
        const size_t off = (size_t(tile.expert) * rows + row) * stride;
        float g[4 * groups]{}, u[4 * groups]{};
        auto stage = [&](unsigned block) {
            auto &dst = stages[block % 2];
            const unsigned local = row % 64;
            const size_t base = off - local * stride;
            if constexpr (Gate) {
                for (unsigned i = threadIdx.x * 4; i < bank; i += 128 * 4) {
                    const size_t src = base + block * bytes - 2 * (block % 2) + (i / pitch) * stride + i % pitch;
                    __pipeline_memcpy_async(dst.iq + i, weights + src, 4);
                    __pipeline_memcpy_async(dst.iq + bank + i, up + src, 4);
                }
            } else if (!block) {
                // Both Down superblocks form one contiguous 64-row slab.
                // Load them together, then overlap the second activation tile.
                auto *iq = storage + 2 * sizeof(Stage);
                for (unsigned i = threadIdx.x * 16; i < bank; i += 128 * 16)
                    __pipeline_memcpy_async(iq + i, weights + base + i, 16);
            }
            constexpr unsigned pieces = 8 * sizeof(Qwen4Q8Block) / 8;
            for (unsigned i = threadIdx.x; i < groups * 8 * pieces; i += 128) {
                const unsigned col = tile.assignments[i / pieces] / (Gate ? 8 : 1);
                const auto *src = packed + (col * blocks + block) * 8;
                __pipeline_memcpy_async(reinterpret_cast<uint8_t *>(dst.activation[i / pieces]) + (i % pieces) * 8,
                    reinterpret_cast<const uint8_t *>(src) + (i % pieces) * 8, 8);
            }
            __pipeline_commit();
        };
        // Down reuses a single slab across both blocks. Wait for every
        // warp to finish the previous work item before overwriting it.
        if constexpr (Pipeline && !Gate) __syncthreads();
        if constexpr (Pipeline) stage(0);
        for (unsigned block = 0; block < blocks; ++block) {
            const size_t offset = off + block * bytes;
            const auto *w = weights + offset;
            const auto *other = Gate ? up + offset : nullptr;
            if constexpr (Pipeline) {
                __pipeline_wait_prior(0);
                __syncthreads();
                if (block + 1 < blocks) stage(block + 1);
                if constexpr (Gate) {
                    w = stages[block % 2].iq + (row % 64) * pitch + 2 * (block % 2);
                    other = w + bank;
                } else {
                    w = storage + 2 * sizeof(Stage) + (row % 64) * pitch + block * bytes;
                }
            }
            Qwen4MmaPair pair[2], up_pair[2];
            #pragma unroll 2
            for (unsigned k = 0; k < 16; ++k) {
                int x[groups];
                float d0[groups], d1[groups];
                #pragma unroll
                for (unsigned n = 0; n < groups; ++n) {
                    const unsigned col = tile.assignments[n * 8 + lane / 4] / (Gate ? 8 : 1);
                    const auto &v = Pipeline
                        ? reinterpret_cast<const Qwen4Q8Block *>(stages[block % 2].activation[n * 8 + lane / 4])[k / 2]
                        : packed[(col * blocks + block) * 8 + k / 2];
                    x[n] = v.packed[sub + 4 * (k % 2)];
                    d0[n] = __shfl_sync(0xffffffffu, v.scale, sub * 8);
                    d1[n] = __shfl_sync(0xffffffffu, v.scale, sub * 8 + 4);
                }
                qwen4_iq_mma_step<Type, Prepack, groups, Pipeline>(*tables, lut, w, Pipeline ? pitch : stride, k, x, d0, d1, g, pair);
                if constexpr (Gate)
                    qwen4_iq_mma_step<Type, Prepack, groups, Pipeline>(*tables, lut, other, Pipeline ? pitch : stride, k, x, d0, d1, u, up_pair);
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 4 * groups; ++i) {
            const unsigned j = (i / 4) * 8 + sub * 2 + i % 2;
            if (j >= tile.count) continue;
            const unsigned token = tile.assignments[j] / 8, slot = tile.assignments[j] % 8;
            const unsigned r = row + 8 * ((i / 2) % 2);
            if constexpr (Gate)
                ws.activation(token)[slot * 512 + r] = (g[i] / (1.f + expf(-g[i]))) * u[i];
            else
                ws.activation(token)[4096 + slot * 2048 + r] = ws.probabilities(token)[slot] * g[i];
        }
    }
#endif
}
}
