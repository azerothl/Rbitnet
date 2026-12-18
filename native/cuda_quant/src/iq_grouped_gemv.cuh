// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_iq.h"

#include <limits>

namespace {

static_assert(sizeof(RbitnetIqCodebooks) == 15488);

constexpr unsigned iq_elements = 256;
constexpr unsigned iq_warp_size = 32;
constexpr unsigned iq_threads = 256;

__host__ __device__ constexpr unsigned iq_block_bytes(unsigned type) {
    switch (type) {
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 22: return 82;
        default: return 0;
    }
}

__device__ __forceinline__ uint16_t iq_read_le16(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

__device__ __forceinline__ uint32_t iq_read_le32(const uint8_t *p) {
    // All four block strides are even, but some make every other word unaligned.
    return uint32_t(iq_read_le16(p)) | (uint32_t(iq_read_le16(p + 2)) << 16);
}

struct IqCoefficients {
    uint64_t grid;
    uint8_t signs;
    float scale;
};

// Grouped prefill owns contiguous GGUF rows with even strides. Use
// halfword loads there, retaining byte loads for external unaligned inputs.
template<bool Aligned>
__device__ __forceinline__ uint16_t iq_halfword(const uint8_t *p) {
    if constexpr (Aligned) return *reinterpret_cast<const uint16_t *>(p);
    return iq_read_le16(p);
}

template<unsigned type, bool Aligned = false>
__device__ __forceinline__ IqCoefficients iq_coefficients(
    const RbitnetIqCodebooks &tables, const uint8_t *block, unsigned group, unsigned subgroup) {
    const float d = fp16_bits_to_f32(iq_halfword<Aligned>(block));
    if constexpr (type == 16) {
        const uint8_t *packed = block + 2 + group * 8;
        const uint32_t aux = iq_halfword<Aligned>(packed + 4) | (uint32_t(iq_halfword<Aligned>(packed + 6)) << 16);
        return {
            tables.iq2_xxs[packed[subgroup]],
            tables.signs[(aux >> (7 * subgroup)) & 127],
            d * (0.5f + float(aux >> 28)) * 0.25f,
        };
    } else if constexpr (type == 17) {
        const uint16_t packed = iq_halfword<Aligned>(block + 2 + group * 8 + subgroup * 2);
        const unsigned scale = (block[66 + group] >> (4 * (subgroup / 2))) & 15;
        return {
            tables.iq2_xs[packed & 511],
            tables.signs[packed >> 9],
            d * (0.5f + float(scale)) * 0.25f,
        };
    } else if constexpr (type == 18) {
        const uint32_t aux = iq_halfword<Aligned>(block + 66 + group * 4)
            | (uint32_t(iq_halfword<Aligned>(block + 68 + group * 4)) << 16);
        const uint16_t indices = iq_halfword<Aligned>(block + 2 + group * 8 + subgroup * 2);
        const uint64_t low = tables.iq3_xxs[indices & 255];
        const uint64_t high = tables.iq3_xxs[indices >> 8];
        return {
            low | (high << 32),
            tables.signs[(aux >> (7 * subgroup)) & 127],
            d * (0.5f + float(aux >> 28)) * 0.5f,
        };
    } else {
        static_assert(type == 22);
        const unsigned index = group * 4 + subgroup;
        const unsigned high = (unsigned(block[66 + group]) << (8 - 2 * subgroup)) & 0x300u;
        const unsigned scale = (block[74 + group] >> (4 * (subgroup / 2))) & 15;
        return {
            tables.iq2_s[block[2 + index] | high],
            block[34 + index],
            d * (0.5f + float(scale)) * 0.25f,
        };
    }
}

// Each byte of an IQ grid is a positive magnitude. Apply the sign bits
// independently, without carrying across adjacent signed bytes.
__device__ __forceinline__ int qwen4_signed_grid(unsigned grid, unsigned signs) {
    // Spread four bits to the low bit of each byte. Negate within seven
    // bits first so even zero cannot carry into the next magnitude.
    const unsigned bits = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return int(((grid ^ (bits * 127u)) + bits) ^ (bits << 7));
}

template<unsigned type, bool PackedSigns = false>
__device__ __forceinline__ float iq_row_dot(
    const RbitnetIqCodebooks &tables, const uint8_t *row, const float *input, unsigned columns) {
    const unsigned lane = threadIdx.x % iq_warp_size;
    float sum = 0.0f;
    // Each lane owns one 8-value grid in each superblock, so it only loads one codebook entry.
    for (unsigned block = 0; block < columns / iq_elements; ++block) {
        const auto weights = iq_coefficients<type>(
            tables, row + size_t(block) * iq_block_bytes(type), lane / 4, lane % 4);
        const auto *activation = reinterpret_cast<const float4 *>(
            input + size_t(block) * iq_elements + lane * 8);
        const float4 low = activation[0], high = activation[1];
        const float values[] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
        if constexpr (PackedSigns) {
            #pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned word = qwen4_signed_grid(unsigned(weights.grid >> (32 * half)),
                    weights.signs >> (4 * half));
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    sum = fmaf(weights.scale * float(int8_t(word >> (8 * j))), values[4 * half + j], sum);
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const float coefficient = float((weights.grid >> (8 * i)) & 255);
                const float signed_value = weights.signs & (1u << i) ? -coefficient : coefficient;
                sum = fmaf(weights.scale * signed_value, values[i], sum);
            }
        }
    }
    for (int step = iq_warp_size / 2; step > 0; step /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    }
    return sum;
}

template<unsigned type>
__global__ void iq_grouped_gemv_kernel(
    const RbitnetIqCodebooks *__restrict__ tables, const uint8_t *weights, size_t row_bytes,
    unsigned columns, unsigned rows, unsigned experts, const unsigned *expert_indices,
    const float *input, unsigned input_stride, float *output) {
    const unsigned row = blockIdx.x * (iq_threads / iq_warp_size) + threadIdx.x / iq_warp_size;
    const unsigned slot = blockIdx.y;
    if (row >= rows) return;
    const unsigned expert = expert_indices ? expert_indices[slot] : 0;
    float sum = 0.0f;
    if (expert < experts) {
        sum = iq_row_dot<type>(*tables,
            weights + (size_t(expert) * rows + row) * row_bytes,
            input + size_t(slot) * input_stride, columns);
    }
    if (threadIdx.x % iq_warp_size == 0) output[size_t(slot) * rows + row] = sum;
}

template<unsigned type>
void launch_iquant_grouped(
    dim3 grid, const RbitnetIqCodebooks *tables, const uint8_t *weights, size_t row_bytes,
    unsigned columns, unsigned rows, unsigned experts, const unsigned *expert_indices,
    const float *input, unsigned input_stride, float *output, cudaStream_t stream) {
    iq_grouped_gemv_kernel<type><<<grid, iq_threads, 0, stream>>>(
        tables, weights, row_bytes, columns, rows, experts, expert_indices, input, input_stride, output);
}

// The two expert rows use the same eight activations per lane. Decode
// both while the vector is live, preserving each independent FMA chain.
template<unsigned Type>
__global__ void iq_moe_pair_2048(const RbitnetIqCodebooks *tables,
    const uint8_t *gate, const uint8_t *up, const unsigned *ids,
    const float *input, float *activated) {
    constexpr unsigned bytes = iq_block_bytes(Type);
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned slot = blockIdx.y, lane = threadIdx.x % 32;
    const unsigned expert = ids[slot];
    float x = 0, y = 0;
    if (expert < 256) {
        const unsigned base = (expert * 512 + row) * 8 * bytes;
        #pragma unroll 2
        for (unsigned b = 0; b < 8; ++b) {
            const unsigned off = base + b * bytes;
            const auto g = iq_coefficients<Type, true>(*tables, gate + off, lane / 4, lane % 4);
            const auto u = iq_coefficients<Type, true>(*tables, up + off, lane / 4, lane % 4);
            const auto *v = reinterpret_cast<const float4 *>(input + b * 256 + lane * 8);
            const float4 lo = v[0], hi = v[1];
            const float values[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            #pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned a = qwen4_signed_grid(unsigned(g.grid >> (32 * half)), g.signs >> (4 * half));
                const unsigned h = qwen4_signed_grid(unsigned(u.grid >> (32 * half)), u.signs >> (4 * half));
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float z = values[half * 4 + j];
                    x = fmaf(g.scale * float(int8_t(a >> (8 * j))), z, x);
                    y = fmaf(u.scale * float(int8_t(h >> (8 * j))), z, y);
                }
            }
        }
        for (int step = 16; step; step >>= 1) {
            x += __shfl_down_sync(0xffffffff, x, step);
            y += __shfl_down_sync(0xffffffff, y, step);
        }
    }
    if (!lane) activated[slot * 512 + row] = (x / (1.0f + expf(-x))) * y;
}

template<unsigned type>
__global__ void iq_moe_gate_up(
    const RbitnetIqCodebooks *tables, const uint8_t *gate, const uint8_t *up,
    size_t row_bytes, unsigned columns, unsigned rows, unsigned experts,
    const unsigned *ids, const float *input, float *activated) {
    const unsigned row = blockIdx.x * (iq_threads / iq_warp_size) + threadIdx.x / iq_warp_size;
    const unsigned slot = blockIdx.y;
    if (row >= rows) return;
    const unsigned expert = ids[slot];
    float x = 0.0f, y = 0.0f;
    if (expert < experts) {
        const size_t offset = (size_t(expert) * rows + row) * row_bytes;
        x = iq_row_dot<type>(*tables, gate + offset, input, columns);
        y = iq_row_dot<type>(*tables, up + offset, input, columns);
    }
    if (threadIdx.x % iq_warp_size == 0) {
        activated[size_t(slot) * rows + row] = (x / (1.0f + expf(-x))) * y;
    }
}

template<unsigned type>
__global__ void iq_moe_down_eight(
    const RbitnetIqCodebooks *tables, const uint8_t *down, size_t row_bytes,
    unsigned columns, unsigned rows, unsigned experts, const unsigned *ids,
    const float *probabilities, const float *activated, float *output) {
    constexpr unsigned slots = iq_threads / iq_warp_size;
    static_assert(slots == 8);
    __shared__ float contributions[slots];
    const unsigned slot = threadIdx.x / iq_warp_size;
    const unsigned expert = ids[slot];
    const unsigned row = blockIdx.x;
    float value = 0.0f;
    if (expert < experts) {
        const size_t offset = (size_t(expert) * rows + row) * row_bytes;
        value = iq_row_dot<type, true>(*tables, down + offset,
            activated + size_t(slot) * columns, columns);
    }
    if (threadIdx.x % iq_warp_size == 0) {
        contributions[slot] = __fmul_rn(probabilities[slot], value);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        // Accumulate in routing order, as in moe_combine and on the CPU.
        for (unsigned i = 0; i < slots; ++i) sum = __fadd_rn(sum, contributions[i]);
        output[row] = sum;
    }
}

bool valid_iq_bank(const RbitnetLlamaMatrix &bank, unsigned columns, unsigned rows,
    unsigned experts) {
    const unsigned bytes = iq_block_bytes(bank.type);
    return bank.weights && bytes && bank.cols == columns
        && bank.rows == size_t(rows) * experts
        && bank.row_bytes == size_t(columns / iq_elements) * bytes
        && bank.row_bytes <= std::numeric_limits<size_t>::max() / rows / experts;
}

} // namespace

extern "C" int rbitnet_cuda_iquant_grouped_gemv(
    unsigned type, const RbitnetIqCodebooks *tables, const void *weights, size_t row_bytes,
    unsigned columns, unsigned rows, unsigned experts, const unsigned *expert_indices,
    unsigned slots, const float *input, unsigned input_stride, float *output, void *stream) {
    const unsigned bytes = iq_block_bytes(type);
    if (!tables || !weights || !bytes || !input || !output || !columns || columns % iq_elements
        || !rows || !experts || !slots || slots > 65535 || slots > experts
        || (!expert_indices && (slots != 1 || experts != 1))
        || (input_stride && input_stride != columns)
        || reinterpret_cast<uintptr_t>(input) % alignof(float4)) {
        return 1;
    }
    if (row_bytes != size_t(columns / iq_elements) * bytes
        || row_bytes > std::numeric_limits<size_t>::max() / rows / experts
        || size_t(rows) > std::numeric_limits<size_t>::max() / sizeof(float) / slots
        || size_t(columns) > std::numeric_limits<size_t>::max() / sizeof(float) / slots) {
        return 1;
    }

    constexpr unsigned rows_per_block = iq_threads / iq_warp_size;
    const dim3 grid(rows / rows_per_block + (rows % rows_per_block != 0), slots);
    const auto *packed = static_cast<const uint8_t *>(weights);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
#define RBITNET_IQ_LAUNCH(id) \
    case id: \
        launch_iquant_grouped<id>(grid, tables, packed, row_bytes, columns, rows, \
            experts, expert_indices, input, input_stride, output, cuda_stream); \
        break
    switch (type) {
        RBITNET_IQ_LAUNCH(16);
        RBITNET_IQ_LAUNCH(17);
        RBITNET_IQ_LAUNCH(18);
        RBITNET_IQ_LAUNCH(22);
        default: return 1;
    }
#undef RBITNET_IQ_LAUNCH
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

extern "C" int rbitnet_cuda_iquant_grouped_moe(
    const RbitnetMoeConfig *config, const RbitnetLlamaMatrix matrices[3],
    const RbitnetIqCodebooks *tables, const unsigned *expert_indices,
    const float *probabilities, const float *input, float *gate, float *up,
    float *down, float *output, void *stream) {
    if (!config || !matrices || !tables || !expert_indices || !probabilities || !input
        || !gate || !up || !down || !output || config->oai) return 1;
    const auto &c = *config;
    const auto &g = matrices[0];
    const auto &u = matrices[1];
    const auto &d = matrices[2];
    if (!c.embd || c.embd % iq_elements || !c.ffn || c.ffn % iq_elements
        || !c.used || c.used > 65535 || c.used > c.experts
        || size_t(c.ffn) * c.used > std::numeric_limits<unsigned>::max() - (iq_threads - 1)
        || size_t(c.embd) * c.used > std::numeric_limits<unsigned>::max() - (iq_threads - 1)
        || reinterpret_cast<uintptr_t>(input) % alignof(float4)
        || reinterpret_cast<uintptr_t>(gate) % alignof(float4)
        || !valid_iq_bank(g, c.embd, c.ffn, c.experts)
        || !valid_iq_bank(u, c.embd, c.ffn, c.experts)
        || !valid_iq_bank(d, c.ffn, c.embd, c.experts)) return 1;

    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (g.type == u.type && c.embd == 2048 && c.ffn == 512 && c.experts == 256 && c.used == 8
        && ((reinterpret_cast<uintptr_t>(g.weights) | reinterpret_cast<uintptr_t>(u.weights)) & 1u) == 0) {
#define RBITNET_IQ_PAIR(id) \
        case id: iq_moe_pair_2048<id><<<dim3(128, 8), 128, 0, cuda_stream>>>( \
            tables, static_cast<const uint8_t *>(g.weights), static_cast<const uint8_t *>(u.weights), \
            expert_indices, input, gate); break
        switch (g.type) {
            RBITNET_IQ_PAIR(16);
            RBITNET_IQ_PAIR(17);
            RBITNET_IQ_PAIR(18);
            RBITNET_IQ_PAIR(22);
            default: return 1;
        }
#undef RBITNET_IQ_PAIR
    } else if (g.type == u.type) {
        constexpr unsigned rows_per_block = iq_threads / iq_warp_size;
        const dim3 grid((c.ffn + rows_per_block - 1) / rows_per_block, c.used);
#define RBITNET_IQ_MOE_GATE_UP(id) \
        case id: iq_moe_gate_up<id><<<grid, iq_threads, 0, cuda_stream>>>( \
            tables, static_cast<const uint8_t *>(g.weights), static_cast<const uint8_t *>(u.weights), \
            g.row_bytes, c.embd, c.ffn, c.experts, expert_indices, input, gate); break
        switch (g.type) {
            RBITNET_IQ_MOE_GATE_UP(16);
            RBITNET_IQ_MOE_GATE_UP(17);
            RBITNET_IQ_MOE_GATE_UP(18);
            RBITNET_IQ_MOE_GATE_UP(22);
            default: return 1;
        }
#undef RBITNET_IQ_MOE_GATE_UP
    } else {
        int status = rbitnet_cuda_iquant_grouped_gemv(g.type, tables, g.weights, g.row_bytes,
            c.embd, c.ffn, c.experts, expert_indices, c.used, input, 0, gate, stream);
        if (status) return status;
        status = rbitnet_cuda_iquant_grouped_gemv(u.type, tables, u.weights, u.row_bytes,
            c.embd, c.ffn, c.experts, expert_indices, c.used, input, 0, up, stream);
        if (status) return status;
        moe_activate<<<(c.ffn * c.used + iq_threads - 1) / iq_threads, iq_threads, 0, cuda_stream>>>(
            gate, up, nullptr, nullptr, expert_indices, c.ffn, c.used, false);
    }
    if (cudaGetLastError() != cudaSuccess) return 2;

    if (c.used == iq_threads / iq_warp_size) {
#define RBITNET_IQ_MOE_DOWN(id) \
        case id: iq_moe_down_eight<id><<<c.embd, iq_threads, 0, cuda_stream>>>( \
            tables, static_cast<const uint8_t *>(d.weights), d.row_bytes, c.ffn, c.embd, \
            c.experts, expert_indices, probabilities, gate, output); break
        switch (d.type) {
            RBITNET_IQ_MOE_DOWN(16);
            RBITNET_IQ_MOE_DOWN(17);
            RBITNET_IQ_MOE_DOWN(18);
            RBITNET_IQ_MOE_DOWN(22);
            default: return 1;
        }
#undef RBITNET_IQ_MOE_DOWN
    } else {
        const int status = rbitnet_cuda_iquant_grouped_gemv(d.type, tables, d.weights, d.row_bytes,
            c.ffn, c.embd, c.experts, expert_indices, c.used, gate, c.ffn, down, stream);
        if (status) return status;
        moe_combine<<<(c.embd + iq_threads - 1) / iq_threads, iq_threads, 0, cuda_stream>>>(
            down, nullptr, expert_indices, probabilities, c.embd, c.used, output);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
