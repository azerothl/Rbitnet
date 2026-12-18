// SPDX-License-Identifier: MIT
// The joint FFN chunk keeps one ordered warp dot per output and token.
#include <cstdlib>
#include <cstring>
#include "iquant_reused_row.cuh"

namespace {
constexpr unsigned joint_batch_slots = joint_threads / joint_warp;
static_assert(joint_batch_slots == 8);

struct JointBatchWorkspace {
    float *cells;
    size_t stride, routed_offset, scores_offset, probabilities_offset, ids_offset;

    __device__ float *activation(unsigned token) const { return cells + size_t(token) * stride; }
    __device__ float *routed(unsigned token) const { return activation(token) + routed_offset; }
    __device__ float *scores(unsigned token) const { return activation(token) + scores_offset; }
    __device__ float *probabilities(unsigned token) const {
        return activation(token) + probabilities_offset;
    }
    __device__ unsigned *ids(unsigned token) const {
        return reinterpret_cast<unsigned *>(activation(token) + ids_offset);
    }
};
}

#include "qwen4_joint_ffn_grouped.cuh"
#include "qwen4_mmq.cuh"

namespace {
__global__ void qwen4_batch_router(
    const float *router, const float *shared_router, const float *router_bias,
    unsigned width, unsigned experts, const float *inputs, JointBatchWorkspace workspace) {
    const unsigned token = blockIdx.y;
    qwen4_joint_score_row(router, shared_router, router_bias, width, experts,
        inputs + size_t(token) * width, workspace.scores(token));
}

// Accumulate four router rows across eight tokens with the original
// lane-to-column mapping and reduction tree.
__global__ void qwen4_router_tile(const float *router, const float *shared_router,
    const float *bias, const float *inputs, JointBatchWorkspace ws, unsigned tokens) {
    const unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    if (row > 256) return;
    const unsigned first = blockIdx.y * 8, lane = threadIdx.x % 32;
    float scores[4][8]{};
    #pragma unroll 2
    for (unsigned col = lane; col < 2048; col += 32) {
        float w[4];
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            w[r] = row == 256 ? shared_router[col] : router[(row + r) * 2048 + col];
        #pragma unroll
        for (unsigned t = 0; t < 8; ++t) {
            float v = inputs[min(first + t, tokens - 1) * 2048 + col];
            #pragma unroll
            for (unsigned r = 0; r < 4; ++r)
                scores[r][t] = fmaf(w[r], v, scores[r][t]);
        }
    }
    const unsigned token = first + lane / 4;
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        float v = qwen4_tile_sum<8>(scores[r]);
        if (lane % 4 || token >= tokens || row + r > 256) continue;
        ws.scores(token)[row + r] = row == 256 ? 1.f / (1.f + expf(-v))
            : (bias ? v + bias[row + r] : v);
    }
}

__global__ void qwen4_batch_routes(unsigned experts, float scale, JointBatchWorkspace workspace) {
    const unsigned token = blockIdx.x;
    qwen4_joint_select_routes(workspace.scores(token), experts, joint_batch_slots, scale,
        workspace.ids(token), workspace.probabilities(token));
}

template<unsigned type>
__global__ void qwen4_batch_routed_gate_up(const RbitnetIqCodebooks *codebooks,
    const uint8_t *gate, const uint8_t *up, size_t row_bytes, unsigned width,
    unsigned hidden, const float *inputs, JointBatchWorkspace workspace) {
    const unsigned row = blockIdx.x * joint_batch_slots + threadIdx.x / joint_warp;
    if (row >= hidden) return;
    const unsigned slot = blockIdx.y;
    const unsigned token = blockIdx.z;
    const unsigned expert = workspace.ids(token)[slot];
    const size_t offset = (size_t(expert) * hidden + row) * row_bytes;
    const float *input = inputs + size_t(token) * width;
    const float g = iq_row_dot<type>(*codebooks, gate + offset, input, width);
    const float u = iq_row_dot<type>(*codebooks, up + offset, input, width);
    if (threadIdx.x % joint_warp == 0) {
        workspace.activation(token)[size_t(slot) * hidden + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template<unsigned type>
__global__ void qwen4_batch_routed_down(const RbitnetIqCodebooks *codebooks,
    const uint8_t *down, size_t row_bytes, unsigned width, unsigned hidden,
    JointBatchWorkspace workspace) {
    __shared__ float contributions[joint_batch_slots];
    const unsigned token = blockIdx.y;
    const unsigned row = blockIdx.x;
    const unsigned slot = threadIdx.x / joint_warp;
    const unsigned expert = workspace.ids(token)[slot];
    const size_t offset = (size_t(expert) * width + row) * row_bytes;
    const float *input = workspace.activation(token) + size_t(slot) * hidden;
    const float value = iq_row_dot<type>(*codebooks, down + offset, input, hidden);
    if (threadIdx.x % joint_warp == 0) {
        contributions[slot] = __fmul_rn(workspace.probabilities(token)[slot], value);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        // Match the scalar expert ordering, including multiplication rounding.
        for (unsigned i = 0; i < joint_batch_slots; ++i) sum = __fadd_rn(sum, contributions[i]);
        workspace.routed(token)[row] = sum;
    }
}

// Four Q8 rows share each activation read. Gate/up use matching rows
// from separate banks, down uses adjacent rows in the same bank.
template<bool Gate, unsigned N>
__global__ void qwen4_shared_pair(const uint8_t *weights, const uint8_t *up,
    size_t row_bytes, const float *inputs, JointBatchWorkspace ws, float *outputs, unsigned tokens) {
    const unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * (Gate ? 2 : 4);
    const unsigned lane = threadIdx.x % 32, first = blockIdx.y * N;
    const unsigned j = (lane % 8) * 4;
    const auto *a = weights + size_t(row) * row_bytes;
    const auto *b = Gate ? up + size_t(row) * row_bytes : a + row_bytes;
    float sums[4][N]{};
    #pragma unroll 2
    for (unsigned block = lane / 8; block < (Gate ? 64 : 16); block += 4) {
        float w[4][4];
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const auto *base = (r % 2 ? b : a) + (r / 2) * (Gate ? 1 : 2) * row_bytes + block * 34;
            const float scale = fp16_bits_to_f32(iq_halfword<true>(base));
            const unsigned word = load_q6k_probe_word(base + 2 + j);
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                w[r][k] = scale * float(int8_t(word >> (8 * k)));
        }
        #pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            const unsigned id = min(first + t, tokens - 1);
            const float *x = Gate ? inputs + id * 2048 : ws.activation(id);
            const float4 v = *reinterpret_cast<const float4 *>(x + block * 32 + j);
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                const float f = k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w;
                #pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                    sums[r][t] = fmaf(w[r][k], f, sums[r][t]);
            }
        }
    }
    const unsigned id = first + lane / (32 / N);
    [[maybe_unused]] __shared__ float partial[Gate ? 1 : N * 16];
    #pragma unroll
    for (unsigned pair = 0; pair < 2; ++pair) {
        const float x = qwen4_tile_sum<N>(sums[2 * pair]);
        const float y = qwen4_tile_sum<N>(sums[2 * pair + 1]);
        if (lane % (32 / N) || id >= tokens) continue;
        if constexpr (Gate)
            ws.activation(id)[row + pair] = (x / (1.0f + expf(-x))) * y;
        else {
            const unsigned idx = (id - first) * 16 + row % 16 + 2 * pair;
            partial[idx] = x;
            partial[idx + 1] = y;
        }
    }
    if constexpr (!Gate) {
        static_assert(N == 8);
        __syncthreads();
        const unsigned token = first + threadIdx.x / 16;
        if (token >= tokens) return;
        const unsigned r = blockIdx.x * 16 + threadIdx.x % 16;
        const float *contributions = ws.activation(token) + 4096 + r;
        float sum = 0.f;
        #pragma unroll
        for (unsigned slot = 0; slot < 8; ++slot)
            sum = __fadd_rn(sum, contributions[slot * 2048]);
        outputs[token * 2048 + r] = __fadd_rn(sum,
            __fmul_rn(ws.scores(token)[256], partial[threadIdx.x]));
    }
}

__global__ void qwen4_batch_shared_gate_up(const uint8_t *gate, const uint8_t *up,
    size_t row_bytes, unsigned width, unsigned hidden, const float *inputs,
    JointBatchWorkspace workspace) {
    const unsigned row = blockIdx.x * joint_batch_slots + threadIdx.x / joint_warp;
    if (row >= hidden) return;
    const unsigned token = blockIdx.y;
    const float *input = inputs + size_t(token) * width;
    const size_t offset = size_t(row) * row_bytes;
    const float g = quant_row_dot<QuantKind::Q8_0>(gate + offset, input, width);
    const float u = quant_row_dot<QuantKind::Q8_0>(up + offset, input, width);
    if (threadIdx.x % joint_warp == 0) {
        workspace.activation(token)[row] = (g / (1.0f + expf(-g))) * u;
    }
}

__global__ void qwen4_batch_shared_down(const uint8_t *down, size_t row_bytes,
    unsigned width, unsigned hidden, unsigned experts, JointBatchWorkspace workspace,
    float *outputs) {
    const unsigned row = blockIdx.x * joint_batch_slots + threadIdx.x / joint_warp;
    if (row >= width) return;
    const unsigned token = blockIdx.y;
    const float value = quant_row_dot<QuantKind::Q8_0>(down + size_t(row) * row_bytes,
        workspace.activation(token), hidden);
    if (threadIdx.x % joint_warp == 0) {
        outputs[size_t(token) * width + row] = __fadd_rn(workspace.routed(token)[row],
            __fmul_rn(workspace.scores(token)[experts], value));
    }
}

bool qwen4_joint_batch_supported(const RbitnetQwen4FfnDescriptor &descriptor,
    const JointFfnPlan &plan) {
    // IQ superblock strides are even. Keep unaligned external banks
    // on the byte-safe scalar path instead of issuing halfword loads.
    for (unsigned i = 2; i <= 4; ++i)
        if (reinterpret_cast<uintptr_t>(descriptor.matrices[i].weights) & 1u) return false;
    return descriptor.config.selected == joint_batch_slots
        && descriptor.matrices[2].type == descriptor.matrices[3].type
        && plan.gate_kind == QuantKind::Q8_0 && plan.up_kind == QuantKind::Q8_0
        && plan.down_kind == QuantKind::Q8_0;
}

template<unsigned Type>
void launch_qwen4_grouped_gate_up(Qwen4GroupedMode mode, unsigned blocks, cudaStream_t stream,
    const RbitnetIqCodebooks *codebooks, const uint8_t *gate, const uint8_t *up,
    size_t row_bytes, unsigned width, unsigned hidden, const float *inputs,
    JointBatchWorkspace workspace, const unsigned *tile_count, const Qwen4ExpertTile *tiles) {
    const bool paired = mode.tile & grouped_fused_gate_up_flag;
#define RBITNET_LAUNCH_GROUPED_GATE(Capacity, Paired) \
    qwen4_grouped_gate_up<Type, Capacity, Paired><<<blocks, joint_threads, 0, stream>>>( \
        codebooks, gate, up, row_bytes, width, hidden, inputs, workspace, tile_count, \
        reinterpret_cast<const Qwen4ExpertTileStorage<Capacity> *>(tiles))
    if ((mode.tile & grouped_tile_count_mask) == 8) {
        if (paired) {
            RBITNET_LAUNCH_GROUPED_GATE(8, true);
        } else {
            RBITNET_LAUNCH_GROUPED_GATE(8, false);
        }
    } else if (paired) {
        RBITNET_LAUNCH_GROUPED_GATE(4, true);
    } else {
        RBITNET_LAUNCH_GROUPED_GATE(4, false);
    }
#undef RBITNET_LAUNCH_GROUPED_GATE
}

template<unsigned Type, unsigned RowsPerCta>
void launch_qwen4_grouped_down(Qwen4GroupedMode mode, unsigned blocks, cudaStream_t stream,
    const RbitnetIqCodebooks *codebooks, const uint8_t *down, size_t row_bytes,
    unsigned width, unsigned hidden, JointBatchWorkspace workspace,
    const unsigned *tile_count, const Qwen4ExpertTile *tiles) {
    constexpr unsigned threads = RowsPerCta * joint_warp;
    if ((mode.tile & grouped_tile_count_mask) == 8) {
        qwen4_grouped_down<Type, RowsPerCta, 8><<<blocks, threads, 0, stream>>>(
            codebooks, down, row_bytes, width, hidden, workspace, tile_count,
            reinterpret_cast<const Qwen4WideExpertTile *>(tiles));
    } else {
        qwen4_grouped_down<Type, RowsPerCta, 4><<<blocks, threads, 0, stream>>>(
            codebooks, down, row_bytes, width, hidden, workspace, tile_count, tiles);
    }
}

bool enqueue_qwen4_joint_batch(const RbitnetQwen4FfnDescriptor &descriptor,
    size_t routed_offset, const float *inputs, float *outputs, float *scratch,
    size_t stride, unsigned tokens, cudaStream_t stream) {
    const auto &c = descriptor.config;
    const auto *m = descriptor.matrices;
    const size_t scores = routed_offset + c.width;
    const size_t probabilities = scores + c.experts + 1;
    const JointBatchWorkspace workspace = {
        scratch, stride, routed_offset, scores, probabilities, probabilities + c.selected,
    };
    const dim3 router_grid((c.experts + joint_batch_slots) / joint_batch_slots, tokens);
    if (tokens >= 16 && c.width == 2048 && c.experts == 256)
        qwen4_router_tile<<<dim3(17, (tokens + 7) / 8), 128, 0, stream>>>(
            static_cast<const float *>(m[0].weights), static_cast<const float *>(m[1].weights),
            descriptor.router_bias, inputs, workspace, tokens);
    else
        qwen4_batch_router<<<router_grid, joint_threads, 0, stream>>>(
            static_cast<const float *>(m[0].weights), static_cast<const float *>(m[1].weights),
            descriptor.router_bias, c.width, c.experts, inputs, workspace);
    qwen4_batch_routes<<<tokens, joint_threads, 0, stream>>>(c.experts, c.expert_scale, workspace);
    const auto grouped = qwen4_grouped_mode(c, tokens);
    const bool use_q8 = qwen4_use_q8(c, grouped);
    static const bool request_mma = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_EXPERT_MMA");
        return v && !std::strcmp(v, "1");
    }();
    const bool expert_mma = use_q8 && (qwen4_auto_mma || request_mma) && tf32_prefill_supported();
    const auto *lut = expert_mma && qwen4_q8_mode() == Qwen4Q8Mode::Both
        ? qwen4_lookup_iq(descriptor.codebooks) : nullptr;
    static const bool manual_pipeline = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_IQ_PIPELINE");
        return v && !std::strcmp(v, "1");
    }();
    static const unsigned manual_mma_width = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_MMA_TILE");
        if (v && !std::strcmp(v, "32")) return 32u;
        return v && !std::strcmp(v, "16") ? 16u : 8u;
    }();
    const bool pipeline = qwen4_auto_mma || manual_pipeline;
    const unsigned mma_width = qwen4_auto_mma ? 32u : manual_mma_width;
    const bool paired_mma = expert_mma && qwen4_q8_mode() == Qwen4Q8Mode::Both
        && (mma_width >= 16 || lut);
    const bool mma32 = paired_mma && !lut && mma_width == 32 && tokens >= mma32_min_tokens;
    static const bool request_large = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_MMQ_TILE");
        return v && !std::strcmp(v, "16");
    }();
    static const bool request_shared = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_MMQ_SHARED");
        return v && !std::strcmp(v, "1");
    }();
    const bool large = (request_large || request_shared) && tokens >= 256 && use_q8 && !expert_mma
        && qwen4_q8_mode() == Qwen4Q8Mode::Both;
    const bool shared_mmq = large && request_shared;
    unsigned *tile_count = nullptr;
    Qwen4ExpertTile *tiles = nullptr;
    if (grouped.tile) {
        tile_count = reinterpret_cast<unsigned *>(scratch + stride * tokens);
        tiles = reinterpret_cast<Qwen4ExpertTile *>(tile_count + (mma32 ? 2 : 1));
        qwen4_grouped_schedule<<<1, joint_threads, 0, stream>>>(
            workspace, tokens, c.experts, mma32 ? 32u : (large || paired_mma) ? 16u : grouped.tile, tile_count, tiles);
    }

    const dim3 gate_grid((c.routed_hidden + joint_batch_slots - 1) / joint_batch_slots,
        joint_batch_slots, tokens);
    const auto *routed_gate = static_cast<const uint8_t *>(m[2].weights);
    const auto *routed_up = static_cast<const uint8_t *>(m[3].weights);
    auto *q8 = use_q8 ? reinterpret_cast<Qwen4Q8Block *>(
        scratch + stride * tokens + qwen4_grouped_schedule_cells(tokens)) : nullptr;
    if (q8 && (reinterpret_cast<uintptr_t>(q8) & 7u))
        q8 = reinterpret_cast<Qwen4Q8Block *>(reinterpret_cast<float *>(q8) + 1);
    const auto *wide = reinterpret_cast<const Qwen4WideExpertTile *>(tiles);
    const bool gate_q8 = q8 && qwen4_q8_mode() != Qwen4Q8Mode::Down;
    const bool down_q8 = q8 && qwen4_q8_mode() != Qwen4Q8Mode::Gate;
    if (gate_q8) {
        if (expert_mma)
            qwen4_pack_q8<true, false><<<tokens * 8, 256, 0, stream>>>(inputs, workspace, q8);
        else
            qwen4_pack_q8<true, true><<<tokens * 8, 256, 0, stream>>>(inputs, workspace, q8);
    }
#define RBITNET_QWEN4_BATCH_GATE_UP(id) \
    case id: \
        if (gate_q8 && lut) { \
            qwen4_expert_mma<id, true, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles), lut); \
        } else if (paired_mma && pipeline && !((reinterpret_cast<uintptr_t>(routed_gate) | reinterpret_cast<uintptr_t>(routed_up)) & 3u)) { \
            if (mma32) qwen4_expert_mma<id, true, false, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count + 1, qwen4_long_tiles(tiles)); \
            qwen4_expert_mma<id, true, false, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (paired_mma) { \
            if (mma32) qwen4_expert_mma<id, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count + 1, qwen4_long_tiles(tiles)); \
            qwen4_expert_mma<id, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (gate_q8 && expert_mma) { \
            qwen4_expert_mma<id, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, wide); \
        } else if (large) { \
            qwen4_mmq<id, true, 16><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (gate_q8) { \
            qwen4_mmq<id, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, q8, workspace, tile_count, wide); \
        } else if (grouped.gate) { \
            launch_qwen4_grouped_gate_up<id>(grouped, qwen4_grouped_grid_blocks(c.routed_hidden, tokens), \
                stream, descriptor.codebooks, routed_gate, routed_up, m[2].row_bytes, c.width, \
                c.routed_hidden, inputs, workspace, tile_count, tiles); \
        } else { \
            qwen4_batch_routed_gate_up<id><<<gate_grid, joint_threads, 0, stream>>>( \
                descriptor.codebooks, routed_gate, routed_up, m[2].row_bytes, c.width, \
                c.routed_hidden, inputs, workspace); \
        } \
        break
    switch (m[2].type) {
        RBITNET_QWEN4_BATCH_GATE_UP(16);
        RBITNET_QWEN4_BATCH_GATE_UP(17);
        RBITNET_QWEN4_BATCH_GATE_UP(18);
        RBITNET_QWEN4_BATCH_GATE_UP(22);
        default: return false;
    }
#undef RBITNET_QWEN4_BATCH_GATE_UP

    // Shared down consumes the compact gate/up schedule directly. Only
    // the original down kernel requires rebuilding eight-column tiles.
    if (large && !shared_mmq)
        qwen4_grouped_schedule<<<1, joint_threads, 0, stream>>>(
            workspace, tokens, c.experts, grouped.tile, tile_count, tiles);
    const dim3 down_grid(c.width, tokens);
    const auto *routed_down = static_cast<const uint8_t *>(m[4].weights);
    static const bool narrow_down = [] {
        const char *warps = std::getenv("RBITNET_QWEN4_CUDA_GROUPED_DOWN_WARPS");
        return warps ? std::strcmp(warps, "4") == 0 : qwen4_configured_grouped_mode().automatic;
    }();
    if (down_q8) {
        if (expert_mma)
            qwen4_pack_q8<false, false><<<tokens * 16, 256, 0, stream>>>(inputs, workspace, q8);
        else
            qwen4_pack_q8<false, true><<<tokens * 16, 256, 0, stream>>>(inputs, workspace, q8);
    }
#define RBITNET_QWEN4_BATCH_DOWN(id) \
    case id: \
        if (down_q8 && lut) { \
            qwen4_expert_mma<id, false, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles), lut); \
        } else if (paired_mma && pipeline && !(reinterpret_cast<uintptr_t>(routed_down) & 15u)) { \
            if (mma32) qwen4_expert_mma<id, false, false, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count + 1, qwen4_long_tiles(tiles)); \
            qwen4_expert_mma<id, false, false, true><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (paired_mma) { \
            if (mma32) qwen4_expert_mma<id, false><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count + 1, qwen4_long_tiles(tiles)); \
            qwen4_expert_mma<id, false><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (down_q8 && expert_mma) { \
            qwen4_expert_mma<id, false><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count, wide); \
        } else if (shared_mmq) { \
            qwen4_mmq_shared_down<id><<<2048, dim3(32, 2), 0, stream>>>( \
                descriptor.codebooks, routed_down, q8, workspace, tile_count, \
                reinterpret_cast<const Qwen4MmqTile *>(tiles)); \
        } else if (down_q8) { \
            qwen4_mmq<id, false><<<1024, 128, 0, stream>>>( \
                descriptor.codebooks, routed_down, nullptr, q8, workspace, tile_count, wide); \
        } else if (grouped.down && narrow_down) { \
            launch_qwen4_grouped_down<id, 4>(grouped, qwen4_grouped_grid_blocks(c.width, tokens), \
                stream, descriptor.codebooks, routed_down, m[4].row_bytes, c.width, c.routed_hidden, \
                workspace, tile_count, tiles); \
        } else if (grouped.down) { \
            launch_qwen4_grouped_down<id, joint_batch_slots>(grouped, \
                qwen4_grouped_grid_blocks(c.width, tokens), stream, descriptor.codebooks, routed_down, \
                m[4].row_bytes, c.width, c.routed_hidden, workspace, tile_count, tiles); \
        } else { \
            qwen4_batch_routed_down<id><<<down_grid, joint_threads, 0, stream>>>( \
                descriptor.codebooks, routed_down, m[4].row_bytes, c.width, c.routed_hidden, workspace); \
        } \
        break
    switch (m[4].type) {
        RBITNET_QWEN4_BATCH_DOWN(16);
        RBITNET_QWEN4_BATCH_DOWN(17);
        RBITNET_QWEN4_BATCH_DOWN(18);
        RBITNET_QWEN4_BATCH_DOWN(22);
        default: return false;
    }
#undef RBITNET_QWEN4_BATCH_DOWN
    const bool fused_shared = q8 && c.shared_hidden == 512 && tokens >= 16;
    if (grouped.down && !fused_shared) {
        const dim3 reduce_grid((c.width + joint_threads - 1) / joint_threads, tokens);
        qwen4_grouped_reduce<<<reduce_grid, joint_threads, 0, stream>>>(workspace, c.width, c.routed_hidden);
    }

    // Shared intermediates overwrite the completed routed gate/up workspace.
    if (fused_shared) {
        constexpr unsigned tile = 8;
        const unsigned tiles_y = (tokens + tile - 1) / tile;
        qwen4_shared_pair<true, tile><<<dim3(64, tiles_y), 128, 0, stream>>>(
            static_cast<const uint8_t *>(m[5].weights), static_cast<const uint8_t *>(m[6].weights),
            m[5].row_bytes, inputs, workspace, outputs, tokens);
        qwen4_shared_pair<false, tile><<<dim3(128, tiles_y), 128, 0, stream>>>(
            static_cast<const uint8_t *>(m[7].weights), nullptr, m[7].row_bytes,
            inputs, workspace, outputs, tokens);
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 shared_gate_grid((size_t(c.shared_hidden) + joint_batch_slots - 1)
        / joint_batch_slots, tokens);
    qwen4_batch_shared_gate_up<<<shared_gate_grid, joint_threads, 0, stream>>>(
        static_cast<const uint8_t *>(m[5].weights), static_cast<const uint8_t *>(m[6].weights),
        m[5].row_bytes, c.width, c.shared_hidden, inputs, workspace);
    const dim3 shared_down_grid((c.width + joint_batch_slots - 1) / joint_batch_slots, tokens);
    qwen4_batch_shared_down<<<shared_down_grid, joint_threads, 0, stream>>>(
        static_cast<const uint8_t *>(m[7].weights), m[7].row_bytes, c.width,
        c.shared_hidden, c.experts, workspace, outputs);
    return cudaGetLastError() == cudaSuccess;
}
}
