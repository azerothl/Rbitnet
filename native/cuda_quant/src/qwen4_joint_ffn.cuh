// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_joint_ffn.h"

namespace {
constexpr unsigned joint_threads = 256;
constexpr unsigned joint_warp = 32;
constexpr unsigned joint_chunk_limit = 32;
constexpr unsigned resident_joint_chunk_limit = qwen4_resident_tokens;

struct JointFfnWorkspace {
    size_t routed_gate_cells, projection_cells, total_cells;
};

JointFfnWorkspace joint_workspace(const RbitnetQwen4JointFfnConfig *config) {
    if (!config) return {};
    const auto &c = *config;
    if (!c.width || c.width % iq_elements || !c.routed_hidden || c.routed_hidden % iq_elements
        || !c.shared_hidden || !c.experts || c.experts > joint_threads
        || !c.selected || c.selected > 8 || c.selected > c.experts
        || size_t(c.routed_hidden) * c.selected > std::numeric_limits<unsigned>::max() - joint_threads
        || size_t(c.width) * c.selected > std::numeric_limits<unsigned>::max() - joint_threads) return {};

    const size_t gates = size_t(c.routed_hidden) * c.selected;
    const size_t routed_cells = 2 * gates + (c.selected == 8 ? 0 : size_t(c.width) * c.selected);
    const size_t shared_cells = 2 * size_t(c.shared_hidden);
    const size_t projection_cells = routed_cells > shared_cells ? routed_cells : shared_cells;
    return {gates, projection_cells, projection_cells + c.width + c.experts + 1 + 2 * c.selected};
}

__device__ __forceinline__ void qwen4_joint_score_row(
    const float *router, const float *shared_router, const float *router_bias,
    unsigned width, unsigned experts, const float *input, float *scores) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / joint_warp;
    if (row > experts) return;
    const auto *weights = row == experts ? shared_router : router + size_t(row) * width;
    const float score = quant_row_dot<QuantKind::F32>(
        reinterpret_cast<const uint8_t *>(weights), input, width);
    if (threadIdx.x % joint_warp == 0) {
        scores[row] = row == experts ? 1.0f / (1.0f + expf(-score))
            : (router_bias ? score + router_bias[row] : score);
    }
}

__global__ void qwen4_joint_router(
    const float *router, const float *shared_router, const float *router_bias,
    unsigned width, unsigned experts, const float *input, float *scores) {
    qwen4_joint_score_row(router, shared_router, router_bias, width, experts, input, scores);
}

__device__ uint64_t qwen4_route_key(float score, unsigned expert) {
    const unsigned bits = __float_as_uint(score);
    // Equivalent to Rust f32::total_cmp, with smaller expert index winning a tie.
    const unsigned ordered = bits & 0x80000000u ? ~bits : (bits ^ 0x80000000u);
    return (uint64_t(ordered) << 32) | (~expert);
}

__device__ __forceinline__ void qwen4_joint_select_routes(
    const float *scores, unsigned experts, unsigned selected, float scale,
    unsigned *ids, float *probabilities) {
    __shared__ uint64_t warp_maximum[joint_threads / joint_warp];
    __shared__ unsigned winner;
    const unsigned expert = threadIdx.x;
    const unsigned lane = expert % joint_warp;
    uint64_t key = expert < experts ? qwen4_route_key(scores[expert], expert) : 0;
    float largest = 0.0f;
    float sum = 0.0f;
    for (unsigned slot = 0; slot < selected; ++slot) {
        uint64_t maximum = key;
        for (int step = joint_warp / 2; step > 0; step /= 2) {
            const uint64_t other = __shfl_down_sync(0xffffffffu, maximum, step);
            if (other > maximum) maximum = other;
        }
        if (lane == 0) warp_maximum[expert / joint_warp] = maximum;
        __syncthreads();
        if (expert == 0) {
            maximum = 0;
            for (const uint64_t other : warp_maximum) {
                if (other > maximum) maximum = other;
            }
            winner = ~unsigned(maximum);
            ids[slot] = winner;
            const float score = scores[winner];
            if (slot == 0) largest = score;
            const float probability = expf(score - largest);
            probabilities[slot] = probability;
            sum = __fadd_rn(sum, probability);
        }
        __syncthreads();
        if (expert == winner) key = 0;
    }
    if (expert == 0) {
        const float scaling = scale / sum;
        for (unsigned i = 0; i < selected; ++i) {
            probabilities[i] = __fmul_rn(probabilities[i], scaling);
        }
    }
}

__global__ void qwen4_joint_routes(
    const float *scores, unsigned experts, unsigned selected, float scale,
    unsigned *ids, float *probabilities) {
    qwen4_joint_select_routes(scores, experts, selected, scale, ids, probabilities);
}

__global__ void qwen4_joint_combine(
    const float *routed, const float *shared_gate, unsigned width, float *output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    output[i] = __fadd_rn(routed[i], __fmul_rn(*shared_gate, output[i]));
}

struct JointFfnPlan {
    JointFfnWorkspace layout;
    QuantKind gate_kind, up_kind, down_kind;
};

bool aligned_joint_workspace(const void *workspace) {
    return workspace && reinterpret_cast<uintptr_t>(workspace) % alignof(float4) == 0;
}
bool plan_joint_ffn(const RbitnetQwen4JointFfnConfig *config, const RbitnetLlamaMatrix matrices[8],
    const RbitnetIqCodebooks *codebooks, size_t workspace_bytes, JointFfnPlan &plan) {
    const auto layout = joint_workspace(config);
    if (!layout.total_cells || !matrices || !codebooks
        || workspace_bytes < layout.total_cells * sizeof(float)) return false;

    const auto &c = *config;
    const auto &router = matrices[0];
    const auto &shared_router = matrices[1];
    const auto &gate = matrices[5];
    const auto &up = matrices[6];
    const auto &down = matrices[7];
    QuantKind gate_kind, up_kind, down_kind;
    if (router.type != 0 || !qwen_matrix_valid(router, c.width, c.experts)
        || shared_router.type != 0 || !qwen_matrix_valid(shared_router, c.width, 1)
        || !valid_iq_bank(matrices[2], c.width, c.routed_hidden, c.experts)
        || !valid_iq_bank(matrices[3], c.width, c.routed_hidden, c.experts)
        || !valid_iq_bank(matrices[4], c.routed_hidden, c.width, c.experts)
        || !qwen_matrix_valid(gate, c.width, c.shared_hidden)
        || !qwen_matrix_valid(up, c.width, c.shared_hidden)
        || !qwen_matrix_valid(down, c.shared_hidden, c.width)
        || !resident_kind(gate.type, gate_kind) || !resident_kind(up.type, up_kind)
        || !resident_kind(down.type, down_kind)) return false;
    plan = {layout, gate_kind, up_kind, down_kind};
    return true;
}

int enqueue_joint_ffn(const RbitnetQwen4JointFfnConfig &c, const RbitnetLlamaMatrix matrices[8],
    const RbitnetIqCodebooks *codebooks, const float *router_bias, const float *input, void *workspace,
    float *output, cudaStream_t cuda_stream, const JointFfnPlan &plan) {
    const auto &layout = plan.layout;
    const auto &router = matrices[0];
    const auto &shared_router = matrices[1];
    const auto &gate = matrices[5];
    const auto &up = matrices[6];
    const auto &down = matrices[7];
    const auto gate_kind = plan.gate_kind, up_kind = plan.up_kind, down_kind = plan.down_kind;
    auto *scratch = static_cast<float *>(workspace);
    float *routed = scratch + layout.projection_cells;
    float *scores = routed + c.width;
    float *probabilities = scores + c.experts + 1;
    auto *ids = reinterpret_cast<unsigned *>(probabilities + c.selected);
    qwen4_joint_router<<<(c.experts + 8) / 8, joint_threads, 0, cuda_stream>>>(
        static_cast<const float *>(router.weights), static_cast<const float *>(shared_router.weights),
        router_bias, c.width, c.experts, input, scores);
    qwen4_joint_routes<<<1, joint_threads, 0, cuda_stream>>>(
        scores, c.experts, c.selected, c.expert_scale, ids, probabilities);
    if (cudaGetLastError() != cudaSuccess) return 2;

    float *routed_up = scratch + layout.routed_gate_cells;
    const RbitnetMoeConfig moe = {c.width, c.routed_hidden, c.experts, c.selected, 0};
    const int status = rbitnet_cuda_iquant_grouped_moe(&moe, matrices + 2, codebooks,
        ids, probabilities, input, scratch, routed_up, routed_up + layout.routed_gate_cells,
        routed, cuda_stream);
    if (status) return status;

    // Shared activation can reuse the routed workspace once the routed sum is ready.
    if (gate_kind == QuantKind::Q8_0 && up_kind == QuantKind::Q8_0) {
        qwen4_shared_gate_up_q8<<<(size_t(c.shared_hidden) + 7) / 8, joint_threads, 0, cuda_stream>>>(
            static_cast<const uint8_t *>(gate.weights), static_cast<const uint8_t *>(up.weights),
            gate.row_bytes, input, c.width, c.shared_hidden, scratch);
    } else {
        float *shared_up = scratch + c.shared_hidden;
        launch_quant_kernel(gate_kind, gate.weights, gate.row_bytes, input, c.width,
            c.shared_hidden, c.shared_hidden, scratch, cuda_stream);
        launch_quant_kernel(up_kind, up.weights, up.row_bytes, input, c.width,
            c.shared_hidden, c.shared_hidden, shared_up, cuda_stream);
        resident_silu<<<(size_t(c.shared_hidden) + joint_threads - 1) / joint_threads,
            joint_threads, 0, cuda_stream>>>(scratch, shared_up, c.shared_hidden);
    }
    launch_quant_kernel(down_kind, down.weights, down.row_bytes, scratch, c.shared_hidden,
        c.width, c.width, output, cuda_stream);
    qwen4_joint_combine<<<(size_t(c.width) + joint_threads - 1) / joint_threads,
        joint_threads, 0, cuda_stream>>>(routed, scores + c.experts, c.width, output);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}

#include "qwen4_joint_ffn_batch.cuh"

namespace {
struct JointFfnChunkPlan {
    JointFfnPlan ffn;
    unsigned tokens;
    size_t intermediate_cells;
    size_t workspace_stride; // Float cells per token. Zero selects the sequential path.
    size_t workspace_bytes;
};

bool plan_joint_ffn_chunk(const RbitnetQwen4FfnDescriptor &descriptor, unsigned tokens,
    JointFfnChunkPlan &plan, bool allow_batch = true) {
    if (!tokens || tokens > resident_joint_chunk_limit) return false;
    const auto &c = descriptor.config;
    const auto layout = joint_workspace(&c);
    const size_t scalar_bytes = layout.total_cells * sizeof(float);
    JointFfnPlan ffn;
    if (!plan_joint_ffn(&c, descriptor.matrices, descriptor.codebooks, scalar_bytes, ffn))
        return false;
    plan = {ffn, tokens, 0, 0, scalar_bytes};
    if (allow_batch && tokens > 1 && qwen4_joint_batch_supported(descriptor, ffn)) {
        const auto grouped = qwen4_grouped_mode(c, tokens);
        const size_t contributions = grouped.down ? size_t(c.selected) * c.width : 0;
        const size_t routed_cells = layout.routed_gate_cells + contributions;
        plan.intermediate_cells = routed_cells > c.shared_hidden ? routed_cells : c.shared_hidden;
        const size_t cells = plan.intermediate_cells + layout.total_cells - layout.projection_cells;
        plan.workspace_stride = (cells + 3) & ~size_t(3);
        const size_t schedule = grouped.tile ? qwen4_grouped_schedule_cells(tokens) : 0;
        plan.workspace_bytes = (plan.workspace_stride * tokens + schedule
            + qwen4_q8_cells(c, grouped, tokens)) * sizeof(float);
    }
    return true;
}

// Token-major inputs/outputs may be the same buffer or separate. The workspace
// is separate from both. The caller retains all device buffers until its stream completes.
// A status of 1 refuses before launch. A status of 2 may leave work on the stream.
int enqueue_joint_ffn_chunk(const RbitnetQwen4FfnDescriptor &descriptor,
    const JointFfnChunkPlan &plan, const float *inputs, float *outputs,
    void *workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!inputs || !outputs || !aligned_joint_workspace(inputs)
        || reinterpret_cast<uintptr_t>(outputs) % alignof(float)
        || !aligned_joint_workspace(workspace) || workspace_bytes < plan.workspace_bytes) return 1;
    if (plan.workspace_stride) {
        return enqueue_qwen4_joint_batch(descriptor, plan.intermediate_cells, inputs, outputs,
            static_cast<float *>(workspace), plan.workspace_stride, plan.tokens, stream) ? 0 : 2;
    }
    const size_t width = descriptor.config.width;
    for (unsigned token = 0; token < plan.tokens; ++token) {
        const size_t offset = token * width;
        if (enqueue_joint_ffn(descriptor.config, descriptor.matrices, descriptor.codebooks,
                descriptor.router_bias, inputs + offset, workspace, outputs + offset,
                stream, plan.ffn) != 0) return 2;
    }
    return 0;
}
}

extern "C" size_t rbitnet_cuda_qwen4_joint_ffn_workspace_bytes(
    const RbitnetQwen4JointFfnConfig *config) {
    static_assert(sizeof(unsigned) == sizeof(float));
    return joint_workspace(config).total_cells * sizeof(float);
}

extern "C" int rbitnet_cuda_qwen4_joint_ffn(
    const RbitnetQwen4JointFfnConfig *config, const RbitnetLlamaMatrix matrices[8],
    const RbitnetIqCodebooks *codebooks, const float *router_bias, const float *input,
    void *workspace, size_t workspace_bytes, float *output, void *stream) {
    JointFfnPlan plan;
    if (!input || !output || reinterpret_cast<uintptr_t>(input) % alignof(float4)
        || !aligned_joint_workspace(workspace)
        || !plan_joint_ffn(config, matrices, codebooks, workspace_bytes, plan)) return 1;
    return enqueue_joint_ffn(*config, matrices, codebooks, router_bias, input, workspace,
        output, static_cast<cudaStream_t>(stream), plan);
}

extern "C" unsigned rbitnet_cuda_qwen4_prefill_chunk_capacity(void) {
    return joint_chunk_limit;
}

extern "C" int rbitnet_cuda_qwen4_joint_ffn_chunk(
    const RbitnetQwen4FfnDescriptor *descriptor, const float *inputs,
    unsigned tokens, float *outputs) {
    JointFfnChunkPlan plan;
    if (!descriptor || !inputs || !outputs || tokens < 2 || tokens > joint_chunk_limit
        || !aligned_joint_workspace(descriptor->workspace)
        || !plan_joint_ffn_chunk(*descriptor, tokens, plan)
        || descriptor->workspace_bytes < plan.ffn.layout.total_cells * sizeof(float)) return 3;
    const size_t count = size_t(descriptor->config.width) * tokens;
    const size_t bytes = count * sizeof(float);
    auto &scratch = qwen4_hyper_scratch;
    if (plan.workspace_stride && !scratch.reserve(count + plan.workspace_bytes / sizeof(float), count)) {
        (void)cudaGetLastError();
        if (!plan_joint_ffn_chunk(*descriptor, tokens, plan, false)) return 3;
    }
    if (!plan.workspace_stride && !scratch.reserve(count, count)) {
        (void)cudaGetLastError();
        return 3;
    }

    const auto stream = scratch.stream;
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(2, 2);
        (void)cudaGetLastError();
        return 2;
    };
    std::memcpy(scratch.host, inputs, bytes);
    if (cudaMemcpyAsync(scratch.device, scratch.host, bytes, cudaMemcpyHostToDevice, stream)
            != cudaSuccess) return fail();
    void *workspace = plan.workspace_stride ? scratch.device + count : descriptor->workspace;
    if (enqueue_joint_ffn_chunk(*descriptor, plan, scratch.device, scratch.device,
            workspace, plan.workspace_bytes, stream) != 0) return fail();
    if (cudaMemcpyAsync(scratch.host, scratch.device, bytes, cudaMemcpyDeviceToHost, stream)
            != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return fail();
    completion.dismiss();
    std::memcpy(outputs, scratch.host, bytes);
    return 0;
}