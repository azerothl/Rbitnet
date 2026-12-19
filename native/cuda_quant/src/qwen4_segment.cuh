// SPDX-License-Identifier: MIT
// The native mixers borrow sequence layers' recurrent state and CUDA stream.
namespace {
constexpr unsigned qwen4_stack_limit = 128;
constexpr unsigned qwen4_delta_capacity = 1048576;

__global__ void qwen4_segment_scatter(float *residual, const float *mixed, const float *inject,
    unsigned width, unsigned streams) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * streams) {
        residual[i] = __fadd_rn(residual[i], __fmul_rn(inject[i / width], mixed[i % width]));
    }
}

struct Qwen4LayerState {
    unsigned width, capacity;
    unsigned *filled;
    cudaStream_t stream;
};

Qwen4LayerState qwen4_layer_state(void *context, unsigned kind) {
    if (!context) return {};
    if (kind == 0) {
        auto *state = static_cast<ResidentQwen4Delta *>(context);
        return {state->cfg.embd, qwen4_delta_capacity, &state->filled, state->stream};
    }
    if (kind == 1) {
        auto *state = static_cast<ResidentQwen4Attention *>(context);
        return {state->cfg.embd, state->cfg.capacity, &state->filled, state->stream};
    }
    return {};
}

struct Qwen4LayerPlan {
    QuantKind hyper_kinds[2][2];
    JointFfnPlan ffn;
};

bool plan_layer_mixers(const RbitnetQwen4HyperDescriptor mixers[2], unsigned width,
    unsigned streams, Qwen4LayerPlan &plan, unsigned &max_projected) {
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = mixers[i];
        if (!m.norm || m.width != width || m.streams != streams
            || !qwen4_hyper_geometry(m.matrices, width, streams, m.epsilon, 1, plan.hyper_kinds[i])) return false;
        max_projected = std::max(max_projected, m.matrices[0].rows);
    }
    return true;
}

struct Qwen4LayerScratch {
    float *residual, *ffn_result, *normalized, *projected, *gate, *attention_mix;
    void *joint;

    bool reserve(unsigned width, unsigned streams, unsigned max_projected,
        bool keep_position, size_t joint_bytes) {
        const unsigned span = width * streams;
        const auto align = [](size_t count) { return (count + 3u) & ~size_t(3); };
        // In a stack the position word survives multiple overwrites of FFN output.
        const size_t ffn_offset = size_t(span) + (keep_position ? 4 : 0);
        const size_t normal_offset = align(ffn_offset + width + streams);
        const size_t projected_offset = normal_offset + align(span);
        const size_t gate_offset = projected_offset + align(max_projected);
        const size_t attention_offset = gate_offset + align(span);
        const size_t joint_offset = align(attention_offset + width + streams);
        const size_t joint_cells = joint_bytes / sizeof(float) + (joint_bytes % sizeof(float) != 0);
        if (joint_cells > std::numeric_limits<size_t>::max() / sizeof(float) - joint_offset) return false;
        auto &scratch = qwen4_hyper_scratch;
        if (!scratch.reserve(joint_offset + joint_cells, size_t(span) + width + streams, false)) {
            (void)cudaGetLastError();
            return false;
        }
        residual = scratch.device;
        ffn_result = residual + ffn_offset;
        normalized = residual + normal_offset;
        projected = residual + projected_offset;
        gate = residual + gate_offset;
        attention_mix = residual + attention_offset;
        joint = residual + joint_offset;
        return true;
    }

    bool upload(const float *input, unsigned span, bool copy_position, unsigned position,
        cudaStream_t stream) const {
        float *host = qwen4_hyper_scratch.host;
        size_t bytes = span * sizeof(float);
        std::memcpy(host, input, bytes);
        if (copy_position) {
            static_assert(sizeof(unsigned) == sizeof(float));
            std::memcpy(host + span, &position, sizeof(position));
            bytes += sizeof(position);
        }
        return cudaMemcpyAsync(residual, host, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }

    bool download(size_t count, cudaStream_t stream) const {
        return cudaGetLastError() == cudaSuccess
            && cudaMemcpyAsync(qwen4_hyper_scratch.host, residual, count * sizeof(float),
                cudaMemcpyDeviceToHost, stream) == cudaSuccess
            && cudaStreamSynchronize(stream) == cudaSuccess;
    }
};

const float *enqueue_layer_attention(void *context, unsigned kind, unsigned position,
    const float *mixed, const unsigned *device_position, cudaStream_t stream) {
    if (kind == 0) {
        auto *state = static_cast<ResidentQwen4Delta *>(context);
        if (position == 0 && cudaMemsetAsync(state->recurrent, 0,
            (state->state_len() + state->history_len()) * sizeof(float), stream) != cudaSuccess) return nullptr;
        const auto previous = state->stream;
        state->stream = stream;
        state->enqueue(mixed);
        state->stream = previous;
        return state->io();
    }
    auto *state = static_cast<ResidentQwen4Attention *>(context);
    const auto previous = state->stream;
    state->stream = stream;
    state->enqueue(position + 1, 1, true, mixed, device_position);
    state->stream = previous;
    return state->io(1);
}

bool enqueue_qwen4_layer(void *context, unsigned kind, const RbitnetQwen4HyperDescriptor mixers[2],
    const RbitnetQwen4FfnDescriptor *ffn, void *workspace, const Qwen4LayerPlan &plan,
    const Qwen4LayerScratch &scratch, unsigned position, cudaStream_t stream) {
    const unsigned width = mixers[0].width, streams = mixers[0].streams;
    const unsigned span = width * streams;
    auto hyper = [&](unsigned i, float *result) {
        const auto &m = mixers[i];
        enqueue_qwen4_hyper(m.matrices, plan.hyper_kinds[i], m.norm, width, streams, m.epsilon, 1, 1,
            scratch.normalized, scratch.projected, scratch.projected, scratch.gate, result,
            stream, scratch.residual);
    };
    hyper(0, scratch.attention_mix);
    const auto *device_position = reinterpret_cast<const unsigned *>(scratch.residual + span);
    const float *attention = enqueue_layer_attention(context, kind, position, scratch.attention_mix,
        device_position, stream);
    if (!attention) return false;
    const unsigned blocks = (span + 255) / 256;
    qwen4_segment_scatter<<<blocks, 256, 0, stream>>>(scratch.residual, attention,
        scratch.attention_mix + width, width, streams);
    hyper(1, scratch.ffn_result);
    if (ffn) {
        // The aligned activation becomes the expert output after its last read.
        if (enqueue_joint_ffn(ffn->config, ffn->matrices, ffn->codebooks, ffn->router_bias,
                scratch.ffn_result, workspace, scratch.ffn_result, stream, plan.ffn) != 0) return false;
        qwen4_segment_scatter<<<blocks, 256, 0, stream>>>(scratch.residual, scratch.ffn_result,
            scratch.ffn_result + width, width, streams);
    }
    return true;
}

bool plan_layer_ffn(const RbitnetQwen4FfnDescriptor &ffn, unsigned width, JointFfnPlan &plan) {
    return ffn.config.width == width && plan_joint_ffn(&ffn.config, ffn.matrices,
        ffn.codebooks, ffn.workspace_bytes, plan);
}

int qwen4_segment(void *context, unsigned kind, const RbitnetQwen4HyperDescriptor mixers[2],
    const RbitnetQwen4FfnDescriptor *ffn, unsigned position, const float *residual, float *result) {
    const auto state = qwen4_layer_state(context, kind);
    if (!state.filled || position >= state.capacity || !mixers || !residual || !result) return 1;
    const unsigned width = state.width, streams = mixers[0].streams;
    unsigned max_projected = 0;
    Qwen4LayerPlan plan;
    if (!plan_layer_mixers(mixers, width, streams, plan, max_projected)) return 1;
    if (position != 0 && position != *state.filled) return 2;
    if (ffn && (!aligned_joint_workspace(ffn->workspace) || !plan_layer_ffn(*ffn, width, plan.ffn))) return 3;

    Qwen4LayerScratch scratch;
    if (!scratch.reserve(width, streams, max_projected, false, 0)) return 3;
    const unsigned span = width * streams;
    const size_t count = ffn ? span : size_t(span) + width + streams;
    NativeCallCompletion completion(state.stream);
    *state.filled = 0;
    if (!scratch.upload(residual, span, kind == 1, position, state.stream)
        || !enqueue_qwen4_layer(context, kind, mixers, ffn, ffn ? ffn->workspace : nullptr,
            plan, scratch, position, state.stream)
        || !scratch.download(count, state.stream)) {
        completion.complete(4, 4);
        (void)cudaGetLastError();
        return 4;
    }
    *state.filled = position + 1;
    completion.dismiss();
    std::memcpy(result, qwen4_hyper_scratch.host, count * sizeof(float));
    return 0;
}
}

#include "qwen4_decode_graph.cuh"

extern "C" {
int rbitnet_cuda_qwen4_delta_segment(void *context, const RbitnetQwen4HyperDescriptor mixers[2],
    unsigned position, const float *residual, float *result) {
    return qwen4_segment(context, 0, mixers, nullptr, position, residual, result);
}

int rbitnet_cuda_qwen4_attention_segment(void *context, const RbitnetQwen4HyperDescriptor mixers[2],
    unsigned position, const float *residual, float *result) {
    return qwen4_segment(context, 1, mixers, nullptr, position, residual, result);
}

int rbitnet_cuda_qwen4_delta_full_layer(void *context, const RbitnetQwen4HyperDescriptor mixers[2],
    const RbitnetQwen4FfnDescriptor *ffn, unsigned position, const float *residual, float *result) {
    if (!ffn) return 1;
    return qwen4_segment(context, 0, mixers, ffn, position, residual, result);
}

int rbitnet_cuda_qwen4_attention_full_layer(void *context, const RbitnetQwen4HyperDescriptor mixers[2],
    const RbitnetQwen4FfnDescriptor *ffn, unsigned position, const float *residual, float *result) {
    if (!ffn) return 1;
    return qwen4_segment(context, 1, mixers, ffn, position, residual, result);
}

static int qwen4_layer_stack(const RbitnetQwen4StackLayer *layers, unsigned count,
    unsigned position, const float *residual, float *result, unsigned *token, const Qwen4HeadPlan *head) {
    if (!layers || !residual || (!result && !token) || !count) return 1;
    if (count > qwen4_stack_limit) return 3;
    const auto first = qwen4_layer_state(layers[0].context, layers[0].kind);
    const unsigned width = first.width, streams = layers[0].mixers[0].streams;
    if (head && (head->hyper->width != width || head->hyper->streams != streams)) return 3;
    Qwen4LayerState states[qwen4_stack_limit];
    Qwen4LayerPlan plans[qwen4_stack_limit];
    unsigned max_projected = 0;
    size_t joint_bytes = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto &layer = layers[i];
        auto &state = states[i];
        state = qwen4_layer_state(layer.context, layer.kind);
        if (!state.filled || position >= state.capacity || state.width != width) return 1;
        if (position != 0 && position != *state.filled) return 2;
        for (unsigned j = 0; j < i; ++j) {
            if (layers[j].context == layer.context) return 1;
        }
        if (!plan_layer_mixers(layer.mixers, width, streams, plans[i], max_projected)
            || !plan_layer_ffn(layer.experts, width, plans[i].ffn)) return 3;
        joint_bytes = std::max(joint_bytes, layer.experts.workspace_bytes);
    }

    Qwen4LayerScratch scratch;
    if (!scratch.reserve(width, streams, max_projected, true, joint_bytes)) return 3;
    Qwen4HeadBuffers head_buffers;
    if (head && !head_buffers.reserve(*head, false)) return 3;
    const unsigned span = width * streams;
    const auto stream = first.stream;
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(4, 4);
        (void)cudaGetLastError();
        // Some earlier layers may already have mutated their state.
        for (unsigned i = 0; i < count; ++i) *states[i].filled = 0;
        return 4;
    };
    if (!scratch.upload(residual, span, true, position, stream)) return fail();
    auto enqueue = [&]() {
        for (unsigned i = 0; i < count; ++i) {
            const auto &layer = layers[i];
            if (!enqueue_qwen4_layer(layer.context, layer.kind, layer.mixers, &layer.experts,
                    scratch.joint, plans[i], scratch, position, stream)) return false;
        }
        if (head) head_buffers.enqueue(*head, scratch.residual, stream);
        return cudaGetLastError() == cudaSuccess;
    };
    static const int graph_mode = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_GRAPHS");
        return v ? int(!std::strcmp(v, "1")) : -1;
    }();
    const bool automatic = graph_mode < 0 && qwen4_auto_enabled() && width == 2048
        && streams == 4 && layers[0].experts.config.experts == 256
        && layers[0].experts.config.selected == 8 && layers[0].experts.config.routed_hidden == 512;
    const bool graphs = graph_mode == 1 || automatic;
    // Before the split-KV threshold dynamic shared memory changes every step.
    // A one-off logits call at the end of a KV tile cannot reuse its
    // graph on the next step. Avoid instantiating the whole stack for it.
    if (graphs && head && position >= attention_tile
        && (head->greedy || (position + 1) % attention_tile != 0)) {
        if (!qwen4_decode_graph(layers, count, position, scratch, *head, head_buffers,
                stream, enqueue, automatic)) return fail();
    } else if (!enqueue()) return fail();
    if (head) {
        if (!head_buffers.download(*head, result, token, stream)) return fail();
    } else if (!scratch.download(span, stream)) {
        return fail();
    }
    for (unsigned i = 0; i < count; ++i) *states[i].filled = position + 1;
    completion.dismiss();
    if (!head) std::memcpy(result, qwen4_hyper_scratch.host, span * sizeof(float));
    return 0;
}

int rbitnet_cuda_qwen4_layer_stack(const RbitnetQwen4StackLayer *layers, unsigned count,
    unsigned position, const float *residual, float *result) {
    return qwen4_layer_stack(layers, count, position, residual, result, nullptr, nullptr);
}

int rbitnet_cuda_qwen4_layer_stack_head(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, const RbitnetQwen4HyperDescriptor *hyper,
    const RbitnetLlamaMatrix *matrix, const float *residual, float *logits, unsigned *token) {
    Qwen4HeadPlan plan;
    if (!qwen4_plan_head(hyper, matrix, logits, token, plan)) return 3;
    return qwen4_layer_stack(layers, count, position, residual, logits, token, &plan);
}
}
