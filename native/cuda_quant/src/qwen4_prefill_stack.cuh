// SPDX-License-Identifier: MIT
// Layer-major prompt execution. State is private to the sequence and the
// temporary storage is reused in stream order across the selected layers.
namespace {
struct Qwen4PrefillLayer {
    Qwen4LayerState state;
    QuantKind hyper_kinds[2][2];
    JointFfnChunkPlan ffn;
};

thread_local Qwen4HyperScratch qwen4_prefill_stack_buffers;
thread_local Qwen4HyperScratch qwen4_prefill_ple_buffers;

struct Qwen4PrefillScratch {
    float *residual, *normalized, *projected, *activated, *gate, *mixed, *injection, *work;
    unsigned *position;
    size_t cells, work_cells;

    bool reserve(unsigned width, unsigned streams, unsigned tokens,
        unsigned max_projected, size_t work_size) {
        const auto align = [](size_t count) { return (count + 3u) & ~size_t(3); };
        const size_t span = size_t(width) * streams;
        cells = span * tokens;
        work_cells = work_size;
        const size_t normal_offset = align(cells + 2);
        const size_t projected_offset = normal_offset + align(cells);
        const size_t activated_offset = projected_offset + align(size_t(max_projected) * tokens);
        const size_t gate_offset = activated_offset + align(size_t(max_projected) * tokens);
        const size_t mixed_offset = gate_offset + align(cells);
        const size_t injection_offset = mixed_offset + align(size_t(width) * tokens);
        const size_t work_offset = injection_offset + align(size_t(streams) * tokens);
        if (work_size > std::numeric_limits<size_t>::max() / sizeof(float) - work_offset
            || !qwen4_prefill_stack_buffers.reserve(work_offset + work_size, cells + 2, false)) {
            (void)cudaGetLastError();
            return false;
        }
        residual = qwen4_prefill_stack_buffers.device;
        position = reinterpret_cast<unsigned *>(residual + cells);
        normalized = residual + normal_offset;
        projected = residual + projected_offset;
        activated = residual + activated_offset;
        gate = residual + gate_offset;
        mixed = residual + mixed_offset;
        injection = residual + injection_offset;
        work = residual + work_offset;
        return true;
    }
};

__global__ void qwen4_prefill_scatter(float *residual, const float *mixed, const float *injection,
    unsigned width, unsigned streams) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned span = width * streams;
    const unsigned token = blockIdx.y;
    if (i < span) {
        float *value = residual + size_t(token) * span + i;
        float addition = __fmul_rn(injection[size_t(token) * streams + i / width],
            mixed[size_t(token) * width + i % width]);
        *value = __fadd_rn(*value, addition);
    }
}

bool enqueue_qwen4_prefill_layer(const RbitnetQwen4StackLayer &layer,
    const Qwen4PrefillLayer &plan, const Qwen4PrefillScratch &scratch, unsigned position,
    unsigned tokens, bool cache_only, unsigned index, cudaStream_t stream) {
    const unsigned width = layer.mixers[0].width, streams = layer.mixers[0].streams;
    const dim3 scatter_grid((width * streams + 255) / 256, tokens);
    auto hyper = [&](unsigned index) {
        const auto &m = layer.mixers[index];
        enqueue_qwen4_hyper(m.matrices, plan.hyper_kinds[index], m.norm, width, streams, m.epsilon,
            1, tokens, scratch.normalized, scratch.projected, scratch.activated, scratch.gate,
            scratch.mixed, stream, scratch.residual, scratch.injection);
    };
    hyper(0);
    if (layer.kind == 0) {
        auto *state = static_cast<ResidentQwen4Delta *>(layer.context);
        if (!state->enqueue_device_chunk(scratch.mixed, scratch.mixed, scratch.work, position,
                tokens, stream)) return false;
    } else {
        auto *state = static_cast<ResidentQwen4Attention *>(layer.context);
        state->enqueue_device_chunk(scratch.mixed, cache_only ? nullptr : scratch.mixed,
            scratch.work, scratch.position, position + tokens, tokens, stream, scratch.position + 1);
    }
    if (cache_only) return true;
    qwen4_prefill_scatter<<<scatter_grid, 256, 0, stream>>>(
        scratch.residual, scratch.mixed, scratch.injection, width, streams);
    hyper(1);
    auto enqueue = [&] {
        return enqueue_joint_ffn_chunk(layer.experts, plan.ffn, scratch.mixed, scratch.mixed,
            scratch.work, scratch.work_cells * sizeof(float), stream) == 0;
    };
    static const bool graphs = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_PREFILL_GRAPHS");
        return v && !std::strcmp(v, "1");
    }();
    // Only the batched FFN is independent of sequence state and KV position.
    // Keep a full chunk and its one-token-short tail per layer and worker.
    if (graphs && tokens >= 128 && plan.ffn.workspace_stride) {
        static thread_local Qwen4Graph cache[qwen4_stack_limit][2];
        static thread_local std::vector<uint64_t> key;
        key.clear();
        key.insert(key.end(), {tokens, unsigned(qwen4_auto_mma), plan.ffn.workspace_stride, plan.ffn.intermediate_cells,
            reinterpret_cast<uintptr_t>(scratch.mixed), reinterpret_cast<uintptr_t>(scratch.work),
            reinterpret_cast<uintptr_t>(qwen4_lookup_iq(layer.experts.codebooks))});
        qwen4_graph_experts(key, layer.experts);
        if (!qwen4_launch_graph(cache[index][tokens % 2], key, stream, enqueue,
                "QWEN4_PREFILL_GRAPH", position, false)) return false;
    } else if (!enqueue()) return false;
    qwen4_prefill_scatter<<<scatter_grid, 256, 0, stream>>>(
        scratch.residual, scratch.mixed, scratch.injection, width, streams);
    return true;
}

// The normalized buffer is unused until the first mixer. Stage one
// embedding per token there and broadcast it in the same stream.
__global__ void qwen4_expand_input(const float *rows, float *residual, unsigned width,
    unsigned streams, unsigned *positions, unsigned start) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * streams)
        residual[size_t(blockIdx.y) * width * streams + i] = rows[size_t(blockIdx.y) * width + i % width];
    if (!blockIdx.y && !i) {
        positions[0] = start;
        positions[1] = attention_tile;
    }
}

int qwen4_prefill_stack(const RbitnetQwen4StackLayer *layers, unsigned count, unsigned position,
    unsigned tokens, const float *residual, float *result,
    const RbitnetQwen4DevicePle *ple, unsigned ple_layer, bool compact = false) {
    if (!layers || !count || !residual) return 1;
    const unsigned max_tokens = ple ? qwen4_resident_tokens : 32;
    if (count > qwen4_stack_limit || tokens < 2 || tokens > max_tokens) return 3;
    const unsigned width = layers[0].mixers[0].width, streams = layers[0].mixers[0].streams;
    Qwen4DevicePlePlan ple_plan{};
    if (ple && (ple_layer >= count || ple->width != width || ple->streams != streams
        || !plan_qwen4_device_ple(*ple, tokens, ple_plan)
        || !qwen4_prefill_ple_buffers.reserve(ple_plan.cells, 0, false))) {
        (void)cudaGetLastError();
        return 3;
    }
    Qwen4PrefillLayer plans[qwen4_stack_limit];
    size_t work_cells = 0;
    unsigned max_projected = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto &layer = layers[i];
        auto &plan = plans[i];
        auto &state = plan.state;
        state = qwen4_layer_state(layer.context, layer.kind);
        if (!state.filled || state.width != width || position >= state.capacity
            || tokens > state.capacity - position || (position != 0 && position != *state.filled))
            return 2;
        for (unsigned j = 0; j < i; ++j) {
            if (layers[j].context == layer.context) return 1;
        }
        const bool cache_only = !result && i + 1 == count;
        Qwen4LayerPlan hyper_plan;
        if (!plan_layer_mixers(layer.mixers, width, streams, hyper_plan, max_projected)) return 3;
        std::memcpy(plan.hyper_kinds, hyper_plan.hyper_kinds, sizeof(plan.hyper_kinds));
        if (layer.kind == 0) {
            auto *delta = static_cast<ResidentQwen4Delta *>(layer.context);
            if (!delta->supports_device_chunk(position, tokens)) return 3;
            work_cells = std::max(work_cells, delta->chunk_workspace_cells(tokens));
        } else {
            auto *attention = static_cast<ResidentQwen4Attention *>(layer.context);
            if (!attention->supports_device_chunk(position, tokens, !cache_only, true)) return 3;
            work_cells = std::max(work_cells, attention->chunk_workspace_cells(position + tokens, tokens));
        }
        if (!cache_only) {
            if (layer.experts.config.width != width
                || !plan_joint_ffn_chunk(layer.experts, tokens, plan.ffn)) return 3;
            auto bytes = plan.ffn.workspace_bytes;
            work_cells = std::max(work_cells, bytes / sizeof(float) + (bytes % sizeof(float) != 0));
        }
    }

    Qwen4PrefillScratch scratch;
    const size_t extra = qwen4_dense_cells(tokens);
    const size_t aligned = (work_cells + 3) & ~size_t(3);
    if (!scratch.reserve(width, streams, tokens, max_projected, aligned + extra)) return 3;
    Qwen4DenseScope dense(extra ? scratch.work + aligned : nullptr);
    const cudaStream_t stream = plans[0].state.stream;
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(4, 4);
        (void)cudaGetLastError();
        for (unsigned i = 0; i < count; ++i) *plans[i].state.filled = 0;
        return 4;
    };
    static_assert(sizeof(unsigned) == sizeof(float));
    const size_t bytes = scratch.cells * sizeof(float);
    auto *host = qwen4_prefill_stack_buffers.host;
    if (compact) {
        const size_t input_bytes = size_t(width) * tokens * sizeof(float);
        std::memcpy(host, residual, input_bytes);
        if (cudaMemcpyAsync(scratch.normalized, host, input_bytes,
                cudaMemcpyHostToDevice, stream) != cudaSuccess) return fail();
        qwen4_expand_input<<<dim3((width * streams + 255) / 256, tokens), 256, 0, stream>>>(
            scratch.normalized, scratch.residual, width, streams, scratch.position, position);
    } else {
        std::memcpy(host, residual, bytes);
        // The second position is used only when a chunk crosses the first KV tile.
        const unsigned positions[] = {position, attention_tile};
        std::memcpy(host + scratch.cells, positions, sizeof(positions));
        if (cudaMemcpyAsync(scratch.residual, host, bytes + sizeof(positions),
                cudaMemcpyHostToDevice, stream) != cudaSuccess) return fail();
    }
    if (ple && !upload_qwen4_device_ple(*ple, ple_plan, qwen4_prefill_ple_buffers.device, stream))
        return fail();
    for (unsigned i = 0; i < count; ++i) {
        if (ple && i == ple_layer && !enqueue_qwen4_device_ple(*ple, ple_plan, scratch.residual,
                qwen4_prefill_ple_buffers.device, tokens, stream)) return fail();
        if (!enqueue_qwen4_prefill_layer(layers[i], plans[i], scratch, position, tokens,
                !result && i + 1 == count, i, stream)) return fail();
    }
    if (cudaGetLastError() != cudaSuccess
        || (result && cudaMemcpyAsync(host, scratch.residual, bytes, cudaMemcpyDeviceToHost, stream)
            != cudaSuccess)
        || cudaStreamSynchronize(stream) != cudaSuccess) return fail();
    for (unsigned i = 0; i < count; ++i) *plans[i].state.filled = position + tokens;
    completion.dismiss();
    if (result) std::memcpy(result, host, bytes);
    return 0;
}
}

extern "C" int rbitnet_cuda_qwen4_prefill_stack(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, unsigned tokens, const float *residual, float *result) {
    return qwen4_prefill_stack(layers, count, position, tokens, residual, result, nullptr, 0);
}

extern "C" int rbitnet_cuda_qwen4_prefill_stack_ple(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, unsigned tokens, const float *residual, float *result,
    const RbitnetQwen4DevicePle *ple, unsigned ple_layer) {
    if (!ple) return 1;
    return qwen4_prefill_stack(layers, count, position, tokens, residual, result, ple, ple_layer);
}

extern "C" int rbitnet_cuda_qwen4_prefill_stack_ple_compact(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, unsigned tokens, const float *residual, float *result,
    const RbitnetQwen4DevicePle *ple, unsigned ple_layer) {
    if (!ple || result) return 1;
    return qwen4_prefill_stack(layers, count, position, tokens, residual, nullptr, ple, ple_layer, true);
}
