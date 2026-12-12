// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_head.h"

namespace {
thread_local Qwen4HyperScratch qwen4_head_scratch;

struct Qwen4HeadPlan {
    const RbitnetQwen4HyperDescriptor *hyper;
    const RbitnetLlamaMatrix *matrix;
    QuantKind hyper_kinds[2], output_kind;
    bool greedy;
};

bool qwen4_plan_head(const RbitnetQwen4HyperDescriptor *hyper, const RbitnetLlamaMatrix *matrix,
    float *logits, unsigned *token, Qwen4HeadPlan &plan) {
    if (!hyper || !hyper->norm || !matrix || !matrix->rows || matrix->rows > 2097152
        || bool(logits) == bool(token)) return false;
    if (!qwen4_hyper_geometry(hyper->matrices, hyper->width, hyper->streams,
            hyper->epsilon, 0, plan.hyper_kinds)
        || !qwen_matrix_valid(*matrix, hyper->width, matrix->rows)
        || !resident_kind(matrix->type, plan.output_kind)) return false;
    plan.hyper = hyper;
    plan.matrix = matrix;
    plan.greedy = token != nullptr;
    return true;
}

struct Qwen4HeadBuffers {
    float *normalized, *projected, *gate, *mixed, *logits, *maxima, *maximum;
    unsigned *ids, *token;
    unsigned reduction_blocks;

    bool reserve(const Qwen4HeadPlan &plan, bool own_stream) {
        const auto align = [](size_t count) { return (count + 3u) & ~size_t(3); };
        const size_t span = size_t(plan.hyper->width) * plan.hyper->streams;
        const size_t projected_offset = align(span);
        const size_t gate_offset = projected_offset + align(plan.hyper->matrices[0].rows);
        const size_t mixed_offset = gate_offset + align(span);
        const size_t logits_offset = mixed_offset + align(plan.hyper->width);
        const size_t reductions_offset = logits_offset + plan.matrix->rows;
        reduction_blocks = plan.greedy ? (plan.matrix->rows + 255) / 256 : 0;
        const size_t scratch = reductions_offset + 2 * reduction_blocks + (plan.greedy ? 2 : 0);
        auto &buffers = qwen4_head_scratch;
        if (!buffers.reserve(scratch, std::max(span, size_t(plan.greedy ? 1 : plan.matrix->rows)),
                own_stream)) {
            (void)cudaGetLastError();
            return false;
        }
        normalized = buffers.device;
        projected = normalized + projected_offset;
        gate = normalized + gate_offset;
        mixed = normalized + mixed_offset;
        logits = normalized + logits_offset;
        if (plan.greedy) {
            maxima = normalized + reductions_offset;
            ids = reinterpret_cast<unsigned *>(maxima + reduction_blocks);
            maximum = maxima + 2 * reduction_blocks;
            token = reinterpret_cast<unsigned *>(maximum + 1);
        }
        return true;
    }

    void enqueue(const Qwen4HeadPlan &plan, const float *residual, cudaStream_t stream) const {
        const auto &h = *plan.hyper;
        enqueue_qwen4_hyper(h.matrices, plan.hyper_kinds, h.norm, h.width, h.streams, h.epsilon,
            0, 1, normalized, projected, projected, gate, mixed, stream, residual);
        const auto &m = *plan.matrix;
        launch_quant_kernel(plan.output_kind, m.weights, m.row_bytes, mixed,
            m.cols, m.rows, m.rows, logits, stream);
        if (plan.greedy) {
            resident_argmax<<<reduction_blocks, 256, 0, stream>>>(logits, nullptr, m.rows, maxima, ids);
            resident_argmax<<<1, 256, 0, stream>>>(maxima, ids, reduction_blocks, maximum, token);
        }
    }

    bool download(const Qwen4HeadPlan &plan, float *scores, unsigned *selected, cudaStream_t stream) const {
        const void *device = plan.greedy ? static_cast<const void *>(token) : logits;
        void *output = plan.greedy ? static_cast<void *>(selected) : scores;
        const size_t bytes = plan.greedy ? sizeof(unsigned) : size_t(plan.matrix->rows) * sizeof(float);
        auto *host = qwen4_head_scratch.host;
        if (cudaGetLastError() != cudaSuccess
            || cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess) return false;
        std::memcpy(output, host, bytes);
        return true;
    }
};
}

extern "C" int rbitnet_cuda_qwen4_head(const RbitnetQwen4HyperDescriptor *hyper,
    const RbitnetLlamaMatrix *matrix, const float *residual, float *logits, unsigned *token) {
    Qwen4HeadPlan plan;
    if (!residual || !qwen4_plan_head(hyper, matrix, logits, token, plan)) return 1;
    Qwen4HeadBuffers buffers;
    if (!buffers.reserve(plan, true)) return 2;
    const auto stream = qwen4_head_scratch.stream;
    auto *host = qwen4_head_scratch.host;
    const size_t bytes = size_t(hyper->width) * hyper->streams * sizeof(float);
    std::memcpy(host, residual, bytes);
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(3, 3);
        (void)cudaGetLastError();
        return 3;
    };
    if (cudaMemcpyAsync(buffers.normalized, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return fail();
    buffers.enqueue(plan, buffers.normalized, stream);
    if (!buffers.download(plan, logits, token, stream)) return fail();
    completion.dismiss();
    return 0;
}
