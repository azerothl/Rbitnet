// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_ple.h"

// Borrowed by the synchronous model stack. Norms, convolution taps and history
// are device arrays. Embeddings are gathered from the mmap table on the host.
struct RbitnetQwen4DevicePle {
    RbitnetLlamaMatrix matrices[2];
    const float *norms, *conv;
    float *history;
    const float *embeddings;
    unsigned width, streams, taps, dilation, oldest;
    float epsilon, score_scale;
};

namespace {
struct Qwen4DevicePlePlan {
    unsigned span, history_steps;
    size_t input_cells, key_offset, value_offset, gated_offset, normalized_offset, cells;
};

bool plan_qwen4_device_ple(const RbitnetQwen4DevicePle &d, unsigned tokens,
    Qwen4DevicePlePlan &plan) {
    if (!d.width || d.width > 4096 || !d.streams || d.streams > 32
        || !d.taps || d.taps > 16 || !d.dilation || d.dilation > 16
        || !tokens || tokens > qwen4_resident_tokens || !d.norms || !d.conv || !d.embeddings
        || !isfinite(d.epsilon) || d.epsilon <= 0.0f
        || !isfinite(d.score_scale) || d.score_scale <= 0.0f) return false;
    const unsigned span = d.width * d.streams;
    const unsigned history_steps = (d.taps - 1) * d.dilation;
    const unsigned cols = d.matrices[0].cols;
    if (span > 32768 || !cols || cols > 32768 || cols % 4
        || (history_steps ? !d.history || d.oldest >= history_steps : d.oldest != 0)) return false;
    const unsigned rows[] = {span, d.width};
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = d.matrices[i];
        if (!m.weights || m.type != 30 || m.cols != cols || m.rows != rows[i]
            || m.row_bytes != size_t(cols) * 2) return false;
    }
    const size_t span_cells = size_t(tokens) * span;
    const size_t input_cells = size_t(tokens) * cols;
    const size_t value_offset = input_cells + span_cells;
    const size_t gated_offset = value_offset + size_t(tokens) * d.width;
    const size_t normalized_offset = gated_offset + span_cells;
    plan = {span, history_steps, input_cells, input_cells, value_offset, gated_offset,
        normalized_offset, normalized_offset + span_cells};
    return true;
}

__device__ float qwen4_ple_rms(float squares, unsigned width, float epsilon) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(squares, float(width)), epsilon)));
}

__device__ float qwen4_ple_sigmoid(float value) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
}

__global__ void qwen4_ple_gate_norm(const float *residual, const float *keys, const float *values,
    const float *norms, unsigned width, unsigned span, float epsilon, float score_scale,
    float *gated, float *normalized) {
    const size_t offset = size_t(blockIdx.y) * span + size_t(blockIdx.x) * width;
    const unsigned norm_offset = blockIdx.x * width;
    const float *key = keys + offset, *query = residual + offset;
    const float *value = values + size_t(blockIdx.y) * width;
    extern __shared__ float tmp[];
    __shared__ float key_scale, query_scale, gate, conv_scale;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        tmp[i] = __fmul_rn(key[i], key[i]);
        tmp[width + i] = __fmul_rn(query[i], query[i]);
    }
    __syncthreads();
    if (!threadIdx.x) {
        // Keep the host's ordered F32 reductions. Only independent products
        // and token/stream groups run in parallel.
        float key_sum = -0.0f, query_sum = -0.0f;
        for (unsigned i = 0; i < width; ++i) {
            key_sum = __fadd_rn(key_sum, tmp[i]);
            query_sum = __fadd_rn(query_sum, tmp[width + i]);
        }
        key_scale = qwen4_ple_rms(key_sum, width, epsilon);
        query_scale = qwen4_ple_rms(query_sum, width, epsilon);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const float k = __fmul_rn(__fmul_rn(key[i], key_scale), norms[norm_offset + i]);
        const float q = __fmul_rn(__fmul_rn(query[i], query_scale), norms[span + norm_offset + i]);
        tmp[i] = __fmul_rn(k, q);
    }
    __syncthreads();
    if (!threadIdx.x) {
        float sum = -0.0f;
        for (unsigned i = 0; i < width; ++i) sum = __fadd_rn(sum, tmp[i]);
        const float score = __fmul_rn(sum, score_scale);
        const int sign = int(score > 0.0f) - int(score < 0.0f);
        gate = qwen4_ple_sigmoid(__fmul_rn(float(sign), sqrtf(fmaxf(fabsf(score), 1e-6f))));
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const float x = __fmul_rn(value[i], gate);
        gated[offset + i] = x;
        tmp[i] = __fmul_rn(x, x);
    }
    __syncthreads();
    if (!threadIdx.x) {
        float sum = -0.0f;
        for (unsigned i = 0; i < width; ++i) sum = __fadd_rn(sum, tmp[i]);
        conv_scale = qwen4_ple_rms(sum, width, epsilon);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        normalized[offset + i] = __fmul_rn(__fmul_rn(gated[offset + i], conv_scale),
            norms[2 * span + norm_offset + i]);
    }
}

__global__ void qwen4_ple_convolve(float *residual, const float *gated, const float *normalized,
    const float *conv, float *history, unsigned span, unsigned taps, unsigned dilation,
    unsigned history_steps, unsigned oldest, unsigned tokens) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= span) return;
    const float *weights = conv + size_t(i) * taps;
    for (unsigned token = 0; token < tokens; ++token) {
        const size_t index = size_t(token) * span + i;
        float sum = -0.0f;
        for (unsigned tap = 0; tap + 1 < taps; ++tap) {
            const unsigned row = (oldest + tap * dilation) % history_steps;
            sum = __fadd_rn(sum, __fmul_rn(weights[tap], history[size_t(row) * span + i]));
        }
        const float current = normalized[index];
        sum = __fadd_rn(sum, __fmul_rn(weights[taps - 1], current));
        const float correction = __fadd_rn(gated[index], __fmul_rn(sum, qwen4_ple_sigmoid(sum)));
        residual[index] = __fadd_rn(residual[index], correction);
        if (history_steps) {
            history[size_t(oldest) * span + i] = current;
            oldest = (oldest + 1) % history_steps;
        }
    }
}

bool upload_qwen4_device_ple(const RbitnetQwen4DevicePle &d, const Qwen4DevicePlePlan &plan,
    float *work, cudaStream_t stream) {
    return cudaMemcpyAsync(work, d.embeddings, plan.input_cells * sizeof(float),
        cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

bool enqueue_qwen4_device_ple(const RbitnetQwen4DevicePle &d, const Qwen4DevicePlePlan &plan,
    float *residual, float *work, unsigned tokens, cudaStream_t stream) {
    float *key = work + plan.key_offset;
    float *value = work + plan.value_offset;
    float *gated = work + plan.gated_offset;
    float *normalized = work + plan.normalized_offset;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = d.matrices[i];
        float *result = i ? value : key;
        if (tokens == 1) {
            launch_quant_kernel(QuantKind::BF16, m.weights, m.row_bytes, work,
                m.cols, m.rows, m.rows, result, stream);
        } else {
            launch_reused_row_gemm<4>(QuantKind::BF16, static_cast<const uint8_t *>(m.weights),
                m.row_bytes, work, m.cols, m.rows, tokens, result, stream);
        }
    }
    qwen4_ple_gate_norm<<<dim3(d.streams, tokens), 128, 2 * d.width * sizeof(float), stream>>>(
        residual, key, value, d.norms, d.width, plan.span, d.epsilon, d.score_scale, gated, normalized);
    qwen4_ple_convolve<<<(plan.span + 255) / 256, 256, 0, stream>>>(residual, gated, normalized,
        d.conv, d.history, plan.span, d.taps, d.dilation, plan.history_steps, d.oldest, tokens);
    return cudaGetLastError() == cudaSuccess;
}
}

extern "C" RBITNET_CUDA_API void *rbitnet_cuda_qwen4_ple_history_create(size_t cells) {
    if (!cells || cells > size_t(32768) * 15 * 16) return nullptr;
    MemoryCategoryScope category(MemoryKv);
    void *history = nullptr;
    if (cudaMalloc(&history, cells * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return history;
}

extern "C" RBITNET_CUDA_API void rbitnet_cuda_qwen4_ple_history_destroy(void *history) {
    if (history) cudaFree(history);
}

extern "C" int rbitnet_cuda_qwen4_ple_project_chunk(
    const RbitnetLlamaMatrix matrices[2], const float *input, unsigned tokens, float *output) {
    if (!matrices || !input || !output || tokens < 2 || tokens > 32) return 3;
    const unsigned cols = matrices[0].cols;
    if (!cols || cols > 32768 || cols % 4) return 3;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = matrices[i];
        if (!m.weights || m.type != 30 || m.cols != cols || m.row_bytes != size_t(cols) * 2
            || !m.rows || m.rows > 32768) return 3;
    }
    const size_t input_count = size_t(cols) * tokens;
    const size_t key_count = size_t(matrices[0].rows) * tokens;
    const size_t output_count = key_count + size_t(matrices[1].rows) * tokens;
    auto &scratch = qwen4_hyper_scratch;
    if (!scratch.reserve(input_count + output_count, std::max(input_count, output_count))) {
        (void)cudaGetLastError();
        return 3;
    }
    const auto stream = scratch.stream;
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(4, 4);
        (void)cudaGetLastError();
        return 4;
    };
    float *result = scratch.device + input_count;
    std::memcpy(scratch.host, input, input_count * sizeof(float));
    if (cudaMemcpyAsync(scratch.device, scratch.host, input_count * sizeof(float),
            cudaMemcpyHostToDevice, stream) != cudaSuccess) return fail();
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = matrices[i];
        launch_reused_row_gemm<4>(QuantKind::BF16, static_cast<const uint8_t *>(m.weights),
            m.row_bytes, scratch.device, cols, m.rows, tokens, result + (i ? key_count : 0), stream);
    }
    if (cudaGetLastError() != cudaSuccess
        || cudaMemcpyAsync(scratch.host, result, output_count * sizeof(float),
            cudaMemcpyDeviceToHost, stream) != cudaSuccess
        || cudaStreamSynchronize(stream) != cudaSuccess) return fail();
    completion.dismiss();
    std::memcpy(output, scratch.host, output_count * sizeof(float));
    return 0;
}
