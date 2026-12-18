// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_hyper.h"

namespace {
constexpr unsigned hyper_threads = 128;

// A single warp per row for the 260 x 8192 hyperconnection projection.
// Interleave 4 independent loads while retaining the scalar FMA order.
__global__ void qwen4_hyper_q8(const uint8_t *weights, size_t stride,
    const float *input, float *output) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const unsigned j = (lane % 8) * 4;
    const auto *w = weights + row * stride;
    float sum = 0;
    #pragma unroll 4
    for (unsigned block = lane / 8; block < 256; block += 4) {
        const auto *p = w + block * 34;
        const float d = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(p));
        const unsigned word = load_q6k_probe_word(p + 2 + j);
        const float4 v = *reinterpret_cast<const float4 *>(input + block * 32 + j);
        sum = fmaf(d * float(int8_t(word)), v.x, sum);
        sum = fmaf(d * float(int8_t(word >> 8)), v.y, sum);
        sum = fmaf(d * float(int8_t(word >> 16)), v.z, sum);
        sum = fmaf(d * float(int8_t(word >> 24)), v.w, sum);
    }
    for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(0xffffffff, sum, step);
    if (!lane) output[row] = sum;
}

// Each group stores eight tokens in the lane order of m16n8k32.
struct Qwen4HyperQ8 {
    unsigned words[2][32];
    float scale[8];
};

template<unsigned Width = 0, bool Pack = false>
__global__ void qwen4_hyper_normalize(const float *input, float *values, const float *weights, unsigned runtime_width,
    unsigned streams, float epsilon, Qwen4HyperQ8 *packed = nullptr, unsigned valid = 0) {
    const unsigned width = Width ? Width : runtime_width;
    // Pad the MMA tile by duplicating the last token in packed storage only.
    const unsigned source = Pack ? min(blockIdx.x / 4, valid - 1) * 4 + blockIdx.x % 4 : blockIdx.x;
    const auto offset = size_t(source) * width;
    auto norm_offset = size_t(blockIdx.x % streams) * width;
    auto lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ double sums[hyper_threads / 32];
    double sum = 0.0;
    for (unsigned i = threadIdx.x; i < width; i += hyper_threads) {
        float value = input[offset + i];
        sum += double(__fmul_rn(value, value));
    }
    for (unsigned shift = 16; shift > 0; shift /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, shift);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    float squares = float(sums[0] + sums[1] + sums[2] + sums[3]);
    float scale = 1.0f / sqrtf(squares / width + epsilon);
    for (unsigned i = threadIdx.x; i < width; i += hyper_threads) {
        float v = __fmul_rn(__fmul_rn(input[offset + i], scale), weights[norm_offset + i]);
        if (source == blockIdx.x) values[offset + i] = v;
        if constexpr (Pack) {
            float peak = fabsf(v);
            #pragma unroll
            for (int step = 16; step; step /= 2)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
            const float d = peak / 127.f;
            const int q = d > 0 ? max(-127, min(127, __float2int_rn(v / d))) : 0;
            const unsigned token = blockIdx.x / 4;
            auto &dst = packed[(token / 8) * 256 + (blockIdx.x % 4) * 64 + i / 32];
            if (!lane) dst.scale[token % 8] = d;
            reinterpret_cast<uint8_t *>(dst.words[lane / 16])[16 * (token % 8) + lane % 16] = uint8_t(q);
        }
    }
}

__global__ void qwen4_hyper_mma(const uint8_t *weights, size_t stride,
    const Qwen4HyperQ8 *packed, float *activated, float *injection, unsigned valid) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x, sub = lane % 4;
    const unsigned row = blockIdx.x * 16 + lane / 4;
    float sums[2][4]{};
    #pragma unroll 4
    for (unsigned g = 0; g < 256; ++g) {
        const auto *a = weights + min(row, 259u) * stride + g * 34;
        const auto *b = weights + min(row + 8, 259u) * stride + g * 34;
        const auto *x = a + 2 + sub * 4, *y = b + 2 + sub * 4;
        const float da = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(a));
        const float db = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(b));
        #pragma unroll
        for (unsigned t = 0; t < 2; ++t) {
            const auto &v = packed[(blockIdx.y * 2 + t) * 256 + g];
            int dot[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                : "r"(load_q6k_probe_word(x)), "r"(load_q6k_probe_word(y)),
                  "r"(load_q6k_probe_word(x + 16)), "r"(load_q6k_probe_word(y + 16)),
                  "r"(v.words[0][lane]), "r"(v.words[1][lane]));
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float d = v.scale[2 * sub + j % 2];
                sums[t][j] = fmaf(d, __fmul_rn(j < 2 ? da : db, float(dot[j])), sums[t][j]);
            }
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned token = blockIdx.y * 16 + t * 8 + sub * 2 + j % 2;
            if (token >= valid) continue;
            const unsigned r = row + 8 * (j / 2);
            const float v = sums[t][j] * 0.25f;
            if (r < 256) activated[token * 256 + r] = v / (1.f + expf(-v));
            else if (r < 260) injection[token * 4 + r - 256] = 2.f / (1.f + expf(-v));
        }
    }
#endif
}

__global__ void qwen4_hyper_activate(const float *projected, unsigned rank, unsigned rows,
    unsigned streams, unsigned width, unsigned scatter, unsigned output_stride,
    float *activated, float *mixed, float *separate_injection) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float *values = projected + size_t(blockIdx.y) * rows;
    float *compact = activated + size_t(blockIdx.y) * rank;
    float *injection = separate_injection
        ? separate_injection + size_t(blockIdx.y) * streams
        : mixed + size_t(blockIdx.y) * output_stride + width;
    float scale = 1.0f / streams;
    if (i < rank) {
        float v = values[i] * scale;
        compact[i] = v / (1.0f + expf(-v));
    } else if (scatter && i < rank + streams) {
        injection[i - rank] = 2.0f / (1.0f + expf(-values[i] * scale));
    }
}

__global__ void qwen4_hyper_mix_values(const float *normalized, const float *gate, unsigned width,
    unsigned streams, unsigned output_stride, float *mixed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float sum = 0.0f;
    auto base = size_t(blockIdx.y) * width * streams;
    for (unsigned s = 0; s < streams; s++) {
        auto offset = base + size_t(s) * width + i;
        float value = normalized[offset] * (1.0f / (1.0f + expf(-gate[offset])));
        sum = __fadd_rn(sum, value);
    }
    mixed[size_t(blockIdx.y) * output_stride + i] = sum * (1.0f / streams);
}

struct Qwen4HyperScratch {
    float *device = nullptr, *host = nullptr;
    size_t device_count = 0, host_count = 0;
    cudaStream_t stream = nullptr;

    ~Qwen4HyperScratch() {
        if (stream) cudaStreamDestroy(stream);
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
    }

    bool reserve(size_t device_need, size_t host_need, bool own_stream = true) {
        if (own_stream && !stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        if (device_count < device_need) {
            if (device) cudaFree(device);
            device = nullptr;
            device_count = 0;
            MemoryCategoryScope category(MemoryScratch);
            if (cudaMalloc(reinterpret_cast<void **>(&device), device_need * sizeof(float)) != cudaSuccess)
                return false;
            device_count = device_need;
        }
        if (host_count < host_need) {
            if (host) cudaFreeHost(host);
            host = nullptr;
            host_count = 0;
            if (cudaMallocHost(reinterpret_cast<void **>(&host), host_need * sizeof(float)) != cudaSuccess)
                return false;
            host_count = host_need;
        }
        return true;
    }
};

thread_local Qwen4HyperScratch qwen4_hyper_scratch;

bool qwen4_hyper_geometry(const RbitnetLlamaMatrix matrices[2], unsigned width,
    unsigned streams, float epsilon, unsigned scatter, QuantKind kinds[2]) {
    if (!width || width > 32768 || !streams || streams > 64 || width * streams > 131072
        || scatter > 1 || !isfinite(epsilon) || epsilon <= 0.0f) return false;
    const unsigned span = width * streams;
    const unsigned rank = matrices[1].cols;
    return rank && rank <= 8192
        && qwen_matrix_valid(matrices[0], span, rank + (scatter ? streams : 0))
        && qwen_matrix_valid(matrices[1], rank, span)
        && resident_kind(matrices[0].type, kinds[0]) && resident_kind(matrices[1].type, kinds[1]);
}
void enqueue_qwen4_hyper(const RbitnetLlamaMatrix matrices[2], const QuantKind kinds[2],
    const float *norm, unsigned width, unsigned streams, float epsilon, unsigned scatter,
    unsigned tokens, float *normalized, float *projected, float *activated, float *gate,
    float *result, cudaStream_t stream, const float *input = nullptr,
    float *separate_injection = nullptr) {
    const unsigned rank = matrices[1].cols;
    const unsigned output_stride = width + (scatter && !separate_injection ? streams : 0);
    static const bool reuse = [] {
        const char *v = std::getenv("RBITNET_QWEN4_CUDA_PROMPT_PROJECTION");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    const bool fused = tokens >= 128 && width == 2048 && streams == 4 && rank == 256
        && scatter && separate_injection && matrices[0].rows == 260 && kinds[0] == QuantKind::Q8_0
        && reuse && qwen4_dense_storage && qwen4_dense_mode() == Qwen4DenseMode::All;
    if (fused) {
        static_assert(sizeof(Qwen4HyperQ8) <= 8 * sizeof(Q8ActivationGroup));
        const unsigned padded = qwen4_padded_tokens(tokens);
        auto *packed = reinterpret_cast<Qwen4HyperQ8 *>(qwen4_dense_storage);
        qwen4_hyper_normalize<2048, true><<<streams * padded, hyper_threads, 0, stream>>>(
            input ? input : normalized, normalized, norm, width, streams, epsilon, packed, tokens);
        qwen4_hyper_mma<<<dim3(17, padded / 16), 32, 0, stream>>>(
            static_cast<const uint8_t *>(matrices[0].weights), matrices[0].row_bytes,
            packed, activated, separate_injection, tokens);
    } else if (tokens == 1 && width == 2048)
        qwen4_hyper_normalize<2048><<<streams, hyper_threads, 0, stream>>>(
            input ? input : normalized, normalized, norm, width, streams, epsilon);
    else
        qwen4_hyper_normalize<<<streams * tokens, hyper_threads, 0, stream>>>(
            input ? input : normalized, normalized, norm, width, streams, epsilon);
    auto project = [&](unsigned index, const float *input, float *output) {
        const auto &matrix = matrices[index];
        // Spread the narrow hyperconnection over more SMs at decode.
        if (tokens == 1 && kinds[index] == QuantKind::Q8_0 && matrix.cols == 8192 && matrix.rows == 260)
            qwen4_hyper_q8<<<matrix.rows, 32, 0, stream>>>(
                static_cast<const uint8_t *>(matrix.weights), matrix.row_bytes, input, output);
        else if (tokens == 1)
            launch_quant_kernel(kinds[index], matrix.weights, matrix.row_bytes, input,
                matrix.cols, matrix.rows, matrix.rows, output, stream);
        else
            launch_qwen4_prompt_projection(kinds[index], static_cast<const uint8_t *>(matrix.weights),
                matrix.row_bytes, input, matrix.cols, matrix.rows, tokens, output, stream);
    };
    if (!fused) {
        project(0, normalized, projected);
        const unsigned down_rows = matrices[0].rows;
        const dim3 activate_grid((down_rows + hyper_threads - 1) / hyper_threads, tokens);
        qwen4_hyper_activate<<<activate_grid, hyper_threads, 0, stream>>>(
            projected, rank, down_rows, streams, width, scatter, output_stride, activated, result,
            separate_injection);
    }
    project(1, activated, gate);
    const dim3 mix_grid((width + hyper_threads - 1) / hyper_threads, tokens);
    qwen4_hyper_mix_values<<<mix_grid, hyper_threads, 0, stream>>>(
        normalized, gate, width, streams, output_stride, result);
}
}

extern "C" int rbitnet_cuda_qwen4_hyper_mix(
    const RbitnetLlamaMatrix matrices[2], const float *norm, unsigned width,
    unsigned streams, float epsilon, unsigned scatter, unsigned tokens,
    const float *input, float *output) {
    QuantKind kinds[2];
    if (!matrices || !norm || !input || !output || !tokens || tokens > 32
        || !qwen4_hyper_geometry(matrices, width, streams, epsilon, scatter, kinds)) return 1;
    const unsigned span = width * streams;
    const unsigned rank = matrices[1].cols;
    const unsigned size = width + (scatter ? streams : 0);
    const size_t input_count = size_t(tokens) * span;
    const size_t output_count = size_t(tokens) * size;
    auto align = [](size_t count) { return (count + 3) & ~size_t(3); };
    const size_t projection_count = align(size_t(tokens) * matrices[0].rows);
    // Down has rank + streams rows per token. Up takes compact rank-sized inputs.
    const size_t activation_count = tokens == 1 ? 0 : align(size_t(tokens) * rank);
    auto &scratch = qwen4_hyper_scratch;
    if (!scratch.reserve(align(input_count) + projection_count + activation_count
            + input_count + output_count,
            input_count > output_count ? input_count : output_count)) {
        (void)cudaGetLastError();
        return 2;
    }
    auto *normalized = scratch.device;
    auto *projected = normalized + align(input_count);
    auto *gate = projected + projection_count + activation_count;
    auto *activated = tokens == 1 ? projected : projected + projection_count;
    auto *result = gate + input_count;

    const auto stream = scratch.stream;
    NativeCallCompletion completion(stream);
    auto fail = [&]() {
        completion.complete(3, 3);
        (void)cudaGetLastError();
        return 3;
    };
    std::memcpy(scratch.host, input, input_count * sizeof(float));
    if (cudaMemcpyAsync(normalized, scratch.host, input_count * sizeof(float),
            cudaMemcpyHostToDevice, stream) != cudaSuccess) return fail();
    enqueue_qwen4_hyper(matrices, kinds, norm, width, streams, epsilon, scatter, tokens,
        normalized, projected, activated, gate, result, stream);
    if (cudaGetLastError() != cudaSuccess
        || cudaMemcpyAsync(scratch.host, result, output_count * sizeof(float), cudaMemcpyDeviceToHost, stream)
            != cudaSuccess
        || cudaStreamSynchronize(stream) != cudaSuccess) return fail();
    completion.dismiss();
    std::memcpy(output, scratch.host, output_count * sizeof(float));
    return 0;
}
