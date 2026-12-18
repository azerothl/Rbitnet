// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_delta.h"

#include <atomic>
namespace {
// Distinguish new contexts even when the allocator recycles their address.
std::atomic<uint64_t> qwen4_context_serial{0};
// Keep the scalar L2 reduction tree. Transpose the four stripes after
// normalization so a single float4 load recovers each lane's original values.
__global__ void qwen4_vector_l2(float *qkv, float epsilon, unsigned stride) {
    float *x = qkv + size_t(blockIdx.y) * stride + blockIdx.x * 128;
    const unsigned i = threadIdx.x;
    const float v = x[i];
    float sum = v * v;
    for (int step = 16; step; step /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, step);
    __shared__ float sums[4];
    if (!(i % 32)) sums[i / 32] = sum;
    __syncthreads();
    const float scale = 1.f / sqrtf(fmaxf(sums[0] + sums[1] + sums[2] + sums[3], epsilon));
    x[(i % 32) * 4 + i / 32] = v * scale;
}

// Adjacent value rows share the same query, key, decay and beta. Keep
// both states in registers and preserve the original 32-lane dot tree.
__global__ void qwen4_delta_pair(float *state, const float *qkv, const float *gates,
    unsigned num_k, unsigned num_v, float *out, unsigned count) {
    constexpr unsigned head = 128;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 2;
    const unsigned lane = threadIdx.x % 32;
    const unsigned vh = row / head, kh = vh % num_k;
    const unsigned values = num_v * head, keys = num_k * head;
    float cells[2][4];
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            cells[r][j] = state[size_t(row + r) * head + lane + j * 32];
    }
    #pragma unroll 2
    for (unsigned t = 0; t < count; ++t) {
        const float *current = qkv + size_t(t) * (2 * keys + values);
        const float *gate = gates + size_t(t) * 2 * num_v + vh;
        const float b = gate[0], decay = gate[num_v];
        const unsigned col = kh * head + lane * 4;
        const float4 qv = *reinterpret_cast<const float4 *>(current + col);
        const float4 kv = *reinterpret_cast<const float4 *>(current + keys + col);
        const float2 vv = *reinterpret_cast<const float2 *>(current + 2 * keys + row);
        const float q[] = {qv.x, qv.y, qv.z, qv.w};
        const float k[] = {kv.x, kv.y, kv.z, kv.w};
        float dot[2]{}, output[2]{};
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                cells[r][j] = __fmul_rn(cells[r][j], decay);
                dot[r] = fmaf(cells[r][j], k[j], dot[r]);
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            #pragma unroll
            for (int step = 16; step; step /= 2)
                dot[r] += __shfl_xor_sync(0xffffffff, dot[r], step);
            const float delta = ((r ? vv.y : vv.x) - dot[r]) * b;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                cells[r][j] = __fadd_rn(cells[r][j], __fmul_rn(k[j], delta));
                output[r] = fmaf(cells[r][j], q[j], output[r]);
            }
            #pragma unroll
            for (int step = 16; step; step /= 2)
                output[r] += __shfl_down_sync(0xffffffff, output[r], step);
            if (!lane) out[size_t(t) * values + row + r] = output[r] / sqrtf(float(head));
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            state[size_t(row + r) * head + lane + j * 32] = cells[r][j];
    }
}

// Separate the history write from the parallel window reads. Each thread
// keeps three samples across eight consecutive outputs of the same channel.
__global__ void qwen4_conv4(const float *input, const float *history, const float *weights,
    unsigned width, float *activated, unsigned count, unsigned stride) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const unsigned start = blockIdx.y * 8;
    const auto *window = start ? input + size_t(start - 3) * stride : history;
    const unsigned step = start ? stride : width;
    float x = window[i], y = window[step + i], z = window[2 * step + i];
    const auto *w = weights + 4 * i;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const unsigned t = start + j;
        if (t >= count) break;
        const float v = input[size_t(t) * stride + i];
        float sum = __fadd_rn(0.f, __fmul_rn(x, w[0]));
        sum = __fadd_rn(sum, __fmul_rn(y, w[1]));
        sum = __fadd_rn(sum, __fmul_rn(z, w[2]));
        sum = __fadd_rn(sum, __fmul_rn(v, w[3]));
        activated[size_t(t) * width + i] = sum / (1.f + expf(-sum));
        x = y;
        y = z;
        z = v;
    }
}

__global__ void qwen4_conv_history(const float *last, float *history, unsigned width, unsigned stride) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) history[blockIdx.y * width + i] = last[blockIdx.y * stride + i];
}

constexpr unsigned qwen4_resident_tokens = 512;

// The packed projection is private scratch. All value rows of a head
// consume the same two gates in the following recurrence.
__global__ void qwen4_prepare_delta(float *packed, const float *dt, const float *a,
    unsigned heads, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * count) return;
    const unsigned h = i % heads;
    float *p = packed + (i / heads) * 2 * heads + h;
    const float t = p[heads] + dt[h];
    const float sp = t > 35.f ? t : (t < -35.f ? 0.f : log1pf(expf(t)));
    p[heads] = expf(sp * a[h]);
    p[0] = 1.f / (1.f + expf(-p[0]));
}

template<bool Batched = false>
__global__ void qwen4_delta_rms_sigmoid(const float *values, const float *z,
    const float *weights, unsigned head, float epsilon, float *output,
    unsigned stride = 0, unsigned z_stride = 0) {
    if constexpr (Batched) {
        values += size_t(blockIdx.y) * stride;
        output += size_t(blockIdx.y) * stride;
        z += size_t(blockIdx.y) * z_stride;
    }
    const unsigned offset = blockIdx.x * head;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ double sums[4];
    double sum = 0.0;
    for (unsigned i = threadIdx.x; i < head; i += blockDim.x) {
        const float value = values[offset + i];
        sum += double(__fmul_rn(value, value));
    }
    for (int shift = 16; shift > 0; shift /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, shift);
    }
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    const float squares = float(sums[0] + sums[1] + sums[2] + sums[3]);
    const float inv = 1.0f / sqrtf(squares / head + epsilon);
    for (unsigned i = threadIdx.x; i < head; i += blockDim.x) {
        const float gate = 1.0f / (1.0f + expf(-z[offset + i]));
        output[offset + i] = ((values[offset + i] * inv) * weights[i]) * gate;
    }
}

struct Qwen4DeltaChunkScratch {
    void *buffer = nullptr;
    size_t bytes = 0;
    ~Qwen4DeltaChunkScratch() { if (buffer) cudaFree(buffer); }
};
thread_local Qwen4DeltaChunkScratch qwen4_delta_chunk_scratch;

struct ResidentQwen4Delta {
    const uint64_t graph_id = ++qwen4_context_serial;
    RbitnetQwen4DeltaConfig cfg;
    RbitnetLlamaMatrix matrices[3];
    QuantKind kinds[3];
    unsigned channels, values, filled = 0;
    float *scratch = nullptr, *recurrent = nullptr, *constants = nullptr;
    cudaStream_t stream = nullptr;

    ~ResidentQwen4Delta() {
        if (stream) cudaStreamSynchronize(stream);
        if (scratch) cudaFree(scratch);
        if (recurrent) cudaFree(recurrent);
        if (constants) cudaFree(constants);
        if (stream) cudaStreamDestroy(stream);
    }

    size_t state_len() const { return size_t(values) * cfg.head; }
    size_t history_len() const { return size_t(channels) * (cfg.conv - 1); }
    size_t conv_len() const { return size_t(channels) * cfg.conv; }
    // The packed quantized matvecs load groups of four input floats.
    size_t aligned_values() const { return (size_t(values) + 3) & ~size_t(3); }
    float *io() const { return scratch + aligned_values(); }

    bool allocate(const float *conv, const float *dt, const float *a, const float *norm) {
        const size_t scratch_len = aligned_values() + cfg.embd + 2 * channels
            + 2 * values + 2 * cfg.num_v;
        {
            MemoryCategoryScope category(MemoryKv);
            if (cudaMalloc(reinterpret_cast<void**>(&recurrent),
                    (state_len() + history_len()) * sizeof(float)) != cudaSuccess) return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&scratch), scratch_len * sizeof(float)) != cudaSuccess
            || cudaMalloc(reinterpret_cast<void**>(&constants),
                (conv_len() + 2 * cfg.num_v + cfg.head) * sizeof(float)) != cudaSuccess) return false;
        float *device_dt = constants + conv_len();
        float *device_a = device_dt + cfg.num_v;
        float *device_norm = device_a + cfg.num_v;
        return cudaMemcpyAsync(constants, conv, conv_len() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaMemcpyAsync(device_dt, dt, cfg.num_v * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaMemcpyAsync(device_a, a, cfg.num_v * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaMemcpyAsync(device_norm, norm, cfg.head * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    void matrix(unsigned i, const float *input, float *output) const {
        const auto &m = matrices[i];
        launch_quant_kernel(kinds[i], m.weights, m.row_bytes, input, m.cols, m.rows, m.rows, output, stream);
    }

    void enqueue_recurrence(const float *mixed, const float *beta, float *activated,
        float *attention, float *output) const {
        const float *alpha = beta + cfg.num_v;
        const float *dt = constants + conv_len();
        const float *a = dt + cfg.num_v;
        const float *norm = a + cfg.num_v;
        qwen_conv<<<(channels + 255) / 256, 256, 0, stream>>>(mixed, recurrent + state_len(),
            constants, cfg.conv, channels, activated);
        qwen_l2<<<2 * cfg.num_k, 128, 0, stream>>>(activated, cfg.head, cfg.epsilon);
        qwen_delta<<<(values + 3) / 4, 128, 0, stream>>>(recurrent, activated, alpha, beta,
            dt, a, cfg.head, cfg.num_k, cfg.num_v, attention);
        qwen4_delta_rms_sigmoid<<<cfg.num_v, 128, 0, stream>>>(attention, mixed + channels,
            norm, cfg.head, cfg.epsilon, output);
    }

    void enqueue(const float *activation = nullptr) const {
        float *mixed = io() + cfg.embd;
        float *beta = mixed + channels + values;
        float *activated = beta + 2 * cfg.num_v;
        float *attention = activated + channels;
        const float *input = activation ? activation : io();
        matrix(0, input, mixed);
        matrix(1, input, beta);
        enqueue_recurrence(mixed, beta, activated, attention, scratch);
        matrix(2, scratch, io());
    }

    struct ChunkLayout {
        size_t beta, gated, activated, attention, cells;
    };

    ChunkLayout chunk_layout(unsigned tokens) const {
        const auto align = [](size_t count) { return (count + 3u) & ~size_t(3); };
        const size_t beta = align(size_t(channels + values) * tokens);
        const size_t gated = beta + align(size_t(2 * cfg.num_v) * tokens);
        const size_t activated = gated + size_t(values) * tokens;
        const size_t attention = activated + size_t(channels) * tokens;
        return {beta, gated, activated, attention, attention + size_t(values) * tokens};
    }

    size_t chunk_workspace_cells(unsigned count) const {
        return (chunk_layout(count).cells + 3u) & ~size_t(3);
    }

    bool supports_device_chunk(unsigned position, unsigned count) const {
        return count && count <= qwen4_resident_tokens && position <= 1048576 - count;
    }

    // Input/output are token-major rows of cfg.embd floats and may alias.
    // Null output keeps only the recurrent state. The caller owns validation,
    // synchronization and filled, and keeps work separate and 16-byte aligned.
    bool enqueue_device_chunk(const float *input, float *output, float *work,
        unsigned position, unsigned count, cudaStream_t launch_stream) const {
        if (position == 0 && cudaMemsetAsync(recurrent, 0,
                (state_len() + history_len()) * sizeof(float), launch_stream) != cudaSuccess) return false;
        const auto layout = chunk_layout(count);
        float *mixed = work;
        float *beta = work + layout.beta;
        float *gated = work + layout.gated;
        float *activated = work + layout.activated;
        float *attention = work + layout.attention;
        const float *dt = constants + conv_len();
        const float *a = dt + cfg.num_v;
        const float *norm = a + cfg.num_v;
        const unsigned mixed_stride = channels + values;
        const auto project = [&](unsigned i, const float *source, float *destination) {
            const auto &m = matrices[i];
            launch_qwen4_prompt_projection(kinds[i], static_cast<const uint8_t *>(m.weights),
                m.row_bytes, source, m.cols, m.rows, count, destination, launch_stream);
        };
        project(0, input, mixed);
        project(1, input, beta);
        if (cfg.conv == 4 && count >= 16) {
            const unsigned blocks = (channels + 127) / 128;
            auto *history = recurrent + state_len();
            qwen4_conv4<<<dim3(blocks, (count + 7) / 8), 128, 0, launch_stream>>>(
                mixed, history, constants, channels, activated, count, mixed_stride);
            qwen4_conv_history<<<dim3(blocks, 3), 128, 0, launch_stream>>>(
                mixed + size_t(count - 3) * mixed_stride, history, channels, mixed_stride);
        } else {
            qwen_conv_block<true><<<(channels + 255) / 256, 256, 0, launch_stream>>>(mixed,
                recurrent + state_len(), constants, cfg.conv, channels, activated, count, mixed_stride);
        }
        if (cfg.head == 128 && count >= 16)
            qwen4_vector_l2<<<dim3(2 * cfg.num_k, count), 128, 0, launch_stream>>>(
                activated, cfg.epsilon, channels);
        else
            qwen_l2<<<dim3(2 * cfg.num_k, count), 128, 0, launch_stream>>>(
                activated, cfg.head, cfg.epsilon, channels);
        // Head 128 has an exact multiple of eight rows per CTA.
        if (cfg.head == 128 && count >= 16) {
            qwen4_prepare_delta<<<(cfg.num_v * count + 127) / 128, 128, 0, launch_stream>>>(
                beta, dt, a, cfg.num_v, count);
            qwen4_delta_pair<<<values / 8, 128, 0, launch_stream>>>(recurrent, activated,
                beta, cfg.num_k, cfg.num_v, attention, count);
        } else
            qwen_delta_block<true><<<(values + 3) / 4, 128, 0, launch_stream>>>(recurrent, activated,
                beta + cfg.num_v, beta, dt, a, cfg.head, cfg.num_k, cfg.num_v, attention, count);
        if (output) {
            qwen4_delta_rms_sigmoid<true><<<dim3(cfg.num_v, count), 128, 0, launch_stream>>>(attention,
                mixed + channels, norm, cfg.head, cfg.epsilon, gated, values, mixed_stride);
            project(2, gated, output);
        }
        return true;
    }
};
}

extern "C" {
void *rbitnet_cuda_qwen4_delta_create(const RbitnetQwen4DeltaConfig *cfg,
    const RbitnetLlamaMatrix *matrices, const float *conv, const float *dt,
    const float *a, const float *norm) {
    if (!cfg || !matrices || !conv || !dt || !a || !norm || !cfg->embd || cfg->embd > 32768
        || !cfg->head || cfg->head > 256 || !cfg->num_k || cfg->num_k > 128
        || !cfg->num_v || cfg->num_v > 128 || cfg->num_v % cfg->num_k
        || !cfg->conv || cfg->conv > 16
        || !isfinite(cfg->epsilon) || cfg->epsilon <= 0.0f) return nullptr;

    const unsigned channels = (2 * cfg->num_k + cfg->num_v) * cfg->head;
    const unsigned values = cfg->num_v * cfg->head;
    const unsigned cols[] = {cfg->embd, cfg->embd, values};
    const unsigned rows[] = {channels + values, 2 * cfg->num_v, cfg->embd};
    for (unsigned i = 0; i < 3; i++) {
        if (!qwen_matrix_valid(matrices[i], cols[i], rows[i])) return nullptr;
    }

    auto *r = new(std::nothrow) ResidentQwen4Delta;
    if (!r) return nullptr;
    r->cfg = *cfg;
    r->channels = channels;
    r->values = values;
    for (unsigned i = 0; i < 3; i++) {
        r->matrices[i] = matrices[i];
        resident_kind(matrices[i].type, r->kinds[i]);
    }
    if (cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) != cudaSuccess
        || !r->allocate(conv, dt, a, norm)) {
        delete r;
        // The caller can fall back to host recurrence with CUDA projections.
        (void)cudaGetLastError();
        return nullptr;
    }
    return r;
}

void rbitnet_cuda_qwen4_delta_destroy(void *context) {
    delete static_cast<ResidentQwen4Delta*>(context);
}

int rbitnet_cuda_qwen4_delta_step(void *context, const float *input, unsigned position, float *output) {
    auto *r = static_cast<ResidentQwen4Delta*>(context);
    if (!r || !input || !output || position >= 1048576) return 1;
    if (position != 0 && position != r->filled) return 2;
    NativeCallCompletion completion(r->stream);
    auto fail = [&](int status) {
        completion.complete(status, status);
        (void)cudaGetLastError();
        return status;
    };
    // A CUDA failure may leave the recurrent buffers partially updated.
    // Only a new sequence can reuse them unless the step completes.
    r->filled = 0;
    if (position == 0 && cudaMemsetAsync(r->recurrent, 0,
            (r->state_len() + r->history_len()) * sizeof(float), r->stream) != cudaSuccess) return fail(3);
    const size_t bytes = r->cfg.embd * sizeof(float);
    if (cudaMemcpyAsync(r->io(), input, bytes, cudaMemcpyHostToDevice, r->stream) != cudaSuccess) return fail(4);
    r->enqueue();
    if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(output, r->io(), bytes,
            cudaMemcpyDeviceToHost, r->stream) != cudaSuccess
        || cudaStreamSynchronize(r->stream) != cudaSuccess) return fail(5);
    r->filled = position + 1;
    completion.dismiss();
    return 0;
}

int rbitnet_cuda_qwen4_delta_chunk(void *context, const float *input, unsigned position,
    unsigned tokens, float *output) {
    auto *r = static_cast<ResidentQwen4Delta *>(context);
    if (!r || !input || !output || tokens < 2 || tokens > 32
        || !r->supports_device_chunk(position, tokens))
        return 1;
    if (position != 0 && position != r->filled) return 2;

    const size_t input_cells = (size_t(tokens) * r->cfg.embd + 3u) & ~size_t(3);
    const size_t cells = input_cells + r->chunk_workspace_cells(tokens);
    auto &scratch = qwen4_delta_chunk_scratch;
    if (!ensure(cells * sizeof(float), &scratch.buffer, &scratch.bytes)) {
        (void)cudaGetLastError();
        return 3;
    }
    auto *io = static_cast<float *>(scratch.buffer);
    NativeCallCompletion completion(r->stream);
    auto fail = [&](int status) {
        completion.complete(status, status);
        (void)cudaGetLastError();
        return status;
    };
    r->filled = 0;
    const size_t bytes = size_t(tokens) * r->cfg.embd * sizeof(float);
    if (cudaMemcpyAsync(io, input, bytes, cudaMemcpyHostToDevice, r->stream) != cudaSuccess)
        return fail(5);
    if (!r->enqueue_device_chunk(io, io, io + input_cells, position, tokens, r->stream)) return fail(4);
    if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(output, io, bytes,
            cudaMemcpyDeviceToHost, r->stream) != cudaSuccess
        || cudaStreamSynchronize(r->stream) != cudaSuccess) return fail(6);
    r->filled = position + tokens;
    completion.dismiss();
    return 0;
}
}
