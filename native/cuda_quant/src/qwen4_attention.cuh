// SPDX-License-Identifier: MIT
// The caller supplies the HC-mixed activation and applies the HC residual.
#include "rbitnet_cuda_qwen4_attention.h"
#include "qwen4_flash.cuh"

namespace {
struct ResidentQwen4Attention {
    const uint64_t graph_id = ++qwen4_context_serial;
    RbitnetQwen4AttentionConfig cfg;
    RbitnetLlamaMatrix matrices[4];
    QuantKind kinds[4];
    unsigned filled = 0, scratch_tokens = 0;
    float *scratch = nullptr, *kv = nullptr, *constants = nullptr;
    unsigned *position = nullptr;
    cudaStream_t stream = nullptr;

    ~ResidentQwen4Attention() {
        if (stream) cudaStreamSynchronize(stream);
        if (scratch) cudaFree(scratch);
        if (kv) cudaFree(kv);
        if (constants) cudaFree(constants);
        if (position) cudaFree(position);
        if (stream) cudaStreamDestroy(stream);
    }

    unsigned query_width() const { return cfg.heads * cfg.head_dim; }
    unsigned kv_width() const { return cfg.kv_heads * cfg.head_dim; }
    size_t cache_len() const { return size_t(cfg.capacity) * kv_width(); }
    // Quantized GEMVs use float4 loads. Both the attended vector and I/O
    // scratch must stay aligned even if an F32 model has an odd head width.
    size_t aligned_queries(unsigned count) const {
        return (size_t(query_width()) * count + 3u) & ~size_t(3);
    }
    size_t chunk_workspace_cells(unsigned length, unsigned count) const {
        const unsigned parts = (length + attention_tile - 1) / attention_tile;
        const size_t split_len = parts > 1 ? size_t(cfg.heads) * parts * (cfg.head_dim + 2) : 0;
        const size_t cells = aligned_queries(count) + count * (3 * query_width() + 3 * kv_width() + split_len);
        return (cells + 3u) & ~size_t(3);
    }

    float *io(unsigned count) const { return scratch + chunk_workspace_cells(cfg.capacity, count); }

    bool supports_device_chunk(unsigned start, unsigned count, bool produce_output,
        bool has_tile_position = false) const {
        if (!count || count > qwen4_resident_tokens || start >= cfg.capacity
            || count > cfg.capacity - start) return false;
        return !produce_output || has_tile_position || start >= attention_tile
            || start + count <= attention_tile;
    }

    bool reserve_scratch(unsigned count) {
        if (count <= scratch_tokens) return true;
        const size_t scratch_len = chunk_workspace_cells(cfg.capacity, count) + size_t(cfg.embd) * count;
        float *next = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&next), scratch_len * sizeof(float)) != cudaSuccess) {
            // No work has been queued and the old scalar buffer is still valid.
            (void)cudaGetLastError();
            return false;
        }
        if (scratch && cudaFree(scratch) != cudaSuccess) {
            cudaFree(next);
            (void)cudaGetLastError();
            return false;
        }
        scratch = next;
        scratch_tokens = count;
        return true;
    }

    bool allocate(const float *query_norm, const float *key_norm, const float *frequency) {
        const size_t norm_bytes = cfg.head_dim * sizeof(float);
        {
            MemoryCategoryScope category(MemoryKv);
            if (cudaMalloc(reinterpret_cast<void **>(&kv), 2 * cache_len() * sizeof(float)) != cudaSuccess) {
                return false;
            }
        }
        if (!reserve_scratch(1)
            || cudaMalloc(reinterpret_cast<void **>(&constants), 2 * norm_bytes + cfg.rotary / 2 * sizeof(float)) != cudaSuccess
            || cudaMalloc(reinterpret_cast<void **>(&position), sizeof(unsigned)) != cudaSuccess) {
            return false;
        }
        return cudaMemcpyAsync(constants, query_norm, norm_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaMemcpyAsync(constants + cfg.head_dim, key_norm, norm_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaMemcpyAsync(constants + 2 * cfg.head_dim, frequency,
                cfg.rotary / 2 * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
            && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    void matrix(unsigned i, const float *input, float *output, unsigned count, cudaStream_t launch_stream) const {
        const auto &m = matrices[i];
        if (count == 1) {
            launch_quant_kernel(kinds[i], m.weights, m.row_bytes, input, m.cols, m.rows, m.rows, output, launch_stream);
        } else {
            launch_qwen4_prompt_projection(kinds[i], static_cast<const uint8_t *>(m.weights), m.row_bytes,
                input, m.cols, m.rows, count, output, launch_stream);
        }
    }

    // Input/output are token-major rows of cfg.embd floats and may alias.
    // Null output advances only K/V. Length is the device position plus count.
    // The caller owns validation, synchronization and filled. Work is separate
    // and 16-byte aligned.
    void enqueue_device_chunk(const float *input, float *output, float *work,
        const unsigned *device_position, unsigned length, unsigned count, cudaStream_t launch_stream,
        const unsigned *tile_position = nullptr) const {
        const unsigned qs = query_width(), ks = kv_width();
        float *q_full = work + aligned_queries(count);
        float *q = q_full + size_t(2 * qs) * count;
        float *k_raw = q + size_t(qs) * count;
        float *k = k_raw + size_t(ks) * count;
        float *v = k + size_t(ks) * count;
        float *cache_v = kv + cache_len();

        if (output) {
            matrix(0, input, q_full, count, launch_stream);
            qwen_head_norm<<<dim3(cfg.heads, count), 128, 0, launch_stream>>>(q_full, constants, cfg.head_dim,
                2 * cfg.head_dim, cfg.epsilon, q, cfg.heads);
        }
        matrix(1, input, k_raw, count, launch_stream);
        matrix(2, input, v, count, launch_stream);
        qwen_head_norm<<<dim3(cfg.kv_heads, count), 128, 0, launch_stream>>>(k_raw, constants + cfg.head_dim,
            cfg.head_dim, cfg.head_dim, cfg.epsilon, k, cfg.kv_heads);
        const unsigned heads = output ? cfg.heads : 0;
        const unsigned rope_pairs = (heads + cfg.kv_heads) * cfg.rotary / 2;
        qwen_neox_rope<<<dim3((rope_pairs + 255) / 256, count), 256, 0, launch_stream>>>(q, k,
            constants + 2 * cfg.head_dim, device_position, heads, cfg.kv_heads, cfg.head_dim, cfg.rotary);
        qwen_write_kv<<<dim3((ks + 255) / 256, count), 256, 0, launch_stream>>>(k, v, kv, cache_v, device_position, ks);
        if (!output) return;

        // The softmax for row t reads only [0, position + t], even though the
        // whole chunk was already copied to the cache.
        // Preserve the per-row reduction used by smaller chunks. Only split
        // the attention launches, leaving projections and FFN at full width.
        const unsigned start = length - count;
        const unsigned dense = start < attention_tile ? std::min(count, attention_tile - start) : 0;
        constexpr unsigned group = 8;
        const bool flash = cfg.head_dim == 256 && (cfg.heads / cfg.kv_heads) % group == 0;
        if (flash && dense >= 16) {
            qwen4_flash_partials<group, true><<<dim3(cfg.heads / group, 1, dense), 128, 0, launch_stream>>>(
                kv, cache_v, q, device_position, cfg.kv_heads, cfg.heads, cfg.scale, 1, work);
        } else if (dense) {
            resident_attention<<<dim3(cfg.heads, dense), 128, (start + dense) * sizeof(float), launch_stream>>>(
                kv, cache_v, q, device_position, cfg.kv_heads, cfg.heads, cfg.head_dim, 0, cfg.scale, work);
        }
        if (dense < count) {
            const size_t offset = size_t(dense) * qs;
            const unsigned queries = count - dense;
            const auto *pos = dense ? tile_position : device_position;
            float *scratch_kv = v + size_t(ks) * count;
            if (flash && queries >= 16) {
                const unsigned parts = (length + attention_tile - 1) / attention_tile;
                qwen4_flash_partials<group><<<dim3(cfg.heads / group, parts, queries), 128, 0, launch_stream>>>(
                    kv, cache_v, q + offset, pos, cfg.kv_heads, cfg.heads, cfg.scale, parts, scratch_kv);
                attention_merge<<<dim3(cfg.heads, queries), 128, parts * sizeof(float), launch_stream>>>(
                    scratch_kv, cfg.heads, cfg.head_dim, parts, work + offset);
            } else {
                launch_split_attention<true>(kv, cache_v, q + offset, pos, cfg.kv_heads, cfg.heads,
                    cfg.head_dim, 0, cfg.scale, length, queries, scratch_kv, work + offset, launch_stream);
            }
        }
        qwen_attention_gate<<<dim3((qs + 255) / 256, count), 256, 0, launch_stream>>>(work, q_full,
            cfg.heads, cfg.head_dim, 1);
        matrix(3, work, output, count, launch_stream);
    }

    void enqueue(unsigned length, unsigned count, bool produce_output, const float *activation = nullptr,
        const unsigned *cache_position = nullptr) const {
        auto *device_io = io(count);
        enqueue_device_chunk(activation ? activation : device_io, produce_output ? device_io : nullptr,
            scratch, cache_position ? cache_position : position, length, count, stream);
    }

    int step(const float *input, unsigned start, unsigned count, float *output) {
        if (!input || start >= cfg.capacity || !count || count > cfg.capacity - start) return 1;
        if (start != 0 && start != filled) return 2;
        const unsigned length = start + count;
        if (count > 32 || !supports_device_chunk(start, count, output != nullptr)
            || !reserve_scratch(count)) return 5;
        NativeCallCompletion completion(stream);
        auto fail = [&](int status) {
            completion.complete(status, status);
            (void)cudaGetLastError();
            return status;
        };
        // Failed calls may have changed the cache. Only position zero restarts it.
        filled = 0;
        const size_t bytes = size_t(cfg.embd) * count * sizeof(float);
        if (cudaMemcpyAsync(io(count), input, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess
            || cudaMemcpyAsync(position, &start, sizeof(start), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return fail(3);
        }
        enqueue(length, count, output != nullptr);
        if (cudaGetLastError() != cudaSuccess
            || (output && cudaMemcpyAsync(output, io(count), bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            || cudaStreamSynchronize(stream) != cudaSuccess) return fail(4);
        filled = length;
        completion.dismiss();
        return 0;
    }
};
}

extern "C" {
void *rbitnet_cuda_qwen4_attention_create(const RbitnetQwen4AttentionConfig *cfg,
    const RbitnetLlamaMatrix *matrices, const float *query_norm, const float *key_norm,
    const float *frequency) {
    if (!cfg || !matrices || !query_norm || !key_norm || !frequency
        || !cfg->embd || cfg->embd > 32768 || !cfg->heads || cfg->heads > 128
        || !cfg->kv_heads || cfg->heads % cfg->kv_heads
        || !cfg->head_dim || cfg->head_dim > 512 || !cfg->capacity || cfg->capacity > 8192
        || !cfg->rotary || cfg->rotary > cfg->head_dim || cfg->rotary % 2
        || !isfinite(cfg->epsilon) || cfg->epsilon <= 0.0f
        || !isfinite(cfg->scale) || cfg->scale <= 0.0f) {
        return nullptr;
    }
    const unsigned qs = cfg->heads * cfg->head_dim, ks = cfg->kv_heads * cfg->head_dim;
    const unsigned cols[] = {cfg->embd, cfg->embd, cfg->embd, qs};
    const unsigned rows[] = {2 * qs, ks, ks, cfg->embd};
    for (unsigned i = 0; i < 4; ++i) {
        if (!qwen_matrix_valid(matrices[i], cols[i], rows[i])) return nullptr;
    }
    auto *r = new(std::nothrow) ResidentQwen4Attention;
    if (!r) return nullptr;
    r->cfg = *cfg;
    for (unsigned i = 0; i < 4; ++i) {
        r->matrices[i] = matrices[i];
        resident_kind(matrices[i].type, r->kinds[i]);
    }
    if (cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) != cudaSuccess
        || !r->allocate(query_norm, key_norm, frequency)) {
        delete r;
        (void)cudaGetLastError();
        return nullptr;
    }
    return r;
}

void rbitnet_cuda_qwen4_attention_destroy(void *context) {
    delete static_cast<ResidentQwen4Attention *>(context);
}

int rbitnet_cuda_qwen4_attention_step(void *context, const float *input, unsigned position, float *output) {
    if (!context) return 1;
    return static_cast<ResidentQwen4Attention *>(context)->step(input, position, 1, output);
}

int rbitnet_cuda_qwen4_attention_chunk(void *context, const float *input, unsigned position,
    unsigned count, float *output) {
    if (!context) return 1;
    return static_cast<ResidentQwen4Attention *>(context)->step(input, position, count, output);
}
}