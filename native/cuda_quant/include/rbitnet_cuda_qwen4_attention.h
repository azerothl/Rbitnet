// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_ATTENTION_H
#define RBITNET_CUDA_QWEN4_ATTENTION_H

#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned embd, heads, kv_heads, head_dim, rotary, capacity;
    float epsilon, scale;
} RbitnetQwen4AttentionConfig;

/* Matrices in order: interleaved query/gate, key, value, output. Matrix
 * weights are borrowed device pointers. The query/key head norms and the
 * rotary frequencies (rotary/2 entries) are copied from host at creation. */
RBITNET_CUDA_API void *rbitnet_cuda_qwen4_attention_create(const RbitnetQwen4AttentionConfig *,
    const RbitnetLlamaMatrix *, const float *query_norm, const float *key_norm, const float *frequency);
RBITNET_CUDA_API void rbitnet_cuda_qwen4_attention_destroy(void *context);

/* One context per sequence and layer. Position zero starts a sequence.
 * Later positions must be sequential. Each activation has embd entries.
 * A null output advances only the key/value cache. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_attention_step(void *context, const float *input,
    unsigned position, float *output);

/* Token-major activations. As in step(), null output only advances the cache.
 * Return 5 when the same positions can be retried with scalar steps. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_attention_chunk(void *context, const float *input,
    unsigned position, unsigned count, float *output);
#ifdef __cplusplus
}
#endif
#endif
