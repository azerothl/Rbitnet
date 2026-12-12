// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_DELTA_H
#define RBITNET_CUDA_QWEN4_DELTA_H

#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned embd, head, num_k, num_v, conv;
    float epsilon;
} RbitnetQwen4DeltaConfig;

/* Matrices in order: merged QKV/Z, merged beta/alpha, output. Matrix weights
 * are borrowed device pointers. The remaining arrays are copied from host at
 * creation: convolution weights are [channel][tap], dt_bias and a each have
 * num_v entries, and all value heads share the head-wide ssm_norm vector. */
RBITNET_CUDA_API void *rbitnet_cuda_qwen4_delta_create(const RbitnetQwen4DeltaConfig*,
    const RbitnetLlamaMatrix*, const float *conv_weights, const float *dt_bias,
    const float *a, const float *ssm_norm);
RBITNET_CUDA_API void rbitnet_cuda_qwen4_delta_destroy(void *context);

/* One context per sequence and layer. Position zero resets the device state.
 * Later positions must be sequential. Each host activation has embd entries. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_delta_step(void *context, const float *input,
    unsigned position, float *output);

/* Token-major input/output (embd entries per row), 2..32 tokens.
 * Return 3 if optional scratch could not be allocated before state changes. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_delta_chunk(void *context, const float *input,
    unsigned position, unsigned tokens, float *output);

#ifdef __cplusplus
}
#endif
#endif
