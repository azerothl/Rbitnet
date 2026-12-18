// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_HYPER_H
#define RBITNET_CUDA_QWEN4_HYPER_H

#include "rbitnet_cuda_qwen4_joint_ffn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Matrices (down, up) and norm are resident. Each host input row has
 * width*streams entries. Each output row contains width mixed values followed
 * by streams injection coefficients if scatter is nonzero. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_hyper_mix(
    const RbitnetLlamaMatrix matrices[2], const float *norm, unsigned width,
    unsigned streams, float epsilon, unsigned scatter, unsigned tokens,
    const float *input, float *output);

typedef struct {
    RbitnetLlamaMatrix matrices[2];
    const float *norm;
    unsigned width, streams;
    float epsilon;
} RbitnetQwen4HyperDescriptor;

/* The descriptors are attention HC and FFN HC, both with scattering.
 * Device weights and norms are borrowed through the synchronous call.
 * The result contains the updated residual, FFN mix and FFN injection.
 * Status 3 permits a retry via scalar calls at the same sequence position. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_delta_segment(void *context,
    const RbitnetQwen4HyperDescriptor mixers[2], unsigned position, const float *residual, float *result);
RBITNET_CUDA_API int rbitnet_cuda_qwen4_attention_segment(void *context,
    const RbitnetQwen4HyperDescriptor mixers[2], unsigned position, const float *residual, float *result);

/* The descriptors remain live until this synchronous call returns. Output is
 * the updated residual spanning width*streams. Status 3 permits retrying
 * the same position through the previous segment/scalar entrypoints. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_delta_full_layer(void *context,
    const RbitnetQwen4HyperDescriptor mixers[2], const RbitnetQwen4FfnDescriptor *ffn,
    unsigned position, const float *residual, float *result);
RBITNET_CUDA_API int rbitnet_cuda_qwen4_attention_full_layer(void *context,
    const RbitnetQwen4HyperDescriptor mixers[2], const RbitnetQwen4FfnDescriptor *ffn,
    unsigned position, const float *residual, float *result);
typedef struct {
    void *context;
    unsigned kind; /* 0 is DeltaNet, 1 is causal attention. */
    RbitnetQwen4HyperDescriptor mixers[2];
    RbitnetQwen4FfnDescriptor experts;
} RbitnetQwen4StackLayer;

/* Advance a chunk on one stream with a token-major F32 residual.
 * When result is NULL, only the last layer's mixer state is needed.
 * Status 3 permits a fallback before sequence state is modified. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_prefill_stack(
    const RbitnetQwen4StackLayer *layers, unsigned count, unsigned position,
    unsigned tokens, const float *residual, float *result);

typedef struct RbitnetQwen4DevicePle RbitnetQwen4DevicePle;
RBITNET_CUDA_API int rbitnet_cuda_qwen4_prefill_stack_ple(
    const RbitnetQwen4StackLayer *layers, unsigned count, unsigned position,
    unsigned tokens, const float *residual, float *result,
    const RbitnetQwen4DevicePle *ple, unsigned ple_layer);

/* Cache-only PLE stack. Input holds tokens * width floats, shared by
 * all hyperconnection streams. The result pointer must be null. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_prefill_stack_ple_compact(
    const RbitnetQwen4StackLayer *layers, unsigned count, unsigned position,
    unsigned tokens, const float *residual, float *result,
    const RbitnetQwen4DevicePle *ple, unsigned ple_layer);

/* The descriptors borrow distinct sequence contexts. Workspace pointers are
 * unused here; workspace_bytes describes the required native scratch. A
 * successful call advances every member to position + 1 and returns span
 * residual values. Status 3 allows retry through the regular layer API. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_layer_stack(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, const float *residual, float *result);
#ifdef __cplusplus
}
#endif
#endif
