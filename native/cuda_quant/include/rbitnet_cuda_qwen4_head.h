// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_HEAD_H
#define RBITNET_CUDA_QWEN4_HEAD_H

#include "rbitnet_cuda_qwen4_hyper.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fused output HyperConnection and vocabulary projection. Weights and norms
 * are resident. The host supplies exactly one output destination. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_head(const RbitnetQwen4HyperDescriptor *hyper,
    const RbitnetLlamaMatrix *matrix, const float *residual, float *logits, unsigned *token);

/* Run the head on the final device residual on the same stream as the stack.
 * Status 3 permits a retry through the regular stack before any state changes. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_layer_stack_head(const RbitnetQwen4StackLayer *layers,
    unsigned count, unsigned position, const RbitnetQwen4HyperDescriptor *hyper,
    const RbitnetLlamaMatrix *matrix, const float *residual, float *logits, unsigned *token);

#ifdef __cplusplus
}
#endif
#endif
