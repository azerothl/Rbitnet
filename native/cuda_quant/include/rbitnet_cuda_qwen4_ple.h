// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_PLE_H
#define RBITNET_CUDA_QWEN4_PLE_H
#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* BF16 key/value matrices, token-major F32 input, followed by two output groups
 * (all token keys, all token values). Return 3 to request the scalar fallback. */
RBITNET_CUDA_API int rbitnet_cuda_qwen4_ple_project_chunk(
    const RbitnetLlamaMatrix matrices[2], const float *input, unsigned tokens, float *output);

#ifdef __cplusplus
}
#endif
#endif
