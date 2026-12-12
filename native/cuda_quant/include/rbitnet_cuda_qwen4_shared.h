// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_SHARED_H
#define RBITNET_CUDA_QWEN4_SHARED_H

#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Gate/up/down descriptors and activations are host-side. Weights are
// device-resident. Returns 1 for invalid or unsupported descriptors.
RBITNET_CUDA_API int rbitnet_cuda_qwen4_shared_ffn(
    const RbitnetLlamaMatrix matrices[3], const float *input, float *output);

#ifdef __cplusplus
}
#endif

#endif
