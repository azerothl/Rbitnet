// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_BF16_H
#define RBITNET_CUDA_BF16_H

#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// The matrix contains device-resident GGML BF16 rows. Input, accumulation
// and returned output use F32. The input and output buffers are host-side.
RBITNET_CUDA_API int rbitnet_cuda_bf16_matvec_device(
    const void *weights, size_t row_bytes, const float *input, size_t columns,
    size_t rows, float *output);

#ifdef __cplusplus
}
#endif

#endif
