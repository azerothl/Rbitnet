// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_IQ_H
#define RBITNET_CUDA_IQ_H

#include "rbitnet_cuda_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Upload these codebooks from the runtime's canonical GGML tables once per device.
typedef struct {
    uint64_t iq2_xxs[256];
    uint64_t iq2_xs[512];
    uint64_t iq2_s[1024];
    uint32_t iq3_xxs[256];
    uint8_t signs[128];
} RbitnetIqCodebooks;

// Prepare a Qwen4 MMA dictionary in caller-owned, aligned device storage
// (240 KiB). Call with null storage to unbind after completion and before
// releasing either buffer. Existing codebooks and GGUF bytes stay unchanged.
RBITNET_CUDA_API int rbitnet_cuda_qwen4_pack_iq_v1(
    const RbitnetIqCodebooks *tables, void *storage, size_t bytes);

// All buffers are device pointers. The call enqueues on stream without synchronizing.
// Packed weights have shape [experts, rows, columns], with contiguous GGML rows.
// Activations are 16-byte aligned, shared when input_stride is zero, and per-slot when it is columns.
// Output has shape [slots, rows]. An index outside the expert bank yields a zero slot.
// For a single matrix, use one expert, one slot and a null expert_indices.
RBITNET_CUDA_API int rbitnet_cuda_iquant_grouped_gemv(
    unsigned type, const RbitnetIqCodebooks *tables, const void *weights,
    size_t row_bytes, unsigned columns, unsigned rows, unsigned experts,
    const unsigned *expert_indices, unsigned slots, const float *input,
    unsigned input_stride, float *output, void *stream);

// Gate/up/down descriptors are host-side. Weights, codebooks, activations,
// route IDs/weights and scratch are device pointers kept alive by the caller.
// Gate and up scratch hold ffn*used floats each, down scratch embd*used, and
// output embd. Output can reuse the input once gate/up is complete. The call
// enqueues the full routed FFN without synchronizing.
RBITNET_CUDA_API int rbitnet_cuda_iquant_grouped_moe(
    const RbitnetMoeConfig *config, const RbitnetLlamaMatrix matrices[3],
    const RbitnetIqCodebooks *tables, const unsigned *expert_indices,
    const float *probabilities, const float *input, float *gate, float *up,
    float *down, float *output, void *stream);

#ifdef __cplusplus
}
#endif

#endif
