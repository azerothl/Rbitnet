// SPDX-License-Identifier: MIT
#ifndef RBITNET_CUDA_QWEN4_JOINT_FFN_H
#define RBITNET_CUDA_QWEN4_JOINT_FFN_H

#include "rbitnet_cuda_iq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned width, routed_hidden, shared_hidden, experts, selected;
    float expert_scale;
} RbitnetQwen4JointFfnConfig;

typedef struct {
    RbitnetQwen4JointFfnConfig config;
    RbitnetLlamaMatrix matrices[8];
    const RbitnetIqCodebooks *codebooks;
    const float *router_bias;
    void *workspace;
    size_t workspace_bytes;
} RbitnetQwen4FfnDescriptor;
// Zero means the shape is unsupported.
RBITNET_CUDA_API size_t rbitnet_cuda_qwen4_joint_ffn_workspace_bytes(
    const RbitnetQwen4JointFfnConfig *config);

// Descriptors are routed router, shared router, routed gate/up/down, and
// shared gate/up/down. The config and descriptors are host-side. All matrix
// weights, optional F32 router bias, codebooks, activation, workspace, and
// output are device-side. Workspace and input require 16-byte alignment.
// Output may alias input. This call enqueues work on stream without waiting.
RBITNET_CUDA_API int rbitnet_cuda_qwen4_joint_ffn(
    const RbitnetQwen4JointFfnConfig *config, const RbitnetLlamaMatrix matrices[8],
    const RbitnetIqCodebooks *codebooks, const float *router_bias, const float *input,
    void *workspace, size_t workspace_bytes, float *output, void *stream);

// Begin a synchronous resident prompt on this thread. Returns the recommended
// MMA chunk size or zero for legacy settings. Call with zero at prompt end.
RBITNET_CUDA_API unsigned rbitnet_cuda_qwen4_auto_prefill(unsigned begin);

// Maximum chunk size supported by this library's Qwen4 prefill kernels.
RBITNET_CUDA_API unsigned rbitnet_cuda_qwen4_prefill_chunk_capacity(void);

// Runs 2 to 32 token-major activation vectors on one stream and waits for output.
// A return value of 3 means the optional chunk was refused before submission.
RBITNET_CUDA_API int rbitnet_cuda_qwen4_joint_ffn_chunk(
    const RbitnetQwen4FfnDescriptor *descriptor, const float *inputs,
    unsigned tokens, float *outputs);

#ifdef __cplusplus
}
#endif

#endif
