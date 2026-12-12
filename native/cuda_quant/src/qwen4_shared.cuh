// SPDX-License-Identifier: MIT
#include "rbitnet_cuda_qwen4_shared.h"

namespace {
__global__ void qwen4_shared_gate_up_q8(
    const uint8_t *gate, const uint8_t *up, size_t row_bytes, const float *input,
    unsigned width, unsigned hidden, float *activated) {
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= hidden) return;
    const float g = quant_row_dot<QuantKind::Q8_0>(gate + row * row_bytes, input, width);
    const float u = quant_row_dot<QuantKind::Q8_0>(up + row * row_bytes, input, width);
    if (threadIdx.x % 32 == 0) activated[row] = (g / (1.0f + expf(-g))) * u;
}
}

extern "C" int rbitnet_cuda_qwen4_shared_ffn(
    const RbitnetLlamaMatrix matrices[3], const float *input, float *output) {
    if (!matrices || !input || !output) return 1;
    const auto &gate = matrices[0];
    const auto &up = matrices[1];
    const auto &down = matrices[2];
    const unsigned width = gate.cols;
    const unsigned hidden = gate.rows;
    QuantKind gate_kind, up_kind, down_kind;
    if (!width || !hidden || !qwen_matrix_valid(gate, width, hidden)
        || !qwen_matrix_valid(up, width, hidden) || !qwen_matrix_valid(down, hidden, width)
        || !resident_kind(gate.type, gate_kind) || !resident_kind(up.type, up_kind)
        || !resident_kind(down.type, down_kind)) return 1;

    const bool fused = gate_kind == QuantKind::Q8_0 && up_kind == QuantKind::Q8_0;
    const size_t activation_bytes = size_t(width) * sizeof(float);
    const size_t scratch_bytes = (fused ? 1 : 2) * size_t(hidden) * sizeof(float);
    if (!ensure(activation_bytes, reinterpret_cast<void **>(&g_scratch.d_x), &g_scratch.cap_x)
        || !ensure(scratch_bytes, reinterpret_cast<void **>(&g_scratch.d_y), &g_scratch.cap_y)) return 2;

    NativeCallCompletion completion(nullptr);
    float *io = g_scratch.d_x;
    float *activated = g_scratch.d_y;
    if (cudaMemcpy(io, input, activation_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
    if (fused) {
        qwen4_shared_gate_up_q8<<<(size_t(hidden) + 7) / 8, 256>>>(
            static_cast<const uint8_t *>(gate.weights), static_cast<const uint8_t *>(up.weights),
            gate.row_bytes, io, width, hidden, activated);
    } else {
        float *up_output = activated + hidden;
        launch_quant_kernel(gate_kind, gate.weights, gate.row_bytes, io, width, hidden, hidden, activated);
        launch_quant_kernel(up_kind, up.weights, up.row_bytes, io, width, hidden, hidden, up_output);
        resident_silu<<<(size_t(hidden) + 255) / 256, 256>>>(activated, up_output, hidden);
    }
    if (cudaGetLastError() != cudaSuccess) return 4;
    // Gate and up have finished reading the input when down writes its output.
    launch_quant_kernel(down_kind, down.weights, down.row_bytes, activated, hidden, width, width, io);
    if (cudaGetLastError() != cudaSuccess) return 4;
    if (cudaMemcpy(output, io, activation_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
    completion.dismiss();
    return 0;
}
