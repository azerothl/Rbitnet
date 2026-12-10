// SPDX-License-Identifier: MIT
// Synthetic input only. No model files, network access or child processes.
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "fused_kernel.cuh"

#define CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(1); \
    } \
} while (false)

constexpr unsigned rows = 14336;
constexpr unsigned cols = 4096;
constexpr unsigned tokens = 256;
constexpr unsigned groups = cols / 32;
constexpr unsigned banks = 4;
constexpr size_t row_bytes = cols / 256 * 144;
constexpr size_t weight_bytes = rows * row_bytes;
constexpr size_t output_count = size_t(tokens) * rows;
using Activation = Q8ActivationGroup;

uint32_t next_word(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void fill_weights(std::vector<uint8_t> &weights, uint32_t &state) {
    for (size_t block = 0; block < weights.size(); block += 144) {
        weights[block] = 0;
        weights[block + 1] = 0x1c;
        weights[block + 2] = 0;
        weights[block + 3] = 0x18;
        for (size_t i = block + 4; i < block + 144; ++i) {
            weights[i] = static_cast<uint8_t>(next_word(state));
        }
    }
}

void fill_activations(std::vector<Activation> &activations, uint32_t &state) {
    for (auto &entry : activations) {
        entry.sum = 0;
        entry.scale = static_cast<float>((next_word(state) & 31) + 1) * 0.0001f;
        for (auto &word : entry.words) {
            word = next_word(state);
            for (unsigned byte = 0; byte < 4; ++byte) {
                entry.sum += static_cast<int8_t>(word >> (8 * byte));
            }
        }
    }
}

template<typename Staged>
float run(const uint8_t *weights, const Activation *activations, float *output,
    unsigned bank, cudaEvent_t start, cudaEvent_t end) {
    const auto *gate = weights + 2 * bank * weight_bytes;
    const auto *up = gate + weight_bytes;
    const dim3 grid(rows / 64, tokens / 64);
    CHECK(cudaEventRecord(start));
    llama_q4k_mmq_gate_up_silu<64, false, Staged><<<grid, 128>>>(
        gate, row_bytes, up, row_bytes, activations, groups, rows, tokens, output);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    return ms;
}

int main() {
    uint32_t state = 0x6d2b79f5u;
    std::vector<uint8_t> host_weights(2 * banks * weight_bytes);
    std::vector<Activation> host_activations(2 * tokens * groups);
    std::vector<float> control(output_count), padded(output_count);
    fill_weights(host_weights, state);
    fill_activations(host_activations, state);
    uint8_t *weights = nullptr;
    Activation *activations = nullptr;
    float *output = nullptr;
    CHECK(cudaMalloc(&weights, host_weights.size()));
    const auto activation_bytes = host_activations.size() * sizeof(Activation);
    CHECK(cudaMalloc(&activations, activation_bytes));
    CHECK(cudaMalloc(&output, output_count * sizeof(float)));
    CHECK(cudaMemcpy(weights, host_weights.data(), host_weights.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(activations, host_activations.data(), activation_bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (unsigned bank = 0; bank < banks; ++bank) {
        run<Activation>(weights, activations, output, bank, start, end);
        CHECK(cudaMemcpy(control.data(), output, output_count * sizeof(float), cudaMemcpyDeviceToHost));
        run<Q4KMMQPaddedActivationGroup>(weights, activations, output, bank, start, end);
        CHECK(cudaMemcpy(padded.data(), output, output_count * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(control.data(), padded.data(), output_count * sizeof(float))) {
            std::fprintf(stderr, "Output mismatch on weight bank %u\n", bank);
            return 2;
        }
    }
    std::puts("bank,repetition,mode,gpu_ms");
    for (unsigned repetition = 0; repetition < 8; ++repetition) {
        for (unsigned step = 0; step < 2; ++step) {
            const bool use_padded = (repetition + step) % 2 == 1;
            for (unsigned bank = 0; bank < banks; ++bank) {
                const float ms = use_padded
                    ? run<Q4KMMQPaddedActivationGroup>(weights, activations, output, bank, start, end)
                    : run<Activation>(weights, activations, output, bank, start, end);
                std::printf("%u,%u,%s,%.6f\n", bank, repetition, use_padded ? "padded" : "control", ms);
            }
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(output));
    CHECK(cudaFree(activations));
    CHECK(cudaFree(weights));
}
