// SPDX-License-Identifier: MIT
// Build as a single CUDA translation unit, like qwen4_dense_mma.cu.
#include "../src/quant_matvec.cu"
#undef cudaFree
#include <cstdio>

template<unsigned N>
__device__ void check_reduction(unsigned *errors, unsigned lane, unsigned seed) {
    float x[N], ref[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        seed = 1664525u * seed + 1013904223u;
        ref[i] = x[i] = float(int(seed)) / (1 + (seed >> 24));
    }
    const float result = qwen4_tile_sum<N>(x);
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i)
            ref[i] += __shfl_down_sync(0xffffffffu, ref[i], step);
    }
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const float expected = __shfl_sync(0xffffffffu, ref[i], 0);
        if (lane == i * (32 / N) && __float_as_uint(result) != __float_as_uint(expected))
            atomicAdd(errors, 1u);
    }
}

template<unsigned Type>
__device__ void check_iq(const RbitnetIqCodebooks &tables, const uint8_t *data,
    unsigned lane, unsigned *errors) {
    const auto a = iq_coefficients<Type>(tables, data, lane / 4, lane % 4);
    const auto b = iq_coefficients<Type, true>(tables, data, lane / 4, lane % 4);
    if (a.grid != b.grid || a.signs != b.signs || a.scale != b.scale)
        atomicAdd(errors, 1u);
}

__global__ void check_layout(const RbitnetIqCodebooks *tables, const uint8_t *data, unsigned *errors) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, lane = i % 32;
    const unsigned signs = i % 256;
    unsigned grid = 0, expected = 0;
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned m = ((i / 256) + 37 * j) % 128;
        grid |= m << (8 * j);
        expected |= ((signs & (1u << j) ? -m : m) & 255) << (8 * j);
    }
    if (unsigned(qwen4_signed_grid(grid, signs)) != expected) atomicAdd(errors, 1u);
    check_reduction<2>(errors, lane, i);
    check_reduction<4>(errors, lane, i);
    check_reduction<8>(errors, lane, i);
    const auto *p = data + (i / 32) * 98;
    check_iq<16>(*tables, p, lane, errors);
    check_iq<17>(*tables, p, lane, errors);
    check_iq<18>(*tables, p, lane, errors);
    check_iq<22>(*tables, p, lane, errors);
}

int main() {
    unsigned *errors;
    RbitnetIqCodebooks *tables;
    uint8_t *data;
    if (cudaMallocManaged(&errors, sizeof(unsigned)) != cudaSuccess
        || cudaMallocManaged(&tables, sizeof(*tables)) != cudaSuccess
        || cudaMallocManaged(&data, 1024 * 98) != cudaSuccess) return 2;
    *errors = 0;
    unsigned seed = 77;
    auto random_byte = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return uint8_t(seed >> 24);
    };
    for (unsigned i = 0; i < sizeof(*tables); ++i)
        reinterpret_cast<uint8_t *>(tables)[i] = random_byte();
    for (unsigned i = 0; i < 1024 * 98; ++i) data[i] = random_byte();
    for (unsigned i = 0; i < 1024; ++i) data[i * 98 + 1] = 0x38;
    check_layout<<<256, 128>>>(tables, data, errors);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    const unsigned failed = *errors;
    std::printf("IQ decoding, signs and reduction errors: %u\n", failed);
    cudaFree(data);
    cudaFree(tables);
    cudaFree(errors);
    return failed != 0;
}
