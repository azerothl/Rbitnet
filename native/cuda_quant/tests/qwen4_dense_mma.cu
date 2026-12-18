// SPDX-License-Identifier: MIT
// Standalone test, build as a single CUDA translation unit on SM80+.
#include "../src/quant_matvec.cu"
// Managed allocations below bypass the production device ledger.
#undef cudaFree
#include <cstdio>

static void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(2);
    }
}

template<typename T>
static T *managed(size_t count) {
    T *p = nullptr;
    check_cuda(cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

// Exactly representable Q8 inputs and small integer weights make both
// reductions exact. Include zero groups, a partial token tile, and 260 rows.
static bool check_dense(QuantKind kind, unsigned tokens, unsigned passes) {
    constexpr unsigned cols = 512;
    const unsigned rows = kind == QuantKind::Q8_0 ? 260 : 64;
    const unsigned bytes = kind == QuantKind::Q8_0 ? 34 : kind == QuantKind::Q4_K ? 144 : 210;
    const unsigned stride = bytes * (kind == QuantKind::Q8_0 ? cols / 32 : cols / 256);
    const unsigned values = tokens * rows;
    auto *weights = managed<uint8_t>(stride * rows);
    auto *x = managed<float>(cols * tokens);
    auto *out = managed<float>(values + 1);
    auto *ref = managed<float>(values);
    auto *scratch = managed<float>(qwen4_padded_tokens(tokens) * (8192 / 32 * 20 + 12288));
    Qwen4DenseScope scope(scratch);
    unsigned seed = 42;
    for (unsigned i = 0; i < stride * rows; ++i) {
        seed = 1664525u * seed + 1013904223u;
        weights[i] = uint8_t(seed >> 24);
    }
    for (unsigned i = 0; i < stride * rows; i += bytes) {
        auto *b = weights + i;
        if (kind == QuantKind::Q6_K) {
            for (unsigned j = 192; j < 208; ++j) b[j] = uint8_t(int(b[j] % 7) - 3);
            b += 208;
        }
        b[0] = 0;
        b[1] = 0x3c; // fp16 1.0
        if (kind == QuantKind::Q4_K) {
            b[2] = 0;
            b[3] = 0x3c;
            for (unsigned j = 4; j < 16; ++j) b[j] &= 7;
        }
    }
    for (unsigned i = 0; i < cols * tokens; ++i)
        x[i] = (i / 32) % 7 == 0 ? 0.f : i % 16 == 0 ? 127.f : float(int(i * 31 % 251) - 125);
    out[values] = 1234567.f;
    if (passes == 1)
        launch_qwen4_dense_mma<1>(kind, weights, stride, x, cols, rows, tokens, out, nullptr);
    else
        launch_qwen4_dense_mma<2>(kind, weights, stride, x, cols, rows, tokens, out, nullptr);
    for (unsigned t = 0; t < tokens; ++t)
        launch_quant_kernel(kind, weights, stride, x + t * cols, cols, rows, rows, ref + t * rows);
    check_cuda(cudaDeviceSynchronize());
    bool ok = out[values] == 1234567.f;
    for (unsigned i = 0; i < values; ++i) {
        if (out[i] != ref[i]) {
            std::fprintf(stderr, "kind=%u tokens=%u passes=%u i=%u got=%g expected=%g\n",
                unsigned(kind), tokens, passes, i, out[i], ref[i]);
            ok = false;
            break;
        }
    }
    for (auto *p : {x, out, ref, scratch}) check_cuda(cudaFree(p));
    check_cuda(cudaFree(weights));
    return ok;
}

int main() {
    if (!tf32_prefill_supported()) return 77;
    for (auto kind : {QuantKind::Q4_K, QuantKind::Q6_K, QuantKind::Q8_0})
        for (unsigned tokens : {16u, 17u, 127u, 128u})
            for (unsigned passes : {1u, 2u})
                if (!check_dense(kind, tokens, passes)) return 1;
    std::puts("24 dense MMA checks passed");
    return 0;
}
