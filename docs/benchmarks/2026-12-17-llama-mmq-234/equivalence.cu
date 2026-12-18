// SPDX-License-Identifier: MIT
// Compare the reference quant_matvec.cu against the optimized MMQ headers.
// Include the reference src and include directories and the optimized native/cuda_quant directory.
// Synthetic fixtures, no timing. Compile for sm_89 without --use_fast_math.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "quant_matvec.cu"

namespace optimized {
#include "src/llama_q4k_q8_probe.cuh"
#include "src/llama_q4k_mmq.cuh"
#include "src/llama_q6k_q8_probe.cuh"
}
#undef cudaMalloc
#undef cudaFree

namespace checks {

#define REQUIRE_CUDA(call) do { \
    const cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "line %d, %s: %s\n", __LINE__, #call, cudaGetErrorString(err_)); \
        std::exit(1); \
    } \
} while (false)

static_assert(q4k_down_splits == 4 && q6k_probe_split_count == 4 &&
              optimized::q6k_probe_split_count == 4);
static_assert(sizeof(Q6Q8ActivationGroup) == sizeof(optimized::Q6Q8ActivationGroup) &&
              offsetof(Q6Q8ActivationGroup, scale) == offsetof(optimized::Q6Q8ActivationGroup, scale));

template<class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) {
        REQUIRE_CUDA(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
    }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device() { REQUIRE_CUDA(cudaFree(p)); }
};

uint32_t random_word() {
    static uint32_t s = 0x321a246fu;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

struct Weights {
    size_t stride;
    Device<uint8_t> bytes;
    RbitnetLlamaMatrix matrix;

    // Odd strides here refer to the number of 32- or 16-bit words.
    // The logical block size remains 144 (Q4_K) or 210 (Q6_K) bytes.
    Weights(unsigned rows, unsigned cols, bool q6, unsigned pad, unsigned base)
        : stride(size_t(cols / 256) * (q6 ? 210 : 144) + pad),
          bytes(base + rows * stride),
          matrix{bytes.p + base, stride, q6 ? 14u : 12u, cols, rows} {
        std::vector<uint8_t> host(base + rows * stride, 0xA5);
        const unsigned block = q6 ? 210 : 144;
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned i = 0; i < cols / 256; ++i) {
                auto *w = host.data() + base + row * stride + i * block;
                for (unsigned j = 0; j < block; j += 2) {
                    const uint32_t word = random_word();
                    w[j] = uint8_t(word);
                    w[j + 1] = uint8_t(word >> 8);
                }
                // Vary the full scale header and nibble payload. Restrict
                // the half superblock factors to finite, small magnitudes.
                if (q6) {
                    w[209] = uint8_t(0x04u | (random_word() & 0x83u));
                } else {
                    w[1] = uint8_t(0x08 + (random_word() & 3));
                    w[3] = uint8_t(0x14 + (random_word() & 3));
                }
            }
        }
        REQUIRE_CUDA(cudaMemcpy(bytes.p, host.data(), host.size(), cudaMemcpyHostToDevice));
    }
};

struct Input {
    Device<float> x;
    Input(unsigned cols, unsigned tokens) : x(size_t(cols) * tokens) {
        std::vector<float> h(size_t(cols) * tokens);
        // Entirely zero first token plus nontrivial residuals on both passes.
        for (size_t i = cols; i < h.size(); ++i)
            h[i] = float(int(random_word() & 0xffffff) - 0x800000) * (1.0f / 8388608.0f);
        REQUIRE_CUDA(cudaMemcpy(x.p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
};

size_t compared = 0;
unsigned comparisons = 0;

struct Pair {
    static constexpr unsigned guard = 32;
    size_t n;
    Device<float> a, b;
    explicit Pair(size_t count) : n(count), a(n + 2 * guard), b(n + 2 * guard) {
        // Poison each float with NaN, including guard bands.
        REQUIRE_CUDA(cudaMemset(a.p, 0xff, (n + 2 * guard) * sizeof(float)));
        REQUIRE_CUDA(cudaMemset(b.p, 0xff, (n + 2 * guard) * sizeof(float)));
    }
    float *ref() { return a.p + guard; }
    float *candidate() { return b.p + guard; }
    void verify(const char *label) {
        std::vector<uint32_t> x(n + 2 * guard), y(n + 2 * guard);
        REQUIRE_CUDA(cudaMemcpy(x.data(), a.p, x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        REQUIRE_CUDA(cudaMemcpy(y.data(), b.p, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool nonzero = false;
        for (size_t i = 0; i < x.size(); ++i) {
            const bool edge = i < guard || i >= n + guard;
            float v;
            std::memcpy(&v, &x[i], sizeof(v));
            if (x[i] != y[i] || (edge ? x[i] != 0xffffffffu : !std::isfinite(v))) {
                std::fprintf(stderr, "%s: %s index=%lld HEAD=%08x optimized=%08x\n",
                             label, edge ? "guard" : "output", static_cast<long long>(i) - guard,
                             unsigned(x[i]), unsigned(y[i]));
                std::exit(2);
            }
            if (!edge && v != 0.0f) nonzero = true;
        }
        if (!nonzero) { std::fprintf(stderr, "%s: all zero\n", label); std::exit(3); }
        compared += n;
        ++comparisons;
        std::printf("  %s: %zu finite FP32 values identical\n", label, n);
    }
};

template<unsigned tile>
void q4_projections(const Input &in, unsigned cols, unsigned rows, unsigned key,
                    unsigned ffn, unsigned tokens, bool padded) {
    const unsigned groups = tokens * (cols / 32);
    Device<Q8ActivationGroup> packed(size_t(groups) * 2);
    pack_q4k_probe_input<2><<<(groups + 3) / 4, 128>>>(in.x.p, packed.p, groups);
    REQUIRE_CUDA(cudaGetLastError());
    Device<optimized::Q8ActivationGroup> transposed(size_t(groups) * 2);
    optimized::launch_pack_mmq<32, 2>(in.x.p, transposed.p, cols, tokens, nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    for (unsigned width : {rows, key}) {
        Weights w(width, cols, false, padded ? 4 : 0, padded ? 4 : 0);
        Pair y(size_t(width) * tokens);
        launch_llama_q4k_mmq(w.matrix, packed.p, tokens, tile, y.ref(), nullptr);
        REQUIRE_CUDA(cudaGetLastError());
        optimized::launch_llama_q4k_mmq(w.matrix, transposed.p, tokens, tile, y.candidate(), nullptr);
        REQUIRE_CUDA(cudaGetLastError());
        y.verify(width == key ? "Q4 K" : "Q4 Q/O");
    }
    Weights gate(ffn, cols, false, padded ? 4 : 0, padded ? 4 : 0);
    Weights up(ffn, cols, false, padded ? 12 : 0, padded ? 12 : 0);
    Pair y(size_t(ffn) * tokens);
    launch_llama_q4k_mmq_gate_up<tile>(gate.matrix, up.matrix, packed.p, tokens, y.ref(), nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    optimized::launch_llama_q4k_mmq_gate_up<tile>(gate.matrix, up.matrix, transposed.p, tokens, y.candidate(), nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    y.verify("Q4 fused gate/up/SiLU");
}

template<unsigned tile>
void q4_down(const Input &in, unsigned cols, unsigned rows, unsigned tokens, bool padded) {
    const unsigned groups = tokens * (cols / 32), values = rows * tokens;
    Device<Q8ActivationGroup> packed(size_t(groups) * 3);
    pack_q4k_probe_input<3><<<(groups + 3) / 4, 128>>>(in.x.p, packed.p, groups);
    REQUIRE_CUDA(cudaGetLastError());
    Device<optimized::Q8ActivationGroup> transposed(size_t(groups) * 3);
    optimized::launch_pack_mmq<32, 3>(in.x.p, transposed.p, cols, tokens, nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    Weights w(rows, cols, false, padded ? 4 : 0, padded ? 4 : 0);
    Pair parts(size_t(4) * values), reduced(values);
    launch_llama_q4k_mmq_down(w.matrix, packed.p, tokens, tile, parts.ref(), nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    optimized::launch_llama_q4k_mmq_down(w.matrix, transposed.p, tokens, tile, parts.candidate(), nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    parts.verify("Q4 down, 4 partials");
    reduce_q4k_down_partials<<<(values + 255) / 256, 256>>>(parts.ref(), values, reduced.ref());
    REQUIRE_CUDA(cudaGetLastError());
    optimized::reduce_q4k_down_partials<<<(values + 255) / 256, 256>>>(parts.candidate(), values, reduced.candidate());
    REQUIRE_CUDA(cudaGetLastError());
    reduced.verify("Q4 down, reduced");
}

template<unsigned tile>
void q6_down(const Input &in, unsigned cols, unsigned rows, unsigned tokens, bool padded) {
    const unsigned groups = tokens * (cols / 16), values = rows * tokens;
    Device<Q6Q8ActivationGroup> packed(size_t(groups) * 2);
    Device<optimized::Q6Q8ActivationGroup> transposed(size_t(groups) * 2);
    pack_q6k_probe_input<<<(groups + 7) / 8, 128>>>(in.x.p, packed.p, groups);
    REQUIRE_CUDA(cudaGetLastError());
    optimized::launch_pack_mmq<16, 2>(in.x.p, transposed.p, cols, tokens, nullptr);
    REQUIRE_CUDA(cudaGetLastError());
    Weights w(rows, cols, true, padded ? 2 : 0, padded ? 2 : 0);
    const auto *weights = static_cast<const uint8_t *>(w.matrix.weights);
    Pair parts(size_t(4) * values), reduced(values);
    const dim3 grid(rows / 64, tokens / tile, 4);
    llama_q6k_mmq_fp32<tile><<<grid, 128>>>(weights, w.stride, packed.p, cols / 16, rows, tokens, parts.ref());
    REQUIRE_CUDA(cudaGetLastError());
    optimized::llama_q6k_mmq_fp32<tile><<<grid, 128>>>(weights, w.stride, transposed.p, cols / 16, rows, tokens, parts.candidate());
    REQUIRE_CUDA(cudaGetLastError());
    parts.verify("Q6 down, 4 partials");
    reduce_q6k_probe_splits<<<(values + 255) / 256, 256>>>(parts.ref(), values, reduced.ref());
    REQUIRE_CUDA(cudaGetLastError());
    optimized::reduce_q6k_probe_splits<<<(values + 255) / 256, 256>>>(parts.candidate(), values, reduced.candidate());
    REQUIRE_CUDA(cudaGetLastError());
    reduced.verify("Q6 down, reduced");
}

template<unsigned tile>
void run(unsigned dim, unsigned key, unsigned ffn, unsigned tokens, bool padded) {
    std::printf("tile=%u dim=%u key=%u ffn=%u tokens=%u padded=%d\n",
                tile, dim, key, ffn, tokens, int(padded));
    std::fflush(stdout);
    Input embedded(dim, tokens), hidden(ffn, tokens);
    q4_projections<tile>(embedded, dim, dim, key, ffn, tokens, padded);
    q4_down<tile>(hidden, ffn, dim, tokens, padded);
    q6_down<tile>(hidden, ffn, dim, tokens, padded);
}

template<unsigned tile>
void suite() {
    run<tile>(768, 128, 2048, 64, true);
    run<tile>(2048, 512, 8192, 128, false);
    run<tile>(4096, 1024, 14336, 256, false);
    run<tile>(2048, 512, 8192, 256, true);
    run<tile>(4096, 1024, 14336, 128, true);
    // Q6_K supports unequal division of nine superblocks amongst four splits.
    Input odd(2304, 128);
    std::printf("tile=%u Q6 uneven splits cols=2304 rows=192 tokens=128 padded=1\n", tile);
    q6_down<tile>(odd, 2304, 192, 128, true);
}

} // namespace checks

int main() {
    cudaDeviceProp gpu{};
    REQUIRE_CUDA(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major < 8) { std::fprintf(stderr, "MMQ requires SM80 or later\n"); return 4; }
    REQUIRE_CUDA(cudaSetDevice(0));
    std::printf("MMQ equivalence, 6215f81 vs optimized, GPU %s\n", gpu.name);
    checks::suite<32>();
    checks::suite<64>();
    REQUIRE_CUDA(cudaDeviceSynchronize());
    std::printf("PASS: %u checks, %zu finite FP32 values bit-identical\n",
                checks::comparisons, checks::compared);
}
