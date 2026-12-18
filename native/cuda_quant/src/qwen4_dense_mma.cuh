// SPDX-License-Identifier: MIT
// Included inside ordered_gemm.cuh's anonymous namespace. The active stack
// owns all scratch and synchronizes its stream before releasing it.
enum class Qwen4DenseMode { Off, K, All, Refine };

Qwen4DenseMode qwen4_dense_mode() {
    static const auto mode = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_DENSE_MMA");
        if (v && !std::strcmp(v, "k")) return Qwen4DenseMode::K;
        if (v && !std::strcmp(v, "1")) return Qwen4DenseMode::All;
        if (v && !std::strcmp(v, "2")) return Qwen4DenseMode::Refine;
        return Qwen4DenseMode::Off;
    }();
    return qwen4_auto_mma ? Qwen4DenseMode::All : mode;
}

constexpr unsigned qwen4_mma_tile = 16;
constexpr unsigned qwen4_dense_cols = 8192, qwen4_dense_rows = 12288;
unsigned qwen4_padded_tokens(unsigned n) {
    return (n + qwen4_mma_tile - 1) / qwen4_mma_tile * qwen4_mma_tile;
}

thread_local float *qwen4_dense_storage = nullptr;
struct Qwen4DenseScope {
    float *previous = qwen4_dense_storage;
    explicit Qwen4DenseScope(float *base) { qwen4_dense_storage = base; }
    ~Qwen4DenseScope() { qwen4_dense_storage = previous; }
};

size_t qwen4_dense_cells(unsigned tokens) {
    if (tokens < 16 || qwen4_dense_mode() == Qwen4DenseMode::Off || !tf32_prefill_supported())
        return 0;
    // Two Q8 passes take 2 * 40 bytes per 32 values in either layout.
    return size_t(qwen4_padded_tokens(tokens)) * (qwen4_dense_cols / 32 * 20 + qwen4_dense_rows);
}

template<unsigned Width, unsigned Passes, typename Group>
__global__ void qwen4_pack_dense(const float *input, Group *packed, unsigned groups,
    unsigned valid, unsigned padded) {
    constexpr unsigned count = 64 / Width;
    const unsigned g = blockIdx.x * (128 / Width) + threadIdx.x / Width;
    const unsigned token = blockIdx.y;
    const unsigned dst = (g / count * padded + token) * count + g % count;
    // Duplicate the last input only in the discarded part of the final tile.
    pack_probe_group<Width, Passes>(input, packed, groups * padded,
        min(token, valid - 1) * groups + g, threadIdx.x % Width, dst);
}

template<unsigned Passes>
__global__ void qwen4_q80_mma(const uint8_t *weights, size_t stride,
    const Q8ActivationGroup *packed, unsigned groups, unsigned rows, unsigned tokens, float *out) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x % 32, sub = lane % 4;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16 + lane / 4;
    const unsigned base = blockIdx.y * 16;
    float sums[2][4]{};
    #pragma unroll 4
    for (unsigned g = 0; g < groups; ++g) {
        const auto *a = weights + min(row, rows - 1) * stride + g * 34;
        const auto *b = weights + min(row + 8, rows - 1) * stride + g * 34;
        // The 34-byte GGUF stride allows only two-byte alignment.
        const auto *x = a + 2 + sub * 4, *y = b + 2 + sub * 4;
        Q4KMMQFragment w{load_q6k_probe_word(x), load_q6k_probe_word(y),
            load_q6k_probe_word(x + 16), load_q6k_probe_word(y + 16),
            fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(a)),
            fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(b)), 0.f, 0.f};
        #pragma unroll
        for (unsigned t = 0; t < 2; ++t) {
            #pragma unroll
            for (unsigned p = 0; p < Passes; ++p) {
                const auto *v = packed + (p * groups + (g & ~1u)) * tokens
                    + (base + t * 8) * 2 + g % 2;
                const auto &q = v[(lane / 4) * 2];
                q4k_mmq_accumulate(w, q.words[sub], q.words[sub + 4], v, sub, sums[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned token = base + (i / 2) * 8 + sub * 2 + i % 2;
        if (row < rows) out[token * rows + row] = sums[i / 2][i % 2];
        if (row + 8 < rows) out[token * rows + row + 8] = sums[i / 2][2 + i % 2];
    }
#endif
}

template<unsigned Passes>
void launch_qwen4_dense_mma(QuantKind kind, const uint8_t *weights, size_t stride,
    const float *input, unsigned cols, unsigned rows, unsigned tokens, float *out, cudaStream_t stream) {
    const unsigned n = qwen4_padded_tokens(tokens);
    const dim3 pack(cols / 128, n), grid((rows + 63) / 64, n / qwen4_mma_tile);
    float *dest = n == tokens ? out : qwen4_dense_storage + n * (qwen4_dense_cols / 32 * 20);
    // Amortize each decoded K block across 64 inputs when enough row
    // tiles remain to occupy the GPU. Keep the existing padding contract.
    const bool wide = Passes == 1 && n >= 256 && n % 64 == 0 && rows >= 1024;
    const bool medium = Passes == 1 && n >= 128 && n % 32 == 0;
    if (kind == QuantKind::Q6_K) {
        auto *q = reinterpret_cast<Q6Q8ActivationGroup *>(qwen4_dense_storage);
        qwen4_pack_dense<16, Passes><<<pack, 128, 0, stream>>>(input, q, cols / 16, tokens, n);
        if (wide)
            llama_q6k_mmq_fp32<64, Passes, 1, true><<<dim3(grid.x, n / 64), 128, 0, stream>>>(
                weights, stride, q, cols / 16, rows, n, dest);
        else if (medium)
            llama_q6k_mmq_fp32<32, Passes, 1><<<dim3(grid.x, n / 32), 128, 0, stream>>>(
                weights, stride, q, cols / 16, rows, n, dest);
        else
            llama_q6k_mmq_fp32<16, Passes, 1><<<grid, 128, 0, stream>>>(
                weights, stride, q, cols / 16, rows, n, dest);
    } else {
        auto *q = reinterpret_cast<Q8ActivationGroup *>(qwen4_dense_storage);
        qwen4_pack_dense<32, Passes><<<pack, 128, 0, stream>>>(input, q, cols / 32, tokens, n);
        if (kind == QuantKind::Q4_K) {
            if (wide)
                llama_q4k_mmq_fp32<64, Passes, 1, true><<<dim3(grid.x, n / 64), 128, 0, stream>>>(
                    weights, stride, q, cols / 32, rows, n, dest);
            else if (medium)
                llama_q4k_mmq_fp32<32, Passes><<<dim3(grid.x, n / 32), 128, 0, stream>>>(
                    weights, stride, q, cols / 32, rows, n, dest);
            else
                llama_q4k_mmq_fp32<16, Passes><<<grid, 128, 0, stream>>>(
                    weights, stride, q, cols / 32, rows, n, dest);
        } else {
            // Narrow hyperconnection matrices have very few row tiles.
            const unsigned warps = rows <= 512 ? 1 : 4;
            const dim3 blocks((rows + warps * 16 - 1) / (warps * 16), grid.y);
            qwen4_q80_mma<Passes><<<blocks, warps * 32, 0, stream>>>(
                weights, stride, q, cols / 32, rows, n, dest);
        }
    }
    if (dest != out)
        cudaMemcpyAsync(out, dest, size_t(tokens) * rows * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}
