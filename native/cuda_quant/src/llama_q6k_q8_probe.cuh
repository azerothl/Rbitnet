// SPDX-License-Identifier: MIT

struct Q6Q8ActivationGroup {
    uint32_t words[4];
    float scale;
};

__global__ void pack_q6k_probe_input(const float *input, Q6Q8ActivationGroup *quantized,
                                    unsigned groups) {
    const unsigned group = blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16;
    if (group < groups) pack_probe_group<16, 2>(input, quantized, groups, group, threadIdx.x % 16, group);
}

__device__ __forceinline__ uint32_t load_q6k_probe_word(const uint8_t *p) {
    return uint32_t(*reinterpret_cast<const uint16_t *>(p))
         | (uint32_t(*reinterpret_cast<const uint16_t *>(p + 2)) << 16);
}

__device__ __forceinline__ uint32_t unpack_q6k_probe_word(
    const uint8_t *block, unsigned low_offset, unsigned high_offset,
    unsigned low_shift, unsigned high_shift) {
    const auto low = (load_q6k_probe_word(block + low_offset) >> low_shift) & 0x0f0f0f0fu;
    const auto high = (load_q6k_probe_word(block + high_offset) >> high_shift) & 0x03030303u;
    return __vsub4(low | (high << 4), 0x20202020u);
}

constexpr unsigned q6k_probe_token_tiles = 2;
constexpr unsigned q6k_probe_tokens_per_warp = 8 * q6k_probe_token_tiles;
constexpr unsigned q6k_probe_split_count = 4;

template<bool split, unsigned token_tiles, unsigned shared_groups = 0>
__device__ __forceinline__ void q6k_q8_probe_gemm_impl(const uint8_t *weights, size_t row_bytes,
                                const Q6Q8ActivationGroup *activation, unsigned groups,
                                unsigned rows, unsigned tokens, float *output,
                                Q6Q8ActivationGroup *staged) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x % 32;
    const unsigned row_base = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (row_base >= rows) return;
    const unsigned group_lane = lane / 4;
    const unsigned sub_lane = lane % 4;
    const unsigned row0 = row_base + group_lane;
    const unsigned row1 = row0 + 8;
    const unsigned token_base = blockIdx.y * 8 * token_tiles;
    const uint8_t *rowp0 = weights + size_t(row0) * row_bytes;
    const uint8_t *rowp1 = weights + size_t(row1) * row_bytes;
    float total[token_tiles][4] = {};
    unsigned first = 0, end = groups / 16;
    if constexpr (split) {
        first = end * blockIdx.z / q6k_probe_split_count;
        end = end * (blockIdx.z + 1) / q6k_probe_split_count;
        output += size_t(blockIdx.z) * tokens * rows;
    }
    for (unsigned block = first; block < end; ++block) {
        const uint8_t *w0 = rowp0 + size_t(block) * 210;
        const uint8_t *w1 = rowp1 + size_t(block) * 210;
        const float d0 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(w0 + 208));
        const float d1 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(w1 + 208));
        #pragma unroll 2
        for (unsigned g = 0; g < 16; ++g) {
            const Q6Q8ActivationGroup *tile_activations = nullptr;
            if constexpr (shared_groups > 0) {
                static_assert(split && token_tiles == 4 && 16 % shared_groups == 0);
                tile_activations = prefill_q8_shared_groups<2, shared_groups>(
                    staged, activation, block * 16 + g, first * 16, end * 16,
                    token_base, groups, tokens);
            }
            const unsigned half = g / 8;
            const unsigned quarter = (g % 8) / 2;
            const unsigned k = (g % 2) * 16 + sub_lane * 4;
            const unsigned low = half * 64 + (quarter % 2) * 32 + k;
            const unsigned high = 128 + half * 32 + k;
            const auto a0 = unpack_q6k_probe_word(w0, low, high, quarter / 2 * 4, quarter * 2);
            const auto a1 = unpack_q6k_probe_word(w1, low, high, quarter / 2 * 4, quarter * 2);
            const float s0 = d0 * float(int8_t(w0[192 + g]));
            const float s1 = d1 * float(int8_t(w1[192 + g]));
            #pragma unroll
            for (unsigned tile = 0; tile < token_tiles; ++tile) {
                const unsigned activation_token = token_base + tile * 8 + group_lane;
                #pragma unroll
                for (unsigned pass = 0; pass < 2; ++pass) {
                    uint32_t b = 0;
                    float scale = 0;
                    if (activation_token < tokens) {
                        const Q6Q8ActivationGroup *x;
                        if constexpr (shared_groups > 0)
                            x = tile_activations + pass * 32 + tile * 8 + group_lane;
                        else
                            x = activation + (size_t(pass) * tokens + activation_token) * groups + block * 16 + g;
                        b = x->words[sub_lane];
                        scale = x->scale;
                    }
                    int dot[4];
                    // Q6_K carries a different signed scale every 16 weights.
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
                        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                        : "r"(a0), "r"(a1), "r"(b));
                    #pragma unroll
                    for (unsigned t = 0; t < 2; ++t) {
                        const float x_scale = __shfl_sync(0xffffffffu, scale, (sub_lane * 2 + t) * 4);
                        total[tile][t] = fmaf(s0 * x_scale, float(dot[t]), total[tile][t]);
                        total[tile][t + 2] = fmaf(s1 * x_scale, float(dot[t + 2]), total[tile][t + 2]);
                    }
                }
            }
        }
    }
    for (unsigned tile = 0; tile < token_tiles; ++tile) {
        for (unsigned t = 0; t < 2; ++t) {
            const unsigned token = token_base + tile * 8 + sub_lane * 2 + t;
            if (token < tokens) {
                output[size_t(token) * rows + row0] = total[tile][t];
                output[size_t(token) * rows + row1] = total[tile][t + 2];
            }
        }
    }
#endif
}

template<bool split, unsigned token_tiles = q6k_probe_token_tiles>
__global__ void q6k_q8_probe_gemm(const uint8_t *weights, size_t row_bytes,
                                const Q6Q8ActivationGroup *activation, unsigned groups,
                                unsigned rows, unsigned tokens, float *output) {
    q6k_q8_probe_gemm_impl<split, token_tiles>(weights, row_bytes, activation, groups,
        rows, tokens, output, nullptr);
}

__global__ void q6k_q8_shared_probe_gemm(const uint8_t *weights, size_t row_bytes,
                                       const Q6Q8ActivationGroup *activation, unsigned groups,
                                       unsigned rows, unsigned tokens, float *output) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned shared_groups = 4;
    __shared__ Q6Q8ActivationGroup staged[2 * 2 * 32 * shared_groups];
    q6k_q8_probe_gemm_impl<true, 4, shared_groups>(weights, row_bytes, activation, groups,
        rows, tokens, output, staged);
#endif
}

// One lane owns four consecutive weights in a row. A 128-element half
// shares its low nibbles and high bits between two consecutive MMQ tiles.
struct Q6KMMQHalf {
    uint32_t low[4], high[2], scales[2];
    float d;
};

__device__ __forceinline__ Q6KMMQHalf q6k_mmq_half(
    const uint8_t *block, unsigned half, unsigned lane) {
    Q6KMMQHalf w;
    w.d = fp16_bits_to_f32(*reinterpret_cast<const uint16_t *>(block + 208));
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k)
        w.low[k] = load_q6k_probe_word(block + half * 64 + k * 16 + lane * 4);
    #pragma unroll
    for (unsigned k = 0; k < 2; ++k) {
        w.high[k] = load_q6k_probe_word(block + 128 + half * 32 + k * 16 + lane * 4);
        w.scales[k] = load_q6k_probe_word(block + 192 + half * 8 + k * 4);
    }
    return w;
}

__device__ __forceinline__ uint32_t q6k_mmq_codes(const Q6KMMQHalf &w, unsigned u, unsigned k) {
    const auto low = (w.low[k] >> (u * 4)) & 0x0f0f0f0fu;
    const auto high = (w.high[k % 2] >> (u * 4 + (k / 2) * 2)) & 0x03030303u;
    // Each byte is in [0,63]. Adding 96 cannot carry between bytes.
    return ((low | (high << 4)) + 0x60606060u) ^ 0x80808080u;
}

template<unsigned tile, unsigned passes = 2, unsigned splits = q6k_probe_split_count, bool Pipeline = false>
__global__ void llama_q6k_mmq_fp32(const uint8_t *weights, size_t row_bytes,
    const Q6Q8ActivationGroup *activation, unsigned groups, unsigned rows, unsigned tokens,
    float *output) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows_per_tile = 64, groups_per_tile = 4, groups_per_block = 16;
    __shared__ __align__(16) Q6Q8ActivationGroup stages[Pipeline ? 2 : 1][groups_per_tile * passes * tile];

    const unsigned row_base = blockIdx.x * rows_per_tile, token_base = blockIdx.y * tile;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, sub_lane = lane % 4;
    const unsigned row0 = warp * 16 + lane / 4, row1 = row0 + 8;
    const auto *w0 = weights + size_t(row_base + row0) * row_bytes;
    const auto *w1 = weights + size_t(row_base + row1) * row_bytes;
    const unsigned blocks = groups / groups_per_block;
    const unsigned first = blocks * blockIdx.z / splits;
    const unsigned end = blocks * (blockIdx.z + 1) / splits;
    output += size_t(blockIdx.z) * tokens * rows;
    float total[tile / 8][4] = {};

    auto stage = [&](unsigned group) {
        const unsigned slot = Pipeline ? (group / groups_per_tile) % 2 : 0;
        stage_mmq_activations<passes, groups_per_tile, tile>(
            stages[slot], activation, group, token_base, groups, tokens);
    };
    if constexpr (Pipeline) stage(first * groups_per_block);
    for (unsigned index = first * 2; index < end * 2; ++index) {
        const auto a = q6k_mmq_half(w0 + size_t(index / 2) * 210, index % 2, sub_lane);
        const auto b = q6k_mmq_half(w1 + size_t(index / 2) * 210, index % 2, sub_lane);
        #pragma unroll
        for (unsigned u = 0; u < 2; ++u) {
            const unsigned group = index * 8 + u * groups_per_tile;
            const auto *staged_activations = stages[Pipeline ? u : 0];
            if constexpr (!Pipeline) stage(group);
            __pipeline_wait_prior(0);
            __syncthreads();
            if constexpr (Pipeline) {
                if (group + groups_per_tile < end * groups_per_block) stage(group + groups_per_tile);
            }
            #pragma unroll
            for (unsigned k = 0; k < groups_per_tile; ++k) {
                const uint32_t a0 = q6k_mmq_codes(a, u, k);
                const uint32_t a1 = q6k_mmq_codes(b, u, k);
                const float s0 = a.d * float(int8_t(a.scales[u] >> (8 * k)));
                const float s1 = b.d * float(int8_t(b.scales[u] >> (8 * k)));
                #pragma unroll
                for (unsigned t = 0; t < tile / 8; ++t) {
                    #pragma unroll
                    for (unsigned pass = 0; pass < passes; ++pass) {
                        const auto *x = staged_activations + (pass * tile + t * 8) * groups_per_tile + k;
                        int dot[4];
                        asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
                            : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                            : "r"(a0), "r"(a1), "r"(x[(lane / 4) * groups_per_tile].words[sub_lane]));
                        #pragma unroll
                        for (unsigned i = 0; i < 2; ++i) {
                            const float scale = x[(sub_lane * 2 + i) * groups_per_tile].scale;
                            total[t][i] = fmaf(s0 * scale, float(dot[i]), total[t][i]);
                            total[t][i + 2] = fmaf(s1 * scale, float(dot[i + 2]), total[t][i + 2]);
                        }
                    }
                }
            }
            if constexpr (!Pipeline) __syncthreads();
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < tile / 8; ++t) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned token = token_base + t * 8 + sub_lane * 2 + i;
            float *destination = output + size_t(token) * rows + row_base;
            destination[row0] = total[t][i];
            destination[row1] = total[t][i + 2];
        }
    }
#endif
}

__global__ void reduce_q6k_probe_splits(const float *partials, unsigned values, float *output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    float sum = 0.0f;
    #pragma unroll
    for (unsigned split = 0; split < q6k_probe_split_count; ++split)
        sum += partials[size_t(split) * values + i];
    output[i] = sum;
}

struct Q6KQ8Probe {
    uint64_t down_layers = 0, value_layers = 0;
    bool down_tile32 = false, down_shared = false;
    unsigned down_mmq_tile = 0, down_mmq_calls = 0;
    unsigned repeats = 0, calls = 0;
    Q6Q8ActivationGroup *scratch = nullptr;
    size_t scratch_groups = 0;
    float *partials = nullptr;
    size_t partial_values = 0;
    float timings[3] = {};

    ~Q6KQ8Probe() { if (scratch) cudaFree(scratch); if (partials) cudaFree(partials); }

    static bool use_split(bool down, unsigned tokens) {
        // The small value matrix benefits from more blocks even at 64 tokens.
        // For down, use the four-way reduction once the block occupies eight token tiles.
        return !down || tokens > 7 * q6k_probe_tokens_per_warp;
    }

    bool prepare(unsigned cols, unsigned rows, unsigned tokens, bool down) {
        const size_t needed = size_t(cols / 16) * tokens * 2;
        MemoryCategoryScope category(MemoryScratch);
        if (scratch_groups < needed) {
            if (scratch && cudaFree(scratch) != cudaSuccess) return false;
            scratch = nullptr;
            scratch_groups = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&scratch), needed * sizeof(*scratch)) != cudaSuccess)
                return false;
            scratch_groups = needed;
        }
        if (!use_split(down, tokens)) return true;
        const size_t needed_partials = size_t(rows) * tokens * q6k_probe_split_count;
        if (partial_values < needed_partials) {
            if (partials && cudaFree(partials) != cudaSuccess) return false;
            partials = nullptr;
            partial_values = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&partials), needed_partials * sizeof(float)) != cudaSuccess)
                return false;
            partial_values = needed_partials;
        }
        return true;
    }

    bool run(const RbitnetLlamaMatrix &m, const float *input, float *output,
             unsigned tokens, cudaStream_t stream, bool tf32, bool down) {
        const unsigned groups = m.cols / 16;
        const unsigned input_groups = groups * tokens;
        const bool full_down = down && LlamaBlock::full_quantized_block(tokens) && m.rows % 64 == 0;
        const unsigned mmq_tile = full_down ? down_mmq_tile : 0;
        auto pack = [&] {
            if (mmq_tile && use_split(down, tokens))
                launch_pack_mmq<16, 2>(input, scratch, m.cols, tokens, stream);
            else
                pack_q6k_probe_input<<<(input_groups + 7) / 8, 128, 0, stream>>>(input, scratch, input_groups);
        };
        auto project = [&] {
            pack();
            const auto *weights = static_cast<const uint8_t *>(m.weights);
            const bool wide = full_down && down_tile32;
            const unsigned tile_tokens = mmq_tile ? mmq_tile : (wide ? 32 : q6k_probe_tokens_per_warp);
            dim3 grid((m.rows + 63) / 64, (tokens + tile_tokens - 1) / tile_tokens);
            if (use_split(down, tokens)) {
                grid.z = q6k_probe_split_count;
                if (mmq_tile == 64)
                    llama_q6k_mmq_fp32<64><<<grid, 128, 0, stream>>>(weights, m.row_bytes, scratch, groups, m.rows, tokens, partials);
                else if (mmq_tile == 32)
                    llama_q6k_mmq_fp32<32><<<grid, 128, 0, stream>>>(weights, m.row_bytes, scratch, groups, m.rows, tokens, partials);
                else if (wide && down_shared)
                    q6k_q8_shared_probe_gemm<<<grid, 128, 0, stream>>>(weights, m.row_bytes,
                        scratch, groups, m.rows, tokens, partials);
                else if (wide)
                    q6k_q8_probe_gemm<true, 4><<<grid, 128, 0, stream>>>(weights, m.row_bytes,
                        scratch, groups, m.rows, tokens, partials);
                else
                    q6k_q8_probe_gemm<true><<<grid, 128, 0, stream>>>(weights, m.row_bytes,
                        scratch, groups, m.rows, tokens, partials);
                const unsigned values = m.rows * tokens;
                reduce_q6k_probe_splits<<<(values + 255) / 256, 256, 0, stream>>>(partials, values, output);
            } else {
                q6k_q8_probe_gemm<false><<<grid, 128, 0, stream>>>(weights, m.row_bytes,
                    scratch, groups, m.rows, tokens, output);
            }
        };
        if (repeats) {
            auto reference = [&] {
                launch_prefill_gemm(QuantKind::Q6_K, m.weights, m.row_bytes, input, m.cols,
                                    m.rows, tokens, output, stream, tf32);
            };
            if (!time_q8_projection(stream, repeats, timings, reference, pack, project)) return false;
        } else {
            project();
        }
        ++calls;
        if (mmq_tile) ++down_mmq_calls;
        return cudaPeekAtLastError() == cudaSuccess;
    }
};
