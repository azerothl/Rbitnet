// SPDX-License-Identifier: MIT

struct Q8ActivationGroup {
    uint32_t words[8];
    float scale;
    float sum; // Exact for a group of 32 signed bytes, converted once at pack time.
};

static constexpr unsigned q4k_probe_token_tiles = 2;

template<unsigned width, unsigned passes, typename Activation>
__device__ void pack_probe_group(const float *input, Activation *quantized,
                                 unsigned groups, unsigned group, unsigned lane, unsigned dst_group) {
    const unsigned active = __activemask();
    float value = input[size_t(group) * width + lane];
    for (unsigned pass = 0; pass < passes; ++pass) {
        float max_abs = fabsf(value);
        for (int stride = width / 2; stride; stride /= 2)
            max_abs = fmaxf(max_abs, __shfl_xor_sync(active, max_abs, stride, width));
        const float scale = max_abs / 127.0f;
        const int q = scale > 0 ? max(-127, min(127, __float2int_rn(value / scale))) : 0;
        const unsigned byte = unsigned(q) & 255;
        unsigned word = byte;
        #pragma unroll
        for (unsigned j = 1; j < 4; ++j)
            word |= __shfl_sync(active, byte, (lane & ~3u) + j, width) << (j * 8);
        auto &out = quantized[size_t(pass) * groups + dst_group];
        if constexpr (width == 32) {
            int sum = q;
            for (int stride = 16; stride; stride /= 2)
                sum += __shfl_xor_sync(active, sum, stride);
            if (lane == 0) out.sum = float(sum);
        }
        if (lane % 4 == 0) out.words[lane / 4] = word;
        if (lane == 0) out.scale = scale;
        if constexpr (passes > 1) value = fmaf(-float(q), scale, value);
    }
}

template<unsigned passes>
__global__ void pack_q4k_probe_input(const float *input, Q8ActivationGroup *quantized,
                                    unsigned groups) {
    const unsigned group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group < groups) pack_probe_group<32, passes>(input, quantized, groups, group, threadIdx.x % 32, group);
}

// MMQ scans 64 columns at a time. Pack the two Q4_K or four Q6_K
// activation groups for adjacent tokens contiguously in the existing buffer.
template<unsigned width, unsigned passes, typename Activation>
__global__ void pack_mmq_input(const float *input, Activation *activation, unsigned groups, unsigned tokens) {
    constexpr unsigned count = 64 / width;
    const unsigned group = blockIdx.x * (128 / width) + threadIdx.x / width;
    const unsigned token = blockIdx.y;
    const unsigned dst = (group / count * tokens + token) * count + group % count;
    pack_probe_group<width, passes>(input, activation, groups * tokens,
                                   token * groups + group, threadIdx.x % width, dst);
}

// Every eligible K-quant row contains whole 256-column superblocks.
// One CTA packs 128 columns of one token, with no division by the row size.
template<unsigned width, unsigned passes, typename Activation>
static void launch_pack_mmq(const float *input, Activation *activation, unsigned cols,
                            unsigned tokens, cudaStream_t stream) {
    static_assert(width == 16 || width == 32);
    pack_mmq_input<width, passes><<<dim3(cols / 128, tokens), 128, 0, stream>>>(
        input, activation, cols / width, tokens);
}

template<unsigned passes, unsigned groups_per_tile, unsigned tile, typename Activation>
__device__ __forceinline__ void stage_mmq_activations(
    Activation *staged, const Activation *activation, unsigned group_base,
    unsigned token_base, unsigned groups, unsigned tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned vectors = sizeof(Activation) * groups_per_tile * tile / 16;
    static_assert(sizeof(Activation) * groups_per_tile == 80);
    // A tile starts on an 80-byte boundary in both buffers. Copy each
    // pass as a contiguous sequence of aligned vectors.
    const auto *src = activation + size_t(group_base) * tokens + token_base * groups_per_tile;
    #pragma unroll
    for (unsigned piece = threadIdx.x; piece < passes * vectors; piece += 128) {
        const unsigned pass = piece / vectors;
        const auto *base = reinterpret_cast<const uint4 *>(src + size_t(pass) * tokens * groups);
        __pipeline_memcpy_async(reinterpret_cast<uint4 *>(staged) + piece, base + piece % vectors, 16);
    }
    __pipeline_commit();
#endif
}

template<unsigned passes, unsigned shared_groups, unsigned tile_tokens, typename Activation>
__device__ __forceinline__ void stage_prefill_q8_activations(
    Activation *staged, const Activation *activation, unsigned group_base,
    unsigned token_base, unsigned groups, unsigned tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned tile_groups = passes * tile_tokens * shared_groups;
    constexpr unsigned copy_bytes = sizeof(Activation) % 8 == 0 ? 8 : 4;
    constexpr unsigned pieces_per_group = sizeof(Activation) / copy_bytes;
    static_assert(sizeof(Activation) % copy_bytes == 0);
    for (unsigned piece = threadIdx.x; piece < tile_groups * pieces_per_group; piece += blockDim.x) {
        const unsigned local_group = piece / pieces_per_group;
        const unsigned byte_offset = (piece % pieces_per_group) * copy_bytes;
        const unsigned pass_token = local_group / shared_groups;
        const unsigned pass = pass_token / tile_tokens;
        const unsigned token = token_base + pass_token % tile_tokens;
        const unsigned local_k = local_group % shared_groups;
        const size_t source = (size_t(pass) * tokens + token) * groups
            + group_base + local_k;
        // Keep adjacent tokens close in shared memory for the matrix loads below.
        const unsigned destination = local_k * (passes * tile_tokens) + pass_token;
        __pipeline_memcpy_async(reinterpret_cast<uint8_t *>(staged + destination) + byte_offset,
                                reinterpret_cast<const uint8_t *>(activation + source) + byte_offset,
                                copy_bytes);
    }
    __pipeline_commit();
#endif
}

template<unsigned passes, unsigned shared_groups, unsigned tile_tokens = 32, typename Activation>
__device__ __forceinline__ const Activation *prefill_q8_shared_groups(
    Activation *staged, const Activation *activation, unsigned group,
    unsigned first, unsigned end, unsigned token_base, unsigned groups, unsigned tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned tile_groups = passes * tile_tokens * shared_groups;
    const unsigned buffer = ((group - first) / shared_groups) % 2;
    auto *current = staged + buffer * tile_groups;
    if ((group - first) % shared_groups == 0) {
        if (group == first)
            stage_prefill_q8_activations<passes, shared_groups, tile_tokens>(current, activation, group,
                token_base, groups, tokens);
        __pipeline_wait_prior(0);
        // Every warp must finish with the old buffer before any thread reuses it.
        __syncthreads();
        if (group + shared_groups < end)
            stage_prefill_q8_activations<passes, shared_groups, tile_tokens>(staged + (1 - buffer) * tile_groups,
                activation, group + shared_groups, token_base, groups, tokens);
    }
    return current + ((group - first) % shared_groups) * passes * tile_tokens;
#else
    return nullptr;
#endif
}

template<unsigned passes, unsigned token_tiles, unsigned splits, unsigned shared_groups = 0>
__device__ __forceinline__ void q4k_q8_probe_gemm_impl(const uint8_t *weights, size_t row_bytes,
    const Q8ActivationGroup *activation, unsigned groups, unsigned rows, unsigned tokens, float *output,
    Q8ActivationGroup *staged) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x % 32;
    const unsigned row_base = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (row_base >= rows) return;
    const unsigned group_lane = lane / 4;
    const unsigned sub_lane = lane % 4;
    constexpr unsigned tile_tokens = 8 * token_tiles;
    const unsigned token_base = blockIdx.y * tile_tokens;
    const unsigned row0 = row_base + group_lane;
    const unsigned row1 = row0 + 8;
    const uint8_t *rowp0 = weights + size_t(row0) * row_bytes;
    const uint8_t *rowp1 = weights + size_t(row1) * row_bytes;
    float total[token_tiles][4] = {};
    unsigned first = 0, end = groups;
    if constexpr (splits > 1) {
        const unsigned weight_blocks = groups / 8;
        first = (weight_blocks * blockIdx.z / splits) * 8;
        end = (weight_blocks * (blockIdx.z + 1) / splits) * 8;
        output += size_t(blockIdx.z) * tokens * rows;
    }
    for (unsigned g = first; g < end; ++g) {
        const Q8ActivationGroup *tile_activations = nullptr;
        if constexpr (shared_groups > 0) {
            static_assert((passes == 2 || passes == 3) && splits == 1);
            tile_activations = prefill_q8_shared_groups<passes, shared_groups, tile_tokens>(
                staged, activation, g, first, end, token_base, groups, tokens);
        }
        const unsigned offset = 16 + (g % 8 / 2) * 32 + sub_lane * 4;
        const unsigned shift = (g & 1) * 4;
        const uint8_t *w0 = rowp0 + size_t(g / 8) * 144 + offset;
        const uint8_t *w1 = rowp1 + size_t(g / 8) * 144 + offset;
        const uint32_t a0 = (*reinterpret_cast<const uint32_t *>(w0) >> shift) & 0x0f0f0f0fu;
        const uint32_t a1 = (*reinterpret_cast<const uint32_t *>(w1) >> shift) & 0x0f0f0f0fu;
        const uint32_t a2 = (*reinterpret_cast<const uint32_t *>(w0 + 16) >> shift) & 0x0f0f0f0fu;
        const uint32_t a3 = (*reinterpret_cast<const uint32_t *>(w1 + 16) >> shift) & 0x0f0f0f0fu;

        float weight_scale[2], weight_min[2];
        q4k_group_scale(rowp0, g * 32, weight_scale[0], weight_min[0]);
        q4k_group_scale(rowp1, g * 32, weight_scale[1], weight_min[1]);
        #pragma unroll
        for (unsigned tile = 0; tile < token_tiles; ++tile) {
            const unsigned activation_token = token_base + tile * 8 + group_lane;
            #pragma unroll
            for (unsigned pass = 0; pass < passes; ++pass) {
                uint32_t b0 = 0, b1 = 0;
                float scale = 0;
                float sum = 0;
                if (activation_token < tokens) {
                    const Q8ActivationGroup *b;
                    if constexpr (shared_groups > 0)
                        b = tile_activations + pass * tile_tokens + tile * 8 + group_lane;
                    else
                        b = activation + (size_t(pass) * tokens + activation_token) * groups + g;
                    b0 = b->words[sub_lane];
                    b1 = b->words[sub_lane + 4];
                    scale = b->scale;
                    sum = b->sum;
                }
                int dot[4];
                // Each warp computes a 16-row, 8-token tile, one 32-weight group at a time.
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                #pragma unroll
                for (unsigned t = 0; t < 2; ++t) {
                    const unsigned source_lane = (sub_lane * 2 + t) * 4;
                    const float input_scale = __shfl_sync(0xffffffffu, scale, source_lane);
                    const float input_sum = __shfl_sync(0xffffffffu, sum, source_lane);
                    #pragma unroll
                    for (unsigned row = 0; row < 2; ++row) {
                        // Sum((scale_w * q4 - min_w) * scale_x * q8).
                        const unsigned i = row * 2 + t;
                        const float corrected_dot = fmaf(weight_scale[row], float(dot[i]),
                                                          -weight_min[row] * input_sum);
                        total[tile][i] = fmaf(input_scale, corrected_dot, total[tile][i]);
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

template<unsigned passes, unsigned token_tiles = q4k_probe_token_tiles, unsigned splits = 1>
__global__ void q4k_q8_probe_gemm(const uint8_t *weights, size_t row_bytes,
    const Q8ActivationGroup *activation, unsigned groups, unsigned rows, unsigned tokens, float *output) {
    q4k_q8_probe_gemm_impl<passes, token_tiles, splits>(weights, row_bytes, activation, groups, rows,
        tokens, output, nullptr);
}

template<unsigned shared_groups, unsigned passes, unsigned token_tiles>
__global__ void q4k_q8_shared_probe_gemm(const uint8_t *weights, size_t row_bytes,
    const Q8ActivationGroup *activation, unsigned groups, unsigned rows, unsigned tokens, float *output) {
#if __CUDA_ARCH__ >= 800
    // The launcher selects full row and token tiles so all four warps reach the block barrier.
    __shared__ __align__(8) Q8ActivationGroup staged[2 * passes * 8 * token_tiles * shared_groups];
    q4k_q8_probe_gemm_impl<passes, token_tiles, 1, shared_groups>(weights, row_bytes, activation, groups, rows,
        tokens, output, staged);
#endif
}

template<unsigned shared_groups, unsigned passes, unsigned token_tiles = 4>
static void launch_q4k_q8_shared_probe_gemm(const RbitnetLlamaMatrix &m, const Q8ActivationGroup *scratch,
                                            unsigned tokens, float *output, cudaStream_t stream) {
    const dim3 grid(m.rows / 64, tokens / (8 * token_tiles));
    q4k_q8_shared_probe_gemm<shared_groups, passes, token_tiles><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t *>(m.weights), m.row_bytes, scratch, m.cols / 32, m.rows, tokens, output);
}

static bool fits_q4k_q8_shared_tile(const RbitnetLlamaMatrix &m, unsigned tokens, unsigned shared_groups) {
    return shared_groups != 0 && LlamaBlock::full_quantized_block(tokens)
        && m.rows % 64 == 0 && m.cols % (32 * shared_groups) == 0;
}

template<typename Reference, typename Pack, typename Project>
bool time_q8_projection(cudaStream_t stream, unsigned repeats, float (&timings)[3],
                        Reference reference, Pack pack, Project project) {
    struct Events {
        cudaEvent_t start = nullptr, end = nullptr;
        ~Events() { if (start) cudaEventDestroy(start); if (end) cudaEventDestroy(end); }
    } events;
    if (cudaEventCreate(&events.start) != cudaSuccess || cudaEventCreate(&events.end) != cudaSuccess)
        return false;
    reference();
    project();
    auto time = [&](auto work, float &ms) {
        if (cudaEventRecord(events.start, stream) != cudaSuccess) return false;
        for (unsigned i = 0; i < repeats; ++i) work();
        if (cudaEventRecord(events.end, stream) != cudaSuccess || cudaEventSynchronize(events.end) != cudaSuccess
            || cudaEventElapsedTime(&ms, events.start, events.end) != cudaSuccess) return false;
        ms /= repeats;
        return true;
    };
    return time(reference, timings[0]) && time(pack, timings[1]) && time(project, timings[2]);
}

template<unsigned passes, unsigned tiles>
static void launch_q4k_q8_probe_gemm(const RbitnetLlamaMatrix &m, const Q8ActivationGroup *scratch,
                                     unsigned tokens, float *output, cudaStream_t stream) {
    constexpr unsigned tile_tokens = 8 * tiles;
    const dim3 grid((m.rows + 63) / 64, (tokens + tile_tokens - 1) / tile_tokens);
    q4k_q8_probe_gemm<passes, tiles><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t *>(m.weights), m.row_bytes, scratch, m.cols / 32, m.rows, tokens, output);
}

struct Q4KQ8Probe {
    unsigned first_layer = 0, end_layer = 0, passes = 2, repeats = 0;
    unsigned first_up = 0, end_up = 0;
    bool full_block_tile32 = false;
    unsigned shared_groups = 0;
    unsigned tile64_mode = 0;
    uint64_t query_layers = 0, output_layers = 0;
    unsigned attention_passes = 0, attention_calls = 0;
    unsigned attention_shared_groups = 0;
    Q8ActivationGroup *scratch = nullptr;
    size_t scratch_groups = 0;
    float timings[3] = {};
    unsigned calls = 0;

    ~Q4KQ8Probe() { if (scratch) cudaFree(scratch); }

    bool prepare(unsigned cols, unsigned tokens, unsigned activation_passes) {
        const size_t needed = size_t(cols / 32) * tokens * activation_passes;
        if (scratch_groups < needed) {
            if (scratch && cudaFree(scratch) != cudaSuccess) return false;
            scratch = nullptr;
            scratch_groups = 0;
            MemoryCategoryScope category(MemoryScratch);
            if (cudaMalloc(reinterpret_cast<void **>(&scratch), needed * sizeof(*scratch)) != cudaSuccess)
                return false;
            scratch_groups = needed;
        }
        return true;
    }

    bool run_attention(const RbitnetLlamaMatrix &m, const float *input, float *output,
                       unsigned tokens, cudaStream_t stream) {
        const unsigned groups = m.cols / 32 * tokens;
        const unsigned blocks = (groups + 3) / 4;
        if (attention_passes == 3) {
            pack_q4k_probe_input<3><<<blocks, 128, 0, stream>>>(input, scratch, groups);
            if (fits_q4k_q8_shared_tile(m, tokens, attention_shared_groups)) {
                if (attention_shared_groups == 2)
                    launch_q4k_q8_shared_probe_gemm<2, 3>(m, scratch, tokens, output, stream);
                else
                    launch_q4k_q8_shared_probe_gemm<4, 3>(m, scratch, tokens, output, stream);
            } else {
                launch_q4k_q8_probe_gemm<3, 4>(m, scratch, tokens, output, stream);
            }
        } else {
            pack_q4k_probe_input<2><<<blocks, 128, 0, stream>>>(input, scratch, groups);
            launch_q4k_q8_probe_gemm<2, 4>(m, scratch, tokens, output, stream);
        }
        ++attention_calls;
        return cudaPeekAtLastError() == cudaSuccess;
    }

    bool run(const RbitnetLlamaMatrix &gate, const RbitnetLlamaMatrix &up,
             const float *input, unsigned tokens, float *gate_output, float *up_output,
             cudaStream_t stream, bool paired) {
        const unsigned groups = gate.cols / 32;
        const unsigned input_groups = groups * tokens;
        auto pack = [&] {
            if (passes == 2) pack_q4k_probe_input<2><<<(input_groups + 3) / 4, 128, 0, stream>>>(input, scratch, input_groups);
            else pack_q4k_probe_input<1><<<(input_groups + 3) / 4, 128, 0, stream>>>(input, scratch, input_groups);
        };
        auto multiply = [&](const RbitnetLlamaMatrix &m, float *output) {
            if (tile64_mode && LlamaBlock::full_quantized_block(tokens) && passes == 2) {
                if (tile64_mode == 4 && fits_q4k_q8_shared_tile(m, tokens, 4))
                    launch_q4k_q8_shared_probe_gemm<4, 2, 8>(m, scratch, tokens, output, stream);
                else if (tile64_mode == 2 && fits_q4k_q8_shared_tile(m, tokens, 2))
                    launch_q4k_q8_shared_probe_gemm<2, 2, 8>(m, scratch, tokens, output, stream);
                else
                    launch_q4k_q8_probe_gemm<2, 8>(m, scratch, tokens, output, stream);
                return;
            }
            if (full_block_tile32 && LlamaBlock::full_quantized_block(tokens) && passes == 2) {
                if (fits_q4k_q8_shared_tile(m, tokens, shared_groups)) {
                    if (shared_groups == 4)
                        launch_q4k_q8_shared_probe_gemm<4, 2>(m, scratch, tokens, output, stream);
                    else
                        launch_q4k_q8_shared_probe_gemm<8, 2>(m, scratch, tokens, output, stream);
                } else {
                    launch_q4k_q8_probe_gemm<2, 4>(m, scratch, tokens, output, stream);
                }
            } else if (passes == 2)
                launch_q4k_q8_probe_gemm<2, q4k_probe_token_tiles>(m, scratch, tokens, output, stream);
            else
                launch_q4k_q8_probe_gemm<1, q4k_probe_token_tiles>(m, scratch, tokens, output, stream);
        };
        auto project = [&] {
            pack();
            multiply(gate, gate_output);
            if (paired) multiply(up, up_output);
        };
        if (repeats) {
            auto reference = [&] {
                launch_prefill_gemm(QuantKind::Q4_K, gate.weights, gate.row_bytes, input, gate.cols,
                                    gate.rows, tokens, gate_output, stream, true);
            };
            if (!time_q8_projection(stream, repeats, timings, reference, pack, project)) return false;
        } else {
            project();
        }
        calls += paired ? 2 : 1;
        return cudaPeekAtLastError() == cudaSuccess;
    }
};

constexpr unsigned q4k_down_token_tiles = 4;
constexpr unsigned q4k_down_splits = 4;

static void launch_llama_q4k_mmq_down(const RbitnetLlamaMatrix &m, const Q8ActivationGroup *activation,
    unsigned tokens, unsigned tile, float *partials, cudaStream_t stream);

__global__ void reduce_q4k_down_partials(const float *partials, unsigned values, float *output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    float total = 0.0f;
    #pragma unroll
    for (unsigned split = 0; split < q4k_down_splits; ++split)
        total += partials[size_t(split) * values + i];
    output[i] = total;
}

struct Q4KQ8DownProbe {
    uint64_t layers = 0;
    uint64_t mmq_layers = 0;
    unsigned mmq_tile = 0, mmq_calls = 0;
    unsigned passes = 2, repeats = 0, calls = 0;
    float timings[3] = {};
    Q8ActivationGroup *activations = nullptr;
    size_t activation_groups = 0;
    float *partials = nullptr;
    size_t partial_values = 0;

    ~Q4KQ8DownProbe() {
        if (activations) cudaFree(activations);
        if (partials) cudaFree(partials);
    }

    // The full-block specialization reuses one scratch buffer across layers.
    bool prepare(unsigned cols, unsigned rows, unsigned tokens) {
        MemoryCategoryScope category(MemoryScratch);
        const size_t groups = size_t(cols / 32) * tokens * passes;
        const size_t values = size_t(rows) * tokens;
        if (activation_groups < groups) {
            if (activations && cudaFree(activations) != cudaSuccess) return false;
            activations = nullptr;
            activation_groups = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&activations), groups * sizeof(*activations))
                != cudaSuccess) return false;
            activation_groups = groups;
        }
        if (partial_values < values) {
            if (partials && cudaFree(partials) != cudaSuccess) return false;
            partials = nullptr;
            partial_values = 0;
            if (cudaMalloc(reinterpret_cast<void **>(&partials), q4k_down_splits * values * sizeof(float))
                != cudaSuccess) return false;
            partial_values = values;
        }
        return true;
    }

    template<unsigned activation_passes>
    bool run_tiled(const RbitnetLlamaMatrix &m, const float *input, float *output,
                   unsigned tokens, cudaStream_t stream, unsigned tile) {
        const unsigned groups = m.cols / 32;
        const unsigned activation_groups = groups * tokens;
        const unsigned values = m.rows * tokens;
        auto pack = [&] {
            if (tile)
                launch_pack_mmq<32, activation_passes>(input, activations, m.cols, tokens, stream);
            else
                pack_q4k_probe_input<activation_passes><<<(activation_groups + 3) / 4, 128, 0, stream>>>(
                    input, activations, activation_groups);
        };
        auto project = [&] {
            pack();
            if (tile) {
                launch_llama_q4k_mmq_down(m, activations, tokens, tile, partials, stream);
            } else {
                constexpr unsigned tile_tokens = 8 * q4k_down_token_tiles;
                const dim3 grid((m.rows + 63) / 64, (tokens + tile_tokens - 1) / tile_tokens, q4k_down_splits);
                q4k_q8_probe_gemm<activation_passes, q4k_down_token_tiles, q4k_down_splits><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t *>(m.weights), m.row_bytes, activations, groups, m.rows, tokens, partials);
            }
            reduce_q4k_down_partials<<<(values + 255) / 256, 256, 0, stream>>>(partials, values, output);
        };
        if (repeats) {
            auto reference = [&] {
                launch_prefill_gemm(QuantKind::Q4_K, m.weights, m.row_bytes, input, m.cols,
                                    m.rows, tokens, output, stream, true);
            };
            if (!time_q8_projection(stream, repeats, timings, reference, pack, project)) return false;
        } else {
            project();
        }
        ++calls;
        if (tile) ++mmq_calls;
        return cudaPeekAtLastError() == cudaSuccess;
    }

    bool run(const RbitnetLlamaMatrix &m, const float *input, float *output,
             unsigned tokens, cudaStream_t stream, unsigned layer) {
        const unsigned tile =
            mmq_tile && (mmq_layers & (uint64_t(1) << layer)) && tokens % mmq_tile == 0 ? mmq_tile : 0;
        return passes == 3 ? run_tiled<3>(m, input, output, tokens, stream, tile)
                           : run_tiled<2>(m, input, output, tokens, stream, 0);
    }
};
