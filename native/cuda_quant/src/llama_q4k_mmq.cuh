// SPDX-License-Identifier: MIT

// The four lanes owning one MMA row each need two packed words. No other
// warp consumes that row, so keep both nibbles in registers across the pair.
struct Q4KMMQRow {
    uint32_t first, second;
    float scale[2], minimum[2];
};

__device__ __forceinline__ Q4KMMQRow q4k_mmq_load_row(
    const uint8_t *row, unsigned group, unsigned lane) {
    const auto *b = reinterpret_cast<const uint32_t *>(row + size_t(group / 8) * 144);
    const auto *q = b + 4 + (group % 8) * 4;
    Q4KMMQRow w;
    w.first = q[lane];
    w.second = q[lane + 4];
    const unsigned header = b[0];
    const float d = fp16_bits_to_f32(uint16_t(header));
    const float dm = fp16_bits_to_f32(uint16_t(header >> 16));
    // group is even. Each shift selects two adjacent bytes from each
    // scale word. Groups 4..7 combine low nibbles with the upper two bits.
    const unsigned shift = (group & 2) * 8;
    const unsigned a = b[1] >> shift, m = b[2] >> shift, t = b[3] >> shift;
    const unsigned scales = (group & 4) ? (t & 0x0f0f) | ((a >> 2) & 0x3030) : a & 0x3f3f;
    const unsigned mins = (group & 4) ? ((t >> 4) & 0x0f0f) | ((m >> 2) & 0x3030) : m & 0x3f3f;
    #pragma unroll
    for (unsigned k = 0; k < 2; ++k) {
        w.scale[k] = d * float((scales >> (8 * k)) & 63);
        w.minimum[k] = dm * float((mins >> (8 * k)) & 63);
    }
    return w;
}

struct Q4KMMQFragment {
    uint32_t a0, a1, a2, a3;
    float scale0, scale1, min0, min1;
};

__device__ __forceinline__ Q4KMMQFragment q4k_mmq_fragment(const Q4KMMQRow &w0,
    const Q4KMMQRow &w1, unsigned k) {
    constexpr uint32_t low_nibbles = 0x0f0f0f0f;
    const unsigned shift = 4 * k;
    return {(w0.first >> shift) & low_nibbles, (w1.first >> shift) & low_nibbles,
            (w0.second >> shift) & low_nibbles, (w1.second >> shift) & low_nibbles,
            w0.scale[k], w1.scale[k], w0.minimum[k], w1.minimum[k]};
}

__device__ __forceinline__ void q4k_mmq_accumulate(const Q4KMMQFragment &w, uint32_t b0, uint32_t b1,
    const Q8ActivationGroup *activations, unsigned sub_lane, float (&accumulator)[4]) {
#if __CUDA_ARCH__ >= 800
    int dot[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(w.a0), "r"(w.a1), "r"(w.a2), "r"(w.a3), "r"(b0), "r"(b1));
    #pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
        // Each token stores its pair of consecutive groups side by side.
        const auto &x = activations[(sub_lane * 2 + t) * 2];
        const float dot0 = fmaf(w.scale0, float(dot[t]), -w.min0 * x.sum);
        const float dot1 = fmaf(w.scale1, float(dot[t + 2]), -w.min1 * x.sum);
        accumulator[t] = fmaf(x.scale, dot0, accumulator[t]);
        accumulator[t + 2] = fmaf(x.scale, dot1, accumulator[t + 2]);
    }
#endif
}

// Reuse one Q4_K weight pair and the Q8 activation passes across an output tile.
template<unsigned tokens_per_tile, unsigned passes = 2, unsigned splits = 1, bool Pipeline = false>
__global__ void llama_q4k_mmq_fp32(const uint8_t *weights, size_t row_bytes,
    const Q8ActivationGroup *activation, unsigned groups, unsigned rows,
    unsigned tokens, float *output) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows_per_tile = 64;
    constexpr unsigned groups_per_tile = 2;
    __shared__ __align__(16) Q8ActivationGroup stages[Pipeline ? 2 : 1][passes * tokens_per_tile * groups_per_tile];

    const unsigned row_base = blockIdx.x * rows_per_tile;
    const unsigned token_base = blockIdx.y * tokens_per_tile;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned row0 = warp * 16 + lane / 4, row1 = row0 + 8;
    const unsigned sub_lane = lane % 4;
    float accumulators[tokens_per_tile / 8][4] = {};
    unsigned first_group = 0, end_group = groups;
    if constexpr (splits > 1) {
        const unsigned blocks_per_split = groups / (8 * splits);
        first_group = blockIdx.z * blocks_per_split * 8;
        end_group = first_group + blocks_per_split * 8;
        output += size_t(blockIdx.z) * tokens * rows;
    }

    auto stage = [&](unsigned group) {
        const unsigned slot = Pipeline ? (group / groups_per_tile) % 2 : 0;
        stage_mmq_activations<passes, groups_per_tile, tokens_per_tile>(
            stages[slot], activation, group, token_base, groups, tokens);
    };
    if constexpr (Pipeline) stage(first_group);
    for (unsigned group = first_group; group < end_group; group += groups_per_tile) {
        const auto *staged_activations = stages[Pipeline ? (group / groups_per_tile) % 2 : 0];
        if constexpr (!Pipeline) stage(group);
        const auto w0 = q4k_mmq_load_row(weights + size_t(row_base + row0) * row_bytes, group, sub_lane);
        const auto w1 = q4k_mmq_load_row(weights + size_t(row_base + row1) * row_bytes, group, sub_lane);
        __pipeline_wait_prior(0);
        __syncthreads();
        // The barrier protects reuse of the other slot two iterations later.
        if constexpr (Pipeline) {
            if (group + groups_per_tile < end_group) stage(group + groups_per_tile);
        }

        #pragma unroll
        for (unsigned k = 0; k < groups_per_tile; ++k) {
            const auto w = q4k_mmq_fragment(w0, w1, k);
            #pragma unroll
            for (unsigned tile = 0; tile < tokens_per_tile / 8; ++tile) {
                #pragma unroll
                for (unsigned pass = 0; pass < passes; ++pass) {
                    const auto *b = staged_activations + (pass * tokens_per_tile + tile * 8) * groups_per_tile + k;
                    const auto &x = b[(lane / 4) * groups_per_tile];
                    q4k_mmq_accumulate(w, x.words[sub_lane], x.words[sub_lane + 4],
                                       b, sub_lane, accumulators[tile]);
                }
            }
        }
        if constexpr (!Pipeline) __syncthreads();
    }

    #pragma unroll
    for (unsigned tile = 0; tile < tokens_per_tile / 8; ++tile) {
        #pragma unroll
        for (unsigned t = 0; t < 2; ++t) {
            const unsigned token = token_base + tile * 8 + sub_lane * 2 + t;
            float *destination = output + size_t(token) * rows + row_base;
            destination[row0] = accumulators[tile][t];
            destination[row1] = accumulators[tile][t + 2];
        }
    }
#endif
}

static void launch_llama_q4k_mmq(const RbitnetLlamaMatrix &m, const Q8ActivationGroup *activation,
    unsigned tokens, unsigned tile, float *output, cudaStream_t stream) {
    const dim3 grid(m.rows / 64, tokens / tile);
    const auto *weights = static_cast<const uint8_t *>(m.weights);
    if (tile == 64)
        llama_q4k_mmq_fp32<64><<<grid, 128, 0, stream>>>(weights, m.row_bytes, activation, m.cols / 32, m.rows, tokens, output);
    else
        llama_q4k_mmq_fp32<32><<<grid, 128, 0, stream>>>(weights, m.row_bytes, activation, m.cols / 32, m.rows, tokens, output);
}

static void launch_llama_q4k_mmq_down(const RbitnetLlamaMatrix &m, const Q8ActivationGroup *activation,
    unsigned tokens, unsigned tile, float *partials, cudaStream_t stream) {
    const dim3 grid(m.rows / 64, tokens / tile, q4k_down_splits);
    const auto *weights = static_cast<const uint8_t *>(m.weights);
    if (tile == 64)
        llama_q4k_mmq_fp32<64, 3, q4k_down_splits><<<grid, 128, 0, stream>>>(weights, m.row_bytes, activation, m.cols / 32, m.rows, tokens, partials);
    else
        llama_q4k_mmq_fp32<32, 3, q4k_down_splits><<<grid, 128, 0, stream>>>(weights, m.row_bytes, activation, m.cols / 32, m.rows, tokens, partials);
}

template<unsigned tile>
__global__ void llama_q4k_mmq_gate_up_silu(const uint8_t *gate_weights, size_t gate_row_bytes,
    const uint8_t *up_weights, size_t up_row_bytes, const Q8ActivationGroup *activation,
    unsigned groups, unsigned rows, unsigned tokens, float *output) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows_per_tile = 64, groups_per_tile = 2, passes = 2;
    constexpr unsigned activation_groups = passes * tile * groups_per_tile;
    __shared__ __align__(16) Q8ActivationGroup staged_activations[activation_groups];
    const unsigned row_base = blockIdx.x * rows_per_tile, token_base = blockIdx.y * tile;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, sub_lane = lane % 4;
    const unsigned row0 = warp * 16 + lane / 4, row1 = row0 + 8;
    float gate[tile / 8][4] = {}, up[tile / 8][4] = {};

    for (unsigned group = 0; group < groups; group += groups_per_tile) {
        stage_mmq_activations<passes, groups_per_tile, tile>(
            staged_activations, activation, group, token_base, groups, tokens);
        const auto g0 = q4k_mmq_load_row(gate_weights + size_t(row_base + row0) * gate_row_bytes, group, sub_lane);
        const auto g1 = q4k_mmq_load_row(gate_weights + size_t(row_base + row1) * gate_row_bytes, group, sub_lane);
        const auto u0 = q4k_mmq_load_row(up_weights + size_t(row_base + row0) * up_row_bytes, group, sub_lane);
        const auto u1 = q4k_mmq_load_row(up_weights + size_t(row_base + row1) * up_row_bytes, group, sub_lane);
        __pipeline_wait_prior(0);
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < groups_per_tile; ++k) {
            const auto g = q4k_mmq_fragment(g0, g1, k);
            const auto u = q4k_mmq_fragment(u0, u1, k);
            #pragma unroll
            for (unsigned t = 0; t < tile / 8; ++t) {
                #pragma unroll
                for (unsigned pass = 0; pass < passes; ++pass) {
                    const auto *x = staged_activations + (pass * tile + t * 8) * groups_per_tile + k;
                    const uint32_t b0 = x[(lane / 4) * groups_per_tile].words[sub_lane];
                    const uint32_t b1 = x[(lane / 4) * groups_per_tile].words[sub_lane + 4];
                    q4k_mmq_accumulate(g, b0, b1, x, sub_lane, gate[t]);
                    q4k_mmq_accumulate(u, b0, b1, x, sub_lane, up[t]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned t = 0; t < tile / 8; ++t) {
        #pragma unroll
        for (unsigned position = 0; position < 2; ++position) {
            const unsigned token = token_base + t * 8 + sub_lane * 2 + position;
            float *destination = output + size_t(token) * rows + row_base;
            const float g0 = gate[t][position], g1 = gate[t][position + 2];
            destination[row0] = (g0 / (1.0f + expf(-g0))) * up[t][position];
            destination[row1] = (g1 / (1.0f + expf(-g1))) * up[t][position + 2];
        }
    }
#endif
}

template<unsigned tile>
static void launch_llama_q4k_mmq_gate_up(const RbitnetLlamaMatrix &gate, const RbitnetLlamaMatrix &up,
    const Q8ActivationGroup *activation, unsigned tokens, float *output, cudaStream_t stream) {
    const dim3 grid(gate.rows / 64, tokens / tile);
    llama_q4k_mmq_gate_up_silu<tile><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t *>(gate.weights), gate.row_bytes,
        static_cast<const uint8_t *>(up.weights), up.row_bytes,
        activation, gate.cols / 32, gate.rows, tokens, output);
}
