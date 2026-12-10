// SPDX-License-Identifier: MIT
// Kernels extracted from the experimental resident Llama 8B implementation.

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t *>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ void q4k_group_scale(const uint8_t *row,unsigned col,float &scale,float &minimum) {
    const uint8_t *b=row+(size_t(col)/256)*144;
    int group=(col/32)%8;
    float d=fp16_bits_to_f32(uint16_t(b[0])|(uint16_t(b[1])<<8));
    float minv=fp16_bits_to_f32(uint16_t(b[2])|(uint16_t(b[3])<<8));
    uint8_t sc,m;get_scale_min_k4(group,b+4,&sc,&m);
    scale=__fmul_rn(d,float(sc));
    minimum=__fmul_rn(minv,float(m));
}

struct Q8ActivationGroup {
    uint32_t words[8];
    float scale;
    int sum;
};

template<unsigned passes, unsigned shared_groups, unsigned tile_tokens, typename Staged, typename Activation>
__device__ __forceinline__ void stage_prefill_q8_activations(
    Staged *staged, const Activation *activation, unsigned group_base,
    unsigned token_base, unsigned groups, unsigned tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned tile_groups = passes * tile_tokens * shared_groups;
    constexpr unsigned copy_bytes = sizeof(Activation) % 8 == 0 ? 8 : 4;
    constexpr unsigned pieces_per_group = sizeof(Activation) / copy_bytes;
    static_assert(sizeof(Activation) % copy_bytes == 0);
    static_assert(sizeof(Staged) >= sizeof(Activation) && sizeof(Staged) % copy_bytes == 0);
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

struct Q4KMMQWeightPair {
    uint32_t words[8];
    float scale[2];
    float minimum[2];
};

struct Q4KMMQFragment {
    uint32_t a0, a1, a2, a3;
    float scale0, scale1, min0, min1;
};

__device__ __forceinline__ void q4k_mmq_stage_weight(const uint8_t *row, unsigned group,
    Q4KMMQWeightPair &staged) {
    const auto *codes = reinterpret_cast<const uint32_t *>(
        row + size_t(group / 8) * 144 + 16 + ((group % 8) / 2) * 32);
    #pragma unroll
    for (unsigned word = 0; word < 8; ++word) staged.words[word] = codes[word];
    #pragma unroll
    for (unsigned k = 0; k < 2; ++k)
        q4k_group_scale(row, (group + k) * 32, staged.scale[k], staged.minimum[k]);
}

__device__ __forceinline__ Q4KMMQFragment q4k_mmq_fragment(const Q4KMMQWeightPair &w0,
    const Q4KMMQWeightPair &w1, unsigned k, unsigned sub_lane) {
    constexpr uint32_t low_nibbles = 0x0f0f0f0f;
    const unsigned shift = 4 * k;
    return {(w0.words[sub_lane] >> shift) & low_nibbles, (w1.words[sub_lane] >> shift) & low_nibbles,
            (w0.words[sub_lane + 4] >> shift) & low_nibbles, (w1.words[sub_lane + 4] >> shift) & low_nibbles,
            w0.scale[k], w1.scale[k], w0.minimum[k], w1.minimum[k]};
}

template<typename Staged>
__device__ __forceinline__ void q4k_mmq_accumulate(const Q4KMMQFragment &w, uint32_t b0, uint32_t b1,
    const Staged *activations, unsigned sub_lane, float (&accumulator)[4]) {
#if __CUDA_ARCH__ >= 800
    int dot[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(w.a0), "r"(w.a1), "r"(w.a2), "r"(w.a3), "r"(b0), "r"(b1));
    #pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
        const auto &x = activations[sub_lane * 2 + t];
        const float dot0 = fmaf(w.scale0, float(dot[t]), -w.min0 * float(x.sum));
        const float dot1 = fmaf(w.scale1, float(dot[t + 2]), -w.min1 * float(x.sum));
        accumulator[t] = fmaf(x.scale, dot0, accumulator[t]);
        accumulator[t + 2] = fmaf(x.scale, dot1, accumulator[t + 2]);
    }
#endif
}

// Experimental shared-memory layout only. The first 40 bytes match the source.
struct alignas(8) Q4KMMQPaddedActivationGroup {
    uint32_t words[8];
    float scale;
    int sum;
    uint32_t padding[2];
};
static_assert(sizeof(Q4KMMQPaddedActivationGroup) == 48);
static_assert(offsetof(Q4KMMQPaddedActivationGroup, words) == offsetof(Q8ActivationGroup, words));
static_assert(offsetof(Q4KMMQPaddedActivationGroup, scale) == offsetof(Q8ActivationGroup, scale));
static_assert(offsetof(Q4KMMQPaddedActivationGroup, sum) == offsetof(Q8ActivationGroup, sum));

template<unsigned tile, bool pipelined = false, typename Staged = Q8ActivationGroup>
__global__ void llama_q4k_mmq_gate_up_silu(const uint8_t *gate_weights, size_t gate_row_bytes,
    const uint8_t *up_weights, size_t up_row_bytes, const Q8ActivationGroup *activation,
    unsigned groups, unsigned rows, unsigned tokens, float *output) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned rows_per_tile = 64, groups_per_tile = 2, passes = 2;
    constexpr unsigned activation_groups = passes * tile * groups_per_tile;
    __shared__ Q4KMMQWeightPair weights[2][rows_per_tile];
    __shared__ __align__(8) Staged staged_activations[(pipelined ? 2 : 1) * activation_groups];
    const unsigned row_base = blockIdx.x * rows_per_tile, token_base = blockIdx.y * tile;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, sub_lane = lane % 4;
    const unsigned row0 = warp * 16 + lane / 4, row1 = row0 + 8;
    const unsigned branch = threadIdx.x / rows_per_tile;
    const unsigned weight_row = threadIdx.x % rows_per_tile;
    const auto *row = branch ? up_weights + size_t(row_base + weight_row) * up_row_bytes
                             : gate_weights + size_t(row_base + weight_row) * gate_row_bytes;
    float gate[tile / 8][4] = {}, up[tile / 8][4] = {};

    if constexpr (pipelined) {
        stage_prefill_q8_activations<passes, groups_per_tile, tile>(
            staged_activations, activation, 0, token_base, groups, tokens);
    }
    for (unsigned group = 0; group < groups; group += groups_per_tile) {
        const unsigned buffer = pipelined ? (group / groups_per_tile) % 2 : 0;
        const auto *current = staged_activations + buffer * activation_groups;
        if constexpr (!pipelined) {
            stage_prefill_q8_activations<passes, groups_per_tile, tile>(
                staged_activations, activation, group, token_base, groups, tokens);
        }
        q4k_mmq_stage_weight(row, group, weights[branch][weight_row]);
        __pipeline_wait_prior(0);
        __syncthreads();
        if constexpr (pipelined) {
            // Read the current buffer while the next Q8 group is copied.
            if (group + groups_per_tile < groups)
                stage_prefill_q8_activations<passes, groups_per_tile, tile>(
                    staged_activations + (1 - buffer) * activation_groups, activation,
                    group + groups_per_tile, token_base, groups, tokens);
        }
        #pragma unroll
        for (unsigned k = 0; k < groups_per_tile; ++k) {
            const auto g = q4k_mmq_fragment(weights[0][row0], weights[0][row1], k, sub_lane);
            const auto u = q4k_mmq_fragment(weights[1][row0], weights[1][row1], k, sub_lane);
            #pragma unroll
            for (unsigned t = 0; t < tile / 8; ++t) {
                #pragma unroll
                for (unsigned pass = 0; pass < passes; ++pass) {
                    const auto *x = current + (k * passes + pass) * tile + t * 8;
                    const uint32_t b0 = x[lane / 4].words[sub_lane];
                    const uint32_t b1 = x[lane / 4].words[sub_lane + 4];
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
