// SPDX-License-Identifier: MIT

// Each block owns four tokens and the four query heads of one GQA group.
// The sixteen warps share one K/V tile and each keeps its output in registers.
__global__ void llama_tiled_prefill_attention_f32(const float *keys, const float *values,
    const float *queries, const unsigned *position, unsigned kv_heads, float *output) {
    constexpr unsigned dim = 128, queries_per_head = 4, group_size = 4, tile_tokens = 16;
    __shared__ float key_tile[tile_tokens][dim], value_tile[tile_tokens][dim];
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned kh = blockIdx.x, first_query = blockIdx.y * queries_per_head;
    const unsigned token = first_query + warp / group_size, head = kh * group_size + warp % group_size;
    const unsigned last_key = *position + first_query + queries_per_head;
    const unsigned query_position = *position + token;
    const unsigned stride = kv_heads * dim, query_stride = stride * group_size;
    const size_t query_offset = size_t(token) * query_stride + head * dim + lane;
    float q[4], out[4] = {};
    #pragma unroll
    for (unsigned d = 0; d < 4; ++d) q[d] = queries[query_offset + d * 32];
    float max_score = -CUDART_INF_F, sum = 0.0f;
    for (unsigned base = 0; base < last_key; base += tile_tokens) {
        for (unsigned i = tid; i < tile_tokens * dim; i += blockDim.x) {
            const unsigned relative = i / dim, d = i % dim, source = base + relative;
            const size_t offset = size_t(source) * stride + kh * dim + d;
            key_tile[relative][d] = source < last_key ? keys[offset] : 0.0f;
            value_tile[relative][d] = source < last_key ? values[offset] : 0.0f;
        }
        __syncthreads();
        float score = -CUDART_INF_F;
        const unsigned available = base <= query_position ? min(tile_tokens, query_position - base + 1) : 0;
        for (unsigned j = 0; j < available; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (unsigned d = 0; d < 4; ++d) dot = fmaf(q[d], key_tile[j][lane + d * 32], dot);
            #pragma unroll
            for (unsigned shift = 16; shift != 0; shift /= 2)
                dot += __shfl_xor_sync(0xffffffff, dot, shift);
            if (lane == j) score = dot * (1.0f / sqrtf(float(dim)));
        }
        float tile_max = score;
        #pragma unroll
        for (unsigned shift = 16; shift != 0; shift /= 2)
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, shift));
        const float new_max = fmaxf(max_score, tile_max);
        const float rescale = expf(max_score - new_max);
        const float weight = expf(score - new_max);
        float tile_sum = weight;
        #pragma unroll
        for (unsigned shift = 16; shift != 0; shift /= 2)
            tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, shift);
        sum = fmaf(sum, rescale, tile_sum);
        max_score = new_max;
        #pragma unroll
        for (unsigned d = 0; d < 4; ++d) out[d] *= rescale;
        for (unsigned j = 0; j < available; ++j) {
            const float p = __shfl_sync(0xffffffff, weight, j);
            #pragma unroll
            for (unsigned d = 0; d < 4; ++d) out[d] = fmaf(p, value_tile[j][lane + d * 32], out[d]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned d = 0; d < 4; ++d) output[query_offset + d * 32] = out[d] / sum;
}
