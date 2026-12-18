// SPDX-License-Identifier: MIT
// Split-KV FlashAttention for grouped queries. A CTA handles H query heads
// and one causal KV tile. Only the local softmax statistics and numerator
// cross the CTA boundary, in the existing attention_merge layout.
namespace {
template<unsigned H, bool Dense = false>
__global__ void qwen4_flash_partials(const float *keys, const float *values,
    const float *queries, const unsigned *position, unsigned kv_heads, unsigned heads,
    float scale, unsigned parts, float *scratch) {
    constexpr unsigned D = 256;
    static_assert(attention_tile == 256);
    __shared__ float scores[H][attention_tile], maxima[H][4], sums[H][4];
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned head = blockIdx.x * H, part = blockIdx.y, token = blockIdx.z;
    const unsigned begin = part * attention_tile, seq = *position + token + 1;
    const size_t stride = Dense ? D : size_t(parts) * (D + 2);
    float *out = scratch + (size_t(token) * heads + head) * stride + part * (D + 2);
    if (seq <= begin) {
        if (tid < H) {
            out[tid * stride] = -CUDART_INF_F;
            out[tid * stride + 1] = 0;
        }
        return;
    }
    const unsigned n = min(attention_tile, seq - begin);
    const unsigned kh = head / (heads / kv_heads);
    const size_t base = (size_t(begin) * kv_heads + kh) * D;
    const unsigned step = kv_heads * D;
    float q[H][8];
    #pragma unroll
    for (unsigned h = 0; h < H; ++h)
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            q[h][j] = queries[(size_t(token) * heads + head + h) * D + lane + 32 * j];
    for (unsigned t = warp; t < n; t += 4) {
        float dots[H]{};
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const float k = keys[base + t * step + lane + 32 * j];
            #pragma unroll
            for (unsigned h = 0; h < H; ++h) dots[h] = fmaf(q[h][j], k, dots[h]);
        }
        #pragma unroll
        for (unsigned h = 0; h < H; ++h) {
            for (int s = 16; s; s >>= 1) dots[h] += __shfl_down_sync(0xffffffff, dots[h], s);
            if (!lane) scores[h][t] = dots[h] * scale;
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned h = 0; h < H; ++h) {
        float m = -CUDART_INF_F;
        for (unsigned t = tid; t < n; t += 128) m = fmaxf(m, scores[h][t]);
        for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, s));
        if (!lane) maxima[h][warp] = m;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned h = 0; h < H; ++h) {
        const auto *r = maxima[h];
        const float m = fmaxf(fmaxf(r[0], r[1]), fmaxf(r[2], r[3]));
        float sum = 0;
        for (unsigned t = tid; t < n; t += 128) {
            scores[h][t] = expf(scores[h][t] - m);
            sum += scores[h][t];
        }
        for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
        if (!lane) sums[h][warp] = sum;
        if (!Dense && !tid) out[h * stride] = m;
    }
    __syncthreads();
    // The first 256 positions use division before the value product.
    // Normalize in shared memory once, preserving that rounding order.
    #pragma unroll
    for (unsigned h = 0; h < H; ++h) {
        const auto *r = sums[h];
        const float total = r[0] + r[1] + r[2] + r[3];
        if constexpr (Dense) {
            for (unsigned t = tid; t < n; t += 128) scores[h][t] /= total;
        } else if (!tid) out[h * stride + 1] = total;
    }
    if constexpr (Dense) __syncthreads();
    #pragma unroll
    for (unsigned i = tid; i < D; i += 128) {
        float acc[H]{};
        #pragma unroll 8
        for (unsigned t = 0; t < n; ++t) {
            const float v = values[base + t * step + i];
            #pragma unroll
            for (unsigned h = 0; h < H; ++h) acc[h] = fmaf(scores[h][t], v, acc[h]);
        }
        #pragma unroll
        for (unsigned h = 0; h < H; ++h) out[h * stride + (Dense ? 0 : 2) + i] = acc[h];
    }
}
}
