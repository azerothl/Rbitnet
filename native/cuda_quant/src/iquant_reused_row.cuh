// SPDX-License-Identifier: MIT
// Include after iq_grouped_gemv.cuh for the canonical IQ block decoders.
namespace {

template<unsigned Type, unsigned Tokens>
__device__ __forceinline__ void iq_reused_row_dots(const RbitnetIqCodebooks &tables,
    const uint8_t *row, const float *const (&inputs)[Tokens], unsigned columns,
    float (&outputs)[Tokens]) {
    static_assert(Tokens == 2 || Tokens == 4 || Tokens == 8);
    static_assert(iq_block_bytes(Type) != 0);
    const unsigned lane = threadIdx.x % iq_warp_size;
    float sums[Tokens] = {};
    for (unsigned block = 0; block < columns / iq_elements; ++block) {
        const auto weights = iq_coefficients<Type>(
            tables, row + size_t(block) * iq_block_bytes(Type), lane / 4, lane % 4);
        float coefficients[8];
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float coefficient = float((weights.grid >> (8 * i)) & 255);
            const float signed_value = weights.signs & (1u << i) ? -coefficient : coefficient;
            coefficients[i] = weights.scale * signed_value;
        }
        const size_t offset = size_t(block) * iq_elements + lane * 8;
        // Decode one grid per lane and keep only one token's loads live at a
        // time. Each accumulator sees the single-token FMA sequence unchanged.
        #pragma unroll
        for (unsigned token = 0; token < Tokens; ++token) {
            const auto *activation = reinterpret_cast<const float4 *>(inputs[token] + offset);
            const float4 low = activation[0], high = activation[1];
            const float values[] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                sums[token] = fmaf(coefficients[i], values[i], sums[token]);
            }
        }
    }
    for (int step = iq_warp_size / 2; step > 0; step /= 2) {
        #pragma unroll
        for (unsigned token = 0; token < Tokens; ++token) {
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], step);
        }
    }
    #pragma unroll
    for (unsigned token = 0; token < Tokens; ++token) outputs[token] = sums[token];
}

} // namespace
