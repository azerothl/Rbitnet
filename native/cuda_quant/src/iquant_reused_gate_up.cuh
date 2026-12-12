// SPDX-License-Identifier: MIT
// Include after iq_grouped_gemv.cuh for the canonical IQ block decoders.
namespace {

template<unsigned Type, unsigned Tokens>
__device__ __forceinline__ void iq_reused_gate_up_dots(const RbitnetIqCodebooks &tables,
    const uint8_t *gate_row, const uint8_t *up_row, const float *const (&inputs)[Tokens],
    unsigned columns, float (&gate_outputs)[Tokens], float (&up_outputs)[Tokens]) {
    static_assert(Tokens == 1 || Tokens == 2 || Tokens == 4);
    static_assert(iq_block_bytes(Type) != 0);
    const unsigned lane = threadIdx.x % iq_warp_size;
    float gate_sums[Tokens] = {};
    float up_sums[Tokens] = {};
    for (unsigned block = 0; block < columns / iq_elements; ++block) {
        const size_t weights_offset = size_t(block) * iq_block_bytes(Type);
        const auto gate = iq_coefficients<Type>(tables, gate_row + weights_offset, lane / 4, lane % 4);
        const auto up = iq_coefficients<Type>(tables, up_row + weights_offset, lane / 4, lane % 4);
        const size_t input_offset = size_t(block) * iq_elements + lane * 8;
        // Work on four coefficients at a time to limit register pressure. Each
        // loaded activation feeds both sums, in the scalar order for each row.
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            float gate_coefficients[4], up_coefficients[4];
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned i = half * 4 + j;
                const float g = float((gate.grid >> (8 * i)) & 255);
                const float u = float((up.grid >> (8 * i)) & 255);
                gate_coefficients[j] = gate.scale * (gate.signs & (1u << i) ? -g : g);
                up_coefficients[j] = up.scale * (up.signs & (1u << i) ? -u : u);
            }
            #pragma unroll
            for (unsigned token = 0; token < Tokens; ++token) {
                const auto *activation = reinterpret_cast<const float4 *>(inputs[token] + input_offset);
                const float4 loaded = activation[half];
                const float values[] = {loaded.x, loaded.y, loaded.z, loaded.w};
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    gate_sums[token] = fmaf(gate_coefficients[j], values[j], gate_sums[token]);
                    up_sums[token] = fmaf(up_coefficients[j], values[j], up_sums[token]);
                }
            }
        }
    }
    for (int step = iq_warp_size / 2; step > 0; step /= 2) {
        #pragma unroll
        for (unsigned token = 0; token < Tokens; ++token) {
            gate_sums[token] += __shfl_down_sync(0xffffffffu, gate_sums[token], step);
            up_sums[token] += __shfl_down_sync(0xffffffffu, up_sums[token], step);
        }
    }
    #pragma unroll
    for (unsigned token = 0; token < Tokens; ++token) {
        gate_outputs[token] = gate_sums[token];
        up_outputs[token] = up_sums[token];
    }
}

} // namespace
