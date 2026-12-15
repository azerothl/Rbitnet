//! Q8_0 CPU prefill: reuse four dequantized rows and four inputs per tile.
//! Keep the exact accumulation order of simd::dot (two AVX2 accumulators)
//! rather than switching to a different precision or reduction tree.

use std::arch::x86_64::*;

const TILE: usize = 4;

/// A Q8_0 block stores one little-endian fp16 scale and 32 signed bytes.
/// Caller guarantees at least 34 readable bytes and AVX512F + F16C.
#[inline]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn unpack(block: *const u8) -> [__m512; 2] {
    let bits = std::ptr::read_unaligned(block.cast::<u16>());
    let packed = _mm_cvtsi32_si128(i32::from(bits));
    let scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(packed)));
    let a = _mm_loadu_si128(block.add(2).cast());
    let b = _mm_loadu_si128(block.add(18).cast());
    [
        _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a))),
        _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b))),
    ]
}

/// Decode exactly four Q8_0 rows into worker-local scratch, once per batch.
#[target_feature(enable = "avx512f,f16c")]
unsafe fn expand(packed: &[u8], dense: &mut [f32]) {
    for (bytes, values) in packed.chunks_exact(34).zip(dense.chunks_exact_mut(32)) {
        let [a, b] = unpack(bytes.as_ptr());
        _mm512_storeu_ps(values.as_mut_ptr(), a);
        _mm512_storeu_ps(values.as_mut_ptr().add(16), b);
    }
}

/// Returns the number of complete output rows written. The caller handles
/// small shapes, non-AVX512 machines and any remaining rows as before.
pub(super) fn fill(
    weights: &[u8],
    cols: usize,
    xs: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> usize {
    if cols < 256
        || !cols.is_multiple_of(32)
        || tokens < 8
        || tokens.checked_mul(cols) != Some(xs.len())
        || out.len() / tokens < TILE
        || crate::ggml::f32_accumulator_lanes() != Some(16)
    {
        return 0;
    }
    let row_bytes = (cols / 32) * 34;
    let mut dense = vec![0.0; TILE * cols];
    let mut filled = 0;
    for (packed, block) in weights
        .chunks_exact(TILE * row_bytes)
        .zip(out.chunks_exact_mut(TILE * tokens))
    {
        // SAFETY: dispatch checked AVX512F + F16C; each dense and output block has
        // four full rows, and xs contains tokens complete rows of cols floats.
        unsafe {
            expand(packed, &mut dense);
            project(&dense, cols, xs, tokens, block);
        }
        filled += TILE;
    }
    filled
}

#[target_feature(enable = "avx512f")]
unsafe fn project(w: &[f32], cols: usize, xs: &[f32], tokens: usize, out: &mut [f32]) {
    let aligned = tokens / TILE * TILE;
    for t in (0..aligned).step_by(TILE) {
        let mut sums = [[_mm512_setzero_ps(); TILE]; TILE];
        // cols is a multiple of 32. Lanes 0..8 and 8..16 track the two
        // original partial sums, including across Q8_0 block boundaries.
        for k in (0..cols).step_by(16) {
            let inputs: [__m512; TILE] =
                std::array::from_fn(|j| _mm512_loadu_ps(xs.as_ptr().add((t + j) * cols + k)));
            for (r, row) in sums.iter_mut().enumerate() {
                let v = _mm512_loadu_ps(w.as_ptr().add(r * cols + k));
                for (sum, &x) in row.iter_mut().zip(&inputs) {
                    *sum = _mm512_fmadd_ps(v, x, *sum);
                }
            }
        }
        for (r, row) in sums.into_iter().enumerate() {
            for (j, sum) in row.into_iter().enumerate() {
                let mut lanes = [0.0; 16];
                _mm512_storeu_ps(lanes.as_mut_ptr(), sum);
                out[r * tokens + t + j] = (0..8).map(|i| lanes[i] + lanes[i + 8]).sum();
            }
        }
    }
    for (r, row) in w.chunks_exact(cols).enumerate() {
        for t in aligned..tokens {
            out[r * tokens + t] = crate::ggml::simd::dot(row, &xs[t * cols..(t + 1) * cols]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::quant_dot::{dots_for_weight_row, matvec_rows_batch};

    #[test]
    fn prefill_is_bit_exact_including_token_and_row_tails() {
        for (cols, tokens, rows) in [
            (32, 8, 4),
            (256, 7, 9),
            (288, 9, 7),
            (1024, 48, 73),
            (3072, 65, 17),
        ] {
            let bytes = (cols / 32) * 34;
            let mut weights = vec![0; rows * bytes];
            for (index, block) in weights.chunks_exact_mut(34).enumerate() {
                let scale = (index as i32 % 31 - 15) as f32 * 0.00123;
                block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for (j, q) in block[2..].iter_mut().enumerate() {
                    *q = (index * 17 + j * 61) as u8;
                }
            }
            let xs: Vec<_> = (0..cols * tokens)
                .map(|i| ((i * 43 % 193) as f32 - 96.) * 0.0413)
                .collect();
            let mut partial = vec![0.0; rows * tokens];
            let filled = fill(&weights, cols, &xs, tokens, &mut partial);
            let active =
                cols >= 256 && tokens >= 8 && crate::ggml::f32_accumulator_lanes() == Some(16);
            assert_eq!(filled, if active { rows / TILE * TILE } else { 0 });
            let actual = matvec_rows_batch(8, &weights, bytes, &xs, tokens, cols, rows).unwrap();
            let mut expected = vec![0.0; tokens];
            let mut dense = vec![0.0; cols];
            for (r, w) in weights.chunks_exact(bytes).enumerate() {
                dots_for_weight_row(8, w, &xs, tokens, cols, &mut dense, &mut expected).unwrap();
                for (t, &value) in expected.iter().enumerate() {
                    assert_eq!(actual[t * rows + r].to_bits(), value.to_bits());
                    if r < filled {
                        assert_eq!(partial[r * tokens + t].to_bits(), value.to_bits());
                    }
                }
            }
        }
    }
}
