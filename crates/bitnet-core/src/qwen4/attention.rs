//! Full causal attention for text contexts within the Qwen4 indexer's token budget.

mod cuda;

use super::cuda_dense::CudaDense;
use super::cuda_experts::JointDescriptor;
use super::cuda_hyper::HyperDescriptor;
use super::weights::{invalid, rms_norm, sigmoid, tensor_vector, Matrix, Projections};
use crate::error::Result;
use crate::ggml::simd::dot;
use crate::gguf::GgufArchive;
use cuda::CudaAttention;

#[derive(Clone, Copy)]
pub(super) struct AttentionParams {
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dims: usize,
    pub(super) rope_theta: f32,
    pub(super) eps: f32,
    pub(super) scale: f32,
}

#[derive(Default)]
pub(super) struct AttentionState {
    // Position-major, with all KV heads stored contiguously for each token.
    keys: Vec<f32>,
    values: Vec<f32>,
    cuda: Option<CudaAttention>,
}

impl AttentionState {
    pub(super) fn stack_context(&mut self) -> Option<usize> {
        Some(self.cuda.as_mut()?.stack_context())
    }

    pub(super) fn full_layer(
        &mut self,
        descriptors: &[HyperDescriptor; 2],
        experts: &JointDescriptor,
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<()>> {
        self.cuda
            .as_mut()?
            .full_layer(descriptors, experts, residual, position)
    }

    pub(super) fn mix_segment(
        &mut self,
        descriptors: &[HyperDescriptor; 2],
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        self.cuda
            .as_mut()?
            .mix_segment(descriptors, residual, position)
    }

    fn append(&mut self, key: Vec<f32>, value: Vec<f32>) {
        self.keys.extend(key);
        self.values.extend(value);
    }
}

pub(super) struct Attention {
    params: AttentionParams,
    query_and_gate: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    query_width: usize,
    kv_width: usize,
    rope_frequency_scale: f32,
}

impl Attention {
    pub(super) fn load(
        gguf: &GgufArchive,
        layer: usize,
        width: usize,
        mut params: AttentionParams,
    ) -> Result<Self> {
        let AttentionParams {
            heads,
            kv_heads,
            head_dim,
            rope_dims,
            rope_theta,
            eps,
            scale,
        } = params;
        if width == 0
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || rope_dims == 0
            || rope_dims % 2 != 0
            || rope_dims > head_dim
            || !rope_theta.is_finite()
            || rope_theta <= 0.0
            || !eps.is_finite()
            || eps <= 0.0
            || !scale.is_finite()
            || scale < 0.0
        {
            return Err(invalid("invalid Qwen4 attention parameters"));
        }
        let query_width = heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("Qwen4 attention query width overflows"))?;
        let query_and_gate_width = query_width
            .checked_mul(2)
            .ok_or_else(|| invalid("Qwen4 attention gate width overflows"))?;
        let kv_width = kv_heads * head_dim;
        if scale == 0.0 {
            params.scale = (head_dim as f32).sqrt().recip();
        }
        let matrix = |name, shape: &[usize]| {
            Matrix::load(gguf, &format!("blk.{layer}.{name}.weight"), shape)
        };
        let norm = |name| {
            tensor_vector(
                gguf,
                &format!("blk.{layer}.{name}.weight"),
                &[head_dim as u64],
            )
        };
        Ok(Self {
            params,
            query_and_gate: matrix("attn_q", &[width, query_and_gate_width])?,
            key: matrix("attn_k", &[width, kv_width])?,
            value: matrix("attn_v", &[width, kv_width])?,
            output: matrix("attn_output", &[query_width, width])?,
            query_norm: norm("attn_q_norm")?,
            key_norm: norm("attn_k_norm")?,
            query_width,
            kv_width,
            rope_frequency_scale: rope_theta.powf(-2.0 / rope_dims as f32),
        })
    }

    fn offsets(&self) -> [usize; 4] {
        [
            self.query_and_gate.offset(),
            self.key.offset(),
            self.value.offset(),
            self.output.offset(),
        ]
    }

    pub(super) fn cuda_available(&self, dense: &CudaDense) -> bool {
        CudaAttention::available(dense, self.offsets())
    }

    pub(super) fn new_state(&self, dense: Option<&CudaDense>, capacity: usize) -> AttentionState {
        let cuda = dense
            .filter(|dense| self.cuda_available(dense))
            .and_then(|dense| {
                let mut frequency = 1.0;
                let frequencies: Vec<_> = (0..self.params.rope_dims / 2)
                    .map(|_| {
                        let current = frequency;
                        frequency *= self.rope_frequency_scale;
                        current
                    })
                    .collect();
                CudaAttention::new(
                    dense,
                    self.offsets(),
                    self.params,
                    capacity,
                    &self.query_norm,
                    &self.key_norm,
                    &frequencies,
                )
            });
        AttentionState {
            cuda,
            ..AttentionState::default()
        }
    }

    fn check_position(&self, state: &AttentionState, position: usize) -> Result<()> {
        let cached = position
            .checked_mul(self.kv_width)
            .ok_or_else(|| invalid("Qwen4 attention cache offset overflows"))?;
        if state.keys.len() != cached || state.values.len() != cached {
            return Err(invalid("Qwen4 attention cache is out of sync"));
        }
        Ok(())
    }

    fn rope_phases(&self, position: usize) -> Vec<(f32, f32)> {
        let mut angle = position as f32;
        // The text positions of every IMRoPE section are identical.
        (0..self.params.rope_dims / 2)
            .map(|_| {
                let phase = angle.sin_cos();
                angle *= self.rope_frequency_scale;
                phase
            })
            .collect()
    }

    fn project_kv(
        &self,
        projections: &Projections<'_>,
        input: &[f32],
        phases: &[(f32, f32)],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut key = self.key.apply(projections, input)?;
        let value = self.value.apply(projections, input)?;
        for head in key.chunks_exact_mut(self.params.head_dim) {
            rms_norm(head, &self.key_norm, self.params.eps);
            rotate(head, phases);
        }
        Ok((key, value))
    }

    pub(super) fn advance(
        &self,
        projections: &Projections<'_>,
        state: &mut AttentionState,
        input: &[f32],
        position: usize,
    ) -> Result<()> {
        if let Some(cuda) = &mut state.cuda {
            return cuda.advance(input, position);
        }
        self.check_position(state, position)?;
        let (key, value) = self.project_kv(projections, input, &self.rope_phases(position))?;
        state.append(key, value);
        Ok(())
    }

    pub(super) fn apply_chunk(
        &self,
        projections: &Projections<'_>,
        state: &mut AttentionState,
        inputs: &[Vec<f32>],
        start_position: usize,
        cache_only: bool,
    ) -> Result<Vec<Vec<f32>>> {
        super::check_cancellation()?;
        if let Some(output) = state
            .cuda
            .as_mut()
            .and_then(|cuda| cuda.chunk(inputs, start_position, cache_only))
        {
            return output;
        }
        let mut outputs = Vec::new();
        for (offset, row) in inputs.iter().enumerate() {
            super::check_cancellation()?;
            let position = start_position + offset;
            if cache_only {
                self.advance(projections, state, row, position)?;
            } else {
                outputs.push(self.apply(projections, state, row, position)?);
            }
        }
        Ok(outputs)
    }
    pub(super) fn apply(
        &self,
        projections: &Projections<'_>,
        state: &mut AttentionState,
        input: &[f32],
        position: usize,
    ) -> Result<Vec<f32>> {
        if let Some(cuda) = &mut state.cuda {
            return cuda.apply(input, position);
        }
        self.check_position(state, position)?;
        let mut query_and_gate = self.query_and_gate.apply(projections, input)?;
        let phases = self.rope_phases(position);
        let (new_key, new_value) = self.project_kv(projections, input, &phases)?;
        let head_dim = self.params.head_dim;
        for group in query_and_gate.chunks_exact_mut(2 * head_dim) {
            let query = &mut group[..head_dim];
            rms_norm(query, &self.query_norm, self.params.eps);
            rotate(query, &phases);
        }
        let queries_per_kv_head = self.params.heads / self.params.kv_heads;
        let mut output = vec![0.0; self.query_width];
        let mut scores = vec![0.0; position + 1];
        for (head, (group, destination)) in query_and_gate
            .chunks_exact(2 * head_dim)
            .zip(output.chunks_exact_mut(head_dim))
            .enumerate()
        {
            let kv_offset = head / queries_per_kv_head * head_dim;
            let kv_range = kv_offset..kv_offset + head_dim;
            let (query, gate) = group.split_at(head_dim);
            let keys = state
                .keys
                .chunks_exact(self.kv_width)
                .chain(std::iter::once(new_key.as_slice()));
            for (score, key) in scores.iter_mut().zip(keys) {
                *score = dot(query, &key[kv_range.clone()]) * self.params.scale;
            }
            softmax(&mut scores);
            let values = state
                .values
                .chunks_exact(self.kv_width)
                .chain(std::iter::once(new_value.as_slice()));
            for (&score, value) in scores.iter().zip(values) {
                for (sum, &element) in destination.iter_mut().zip(&value[kv_range.clone()]) {
                    *sum += score * element;
                }
            }
            for (value, &gate) in destination.iter_mut().zip(gate) {
                *value *= sigmoid(gate);
            }
        }

        let output = self.output.apply(projections, &output)?;
        state.append(new_key, new_value);
        Ok(output)
    }
}

fn rotate(head: &mut [f32], phases: &[(f32, f32)]) {
    let half = phases.len();
    let (left, right) = head[..2 * half].split_at_mut(half);
    for ((x, y), &(sin, cos)) in left.iter_mut().zip(right).zip(phases) {
        let (original_x, original_y) = (*x, *y);
        *x = original_x * cos - original_y * sin;
        *y = original_y * cos + original_x * sin;
    }
}

fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        total += *score;
    }
    for score in scores {
        *score /= total;
    }
}

#[cfg(test)]
mod tests {
    use super::{rotate, softmax};
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn text_rope_rotates_first_dimensions_in_split_pairs() {
        let mut head = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        rotate(&mut head, &[FRAC_PI_2.sin_cos(), 0.0_f32.sin_cos()]);
        for (&actual, expected) in head.iter().zip([-3.0, 2.0, 1.0, 4.0, 5.0, 6.0]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn attention_softmax_is_stable_for_large_logits() {
        let mut scores = [1000.0, 1001.0];
        softmax(&mut scores);
        assert!((scores[0] - 0.2689414).abs() < 1e-6);
        assert!((scores[1] - 0.7310586).abs() < 1e-6);
    }
}
