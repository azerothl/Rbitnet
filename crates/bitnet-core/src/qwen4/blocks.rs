use std::sync::Arc;

use crate::error::Result;
use crate::gguf::GgufArchive;
use crate::qwen35::gdn::{gated_delta_net_step_inplace, l2_normalize_vec, silu_inplace};

use super::check_cancellation;
use super::cuda_delta::CudaDelta;
use super::cuda_dense::CudaDense;
use super::cuda_experts::{apply_shared_cuda, CudaExpertRuntime, CudaExperts, JointDescriptor};
use super::cuda_hyper::{CudaHyper, HyperDescriptor};
use super::weights::{invalid, rms_norm, sigmoid, tensor_vector, Matrix, Projections};

pub(super) struct HyperConnection {
    width: usize,
    streams: usize,
    rank: usize,
    eps: f32,
    norm: Vec<f32>,
    down: Matrix,
    up: Matrix,
    scatter: bool,
    cuda: Option<CudaHyper>,
}

impl HyperConnection {
    pub(super) fn load(
        gguf: &GgufArchive,
        prefix: &str,
        width: usize,
        streams: usize,
        rank: usize,
        eps: f32,
        scatter: bool,
    ) -> Result<Self> {
        let span = width * streams;
        let (down_name, down_rows) = if scatter {
            (format!("{prefix}_down_inject.weight"), rank + streams)
        } else {
            (format!("{prefix}_down.weight"), rank)
        };
        let norm_name = format!("{prefix}_norm.weight");
        let norm_dims = gguf
            .tensor_by_name(&norm_name)
            .map(|tensor| tensor.dimensions.as_slice())
            .ok_or_else(|| invalid(format!("Qwen4 is missing {norm_name}")))?;
        if norm_dims != [span as u64] && norm_dims != [width as u64, streams as u64] {
            return Err(invalid(format!("Qwen4 invalid {norm_name} shape")));
        }

        Ok(Self {
            width,
            streams,
            rank,
            eps,
            norm: tensor_vector(gguf, &norm_name, norm_dims)?,
            down: Matrix::load(gguf, &down_name, &[span, down_rows])?,
            up: Matrix::load(gguf, &format!("{prefix}_up.weight"), &[rank, span])?,
            scatter,
            cuda: None,
        })
    }

    pub(super) fn place_cuda(&mut self, dense: &CudaDense) {
        self.cuda = CudaHyper::load(dense, [self.down.offset(), self.up.offset()], &self.norm);
    }

    pub(super) fn mix(
        &self,
        projections: &Projections<'_>,
        residual: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(mut mixed) = self.cuda.as_ref().and_then(|cuda| {
            cuda.apply(
                residual,
                self.width,
                self.streams,
                self.eps,
                self.scatter,
                1,
            )
        }) {
            let injection = mixed.split_off(self.width);
            return Ok((mixed, injection));
        }
        let mut normalized = residual.to_vec();
        let reciprocal_streams = (self.streams as f32).recip();
        for (stream, norm) in normalized
            .chunks_exact_mut(self.width)
            .zip(self.norm.chunks_exact(self.width))
        {
            rms_norm(stream, norm, self.eps);
        }
        let mut projected = self.down.apply(projections, &normalized)?;
        projected
            .iter_mut()
            .for_each(|value| *value *= reciprocal_streams);
        let mut inject = projected.split_off(self.rank);
        silu_inplace(&mut projected);
        let gate = self.up.apply(projections, &projected)?;
        let mut mixed = vec![0.0; self.width];
        for (stream, gate) in normalized
            .chunks_exact(self.width)
            .zip(gate.chunks_exact(self.width))
        {
            for ((output, &value), &weight) in mixed.iter_mut().zip(stream).zip(gate) {
                *output += value * sigmoid(weight);
            }
        }
        mixed
            .iter_mut()
            .for_each(|value| *value *= reciprocal_streams);
        if self.scatter {
            inject
                .iter_mut()
                .for_each(|value| *value = 2.0 * sigmoid(*value));
        }
        Ok((mixed, inject))
    }

    pub(super) fn cuda_descriptor(&self) -> Option<HyperDescriptor> {
        if !self.scatter {
            return None;
        }
        self.cuda
            .as_ref()?
            .describe(self.width, self.streams, self.eps)
    }

    pub(super) fn cuda_output_descriptor(&self) -> Option<HyperDescriptor> {
        if self.scatter {
            return None;
        }
        self.cuda
            .as_ref()?
            .describe(self.width, self.streams, self.eps)
    }

    pub(super) fn cuda_chunk_available(&self) -> bool {
        self.cuda.is_some()
    }

    pub(super) fn mix_chunk(
        &self,
        projections: &Projections<'_>,
        residuals: &[Vec<f32>],
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if let Some(cuda) = &self.cuda {
            let input: Vec<f32> = residuals.iter().flatten().copied().collect();
            if let Some(output) = cuda.apply(
                &input,
                self.width,
                self.streams,
                self.eps,
                self.scatter,
                residuals.len(),
            ) {
                let stride = self.width + if self.scatter { self.streams } else { 0 };
                return Ok(output
                    .chunks_exact(stride)
                    .map(|row| {
                        let (mixed, inject) = row.split_at(self.width);
                        (mixed.to_vec(), inject.to_vec())
                    })
                    .collect());
            }
        }
        residuals
            .iter()
            .map(|row| self.mix(projections, row))
            .collect()
    }

    pub(super) fn scatter(&self, residual: &mut [f32], mixed: &[f32], inject: &[f32]) {
        for (stream, &scale) in residual.chunks_exact_mut(self.width).zip(inject) {
            for (value, &addition) in stream.iter_mut().zip(mixed) {
                *value += scale * addition;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DeltaParams {
    pub(super) taps: usize,
    pub(super) head_dim: usize,
    pub(super) key_heads: usize,
    pub(super) value_heads: usize,
    pub(super) eps: f32,
}

impl DeltaParams {
    fn key_width(self) -> usize {
        self.head_dim * self.key_heads
    }

    fn value_width(self) -> usize {
        self.head_dim * self.value_heads
    }

    fn channels(self) -> usize {
        2 * self.key_width() + self.value_width()
    }
}

pub(super) struct Delta {
    params: DeltaParams,
    qkv_gate: Matrix,
    beta_alpha: Matrix,
    conv: Vec<f32>,
    dt: Vec<f32>,
    decay: Vec<f32>,
    norm: Vec<f32>,
    output: Matrix,
}

pub(super) struct DeltaState {
    history: Vec<f32>,
    memory: Vec<f32>,
    cuda: Option<CudaDelta>,
}

impl DeltaState {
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
}

impl Delta {
    pub(super) fn load(
        gguf: &GgufArchive,
        layer: usize,
        width: usize,
        params: DeltaParams,
    ) -> Result<Self> {
        let prefix = format!("blk.{layer}");
        let channels = params.channels();
        let values = params.value_width();
        let heads = params.value_heads;
        Ok(Self {
            params,
            qkv_gate: Matrix::load(
                gguf,
                &format!("{prefix}.attn_qkv_gate.weight"),
                &[width, channels + values],
            )?,
            beta_alpha: Matrix::load(
                gguf,
                &format!("{prefix}.ssm_beta_alpha.weight"),
                &[width, 2 * heads],
            )?,
            conv: tensor_vector(
                gguf,
                &format!("{prefix}.ssm_conv1d.weight"),
                &[params.taps as u64, channels as u64],
            )?,
            dt: tensor_vector(gguf, &format!("{prefix}.ssm_dt.bias"), &[heads as u64])?,
            decay: tensor_vector(gguf, &format!("{prefix}.ssm_a"), &[heads as u64])?,
            norm: tensor_vector(
                gguf,
                &format!("{prefix}.ssm_norm.weight"),
                &[params.head_dim as u64],
            )?,
            output: Matrix::load(gguf, &format!("{prefix}.ssm_out.weight"), &[values, width])?,
        })
    }

    fn offsets(&self) -> [usize; 3] {
        [
            self.qkv_gate.offset(),
            self.beta_alpha.offset(),
            self.output.offset(),
        ]
    }

    pub(super) fn cuda_available(&self, dense: &CudaDense) -> bool {
        CudaDelta::available(dense, self.offsets())
    }

    pub(super) fn new_state(&self, dense: Option<&CudaDense>) -> DeltaState {
        let params = self.params;
        if let Some(cuda) = dense.and_then(|dense| {
            CudaDelta::new(
                dense,
                self.offsets(),
                params,
                &self.conv,
                &self.dt,
                &self.decay,
                &self.norm,
            )
        }) {
            return DeltaState {
                history: Vec::new(),
                memory: Vec::new(),
                cuda: Some(cuda),
            };
        }
        DeltaState {
            history: vec![0.0; (params.taps - 1) * params.channels()],
            memory: vec![0.0; params.value_width() * params.head_dim],
            cuda: None,
        }
    }

    pub(super) fn apply_chunk(
        &self,
        projections: &Projections<'_>,
        state: &mut DeltaState,
        inputs: &[Vec<f32>],
        position: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(outputs) = state
            .cuda
            .as_mut()
            .and_then(|cuda| cuda.apply_chunk(inputs, position))
        {
            return outputs;
        }
        inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                super::check_cancellation()?;
                self.apply(projections, state, input, position + index)
            })
            .collect()
    }

    pub(super) fn apply(
        &self,
        projections: &Projections<'_>,
        state: &mut DeltaState,
        input: &[f32],
        position: usize,
    ) -> Result<Vec<f32>> {
        if let Some(cuda) = &mut state.cuda {
            return cuda.apply(input, position);
        }
        let params = self.params;
        let channels = params.channels();
        let head_dim = params.head_dim;
        let key_width = params.key_width();
        let qkv_gate = self.qkv_gate.apply(projections, input)?;
        let (current, z) = qkv_gate.split_at(channels);
        let beta_alpha = self.beta_alpha.apply(projections, input)?;
        let (beta, alpha) = beta_alpha.split_at(params.value_heads);
        let mut convolved = vec![0.0; channels];
        for (channel, (weights, result)) in self
            .conv
            .chunks_exact(params.taps)
            .zip(&mut convolved)
            .enumerate()
        {
            for (tap, previous) in state.history.chunks_exact(channels).enumerate() {
                *result += weights[tap] * previous[channel];
            }
            *result += weights[params.taps - 1] * current[channel];
        }
        if params.taps > 1 {
            state.history.rotate_left(channels);
            let start = state.history.len() - channels;
            state.history[start..].copy_from_slice(current);
        }
        silu_inplace(&mut convolved);
        let (query_keys, values) = convolved.split_at_mut(2 * key_width);
        for head in query_keys.chunks_exact_mut(head_dim) {
            l2_normalize_vec(head, params.eps);
        }
        let (queries, keys) = query_keys.split_at(key_width);

        let mut gated_output = vec![0.0; params.value_width()];
        for (head, memory) in state
            .memory
            .chunks_exact_mut(head_dim * head_dim)
            .enumerate()
        {
            let qk = (head % params.key_heads) * head_dim;
            let v = head * head_dim;
            let log_decay = softplus(alpha[head] + self.dt[head]) * self.decay[head];
            let mut output = gated_delta_net_step_inplace(
                memory,
                &queries[qk..qk + head_dim],
                &keys[qk..qk + head_dim],
                &values[v..v + head_dim],
                &[log_decay],
                sigmoid(beta[head]),
                head_dim,
                true,
            );
            rms_norm(&mut output, &self.norm, params.eps);
            for (weight, &gate) in output.iter_mut().zip(&z[v..v + head_dim]) {
                *weight *= sigmoid(gate);
            }
            gated_output[v..v + head_dim].copy_from_slice(&output);
        }
        self.output.apply(projections, &gated_output)
    }
}

fn softplus(value: f32) -> f32 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

#[derive(Clone, Copy)]
pub(super) struct ExpertParams {
    pub(super) count: usize,
    pub(super) used: usize,
    pub(super) hidden: usize,
    pub(super) shared_hidden: usize,
    pub(super) scale: f32,
}

pub(super) struct Experts {
    params: ExpertParams,
    router: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    shared_router: Matrix,
    shared_gate: Matrix,
    shared_up: Matrix,
    shared_down: Matrix,
    cuda: Option<CudaExperts>,
}

impl Experts {
    pub(super) fn load(
        gguf: &GgufArchive,
        layer: usize,
        width: usize,
        params: ExpertParams,
    ) -> Result<Self> {
        let name = |suffix| format!("blk.{layer}.ffn_{suffix}.weight");
        let routed = &[width, params.hidden, params.count];
        Ok(Self {
            params,
            router: Matrix::load(gguf, &name("gate_inp"), &[width, params.count])?,
            gate: Matrix::load(gguf, &name("gate_exps"), routed)?,
            up: Matrix::load(gguf, &name("up_exps"), routed)?,
            down: Matrix::load(
                gguf,
                &name("down_exps"),
                &[params.hidden, width, params.count],
            )?,
            shared_router: Matrix::load(gguf, &name("gate_inp_shexp"), &[width])?,
            shared_gate: Matrix::load(gguf, &name("gate_shexp"), &[width, params.shared_hidden])?,
            shared_up: Matrix::load(gguf, &name("up_shexp"), &[width, params.shared_hidden])?,
            shared_down: Matrix::load(gguf, &name("down_shexp"), &[params.shared_hidden, width])?,
            cuda: None,
        })
    }

    pub(super) fn place_cuda(
        &mut self,
        runtime: Arc<CudaExpertRuntime>,
        archive: Arc<GgufArchive>,
        layer: usize,
        remaining: usize,
    ) -> Result<usize> {
        self.cuda = CudaExperts::load(runtime, archive, layer, self.params.count, remaining)?;
        Ok(self.cuda.as_ref().map_or(0, CudaExperts::resident_bytes))
    }

    pub(super) fn place_joint_cuda(
        &mut self,
        dense: &CudaDense,
        archive: &Arc<GgufArchive>,
        layer: usize,
        remaining: usize,
    ) -> Result<Option<usize>> {
        let Some(cuda) = &mut self.cuda else {
            return Ok(None);
        };
        cuda.place_joint(
            dense,
            archive,
            layer,
            [
                self.shared_gate.offset(),
                self.shared_up.offset(),
                self.shared_down.offset(),
            ],
            self.params,
            remaining,
        )
    }

    pub(super) fn stack_descriptor(&self) -> Option<JointDescriptor> {
        self.cuda.as_ref()?.stack_descriptor()
    }

    pub(super) fn with_joint_descriptor(
        &self,
        callback: impl FnOnce(&JointDescriptor) -> Option<Result<()>>,
    ) -> Option<Result<()>> {
        self.cuda.as_ref()?.with_joint_descriptor(callback)
    }

    pub(super) fn apply(&self, projections: &Projections<'_>, input: &[f32]) -> Result<Vec<f32>> {
        if let Some(output) = self.cuda.as_ref().and_then(|cuda| cuda.apply_joint(input)) {
            return output;
        }
        let scores = self.router.apply(projections, input)?;
        let mut ranked: Vec<usize> = (0..scores.len()).collect();
        ranked.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let selected = &ranked[..self.params.used];
        let largest = scores[selected[0]];
        let probabilities: Vec<_> = selected
            .iter()
            .map(|&expert| (scores[expert] - largest).exp())
            .collect();
        let scaling = self.params.scale / probabilities.iter().sum::<f32>();
        let weights: Vec<f32> = probabilities.into_iter().map(|p| p * scaling).collect();
        let mut routed = if let Some(cuda) = &self.cuda {
            cuda.apply(input, selected, &weights)?
        } else {
            self.apply_routed_cpu(projections.archive, input, selected, &weights)?
        };

        let shared = if let Some(output) = projections.cuda.and_then(|dense| {
            apply_shared_cuda(
                dense,
                [
                    self.shared_gate.offset(),
                    self.shared_up.offset(),
                    self.shared_down.offset(),
                ],
                input,
            )
        }) {
            output?
        } else {
            let mut gate = self.shared_gate.apply(projections, input)?;
            let up = self.shared_up.apply(projections, input)?;
            swiglu(&mut gate, &up);
            self.shared_down.apply(projections, &gate)?
        };
        let weight = sigmoid(self.shared_router.apply(projections, input)?[0]);
        for (sum, &value) in routed.iter_mut().zip(&shared) {
            *sum += weight * value;
        }
        Ok(routed)
    }

    pub(super) fn apply_chunk(
        &self,
        projections: &Projections<'_>,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        check_cancellation()?;
        if let Some(output) = self.cuda.as_ref().and_then(|cuda| cuda.apply_chunk(inputs)) {
            let output = output?;
            check_cancellation()?;
            return Ok(output);
        }
        inputs
            .iter()
            .map(|input| {
                check_cancellation()?;
                self.apply(projections, input)
            })
            .collect()
    }

    fn apply_routed_cpu(
        &self,
        gguf: &GgufArchive,
        input: &[f32],
        selected: &[usize],
        weights: &[f32],
    ) -> Result<Vec<f32>> {
        let mut routed = vec![0.0; input.len()];
        for (&expert, &weight) in selected.iter().zip(weights) {
            let mut gate = self.gate.apply_slab(gguf, input, expert)?;
            let up = self.up.apply_slab(gguf, input, expert)?;
            swiglu(&mut gate, &up);
            let down = self.down.apply_slab(gguf, &gate, expert)?;
            for (sum, &value) in routed.iter_mut().zip(&down) {
                *sum += weight * value;
            }
        }
        Ok(routed)
    }
}

fn swiglu(gate: &mut [f32], values: &[f32]) {
    silu_inplace(gate);
    for (gate, &value) in gate.iter_mut().zip(values) {
        *gate *= value;
    }
}
