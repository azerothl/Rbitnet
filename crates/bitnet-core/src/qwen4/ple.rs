//! Qwen4 per-layer n-gram embeddings and their sequence-local convolution.

use std::sync::Arc;

use crate::error::{BitNetError, Result};
use crate::ggml::{decode_row_to_f32, ggml_row_size, tensor_to_f32, QuantMatvecKernel};
use crate::gguf::{GgufArchive, GgufTensorInfo, GgufValue};

use super::cuda_dense::CudaDense;
use super::cuda_ple::{
    CudaPle, CudaPleDevice, CudaPleDeviceConfig, CudaPleDeviceDescriptor, CudaPleHistory,
};

const TABLE: &str = "per_layer_token_embd.weight";
const SCALE: &str = "per_layer_token_embd.scale";

pub(super) struct Ple {
    trunk: Arc<GgufArchive>,
    table: Arc<GgufArchive>,
    rows: GgufTensorInfo,
    row_bytes: usize,
    head_width: usize,
    table_scale: f32,
    layer: usize,
    width: usize,
    residual_width: usize,
    rms_eps: f32,
    hash: PleHash,
    key: GgufTensorInfo,
    value: GgufTensorInfo,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    conv_kernel: usize,
    conv_weights: Vec<f32>,
    history_steps: usize,
    device: Option<CudaPleDevice>,
}

pub(super) struct PleState {
    previous: Vec<u32>,
    history: Vec<f32>,
    oldest: usize,
    device_history: Option<CudaPleHistory>,
    history_on_device: bool,
    tap_offsets: Vec<usize>,
    rows: Vec<usize>,
    embedding: Vec<f32>,
    normalized: Vec<f32>,
    gated: Vec<f32>,
}

pub(super) struct PleDeviceChunk {
    descriptor: CudaPleDeviceDescriptor,
    embeddings: Vec<f32>,
    previous: Vec<u32>,
    count: usize,
}

impl PleDeviceChunk {
    pub(super) fn descriptor(&self) -> &CudaPleDeviceDescriptor {
        &self.descriptor
    }
}

struct PleHash {
    eos: u32,
    heads_per_ngram: usize,
    multipliers: Vec<u64>,
    bins: Vec<(u64, u64)>, // (row offset, vocabulary size)
}

impl PleHash {
    // Predecessors are newest first; EOS cuts off its older predecessors.
    fn rows(&self, token: u32, previous: &[u32], output: &mut [usize]) {
        let mut mixed = u64::from(token).wrapping_mul(self.multipliers[0]);
        let mut past_eos = false;
        let groups = self.bins.chunks_exact(self.heads_per_ngram);
        let outputs = output.chunks_exact_mut(self.heads_per_ngram);
        for (((&token, &multiplier), bins), output) in previous
            .iter()
            .zip(&self.multipliers[1..])
            .zip(groups)
            .zip(outputs)
        {
            past_eos |= token == self.eos;
            let token = if past_eos { self.eos } else { token };
            mixed ^= u64::from(token).wrapping_mul(multiplier);
            for (&(offset, vocab), row) in bins.iter().zip(output) {
                *row = (offset + mixed % vocab) as usize;
            }
        }
    }
}

impl Ple {
    pub(super) fn load(
        trunk: Arc<GgufArchive>,
        table: Arc<GgufArchive>,
        width: usize,
        stream_count: usize,
        rms_eps: f32,
    ) -> Result<Option<Self>> {
        let layer = match trunk.metadata.get("qwen4exp.ple.layers") {
            None => return Ok(None),
            Some(GgufValue::Array(layers)) if layers.is_empty() => return Ok(None),
            Some(GgufValue::Array(layers)) if layers.len() == 1 => {
                usize::try_from(as_u64(&layers[0], "qwen4exp.ple.layers")?)
                    .map_err(|_| invalid("layer number overflow"))?
            }
            _ => return Err(invalid("expected one qwen4exp.ple.layers entry")),
        };
        let size = |key| usize::try_from(integer(&trunk, key)?).map_err(|_| invalid(key));
        if layer >= size("qwen4exp.block_count")? {
            return Err(invalid("layer is outside qwen4exp.block_count"));
        }
        let eos = u32::try_from(integer(&trunk, "qwen4exp.ple.eos_token_id")?)
            .map_err(|_| invalid("eos_token_id exceeds u32"))?;
        let ngram = size("qwen4exp.ple.ngram_size")?;
        let heads_per_ngram = size("qwen4exp.ple.heads_per_ngram")?;
        let head_count = ngram
            .checked_sub(1)
            .and_then(|n| n.checked_mul(heads_per_ngram))
            .filter(|&n| n != 0)
            .ok_or_else(|| invalid("invalid n-gram size or head count"))?;
        let head_width = size("qwen4exp.embedding_length_per_layer_input")?;
        let conv_kernel = size("qwen4exp.ple.conv_kernel")?;
        if head_width == 0 || conv_kernel == 0 || width == 0 || stream_count == 0 {
            return Err(invalid("zero PLE dimension"));
        }
        let residual_width = checked_mul(width, stream_count)?;
        let input_width = checked_mul(head_width, head_count)?;
        let history_steps = checked_mul(conv_kernel - 1, ngram)?;
        checked_mul(history_steps, residual_width)?;
        let multipliers = array(&trunk, "qwen4exp.ple.layer_multipliers", ngram)?;
        let offsets = array(&trunk, "qwen4exp.ple.head_offsets", head_count)?;
        let vocabs = array(&trunk, "qwen4exp.ple.head_vocab_sizes", head_count)?;

        let rows = tensor(&table, TABLE)?.clone();
        if rows.dimensions.len() != 2 || rows.dimensions[0] != head_width as u64 {
            return Err(invalid("invalid n-gram table shape"));
        }
        let bins = offsets.into_iter().zip(vocabs).collect::<Vec<_>>();
        let row_limit = rows.dimensions[1].min(i32::MAX as u64);
        for &(offset, vocab) in &bins {
            if vocab == 0
                || offset
                    .checked_add(vocab)
                    .map_or(true, |end| end > row_limit)
            {
                return Err(invalid("n-gram head range exceeds its table"));
            }
        }
        // Slicing the mmap verifies the tensor range without faulting in the table.
        table.tensor_payload(&rows)?;
        let row_bytes = ggml_row_size(rows.ggml_type, head_width as u64)?;
        let scale = table
            .tensor_by_name(SCALE)
            .map(|t| (&table, t))
            .or_else(|| trunk.tensor_by_name(SCALE).map(|t| (&trunk, t)));
        let table_scale = match scale {
            Some((archive, scale)) if scale.dimensions == [1] && scale.ggml_type == 0 => {
                tensor_to_f32(archive.tensor_payload(scale)?, 0, &[1])?[0]
            }
            Some(_) => return Err(invalid("n-gram table scale must be a scalar F32")),
            None => 1.0,
        };

        let name = |suffix| format!("blk.{layer}.ple_{suffix}.weight");
        let projection = |suffix, outputs| -> Result<_> {
            let tensor = tensor(&trunk, &name(suffix))?;
            if tensor.dimensions != [input_width as u64, outputs as u64] {
                return Err(invalid(format!("unexpected {} shape", tensor.name)));
            }
            trunk.tensor_payload(tensor)?;
            Ok(tensor.clone())
        };
        let norm = |suffix| -> Result<_> {
            let tensor = tensor(&trunk, &name(suffix))?;
            if tensor.dimensions != [residual_width as u64]
                && tensor.dimensions != [width as u64, stream_count as u64]
            {
                return Err(invalid(format!("unexpected {} shape", tensor.name)));
            }
            tensor_to_f32(
                trunk.tensor_payload(tensor)?,
                tensor.ggml_type,
                &tensor.dimensions,
            )
        };
        let conv = tensor(&trunk, &name("conv1d"))?;
        if conv.dimensions != [conv_kernel as u64, residual_width as u64] {
            return Err(invalid(format!("unexpected {} shape", conv.name)));
        }
        let conv_weights = tensor_to_f32(
            trunk.tensor_payload(conv)?,
            conv.ggml_type,
            &conv.dimensions,
        )?;
        let key = projection("key", residual_width)?;
        let value = projection("value", width)?;
        let key_norm = norm("norm_key")?;
        let query_norm = norm("norm_query")?;
        let conv_norm = norm("norm_conv")?;
        Ok(Some(Self {
            trunk,
            table,
            rows,
            row_bytes,
            head_width,
            table_scale,
            layer,
            width,
            residual_width,
            rms_eps,
            hash: PleHash {
                eos,
                heads_per_ngram,
                multipliers,
                bins,
            },
            key,
            value,
            key_norm,
            query_norm,
            conv_norm,
            conv_kernel,
            conv_weights,
            history_steps,
            device: None,
        }))
    }

    pub(super) fn layer(&self) -> usize {
        self.layer
    }

    pub(super) fn place_device(&mut self, dense: &CudaDense) {
        fn config(ple: &Ple) -> Option<CudaPleDeviceConfig> {
            Some(CudaPleDeviceConfig {
                width: ple.width.try_into().ok()?,
                streams: (ple.residual_width / ple.width).try_into().ok()?,
                taps: ple.conv_kernel.try_into().ok()?,
                dilation: ple.hash.multipliers.len().try_into().ok()?,
                epsilon: ple.rms_eps,
            })
        }
        self.device = config(self).and_then(|config| {
            CudaPleDevice::load(
                dense,
                [self.key.offset, self.value.offset],
                config,
                [&self.key_norm, &self.query_norm, &self.conv_norm],
                &self.conv_weights,
            )
        });
    }

    pub(super) fn new_state(&self) -> PleState {
        PleState {
            previous: vec![self.hash.eos; self.hash.multipliers.len() - 1],
            history: vec![0.0; self.history_steps * self.residual_width],
            oldest: 0,
            device_history: None,
            history_on_device: false,
            tap_offsets: vec![0; self.conv_kernel - 1],
            rows: vec![0; self.hash.bins.len()],
            embedding: vec![0.0; self.hash.bins.len() * self.head_width],
            normalized: vec![0.0; self.residual_width],
            gated: vec![0.0; self.residual_width],
        }
    }

    /// Gather a tentative chunk. Only a successful native stack publishes the
    /// updated token predecessors and convolution cursor via commit.
    pub(super) fn device_available(&self) -> bool {
        self.device.is_some()
    }

    pub(super) fn prepare_device_chunk(
        &self,
        state: &mut PleState,
        tokens: &[u32],
    ) -> Result<Option<PleDeviceChunk>> {
        let Some(device) = &self.device else {
            return Ok(None);
        };
        if !(1..=super::prefill::MAX_RESIDENT_CHUNK_TOKENS).contains(&tokens.len()) {
            return Ok(None);
        }
        if !state.history.is_empty() && !state.history_on_device {
            if state.device_history.is_none() {
                state.device_history = device.allocate_history(state.history.len());
            }
            let Some(history) = &state.device_history else {
                return Ok(None);
            };
            if !device.upload_history(history, &state.history) {
                return Ok(None);
            }
        }

        let mut previous = state.previous.clone();
        let input_width = state.embedding.len();
        let mut embeddings = vec![0.0; tokens.len() * input_width];
        for (&token, embedding) in tokens.iter().zip(embeddings.chunks_exact_mut(input_width)) {
            super::check_cancellation()?;
            self.gather(token, &previous, &mut state.rows, embedding)?;
            Self::advance_previous(&mut previous, token);
        }
        let Some(descriptor) =
            device.describe(state.device_history.as_ref(), state.oldest, &embeddings)
        else {
            return Ok(None);
        };
        Ok(Some(PleDeviceChunk {
            descriptor,
            embeddings,
            previous,
            count: tokens.len(),
        }))
    }

    pub(super) fn commit_device_chunk(&self, state: &mut PleState, chunk: PleDeviceChunk) {
        state.previous = chunk.previous;
        if self.history_steps != 0 {
            state.oldest = (state.oldest + chunk.count) % self.history_steps;
            state.history_on_device = true;
        }
        crate::perf::record_gpu_transfer(
            std::mem::size_of_val(chunk.embeddings.as_slice()) as u64,
            0,
            2 * chunk.count as u64,
        );
    }

    fn restore_host_history(&self, state: &mut PleState) -> Result<()> {
        if !state.history_on_device {
            return Ok(());
        }
        if !self
            .device
            .as_ref()
            .zip(state.device_history.as_ref())
            .is_some_and(|(device, history)| device.download_history(history, &mut state.history))
        {
            return Err(BitNetError::Inference(
                "Qwen4 CUDA PLE history download failed".into(),
            ));
        }
        state.history_on_device = false;
        Ok(())
    }

    pub(super) fn apply(
        &self,
        state: &mut PleState,
        token_id: u32,
        residual: &mut [f32],
        cuda: Option<&CudaDense>,
    ) -> Result<()> {
        if residual.len() != self.residual_width {
            return Err(BitNetError::Inference(
                "Qwen4 PLE residual width mismatch".into(),
            ));
        }
        self.restore_host_history(state)?;
        self.gather(
            token_id,
            &state.previous,
            &mut state.rows,
            &mut state.embedding,
        )?;
        let kernel = QuantMatvecKernel::cpu_parallel();
        let project = |tensor: &GgufTensorInfo, outputs| {
            if let Some(result) = cuda.and_then(|cuda| {
                usize::try_from(tensor.offset)
                    .ok()
                    .and_then(|offset| cuda.project(offset, &state.embedding))
            }) {
                return result;
            }
            kernel.matvec_payload(
                tensor.ggml_type,
                self.trunk.tensor_payload(tensor)?,
                &state.embedding,
                state.embedding.len(),
                outputs,
            )
        };
        let key = project(&self.key, self.residual_width)?;
        let value = project(&self.value, self.width)?;
        self.apply_projected(state, residual, &key, &value);
        Self::advance_previous(&mut state.previous, token_id);
        Ok(())
    }

    pub(super) fn apply_chunk(
        &self,
        state: &mut PleState,
        tokens: &[u32],
        residuals: &mut [Vec<f32>],
        cuda: Option<&CudaDense>,
    ) -> Result<()> {
        if tokens.len() != residuals.len()
            || residuals.iter().any(|row| row.len() != self.residual_width)
        {
            return Err(BitNetError::Inference(
                "Qwen4 PLE chunk shape mismatch".into(),
            ));
        }
        self.restore_host_history(state)?;
        if let Some(cuda) =
            cuda.and_then(|dense| CudaPle::load(dense, self.key.offset, self.value.offset))
        {
            let mut previous = state.previous.clone();
            let input_width = state.embedding.len();
            let mut input = vec![0.0; input_width * tokens.len()];
            for (&token, embedding) in tokens.iter().zip(input.chunks_exact_mut(input_width)) {
                super::check_cancellation()?;
                self.gather(token, &previous, &mut state.rows, embedding)?;
                Self::advance_previous(&mut previous, token);
            }
            if let Some(output) = cuda.project(&input, tokens.len()).transpose()? {
                let (keys, values) = output.split_at(tokens.len() * self.residual_width);
                for ((residual, key), value) in residuals
                    .iter_mut()
                    .zip(keys.chunks_exact(self.residual_width))
                    .zip(values.chunks_exact(self.width))
                {
                    super::check_cancellation()?;
                    self.apply_projected(state, residual, key, value);
                }
                state.previous = previous;
                return Ok(());
            }
        }
        for (&token, residual) in tokens.iter().zip(residuals) {
            super::check_cancellation()?;
            self.apply(state, token, residual, cuda)?;
        }
        Ok(())
    }

    fn gather(
        &self,
        token: u32,
        previous: &[u32],
        rows: &mut [usize],
        embedding: &mut [f32],
    ) -> Result<()> {
        self.hash.rows(token, previous, rows);
        let payload = self.table.tensor_payload(&self.rows)?;
        for (&row, output) in rows.iter().zip(embedding.chunks_exact_mut(self.head_width)) {
            // Every range was checked against the backing tensor during load.
            let start = row * self.row_bytes;
            decode_row_to_f32(
                self.rows.ggml_type,
                &payload[start..start + self.row_bytes],
                output,
            )?;
            if self.table_scale != 1.0 {
                for x in output {
                    *x *= self.table_scale;
                }
            }
        }

        Ok(())
    }

    fn apply_projected(
        &self,
        state: &mut PleState,
        residual: &mut [f32],
        key: &[f32],
        value: &[f32],
    ) {
        let score_scale = (self.width as f32).sqrt().recip();
        for start in (0..self.residual_width).step_by(self.width) {
            let range = start..start + self.width;
            let key_stream = &key[range.clone()];
            let query_stream = &residual[range.clone()];
            let key_scale = rms_scale(key_stream, self.rms_eps);
            let query_scale = rms_scale(query_stream, self.rms_eps);
            let score = key_stream
                .iter()
                .zip(query_stream)
                .enumerate()
                .map(|(i, (&k, &q))| {
                    let k = k * key_scale * self.key_norm[start + i];
                    let q = q * query_scale * self.query_norm[start + i];
                    k * q
                })
                .sum::<f32>()
                * score_scale;
            let sign = (score > 0.0) as i32 - (score < 0.0) as i32;
            let gate_logit = sign as f32 * score.abs().max(1e-6).sqrt();
            let gate = sigmoid(gate_logit);
            let gated = &mut state.gated[range.clone()];
            for (dst, src) in gated.iter_mut().zip(value) {
                *dst = src * gate;
            }
            let scale = rms_scale(gated, self.rms_eps);
            for (i, dst) in state.normalized[range].iter_mut().enumerate() {
                *dst = gated[i] * scale * self.conv_norm[start + i];
            }
        }

        let dilation = self.hash.multipliers.len();
        // Physical slots form a ring, while convolution taps use token order.
        for (tap, offset) in state.tap_offsets.iter_mut().enumerate() {
            let row = (state.oldest + tap * dilation) % self.history_steps;
            *offset = row * self.residual_width;
        }
        for (i, hidden) in residual.iter_mut().enumerate() {
            let weights = &self.conv_weights[i * self.conv_kernel..(i + 1) * self.conv_kernel];
            let past = weights[..self.conv_kernel - 1]
                .iter()
                .zip(&state.tap_offsets)
                .map(|(weight, offset)| weight * state.history[offset + i])
                .sum::<f32>();
            let conv = past + weights[self.conv_kernel - 1] * state.normalized[i];
            *hidden += state.gated[i] + conv * sigmoid(conv);
        }
        if self.history_steps > 0 {
            let start = state.oldest * self.residual_width;
            state.history[start..start + self.residual_width].copy_from_slice(&state.normalized);
            state.oldest = (state.oldest + 1) % self.history_steps;
        }
    }

    fn advance_previous(previous: &mut [u32], token: u32) {
        previous.rotate_right(1);
        previous[0] = token;
    }
}

fn integer(archive: &GgufArchive, key: &str) -> Result<u64> {
    let value = archive
        .metadata
        .get(key)
        .ok_or_else(|| invalid(format!("missing {key}")))?;
    as_u64(value, key)
}

fn array(archive: &GgufArchive, key: &str, required: usize) -> Result<Vec<u64>> {
    match archive.metadata.get(key) {
        Some(GgufValue::Array(values)) if values.len() >= required => values[..required]
            .iter()
            .map(|value| as_u64(value, key))
            .collect(),
        _ => Err(invalid(format!("missing or too few entries in {key}"))),
    }
}

fn as_u64(value: &GgufValue, key: &str) -> Result<u64> {
    match *value {
        GgufValue::U8(n) => Ok(n.into()),
        GgufValue::U16(n) => Ok(n.into()),
        GgufValue::U32(n) => Ok(n.into()),
        GgufValue::U64(n) => Ok(n),
        GgufValue::I32(n) if n >= 0 => Ok(n as u64),
        GgufValue::I64(n) if n >= 0 => Ok(n as u64),
        _ => Err(invalid(format!("expected a nonnegative integer for {key}"))),
    }
}

fn tensor<'a>(archive: &'a GgufArchive, name: &str) -> Result<&'a GgufTensorInfo> {
    archive
        .tensor_by_name(name)
        .ok_or_else(|| invalid(format!("missing {name}")))
}

fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("dimension overflow"))
}

fn invalid(message: impl std::fmt::Display) -> BitNetError {
    BitNetError::InvalidGguf(format!("Qwen4 PLE: {message}"))
}

#[inline]
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip()
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_bigram_and_trigram_heads_and_respects_eos_boundary() {
        let hash = PleHash {
            eos: 3,
            heads_per_ngram: 2,
            multipliers: vec![u64::MAX - 2, 5, 11],
            bins: vec![(0, 7), (10, 11), (30, 13), (50, 23)],
        };
        let mut rows = [0; 4];
        hash.rows(7, &[2, 8], &mut rows);
        assert_eq!(rows, [6, 17, 40, 54]);
        hash.rows(7, &[3, 8], &mut rows);
        assert_eq!(rows, [2, 20, 39, 66]);
        hash.rows(7, &[3, 3], &mut rows);
        assert_eq!(rows, [2, 20, 39, 66]);
        hash.rows(3, &[2, 8], &mut rows);
        assert_eq!(rows, [6, 12, 33, 57]);
    }
}
