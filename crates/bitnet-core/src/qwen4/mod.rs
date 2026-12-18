//! Qwen4 text inference. Causal dense attention visits the same tokens as
//! Qwen Sparse Attention while the visible history fits in the indexer budget.

mod attention;
mod blocks;
mod cuda_delta;
mod cuda_dense;
mod cuda_experts;
mod cuda_head;
mod cuda_hyper;
mod cuda_ple;
mod cuda_segment;
mod ple;
mod prefill;
mod weights;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rand::{rngs::StdRng, SeedableRng};

use crate::backend::BackendKind;
use crate::cancel::inference_cancelled;
use crate::context_capacity::{capacity_from_env, check_request};
use crate::error::{BitNetError, Result};
use crate::gguf::{open_qwen4_ple_shard, GgufArchive, GgufValue};
use crate::loaders::prompt_tokenizer::LoadedPromptTokenizer;
use crate::loaders::tokenizer::{resolve_tokenizer_path, resolve_tokenizer_path_for_load};
use crate::model::ModelExecutor;
use crate::native::weights::Weights;
use crate::sampling::{logit_top_enabled, sample_token, SamplingOptions};
use crate::scheduler::{InferenceOutput, InferenceStats};
use crate::stream::{emit_text_delta, StreamEvent};
use crate::timings::{GenerationFinishReason, PhaseTimings};

use attention::{Attention, AttentionParams, AttentionState};
use blocks::{Delta, DeltaParams, DeltaState, ExpertParams, Experts, HyperConnection};
use cuda_dense::CudaDense;
use cuda_experts::CudaExpertRuntime;
use cuda_head::{CudaHead, Prediction};
use ple::{Ple, PleState};
use weights::{float, invalid, number, Matrix, Projections};

const ARCHITECTURE: &str = "qwen4exp";
type Callback<'a> = &'a mut (dyn FnMut(StreamEvent) -> Result<()> + Send);

pub(crate) fn build_executor(
    backend: BackendKind,
    archive: Arc<GgufArchive>,
    path: &Path,
    isolated_from_env: bool,
    tokenizer_override: Option<&Path>,
) -> Result<Box<dyn ModelExecutor>> {
    if !matches!(backend, BackendKind::Cpu | BackendKind::Hybrid) {
        return Err(BitNetError::Inference(
            "Qwen4 requires RBITNET_BACKEND=cpu or hybrid".into(),
        ));
    }
    let tokenizer = if isolated_from_env {
        resolve_tokenizer_path_for_load(path, tokenizer_override)?
    } else {
        resolve_tokenizer_path(path)?
    };
    Ok(Box::new(Executor {
        tokenizer: LoadedPromptTokenizer::from_path_for_gguf(&tokenizer, &archive)?,
        model: Model::load(path, archive, backend)?,
    }))
}

struct Executor {
    model: Model,
    tokenizer: LoadedPromptTokenizer,
}

struct Model {
    archive: Arc<GgufArchive>,
    capacity: usize,
    width: usize,
    streams: usize,
    embedding: Matrix,
    blocks: Vec<Block>,
    head: HyperConnection,
    output: Matrix,
    cuda: Option<CudaPlacement>,
    ple: Option<Ple>,
}

struct CudaPlacement {
    weights: Weights,
    output_name: &'static str,
    expert_bytes: usize,
    expert_layers: usize,
    dense: Option<CudaDense>,
    head: Option<CudaHead>,
}

struct Block {
    attn_mix: HyperConnection,
    mixer: Mixer,
    ffn_mix: HyperConnection,
    experts: Experts,
}

enum Mixer {
    Delta(Delta),
    Attention(Attention),
}

enum MixerState {
    Delta(DeltaState),
    Attention(AttentionState),
}

struct Sequence {
    blocks: Vec<MixerState>,
    ple: Option<PleState>,
}

impl Block {
    fn apply_mixer(
        &self,
        projections: &Projections<'_>,
        state: &mut MixerState,
        input: &[f32],
        position: usize,
        cache_only: bool,
    ) -> Result<Option<Vec<f32>>> {
        match (&self.mixer, state) {
            (Mixer::Delta(delta), MixerState::Delta(state)) => {
                let output = delta.apply(projections, state, input, position)?;
                Ok((!cache_only).then_some(output))
            }
            (Mixer::Attention(attention), MixerState::Attention(state)) => {
                if cache_only {
                    attention.advance(projections, state, input, position)?;
                    return Ok(None);
                }
                attention
                    .apply(projections, state, input, position)
                    .map(Some)
            }
            _ => unreachable!("sequence state follows the model's mixer order"),
        }
    }
}

impl Model {
    fn load(path: &Path, archive: Arc<GgufArchive>, backend: BackendKind) -> Result<Self> {
        let q = |key| number(&archive, key);
        let width = q("embedding_length")?;
        let streams = q("hyper_connection.count")?;
        let rank = q("hyper_connection.low_rank")?;
        let span = width
            .checked_mul(streams)
            .ok_or_else(|| invalid("Qwen4 residual width overflows"))?;
        if streams < 2 || rank.checked_add(streams).is_none() {
            return Err(invalid("Qwen4 hyper-connection dimensions are invalid"));
        }
        let eps = float(&archive, "attention.layer_norm_rms_epsilon")
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| invalid("Qwen4 RMS epsilon is missing or invalid"))?;
        let all_layers = q("block_count")?;
        let mtp_layers = archive
            .metadata_u64("qwen4exp.nextn_predict_layers")
            .unwrap_or(0);
        let layers = usize::try_from(mtp_layers)
            .ok()
            .and_then(|mtp| all_layers.checked_sub(mtp))
            .filter(|&layers| layers > 0 && layers <= archive.tensor_count())
            .ok_or_else(|| invalid("Qwen4 trunk layer count is invalid"))?;
        let recurrent = recurrence(&archive, layers)?;
        let expert = ExpertParams {
            count: q("expert_count")?,
            used: q("expert_used_count")?,
            hidden: q("expert_feed_forward_length")?,
            shared_hidden: q("expert_shared_feed_forward_length")?,
            scale: float(&archive, "expert_weights_scale")
                .filter(|value| *value != 0.0)
                .unwrap_or(1.0),
        };
        if expert.used > expert.count || !expert.scale.is_finite() {
            return Err(invalid("Qwen4 router dimensions or scale are invalid"));
        }
        let delta = DeltaParams {
            taps: q("ssm.conv_kernel")?,
            head_dim: q("ssm.state_size")?,
            key_heads: q("ssm.group_count")?,
            value_heads: q("ssm.time_step_rank")?,
            eps,
        };
        let delta_values = q("ssm.inner_size")?;
        let delta_channels = delta
            .head_dim
            .checked_mul(delta.key_heads)
            .and_then(|key_width| key_width.checked_mul(2))
            .and_then(|key_widths| key_widths.checked_add(delta_values))
            .ok_or_else(|| invalid("Qwen4 DeltaNet channels overflow"))?;
        if delta.head_dim.checked_mul(delta.value_heads) != Some(delta_values)
            || delta_channels.checked_add(delta_values).is_none()
            || delta_values.checked_mul(delta.head_dim).is_none()
            || delta_channels.checked_mul(delta.taps).is_none()
            || delta.value_heads % delta.key_heads != 0
        {
            return Err(invalid("Qwen4 DeltaNet dimensions are invalid"));
        }
        let attn_shape = AttentionParams {
            heads: q("attention.head_count")?,
            kv_heads: q("attention.head_count_kv")?,
            head_dim: q("attention.key_length")?,
            rope_dims: q("rope.dimension_count")?,
            rope_theta: float(&archive, "rope.freq_base")
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| invalid("Qwen4 RoPE frequency is missing or invalid"))?,
            eps,
            scale: float(&archive, "attention.scale").unwrap_or(0.0),
        };
        if attn_shape.head_dim != q("attention.value_length")? {
            return Err(invalid("Qwen4 key and value head dimensions must match"));
        }
        let context = q("context_length")?;
        let budget = q("attention.indexer.top_k")?;
        let capacity = capacity_from_env(context, budget, Some(budget))?;
        let vocab = archive
            .tensor_by_name("token_embd.weight")
            .and_then(|tensor| tensor.dimensions.get(1))
            .and_then(|&vocab| usize::try_from(vocab.min(u32::MAX.into())).ok())
            .filter(|&vocab| vocab > 0)
            .ok_or_else(|| invalid("Qwen4 vocab dimensions are invalid"))?;
        let embedding = Matrix::load(&archive, "token_embd.weight", &[width, vocab])?;
        let output_name = if archive.tensor_by_name("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = Matrix::load(&archive, output_name, &[width, vocab])?;
        let mut head =
            HyperConnection::load(&archive, "output_hc", width, streams, rank, eps, false)?;
        let companion = open_qwen4_ple_shard(path, &archive)?
            .map(Arc::new)
            .unwrap_or_else(|| Arc::clone(&archive));
        let mut ple = Ple::load(Arc::clone(&archive), companion, width, streams, eps)?;
        let ple_layer = ple.as_ref().map(Ple::layer);
        if ple_layer.is_some_and(|layer| layer >= layers) {
            return Err(invalid("Qwen4 PLE layer is outside the trunk"));
        }
        let mut blocks = recurrent
            .into_iter()
            .enumerate()
            .map(|(layer, recurrent)| {
                let attn = format!("blk.{layer}.hc_attn");
                let ffn = format!("blk.{layer}.hc_ffn");
                Ok(Block {
                    attn_mix: HyperConnection::load(
                        &archive, &attn, width, streams, rank, eps, true,
                    )?,
                    mixer: if recurrent {
                        Mixer::Delta(Delta::load(&archive, layer, width, delta)?)
                    } else {
                        Mixer::Attention(Attention::load(&archive, layer, width, attn_shape)?)
                    },
                    ffn_mix: HyperConnection::load(
                        &archive, &ffn, width, streams, rank, eps, true,
                    )?,
                    experts: Experts::load(&archive, layer, width, expert)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let cuda = if backend == BackendKind::Hybrid {
            let runtime = CudaExpertRuntime::load(width, expert.hidden, expert.used)?
                .ok_or_else(|| BitNetError::Inference(
                    "Qwen4 hybrid requires the grouped I-quant kernels in the native CUDA library".into(),
                ))?;
            let weights = Weights::new(Arc::clone(&archive), backend)?;
            let output_weights = weights.device_matrix(output_name).ok_or_else(|| {
                BitNetError::Inference(
                    "Qwen4 hybrid requires enough VRAM for the output projection".into(),
                )
            })?;
            let mut remaining = weights
                .residency_budget_bytes
                .saturating_sub(weights.resident_bytes);
            let mut expert_bytes = 0;
            let mut expert_layers = 0;
            for (layer, block) in blocks.iter_mut().enumerate() {
                let size = block.experts.place_cuda(
                    Arc::clone(&runtime),
                    Arc::clone(&archive),
                    layer,
                    remaining,
                )?;
                remaining -= size;
                expert_bytes += size;
                expert_layers += usize::from(size != 0);
            }
            if expert_layers == 0 {
                return Err(BitNetError::Inference(
                    "Qwen4 hybrid needs enough VRAM for one complete routed-expert layer".into(),
                ));
            }
            let dense = CudaDense::load(Arc::clone(&archive), blocks.len(), remaining)?;
            if std::env::var("RBITNET_QWEN4_CUDA_JOINT_FFN").as_deref() != Ok("0") {
                let mut joint_layers = 0;
                let mut joint_bytes = 0;
                if let Some(dense) = &dense {
                    let budget = remaining - dense.resident_bytes();
                    for (layer, block) in blocks.iter_mut().enumerate() {
                        if let Some(bytes) = block.experts.place_joint_cuda(
                            dense,
                            &archive,
                            layer,
                            budget - joint_bytes,
                        )? {
                            joint_bytes += bytes;
                            joint_layers += 1;
                        }
                    }
                }
                tracing::info!(joint_layers, joint_bytes, "Qwen4 joint CUDA FFN placement");
            }
            if let Some(dense) = &dense {
                head.place_cuda(dense);
                if cuda_segment::prefill_ple_available() {
                    if let Some(ple) = &mut ple {
                        ple.place_device(dense);
                    }
                }
                for block in &mut blocks {
                    block.attn_mix.place_cuda(dense);
                    block.ffn_mix.place_cuda(dense);
                }
            }
            let cuda_head = head
                .cuda_output_descriptor()
                .and_then(|_| CudaHead::load(output_weights));
            Some(CudaPlacement {
                weights,
                output_name,
                expert_bytes,
                expert_layers,
                dense,
                head: cuda_head,
            })
        } else {
            None
        };
        debug_assert_eq!(span, width * streams);
        Ok(Self {
            archive,
            capacity,
            width,
            streams,
            embedding,
            blocks,
            head,
            output,
            cuda,
            ple,
        })
    }

    fn new_sequence(&self, capacity: usize) -> Sequence {
        let dense = self.cuda.as_ref().and_then(|cuda| cuda.dense.as_ref());
        let blocks = self
            .blocks
            .iter()
            .map(|block| match &block.mixer {
                Mixer::Delta(delta) => MixerState::Delta(delta.new_state(dense)),
                Mixer::Attention(attention) => {
                    MixerState::Attention(attention.new_state(dense, capacity))
                }
            })
            .collect();
        Sequence {
            blocks,
            ple: self.ple.as_ref().map(Ple::new_state),
        }
    }

    fn projections(&self) -> Projections<'_> {
        Projections {
            archive: &self.archive,
            cuda: self.cuda.as_ref().and_then(|cuda| cuda.dense.as_ref()),
        }
    }

    fn input_residual(&self, token: u32) -> Result<Vec<f32>> {
        let row = self.embedding.row(&self.archive, token as usize)?;
        let residual = row.repeat(self.streams);
        debug_assert_eq!(residual.len(), self.width * self.streams);
        Ok(residual)
    }

    fn forward(
        &self,
        sequence: &mut Sequence,
        token: u32,
        position: usize,
        need_logits: bool,
    ) -> Result<Vec<f32>> {
        match self.forward_prediction(sequence, token, position, need_logits, false)? {
            Prediction::Logits(logits) => Ok(logits),
            Prediction::Greedy(_) => unreachable!("Qwen4 forward requested full logits"),
        }
    }

    fn forward_prediction(
        &self,
        sequence: &mut Sequence,
        token: u32,
        position: usize,
        need_logits: bool,
        device_greedy: bool,
    ) -> Result<Prediction> {
        let mut residual = self.input_residual(token)?;
        let projections = self.projections();
        let output_head = if need_logits {
            self.cuda
                .as_ref()
                .and_then(|cuda| cuda.head.as_ref())
                .and_then(|head| {
                    self.head
                        .cuda_output_descriptor()
                        .map(|hyper| (head, hyper))
                })
        } else {
            None
        };

        let stack_start = (need_logits && cuda_segment::stack_available())
            .then(|| self.ple.as_ref().map_or(0, Ple::layer));
        for (layer, block) in self.blocks.iter().enumerate() {
            check_cancellation()?;
            if let Some((ple, state)) = self.ple.as_ref().zip(sequence.ple.as_mut()) {
                if ple.layer() == layer {
                    ple.apply(state, token, &mut residual, projections.cuda)?;
                }
            }
            if stack_start == Some(layer) {
                let stack: Option<Vec<_>> = self.blocks[layer..]
                    .iter()
                    .zip(&mut sequence.blocks[layer..])
                    .map(|(block, state)| block.stack_layer(state))
                    .collect();
                if let Some(stack) = stack {
                    if let Some((head, hyper)) = &output_head {
                        if let Some(prediction) =
                            head.predict(hyper, &residual, device_greedy, Some((&stack, position)))
                        {
                            return prediction;
                        }
                    }
                    if cuda_segment::run_stack(&stack, &mut residual, position)
                        .transpose()?
                        .is_some()
                    {
                        break;
                    }
                }
            }

            let state = &mut sequence.blocks[layer];
            let cache_only = !need_logits && layer == self.blocks.len() - 1;
            if !cache_only
                && block
                    .full_layer(state, &mut residual, position)
                    .transpose()?
                    .is_some()
            {
                continue;
            }
            let segment = if cache_only {
                None
            } else {
                block
                    .mix_segment(state, &mut residual, position)
                    .transpose()?
            };
            let (mixed, inject) = if let Some(output) = segment {
                output
            } else {
                let (mixed, inject) = block.attn_mix.mix(&projections, &residual)?;
                let Some(attention) =
                    block.apply_mixer(&projections, state, &mixed, position, cache_only)?
                else {
                    return Ok(Prediction::Logits(Vec::new()));
                };
                block.attn_mix.scatter(&mut residual, &attention, &inject);
                block.ffn_mix.mix(&projections, &residual)?
            };
            let experts = block.experts.apply(&projections, &mixed)?;
            block.ffn_mix.scatter(&mut residual, &experts, &inject);
        }

        if let Some((head, hyper)) = &output_head {
            if let Some(prediction) = head.predict(hyper, &residual, device_greedy, None) {
                return prediction;
            }
        }
        let (mixed, _) = self.head.mix(&projections, &residual)?;
        let logits = if let Some(cuda) = &self.cuda {
            cuda.weights.matvec(cuda.output_name, &mixed)
        } else {
            self.output.apply(&projections, &mixed)
        }?;
        Ok(Prediction::Logits(logits))
    }
}

impl Block {
    fn stack_layer(&self, state: &mut MixerState) -> Option<cuda_segment::StackLayer> {
        let experts = self.experts.stack_descriptor()?;
        let mixers = [
            self.attn_mix.cuda_descriptor()?,
            self.ffn_mix.cuda_descriptor()?,
        ];
        let (context, mixer) = match state {
            MixerState::Delta(state) => (state.stack_context()?, cuda_segment::Mixer::Delta),
            MixerState::Attention(state) => {
                (state.stack_context()?, cuda_segment::Mixer::Attention)
            }
        };
        Some(cuda_segment::StackLayer::new(
            context, mixer, mixers, experts,
        ))
    }

    fn full_layer(
        &self,
        state: &mut MixerState,
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<()>> {
        self.experts.with_joint_descriptor(|experts| {
            let descriptors = [
                self.attn_mix.cuda_descriptor()?,
                self.ffn_mix.cuda_descriptor()?,
            ];
            match state {
                MixerState::Delta(state) => {
                    state.full_layer(&descriptors, experts, residual, position)
                }
                MixerState::Attention(state) => {
                    state.full_layer(&descriptors, experts, residual, position)
                }
            }
        })
    }

    fn mix_segment(
        &self,
        state: &mut MixerState,
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        let descriptors = [
            self.attn_mix.cuda_descriptor()?,
            self.ffn_mix.cuda_descriptor()?,
        ];
        match state {
            MixerState::Delta(state) => state.mix_segment(&descriptors, residual, position),
            MixerState::Attention(state) => state.mix_segment(&descriptors, residual, position),
        }
    }
}

fn check_cancellation() -> Result<()> {
    if inference_cancelled() {
        return Err(BitNetError::Inference("inference cancelled".into()));
    }
    Ok(())
}

fn recurrence(archive: &GgufArchive, count: usize) -> Result<Vec<bool>> {
    match archive.metadata.get("qwen4exp.attention.recurrent_layers") {
        Some(GgufValue::Array(layers)) if layers.len() >= count => layers[..count]
            .iter()
            .map(|value| match value {
                GgufValue::Bool(recurrent) => Ok(*recurrent),
                _ => Err(invalid("Qwen4 recurrent layer flags must be booleans")),
            })
            .collect(),
        Some(_) => Err(invalid("Qwen4 recurrent layer flags are invalid")),
        None => {
            let interval = number(archive, "full_attention_interval")?;
            Ok((1..=count).map(|layer| layer % interval != 0).collect())
        }
    }
}

impl Executor {
    fn run(
        &self,
        prompt: &str,
        limit: u32,
        sampling: SamplingOptions,
        mut callback: Option<Callback<'_>>,
    ) -> Result<(String, PhaseTimings)> {
        sampling.validate_structured_output()?;
        let start = Instant::now();
        let prompt_ids = self.tokenizer.encode_ids(prompt, true)?;
        check_request(prompt_ids.len(), limit, self.model.capacity)?;
        let mut timings = PhaseTimings {
            encode_ms: start.elapsed().as_millis() as u64,
            prompt_tokens: prompt_ids.len() as u32,
            finish_reason: GenerationFinishReason::Length,
            ..PhaseTimings::default()
        };
        if prompt_ids.is_empty() || limit == 0 {
            return Ok((String::new(), timings));
        }
        let start = Instant::now();
        let mut sequence = self.model.new_sequence(prompt_ids.len() + limit as usize);
        let mut prediction = Prediction::Logits(self.model.prefill(&mut sequence, &prompt_ids)?);
        timings.prefill_ms = start.elapsed().as_millis() as u64;
        let mut rng = sampling
            .seed
            .map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);
        let eos = self.tokenizer.eos_token_ids();
        let mut generated = Vec::new();
        let mut previous = String::new();
        let device_greedy = sampling.device_greedy_eligible() && !logit_top_enabled();
        let start = Instant::now();
        for step in 0..limit {
            let token = match &prediction {
                Prediction::Logits(logits) => sample_token(logits, &sampling, &generated, &mut rng),
                Prediction::Greedy(token) => *token,
            };
            if eos.contains(&token) {
                timings.finish_reason = GenerationFinishReason::Stop;
                break;
            }
            generated.push(token);
            if let Some(events) = callback.as_deref_mut() {
                let text = self.tokenizer.decode_ids(&generated, true)?;
                emit_text_delta(&text, &mut previous, false, events)?;
            }
            if step + 1 < limit {
                prediction = self.model.forward_prediction(
                    &mut sequence,
                    token,
                    prompt_ids.len() + step as usize,
                    true,
                    device_greedy,
                )?;
            }
        }
        timings.decode_ms = start.elapsed().as_millis() as u64;
        timings.completion_tokens = generated.len() as u32;
        let text = self.tokenizer.decode_ids(&generated, true)?;
        if let Some(events) = callback {
            emit_text_delta(&text, &mut previous, true, events)?;
        }
        Ok((text, timings))
    }
}

impl ModelExecutor for Executor {
    fn context_capacity(&self) -> Option<usize> {
        Some(self.model.capacity)
    }

    fn family(&self) -> &'static str {
        ARCHITECTURE
    }

    fn backend(&self) -> BackendKind {
        if self.model.cuda.is_some() {
            BackendKind::Hybrid
        } else {
            BackendKind::Cpu
        }
    }

    fn backend_accelerated(&self) -> bool {
        self.model.cuda.is_some()
    }

    fn offload_metadata(&self) -> Option<String> {
        self.model.cuda.as_ref().map(|cuda| format!(
            "Qwen4 grouped CUDA routed experts ({}/{} layers, {} MiB) and output projection ({} MiB); {} dense projections ({} MiB); {} DeltaNet and {} attention layers eligible for resident CUDA state",
            cuda.expert_layers,
            self.model.blocks.len(),
            cuda.expert_bytes / (1024 * 1024),
            cuda.weights.resident_bytes / (1024 * 1024),
            cuda.dense.as_ref().map_or(0, CudaDense::resident_count),
            cuda.dense.as_ref().map_or(0, CudaDense::resident_bytes) / (1024 * 1024),
            cuda.dense.as_ref().map_or(0, |dense| self.model.blocks.iter().filter(|block| {
                matches!(&block.mixer, Mixer::Delta(delta) if delta.cuda_available(dense))
            }).count()),
            cuda.dense.as_ref().map_or(0, |dense| self.model.blocks.iter().filter(|block| {
                matches!(&block.mixer, Mixer::Attention(attention) if attention.cuda_available(dense))
            }).count()),
        ))
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn openai_model_id(&self, gguf: Option<&GgufArchive>) -> Option<String> {
        gguf.map(GgufArchive::suggested_openai_model_id)
    }

    fn count_prompt_tokens(&self, prompt: &str) -> Result<u32> {
        Ok(self.tokenizer.encode_ids(prompt, true)?.len() as u32)
    }

    fn generate_with_timings(
        &self,
        prompt: &str,
        max_tokens: u32,
        sampling: SamplingOptions,
    ) -> Result<(String, PhaseTimings)> {
        self.run(prompt, max_tokens, sampling, None)
    }

    fn generate_streaming(
        &self,
        prompt: &str,
        max_tokens: u32,
        sampling: SamplingOptions,
        callback: Callback<'_>,
    ) -> Result<()> {
        let (text, phases) = self.run(prompt, max_tokens, sampling, Some(callback))?;
        callback(StreamEvent::Done(InferenceOutput {
            text,
            stats: InferenceStats::from_phases(phases, false),
        }))
    }
}

// Compare separate processes since the native dispatch settings are cached.
#[test]
#[ignore = "requires both Qwen4 GGUF shards, tokenizer and a CUDA GPU"]
fn qwen4_prefill_digest() -> Result<()> {
    use sha2::{Digest, Sha256};

    let file = std::env::var("RBITNET_TEST_GGUF").expect("set RBITNET_TEST_GGUF");
    let path = Path::new(&file);
    let archive = Arc::new(GgufArchive::mmap_path(path)?);
    let tokenizer =
        LoadedPromptTokenizer::from_path_for_gguf(&resolve_tokenizer_path(path)?, &archive)?;
    let model = Model::load(path, archive, BackendKind::Hybrid)?;
    let mut hash = Sha256::new();
    use std::io::Write;
    let mut dump = std::env::var_os("RBITNET_TEST_QWEN4_DUMP")
        .map(std::fs::File::create)
        .transpose()?
        .map(std::io::BufWriter::new);
    let mut positions = 0;
    for prompt in [
        "Write a Python module to track books, loans and overdue fees. Explain all invariants. ",
        "Résume les observations du journal de bord et compare les mesures de température. ",
    ] {
        let ids = tokenizer.encode_ids(&prompt.repeat(100), true)?;
        for n in [16, 32, 33, 64, 128, 129, 130, 256, 513, 1024] {
            let mut seq = model.new_sequence(n + 2);
            let mut logits = model.prefill(&mut seq, &ids[..n])?;
            for step in 0..3 {
                if step != 0 {
                    let pos = n + step - 1;
                    logits = model.forward(&mut seq, ids[pos], pos, true)?;
                }
                assert!(!logits.is_empty() && logits.iter().all(|x| x.is_finite()));
                for x in &logits {
                    hash.update(x.to_le_bytes());
                    if let Some(writer) = &mut dump {
                        writer.write_all(&x.to_le_bytes())?;
                    }
                }
                positions += 1;
            }
        }
    }
    if let Some(writer) = dump.as_mut() {
        writer.flush()?;
    }
    let digest = format!("{:x}", hash.finalize());
    eprintln!("QWEN4_LOGITS positions={positions} sha256={digest}");
    if let Ok(expected) = std::env::var("RBITNET_TEST_QWEN4_SHA256") {
        assert_eq!(digest, expected);
    }
    Ok(())
}
