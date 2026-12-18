//! Causal Qwen4 prompt chunks with batched hyperconnection projections.

use std::sync::OnceLock;

use super::{
    check_cancellation, cuda_segment, Block, Mixer, MixerState, Model, Ple, Projections, Sequence,
};
use crate::error::Result;
use crate::ggml::load_cuda_quant_library;

const LEGACY_CHUNK_TOKENS: usize = 16;
pub(super) const MAX_CHUNK_TOKENS: usize = 32;
const AUTO_RESIDENT_CHUNK_TOKENS: usize = 128;
pub(super) const MAX_RESIDENT_CHUNK_TOKENS: usize = 512;

type AutoPrefill = unsafe extern "C" fn(u32) -> u32;

// The native override is thread-local. Keep the guard on this thread even
// across cancellation and early returns from the synchronous prompt loop.
#[derive(Default)]
struct AutoPrompt(Option<AutoPrefill>, std::marker::PhantomData<*mut ()>);

impl Drop for AutoPrompt {
    fn drop(&mut self) {
        if let Some(reset) = self.0 {
            unsafe { reset(0) };
        }
    }
}

fn manual_mma_setting(present: impl Fn(&str) -> bool) -> bool {
    [
        "RBITNET_QWEN4_CUDA_MMQ",
        "RBITNET_QWEN4_CUDA_MMQ_TILE",
        "RBITNET_QWEN4_CUDA_MMQ_SHARED",
        "RBITNET_QWEN4_CUDA_DENSE_MMA",
        "RBITNET_QWEN4_CUDA_EXPERT_MMA",
        "RBITNET_QWEN4_CUDA_MMA_TILE",
        "RBITNET_QWEN4_CUDA_IQ_PIPELINE",
        "RBITNET_QWEN4_CUDA_IQ_PREPACK",
    ]
    .into_iter()
    .any(present)
}

fn cuda_chunk_tokens(auto_wide: bool, guard: &mut AutoPrompt) -> usize {
    static CAPACITY: OnceLock<usize> = OnceLock::new();
    let capacity = *CAPACITY.get_or_init(|| {
        type Capacity = unsafe extern "C" fn() -> u32;
        let native = load_cuda_quant_library().and_then(|library| unsafe {
            library
                .get::<Capacity>(b"rbitnet_cuda_qwen4_prefill_chunk_capacity\0")
                .ok()
                .map(|capacity| capacity() as usize)
        });
        native
            .unwrap_or(LEGACY_CHUNK_TOKENS)
            .clamp(LEGACY_CHUNK_TOKENS, MAX_CHUNK_TOKENS)
    });
    let requested = std::env::var("RBITNET_QWEN4_CUDA_CHUNK_TOKENS");
    let wide = auto_wide && std::env::var_os("RBITNET_QWEN4_CUDA_GROUPED_EXPERTS").is_none();
    if wide
        && cuda_segment::prefill_ple_available()
        && !manual_mma_setting(|name| std::env::var_os(name).is_some())
    {
        if let Some(begin) = load_cuda_quant_library().and_then(|lib| unsafe {
            lib.get::<AutoPrefill>(b"rbitnet_cuda_qwen4_auto_prefill\0")
                .ok()
                .map(|f| *f)
        }) {
            guard.0 = Some(begin);
            let tokens = unsafe { begin(1) };
            if requested.is_err() && matches!(tokens, 128 | 256 | 512) {
                return tokens as usize;
            }
        }
    }
    select_chunk_size(
        requested.as_deref().ok(),
        capacity,
        wide,
        cuda_segment::prefill_ple_available(),
    )
}

fn select_chunk_size(
    requested: Option<&str>,
    capacity: usize,
    auto_wide: bool,
    ple: bool,
) -> usize {
    match requested {
        Some("512") if ple => MAX_RESIDENT_CHUNK_TOKENS,
        Some("256") if ple => 256,
        Some("128") if ple => AUTO_RESIDENT_CHUNK_TOKENS,
        Some("64") if ple => 64,
        Some("32") => MAX_CHUNK_TOKENS.min(capacity),
        Some("16") => LEGACY_CHUNK_TOKENS.min(capacity),
        Some("8") => 8,
        None if auto_wide && ple => AUTO_RESIDENT_CHUNK_TOKENS,
        _ => capacity,
    }
}

// Do not fold a short FP32 or scalar tail into a quantized batch.
// Wider overrides are multiples of the automatic 128-token chunk.
fn next_chunk_len(remaining: usize, limit: usize) -> usize {
    let count = remaining.min(limit);
    let tail = count % AUTO_RESIDENT_CHUNK_TOKENS;
    if count > AUTO_RESIDENT_CHUNK_TOKENS && tail < LEGACY_CHUNK_TOKENS {
        count - tail
    } else {
        count
    }
}

impl Model {
    pub(super) fn prefill(&self, sequence: &mut Sequence, tokens: &[u32]) -> Result<Vec<f32>> {
        let Some((&last, prefix)) = tokens.split_last() else {
            return Ok(Vec::new());
        };
        let enabled = match std::env::var("RBITNET_QWEN4_CUDA_BLOCK_PREFILL").as_deref() {
            Ok("0") => false,
            Ok("1") => prefix.len() > 1,
            _ => prefix.len() >= LEGACY_CHUNK_TOKENS,
        };
        let mut guard = AutoPrompt::default();
        let chunk_size = if enabled
            && self.blocks.iter().any(|block| {
                block.attn_mix.cuda_chunk_available() || block.ffn_mix.cuda_chunk_available()
            }) {
            // Larger chunks share expert weights across more routed tokens.
            // A refused resident stack falls back to 32-token chunks below.
            cuda_chunk_tokens(
                self.width == 2048
                    && self.blocks.len() == 40
                    && self.ple.as_ref().is_some_and(Ple::device_available)
                    && self
                        .cuda
                        .as_ref()
                        .is_some_and(|cuda| cuda.expert_layers == self.blocks.len()),
                &mut guard,
            )
        } else {
            1
        };
        let mut position = 0;
        while position < prefix.len() {
            let len = next_chunk_len(prefix.len() - position, chunk_size);
            let chunk = &prefix[position..position + len];
            if let &[token] = chunk {
                self.forward(sequence, token, position, false)?;
            } else {
                self.prefill_chunk(sequence, chunk, position)?;
            }
            position += len;
        }
        drop(guard);
        // The global final prompt token uses the same logits path as decode.
        self.forward(sequence, last, prefix.len(), true)
    }

    fn prefill_chunk(
        &self,
        sequence: &mut Sequence,
        tokens: &[u32],
        start_position: usize,
    ) -> Result<()> {
        check_cancellation()?;
        let projections = self.projections();
        let compact = self.ple.is_some() && cuda_segment::compact_ple_available();
        let mut residuals = tokens
            .iter()
            .map(|&token| {
                if compact {
                    self.embedding.row(&self.archive, token as usize)
                } else {
                    self.input_residual(token)
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let layers = self.blocks.len();
        let ple_layer = self.ple.as_ref().map_or(layers, Ple::layer);
        let resident = cuda_segment::prefill_stack_available();
        if self.prefill_with_device_ple(sequence, tokens, &mut residuals, start_position)? {
            return Ok(());
        }
        if tokens.len() > MAX_CHUNK_TOKENS {
            // An unsupported resident batch has not advanced any sequence state.
            drop(residuals);
            for (index, chunk) in tokens.chunks(MAX_CHUNK_TOKENS).enumerate() {
                let position = start_position + index * MAX_CHUNK_TOKENS;
                if let &[token] = chunk {
                    self.forward(sequence, token, position, false)?;
                } else {
                    self.prefill_chunk(sequence, chunk, position)?;
                }
            }
            return Ok(());
        }
        // A refused compact call has not consumed these rows. Expand them
        // before any CPU or non-PLE segment sees the residuals.
        if compact {
            for row in &mut residuals {
                *row = row.repeat(self.streams);
            }
        }
        // Both paths advance the recurrent and KV state in token order within each layer.
        let mut layer = 0;
        while layer < layers {
            check_cancellation()?;
            if let Some((ple, state)) = self.ple.as_ref().zip(sequence.ple.as_mut()) {
                if ple.layer() == layer {
                    ple.apply_chunk(state, tokens, &mut residuals, projections.cuda)?;
                }
            }

            // The PLE table is read from the host, between two resident stacks.
            // If a stack is refused, its sequence is untouched and the scalar
            // layer loop handles the same positions and activations.
            if resident && (layer == 0 || layer == ple_layer) {
                let end = if layer < ple_layer { ple_layer } else { layers };
                let stack: Option<Vec<_>> = self.blocks[layer..end]
                    .iter()
                    .zip(&mut sequence.blocks[layer..end])
                    .map(|(block, state)| block.stack_layer(state))
                    .collect();
                if let Some(stack) = stack {
                    if cuda_segment::run_prefill_stack(
                        &stack,
                        &mut residuals,
                        start_position,
                        end == layers,
                        None,
                    )
                    .transpose()?
                    .is_some()
                    {
                        layer = end;
                        continue;
                    }
                }
            }

            let cache_only = layer + 1 == layers;
            let block = &self.blocks[layer];
            let state = &mut sequence.blocks[layer];
            block.apply_mixer_chunk(
                &projections,
                state,
                &mut residuals,
                start_position,
                cache_only,
            )?;
            if cache_only {
                break;
            }

            check_cancellation()?;
            let mixed = block.ffn_mix.mix_chunk(&projections, &residuals)?;
            let (inputs, inject): (Vec<_>, Vec<_>) = mixed.into_iter().unzip();
            let experts = block.experts.apply_chunk(&projections, &inputs)?;
            check_cancellation()?;
            for ((residual, output), inject) in residuals.iter_mut().zip(experts).zip(inject) {
                block.ffn_mix.scatter(residual, &output, &inject);
            }
            layer += 1;
        }
        Ok(())
    }

    fn prefill_with_device_ple(
        &self,
        sequence: &mut Sequence,
        tokens: &[u32],
        residuals: &mut [Vec<f32>],
        position: usize,
    ) -> Result<bool> {
        if !cuda_segment::prefill_ple_available() {
            return Ok(false);
        }
        let Some((ple, state)) = self.ple.as_ref().zip(sequence.ple.as_mut()) else {
            return Ok(false);
        };
        let stack: Option<Vec<_>> = self
            .blocks
            .iter()
            .zip(&mut sequence.blocks)
            .map(|(block, state)| block.stack_layer(state))
            .collect();
        let Some(stack) = stack else {
            return Ok(false);
        };
        let Some(prepared) = ple.prepare_device_chunk(state, tokens)? else {
            return Ok(false);
        };
        if cuda_segment::run_prefill_stack(
            &stack,
            residuals,
            position,
            true,
            Some((ple.layer(), &prepared)),
        )
        .transpose()?
        .is_none()
        {
            return Ok(false);
        }
        ple.commit_device_chunk(state, prepared);
        if std::env::var("RBITNET_QWEN4_TRACE_CHUNKS").as_deref() == Ok("1") {
            eprintln!("QWEN4_RESIDENT start={position} tokens={}", tokens.len());
        }
        Ok(true)
    }
}

impl Block {
    fn apply_mixer_chunk(
        &self,
        projections: &Projections<'_>,
        state: &mut MixerState,
        residuals: &mut [Vec<f32>],
        start_position: usize,
        cache_only: bool,
    ) -> Result<()> {
        let mixed = self.attn_mix.mix_chunk(projections, residuals)?;
        debug_assert_eq!(mixed.len(), residuals.len());
        let (inputs, inject): (Vec<_>, Vec<_>) = mixed.into_iter().unzip();
        check_cancellation()?;
        let outputs = match (&self.mixer, state) {
            (Mixer::Delta(delta), MixerState::Delta(state)) => {
                delta.apply_chunk(projections, state, &inputs, start_position)?
            }
            (Mixer::Attention(attention), MixerState::Attention(state)) => {
                attention.apply_chunk(projections, state, &inputs, start_position, cache_only)?
            }
            _ => unreachable!("sequence state follows the model's mixer order"),
        };
        check_cancellation()?;
        if !cache_only {
            debug_assert_eq!(outputs.len(), residuals.len());
            for ((residual, output), inject) in residuals.iter_mut().zip(outputs).zip(inject) {
                self.attn_mix.scatter(residual, &output, &inject);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{manual_mma_setting, next_chunk_len, select_chunk_size};

    #[test]
    fn explicit_mma_settings_preserve_manual_dispatch() {
        for key in ["MMQ", "DENSE_MMA", "EXPERT_MMA", "IQ_PIPELINE", "MMA_TILE"] {
            assert!(manual_mma_setting(
                |name| name == format!("RBITNET_QWEN4_CUDA_{key}")
            ));
        }
        assert!(!manual_mma_setting(
            |name| name == "RBITNET_QWEN4_CUDA_GRAPHS"
        ));
    }

    #[test]
    fn wide_chunks_preserve_short_tails() {
        for limit in [256, 512] {
            for base in (128..limit).step_by(128) {
                for tail in 1..16 {
                    assert_eq!(next_chunk_len(base + tail, limit), base);
                    assert_eq!(next_chunk_len(tail, limit), tail);
                }
                assert_eq!(next_chunk_len(base + 16, limit), base + 16);
            }
            assert_eq!(next_chunk_len(1023, limit), limit);
            assert_eq!(next_chunk_len(limit - 1, limit), limit - 1);
        }
    }

    #[test]
    fn wide_chunks_require_resident_ple_and_honor_overrides() {
        assert_eq!(select_chunk_size(None, 32, true, true), 128);
        assert_eq!(select_chunk_size(None, 32, false, true), 32);
        assert_eq!(select_chunk_size(None, 16, true, false), 16);
        assert_eq!(select_chunk_size(Some("128"), 32, true, false), 32);
        assert_eq!(select_chunk_size(Some("64"), 32, false, true), 64);
        assert_eq!(select_chunk_size(Some("32"), 16, true, true), 16);
        assert_eq!(select_chunk_size(Some("512"), 32, true, false), 32);
        assert_eq!(select_chunk_size(Some("256"), 16, false, false), 16);
        for size in [8, 16, 32, 64, 128, 256, 512] {
            assert_eq!(
                select_chunk_size(Some(&size.to_string()), 32, true, true),
                size
            );
        }
    }
}
