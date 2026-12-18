//! Causal Qwen4 prompt chunks with batched hyperconnection projections.

use std::sync::OnceLock;

use super::{
    check_cancellation, cuda_segment, Block, Mixer, MixerState, Model, Ple, Projections, Sequence,
};
use crate::error::Result;
use crate::ggml::load_cuda_quant_library;

const LEGACY_CHUNK_TOKENS: usize = 16;
pub(super) const MAX_CHUNK_TOKENS: usize = 32;
pub(super) const MAX_RESIDENT_CHUNK_TOKENS: usize = 128;

fn cuda_chunk_tokens(auto_wide: bool) -> usize {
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
        Some("128") if ple => MAX_RESIDENT_CHUNK_TOKENS,
        Some("64") if ple => 64,
        Some("32") => MAX_CHUNK_TOKENS.min(capacity),
        Some("16") => LEGACY_CHUNK_TOKENS.min(capacity),
        Some("8") => 8,
        None if auto_wide && ple => MAX_RESIDENT_CHUNK_TOKENS,
        _ => capacity,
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
            )
        } else {
            1
        };
        for (index, chunk) in prefix.chunks(chunk_size).enumerate() {
            let position = index * chunk_size;
            if let &[token] = chunk {
                self.forward(sequence, token, position, false)?;
            } else {
                self.prefill_chunk(sequence, chunk, position)?;
            }
        }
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
        let mut residuals = tokens
            .iter()
            .map(|&token| self.input_residual(token))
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
    use super::select_chunk_size;

    #[test]
    fn wide_chunks_require_resident_ple_and_honor_overrides() {
        assert_eq!(select_chunk_size(None, 32, true, true), 128);
        assert_eq!(select_chunk_size(None, 32, false, true), 32);
        assert_eq!(select_chunk_size(None, 16, true, false), 16);
        assert_eq!(select_chunk_size(Some("128"), 32, true, false), 32);
        assert_eq!(select_chunk_size(Some("64"), 32, false, true), 64);
        assert_eq!(select_chunk_size(Some("32"), 16, true, true), 16);
        for size in [8, 16, 32, 64, 128] {
            assert_eq!(
                select_chunk_size(Some(&size.to_string()), 32, true, true),
                size
            );
        }
    }
}
