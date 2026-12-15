//! Stop before decoding an end marker. The generic tokenizer may also contain
//! literal strings such as "</s>" that are ordinary Qwen vocabulary entries.

use std::collections::HashMap;

use crate::cancel::inference_cancelled;
use crate::error::{BitNetError, Result};
use crate::gguf::GgufValue;
use crate::loaders::prompt_tokenizer::LoadedPromptTokenizer;
use crate::sampling::{sample_token, SamplingOptions};
use crate::timings::GenerationFinishReason;

pub(super) fn stop_ids(
    tokenizer: &LoadedPromptTokenizer,
    metadata: &HashMap<String, GgufValue>,
    vocab: usize,
) -> Vec<u32> {
    let mut ids = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = crate::qwen3::config::metadata_usize(metadata, key)
            .filter(|&id| id < vocab)
            .and_then(|id| u32::try_from(id).ok())
        {
            ids.push(id);
        }
    }
    if let LoadedPromptTokenizer::Hf(t) = tokenizer {
        for marker in ["<|im_end|>", "<|endoftext|>"] {
            if t.get_added_vocabulary().is_special_token(marker) {
                if let Some(id) = t.token_to_id(marker).filter(|&id| (id as usize) < vocab) {
                    ids.push(id);
                }
            }
        }
    }
    if ids.is_empty() {
        // Preserve the previous fallback for legacy tokenizer exports.
        ids.extend(tokenizer.eos_token_id().filter(|&id| (id as usize) < vocab));
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Prefill already produced the logits for the first token. Only run another
/// forward pass if that distribution will actually be sampled.
pub(super) fn complete(
    mut logits: Vec<f32>,
    max_tokens: u32,
    sampling: SamplingOptions,
    stops: &[u32],
    mut decode: impl FnMut(u32, usize) -> Result<Vec<f32>>,
) -> Result<(Vec<u32>, GenerationFinishReason)> {
    let mut generated = Vec::new();
    let mut rng = super::seeded_rng(sampling.seed);
    for step in 0..max_tokens {
        if inference_cancelled() {
            return Err(BitNetError::Inference("inference cancelled".into()));
        }
        let next = sample_token(&logits, &sampling, &generated, &mut rng);
        if stops.contains(&next) {
            return Ok((generated, GenerationFinishReason::Stop));
        }
        generated.push(next);
        if step + 1 < max_tokens {
            logits = decode(next, step as usize)?;
        }
    }
    Ok((generated, GenerationFinishReason::Length))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{models::wordlevel::WordLevel, AddedToken, Tokenizer};

    fn tokenizer() -> LoadedPromptTokenizer {
        let vocab = [
            "[UNK]",
            "</s>",
            "</think>",
            "<|im_end|>",
            "<|endoftext|>",
            "Human",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s.to_string(), i as u32))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut t = Tokenizer::new(model);
        t.add_special_tokens(&[
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|endoftext|>", true),
        ]);
        LoadedPromptTokenizer::Hf(t)
    }

    fn logits(id: usize) -> Vec<f32> {
        let mut scores = vec![0.0; 8];
        scores[id] = 1.0;
        scores
    }

    #[test]
    fn chatml_stops_are_special_tokens_and_respect_gguf_overrides() {
        let t = tokenizer();
        assert_eq!(t.eos_token_id(), Some(1)); // This literal previously won.
        assert_eq!(stop_ids(&t, &HashMap::new(), 8), [3, 4]);
        let mut md = HashMap::from([
            ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(3)),
            ("tokenizer.ggml.eot_token_id".into(), GgufValue::U32(7)),
        ]);
        assert_eq!(stop_ids(&t, &md, 8), [3, 4, 7]);
        md.insert("tokenizer.ggml.eot_token_id".into(), GgufValue::I32(-1));
        md.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(8));
        assert_eq!(stop_ids(&t, &md, 8), [3, 4]);
    }

    #[test]
    fn keeps_literal_text_and_thinking_boundary_but_never_decodes_a_stop() {
        let stops = stop_ids(&tokenizer(), &HashMap::new(), 8);
        for stop in [3, 4] {
            let mut passes = vec![];
            let (out, reason) = complete(
                logits(1),
                8,
                SamplingOptions::from_temperature(0.0),
                &stops,
                |token, step| {
                    passes.push((token, step));
                    Ok(logits([2, 5, stop][step]))
                },
            )
            .unwrap();
            assert_eq!(passes, [(1, 0), (2, 1), (5, 2)]);
            assert_eq!(out, [1, 2, 5]);
            assert_eq!(reason, GenerationFinishReason::Stop);
        }
    }

    #[test]
    fn no_forward_pass_for_empty_first_stop_or_last_budgeted_token() {
        for (limit, first, expected, reason) in [
            (0, 1, vec![], GenerationFinishReason::Length),
            (1, 1, vec![1], GenerationFinishReason::Length),
            (1, 3, vec![], GenerationFinishReason::Stop),
        ] {
            let actual = complete(
                logits(first),
                limit,
                SamplingOptions::from_temperature(0.0),
                &[3],
                |_, _| panic!("unconsumed logits"),
            )
            .unwrap();
            assert_eq!(actual, (expected, reason));
        }
    }
}
