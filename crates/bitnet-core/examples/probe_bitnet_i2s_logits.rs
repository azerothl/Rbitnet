use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use bitnet_core::backend::BackendKind;
use bitnet_core::llama::LlamaRuntime;
use bitnet_core::sampling::{sample_token, SamplingOptions};
use bitnet_core::GgufArchive;
use rand::{rngs::StdRng, SeedableRng};

fn read_ids(path: &Path) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    Ok(fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(5..=6).contains(&args.len()) {
        return Err(
            "usage: probe_bitnet_i2s_logits MODEL TOKENIZER PROMPT_IDS OUTPUT STEPS [FORCED_IDS]"
                .into(),
        );
    }
    let archive = Arc::new(GgufArchive::mmap_path(Path::new(&args[0]))?);
    let mut runtime = LlamaRuntime::load(archive, Path::new(&args[1]), BackendKind::Cpu)?;
    let prompt = read_ids(Path::new(&args[2]))?;
    let steps: usize = args[4].to_str().ok_or("steps must be UTF-8")?.parse()?;
    let forced = args.get(5).map(|p| read_ids(Path::new(p))).transpose()?;
    if prompt.is_empty() || steps == 0 || forced.as_ref().is_some_and(|ids| ids.len() != steps) {
        return Err("require a nonempty prompt, positive steps and one forced ID per step".into());
    }

    let chunk_size = std::env::var("RBITNET_PREFILL_CHUNK_TOKENS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(128);
    let mut logits = Vec::new();
    for (index, chunk) in prompt.chunks(chunk_size).enumerate() {
        logits = runtime.prefill_chunk(chunk, index * chunk_size)?;
    }
    let vocab = logits.len();
    let mut writer = BufWriter::new(File::create(&args[3])?);
    let mut greedy_ids = Vec::with_capacity(steps);
    let mut fed_ids = Vec::with_capacity(steps);
    let mut rng = StdRng::seed_from_u64(42);
    let sampling = SamplingOptions::from_temperature(0.0);

    for step in 0..steps {
        if logits.len() != vocab || logits.iter().any(|value| !value.is_finite()) {
            return Err(format!("invalid logits at step {step}").into());
        }
        for &value in &logits {
            writer.write_all(&value.to_le_bytes())?;
        }
        let greedy = sample_token(&logits, &sampling, &fed_ids, &mut rng);
        let token = forced.as_ref().map_or(greedy, |ids| ids[step]);
        greedy_ids.push(greedy);
        fed_ids.push(token);
        if step + 1 < steps {
            logits = runtime.decode_one(token, prompt.len() + step)?;
        }
    }

    writer.flush()?;
    println!(
        "{}",
        serde_json::json!({
            "vocab": vocab,
            "prompt_tokens": prompt.len(),
            "greedy_ids": greedy_ids,
            "fed_ids": fed_ids,
        })
    );
    Ok(())
}
