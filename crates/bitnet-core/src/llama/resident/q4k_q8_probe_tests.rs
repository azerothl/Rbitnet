use super::*;

const FORCED_POSITIONS: usize = 6;

#[derive(Default)]
struct LogitComparison {
    positions: usize,
    max_abs: f64,
    max_scaled_abs: f64,
    max_kl: f64,
    max_nll_delta: f64,
    argmax_changes: usize,
}

fn log_probabilities(logits: &[f32]) -> (usize, Vec<f64>) {
    let (argmax, &max) = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let max = f64::from(max);
    let log_z = logits
        .iter()
        .map(|&v| (f64::from(v) - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    (
        argmax,
        logits.iter().map(|&v| f64::from(v) - log_z).collect(),
    )
}

impl LogitComparison {
    fn add(&mut self, reference: &[f32], actual: &[f32], next: usize) {
        assert_eq!(reference.len(), actual.len());
        for (&reference, &actual) in reference.iter().zip(actual) {
            assert!(reference.is_finite() && actual.is_finite());
            let abs = (f64::from(reference) - f64::from(actual)).abs();
            self.max_abs = self.max_abs.max(abs);
            self.max_scaled_abs = self
                .max_scaled_abs
                .max(abs / (1.0 + f64::from(reference).abs()));
        }
        let (reference_argmax, p) = log_probabilities(reference);
        let (actual_argmax, q) = log_probabilities(actual);
        let kl = p.iter().zip(&q).map(|(&p, &q)| p.exp() * (p - q)).sum();
        self.max_kl = self.max_kl.max(kl);
        self.max_nll_delta = self.max_nll_delta.max((p[next] - q[next]).abs());
        self.argmax_changes += usize::from(reference_argmax != actual_argmax);
        self.positions += 1;
    }

    fn within_tolerance(&self) -> bool {
        self.max_scaled_abs < 0.003
            && self.max_kl <= 1e-5
            && self.max_nll_delta <= 1e-3
            && self.argmax_changes == 0
    }
}

// Run this opt-in GPU test in isolation because CUDA prefill settings are process-wide.
struct PrefillEnvironment(Vec<(std::ffi::OsString, std::ffi::OsString)>);

impl PrefillEnvironment {
    fn clear() -> Self {
        let saved = Self(
            std::env::vars_os()
                .filter(|(k, _)| {
                    let key = k.to_string_lossy();
                    key == "RBITNET_CUDA_PREFILL" || key.starts_with("RBITNET_CUDA_PREFILL_")
                })
                .collect(),
        );
        for (key, _) in &saved.0 {
            std::env::remove_var(key);
        }
        saved
    }
}

impl Drop for PrefillEnvironment {
    fn drop(&mut self) {
        for (key, _) in std::env::vars_os() {
            if key == "RBITNET_CUDA_PREFILL"
                || key.to_string_lossy().starts_with("RBITNET_CUDA_PREFILL_")
            {
                std::env::remove_var(key);
            }
        }
        for (key, value) in &self.0 {
            std::env::set_var(key, value);
        }
    }
}

#[test]
fn optional_llama_8b_native_mmq() {
    let mode = match std::env::var("RBITNET_TEST_NATIVE_MMQ") {
        Ok(mode) if mode == "32" || mode == "64" => format!("16:{mode}"),
        Ok(mode) if mode == "all" || mode.starts_with("mask:") => mode,
        Err(std::env::VarError::NotPresent) => return,
        invalid => panic!("invalid RBITNET_TEST_NATIVE_MMQ: {invalid:?}"),
    };
    let weights = std::env::var("RBITNET_TEST_GGUF").unwrap();
    let tokenizer =
        tokenizers::Tokenizer::from_file(std::env::var("RBITNET_TOKENIZER").unwrap()).unwrap();
    let archive =
        std::sync::Arc::new(crate::gguf::GgufArchive::mmap_path(weights.as_ref()).unwrap());
    let model =
        LlamaModel::from_gguf_arc_for_backend(archive, crate::backend::BackendKind::Cuda).unwrap();
    assert_eq!(
        (model.cfg.n_embd, model.cfg.n_ff, model.cfg.n_layer),
        (4096, 14336, 32)
    );

    let _env = PrefillEnvironment::clear();
    let fused = std::env::var("RBITNET_TEST_NATIVE_MMQ_FUSED").as_deref() == Ok("1");
    let fused_tile = std::env::var("RBITNET_TEST_NATIVE_MMQ_FUSED_TILE").ok();
    let fused_scope = std::env::var("RBITNET_TEST_NATIVE_MMQ_FUSED_SCOPE").ok();
    let down = std::env::var("RBITNET_TEST_NATIVE_MMQ_DOWN").ok();
    let q6_tile = std::env::var("RBITNET_TEST_NATIVE_MMQ_Q6K_TILE").ok();
    let control_native_down = fused_tile.is_some() || q6_tile.is_some() || fused_scope.is_some();
    let down_layers = match down.as_deref() {
        Some("all") => 16,
        Some(_) => 1,
        None => 0,
    };
    assert!((down.is_none() && !control_native_down) || fused);
    for (setting, value) in [
        ("PREFILL", "1"),
        ("PREFILL_TF32X3", "1"),
        ("PREFILL_TOKENS", "256"),
    ] {
        std::env::set_var(format!("RBITNET_CUDA_{setting}"), value);
    }
    let mut tf32 = Resident::new(&model).unwrap();
    set_optimized_q8_prefill();
    if fused {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ", &mode);
    }
    if down.is_some() || control_native_down {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED", "1");
    }
    if let Some(scope) = down.as_ref().filter(|_| control_native_down) {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_DOWN", scope);
    }
    if let Some(tile) = q6_tile.as_ref().filter(|_| fused_scope.is_some()) {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q6K_MMQ_DOWN", tile);
    }
    let mut control = Resident::new(&model).unwrap();
    std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ", &mode);
    if fused {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED", "1");
    }
    if let Some(tile) = &fused_tile {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_TILE", tile);
        eprintln!("NATIVE_MMQ_FUSED_TILE tile={tile}");
    }
    if let Some(scope) = &fused_scope {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_SCOPE", scope);
        eprintln!("NATIVE_Q4K_MMQ_FUSED_SCOPE scope={scope}");
    }
    if let Some(scope) = &down {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ_DOWN", scope);
        eprintln!("NATIVE_MMQ_DOWN scope={scope}");
    }
    if let Some(tile) = &q6_tile {
        std::env::set_var("RBITNET_CUDA_PREFILL_Q6K_MMQ_DOWN", tile);
        eprintln!("NATIVE_Q6K_MMQ_DOWN tile={tile}");
    }
    let mut candidate = Resident::new(&model).unwrap();
    assert!(tf32.mmq.wide_prefill && control.mmq.wide_prefill && candidate.mmq.wide_prefill);
    assert_eq!(control.mmq.q4k_mmq_calls.is_some(), fused);
    assert_eq!(
        control.mmq.q4k_mmq_fused_calls.is_some(),
        down.is_some() || control_native_down
    );
    assert_eq!(
        control.mmq.q4k_mmq_down_calls.is_some(),
        control_native_down && down.is_some()
    );
    assert_eq!(candidate.mmq.q4k_mmq_fused_calls.is_some(), fused);
    assert_eq!(candidate.mmq.q4k_mmq_down_calls.is_some(), down.is_some());
    assert_eq!(
        control.mmq.q6k_mmq_down_calls.is_some(),
        fused_scope.is_some() && q6_tile.is_some()
    );
    assert_eq!(
        candidate.mmq.q6k_mmq_down_calls.is_some(),
        q6_tile.is_some()
    );
    assert!(candidate.mmq.q4k_mmq_calls.is_some() && candidate.mmq.q6k_auto_scope.is_some());
    assert!(tf32.mmq.q4k_q8_calls.is_none() && tf32.mmq.q6k_q8_calls.is_none());
    assert!(!tf32.mmq.tiled_attention);
    for resident in [&control, &candidate] {
        assert!(resident.mmq.tiled_attention);
        assert!(resident.mmq.q4k_q8_calls.is_some());
        assert!(resident.mmq.q4k_q8_attention_calls.is_some());
        assert!(resident.mmq.q4k_q8_down_calls.is_some());
        assert!(resident.mmq.q6k_auto_scope.is_some());
    }
    let layer_mask = if mode == "all" {
        type Eligible = unsafe extern "C" fn(*mut c_void) -> u64;
        let library = crate::ggml::load_cuda_quant_library().unwrap();
        let eligible =
            unsafe { library.get::<Eligible>(b"rbitnet_cuda_llama_q4k_mmq_eligible_layers\0") }
                .unwrap();
        unsafe { eligible(candidate.context as *mut c_void) }
    } else if let Some(mask) = mode.strip_prefix("mask:") {
        u64::from_str_radix(mask, 16).unwrap()
    } else {
        1 << 16
    };
    let projections = u64::from(layer_mask.count_ones()) * 5;
    assert!(projections > 0);
    eprintln!(
        "NATIVE_MMQ_SCOPE mode={mode} mask={layer_mask:08x} layers={} projections={projections}",
        layer_mask.count_ones()
    );

    let lengths = [(63, 0), (64, 1), (128, 1), (256, 1), (257, 1), (1024, 4)];
    let mut cases = Vec::new();
    for text in MMQ_TEST_PROMPTS {
        let tokens = tokenizer.encode(text.repeat(100), true).unwrap();
        let ids = tokens.get_ids();
        for &(count, blocks) in &lengths {
            let mut reference = vec![tf32.prefill(&model, &ids[..count], 0, false).unwrap().0];
            let mut current = vec![control.prefill(&model, &ids[..count], 0, false).unwrap().0];
            for (offset, &next) in ids[count..count + FORCED_POSITIONS - 1].iter().enumerate() {
                reference.push(tf32.forward(&model, next, count + offset, true).unwrap());
                current.push(control.forward(&model, next, count + offset, true).unwrap());
            }
            cases.push((
                count,
                blocks,
                ids[..count + FORCED_POSITIONS].to_vec(),
                reference,
                current,
            ));
        }
    }
    drop(tf32);
    drop(control);
    let scope = layer_mask;
    let extra_fused_layers = fused_scope.as_deref().map_or(0, |value| {
        let mask = if value == "all" {
            u32::MAX as u64
        } else {
            u64::from_str_radix(value.strip_prefix("mask:").unwrap(), 16).unwrap()
        };
        u64::from((mask & !scope).count_ones())
    });
    // Hash the full vocabulary at every forced position, including the decode
    // steps. A shared kernel change could otherwise affect both references.
    use sha2::{Digest, Sha256};
    let mut logits_digest = Sha256::new();
    let mut against_tf32 = LogitComparison::default();
    let mut against_control = LogitComparison::default();
    let mut by_length =
        std::collections::BTreeMap::<usize, (LogitComparison, LogitComparison)>::new();
    for (count, blocks, ids, reference, current) in &cases {
        let &count = count;
        let before = crate::perf::snapshot();
        let mut actual = candidate
            .prefill(&model, &ids[..count], 0, false)
            .unwrap()
            .0;
        let after = crate::perf::snapshot();
        let split_tokens = match count {
            63 | 64 => count,
            257 => 1,
            _ => 0,
        };
        assert_eq!(
            after.gpu_split_attention_queries - before.gpu_split_attention_queries,
            candidate.split_layers * split_tokens as u64,
            "{count} tokens, tiled attention must not be counted as split KV"
        );
        let extra_fused_calls = (count / 256) as u64 * extra_fused_layers;
        assert_eq!(
            after.gpu_llama_q4k_mmq_calls - before.gpu_llama_q4k_mmq_calls,
            blocks * u64::from(scope.count_ones()) * 5 + extra_fused_calls * 2,
            "{mode}, {scope:08x}, {count} tokens, including additional fused projections"
        );
        assert_eq!(
            after.gpu_llama_q4k_mmq_fused_calls - before.gpu_llama_q4k_mmq_fused_calls,
            if fused {
                blocks * u64::from(scope.count_ones()) + extra_fused_calls
            } else {
                0
            }
        );
        assert_eq!(
            after.gpu_llama_q4k_mmq_down_calls - before.gpu_llama_q4k_mmq_down_calls,
            if count >= 128 {
                blocks * down_layers
            } else {
                0
            },
            "{count} tokens, {down_layers} MMQ down launches per full block"
        );
        assert_eq!(
            after.gpu_llama_q6k_mmq_down_calls - before.gpu_llama_q6k_mmq_down_calls,
            if q6_tile.is_some() && count >= 128 {
                blocks * 14
            } else {
                0
            },
            "{count} tokens, Q6_K auto MMQ down launches"
        );
        for (offset, &next) in ids[count..count + FORCED_POSITIONS].iter().enumerate() {
            for logit in &actual {
                logits_digest.update(logit.to_le_bytes());
            }
            against_tf32.add(&reference[offset], &actual, next as usize);
            against_control.add(&current[offset], &actual, next as usize);
            let (tf32_score, control_score) = by_length.entry(count).or_default();
            tf32_score.add(&reference[offset], &actual, next as usize);
            control_score.add(&current[offset], &actual, next as usize);
            if offset + 1 < FORCED_POSITIONS {
                actual = candidate
                    .forward(&model, next, count + offset, true)
                    .unwrap();
            }
        }
    }
    for (count, (tf32_score, control_score)) in by_length {
        eprintln!("NATIVE_MMQ_LENGTH mode={mode} mask={scope:08x} tokens={count} positions={} max_scaled_abs={:.8e} optimized_error={:.8e} argmax_changes={}",
                tf32_score.positions, tf32_score.max_scaled_abs, control_score.max_scaled_abs, tf32_score.argmax_changes);
    }
    let control_name = if fused_scope.is_some() {
        "fused-mmq-incumbent-scope"
    } else if q6_tile.is_some() {
        "q6k-auto-tile32-direct"
    } else if fused_tile.is_some() {
        "fused-mmq-tile64"
    } else if down.is_some() {
        "fused-mmq-legacy-down"
    } else if fused {
        "unfused-mmq"
    } else {
        "optimized-native"
    };
    let scores = [("tf32x3", against_tf32), (control_name, against_control)];
    for (reference, score) in &scores {
        assert_eq!(score.positions, cases.len() * FORCED_POSITIONS);
        eprintln!("NATIVE_MMQ_LOGITS mode={mode} mask={scope:08x} reference={reference} positions={} max_scaled_abs={:.8e} max_kl={:.8e} max_nll_delta={:.8e} argmax_changes={} within_tolerance={}",
                score.positions, score.max_scaled_abs, score.max_kl, score.max_nll_delta,
                score.argmax_changes, score.within_tolerance());
    }
    let digest = format!("{:x}", logits_digest.finalize());
    eprintln!("NATIVE_MMQ_SHA256 {digest}");
    if let Ok(expected) = std::env::var("RBITNET_TEST_NATIVE_MMQ_SHA256") {
        assert_eq!(digest, expected, "forced logits differ from the baseline");
    }
    assert!(scores.iter().all(|(_, score)| score.within_tolerance()));
}

const MMQ_TEST_PROMPTS: [&str; 3] = [
    "Le robot parcourt une forêt de bouleaux, décrit ce qu'il voit et note la position des panneaux. ",
    "fn sum(values: &[i32]) -> i32 { values.iter().sum() } // Explain overflow and propose a checked version. ",
    "Read the map coordinates, compare 113.729 with 113.738, and write down the distance in meters. ",
];

fn set_optimized_q8_prefill() {
    // Match q8-block-256-tiled-attn in the HTTP benchmark.
    for (setting, value) in [
        ("Q4K_Q8", "gate-up:32:24"),
        ("Q4K_Q8_TILE32", "1"),
        ("Q4K_Q8_SHARED", "4"),
        ("Q4K_Q8_TILE64", "shared2"),
        ("Q4K_Q8_ATTN", "3"),
        ("Q4K_Q8_ATTN_SHARED", "2"),
        ("Q4K_Q8_DOWN", "1"),
        ("Q6K_Q8", "auto"),
        ("Q6K_Q8_TILE32", "direct"),
        ("TILED_ATTN", "1"),
    ] {
        std::env::set_var(format!("RBITNET_CUDA_PREFILL_{setting}"), value);
    }
}

#[test]
fn optional_llama_1b_native_mmq() {
    use sha2::{Digest, Sha256};
    let Ok(scope) = std::env::var("RBITNET_TEST_NATIVE_MMQ_1B") else {
        return;
    };
    let mask = u16::from_str_radix(&scope, 16).unwrap();
    let layers = u64::from(mask.count_ones());
    assert!(layers > 0);
    let weights = std::env::var("RBITNET_TEST_GGUF").unwrap();
    let tokenizer =
        tokenizers::Tokenizer::from_file(std::env::var("RBITNET_TOKENIZER").unwrap()).unwrap();
    let archive =
        std::sync::Arc::new(crate::gguf::GgufArchive::mmap_path(weights.as_ref()).unwrap());
    let model =
        LlamaModel::from_gguf_arc_for_backend(archive, crate::backend::BackendKind::Cuda).unwrap();
    assert_eq!(
        (model.cfg.n_embd, model.cfg.n_ff, model.cfg.n_layer),
        (2048, 8192, 16)
    );

    let _env = PrefillEnvironment::clear();
    std::env::set_var("RBITNET_CUDA_PREFILL", "1");
    std::env::set_var("RBITNET_CUDA_PREFILL_TF32X3", "1");
    std::env::set_var("RBITNET_CUDA_PREFILL_TOKENS", "256");
    let mut tf32 = Resident::new(&model).unwrap();
    std::env::set_var("RBITNET_CUDA_PREFILL_Q4K_MMQ", format!("mask:{scope}"));
    for (setting, value) in [
        ("Q4K_MMQ_FUSED", "1"),
        ("Q4K_MMQ_FUSED_TILE", "64"),
        ("Q4K_Q8_DOWN", "1"),
        ("Q4K_MMQ_DOWN", "all"),
        ("Q6K_Q8", "down"),
        ("Q6K_MMQ_DOWN", "64"),
    ] {
        std::env::set_var(format!("RBITNET_CUDA_PREFILL_{setting}"), value);
    }
    let mut candidate = Resident::new(&model).unwrap();
    let mut digest = Sha256::new();
    let mut score = LogitComparison::default();
    for text in MMQ_TEST_PROMPTS {
        let tokens = tokenizer.encode(text.repeat(100), true).unwrap();
        let ids = tokens.get_ids();
        for count in [63, 64, 128, 256, 257, 1024] {
            let mut reference = tf32.prefill(&model, &ids[..count], 0, false).unwrap().0;
            let before = crate::perf::snapshot();
            let mut actual = candidate
                .prefill(&model, &ids[..count], 0, false)
                .unwrap()
                .0;
            let after = crate::perf::snapshot();
            let blocks = match count {
                63 => 0,
                1024 => 4,
                _ => 1,
            };
            let down = if count >= 128 { blocks * 8 } else { 0 };
            assert_eq!(
                after.gpu_llama_q4k_mmq_calls - before.gpu_llama_q4k_mmq_calls,
                blocks * layers * 5
            );
            assert_eq!(
                after.gpu_llama_q4k_mmq_fused_calls - before.gpu_llama_q4k_mmq_fused_calls,
                blocks * layers
            );
            assert_eq!(
                after.gpu_llama_q4k_mmq_down_calls - before.gpu_llama_q4k_mmq_down_calls,
                down
            );
            assert_eq!(
                after.gpu_llama_q6k_mmq_down_calls - before.gpu_llama_q6k_mmq_down_calls,
                down
            );
            for (offset, &next) in ids[count..count + FORCED_POSITIONS].iter().enumerate() {
                for logit in &actual {
                    digest.update(logit.to_le_bytes());
                }
                score.add(&reference, &actual, next as usize);
                if offset + 1 < FORCED_POSITIONS {
                    reference = tf32.forward(&model, next, count + offset, true).unwrap();
                    actual = candidate
                        .forward(&model, next, count + offset, true)
                        .unwrap();
                }
            }
        }
    }
    assert_eq!(
        score.positions,
        MMQ_TEST_PROMPTS.len() * 6 * FORCED_POSITIONS
    );
    eprintln!("NATIVE_MMQ_LOGITS_1B mask={scope} positions={} max_scaled_abs={:.8e} max_kl={:.8e} max_nll_delta={:.8e} argmax_changes={} within_tolerance={}", score.positions, score.max_scaled_abs, score.max_kl, score.max_nll_delta, score.argmax_changes, score.within_tolerance());
    let digest = format!("{:x}", digest.finalize());
    eprintln!("NATIVE_MMQ_1B_SHA256 {digest}");
    if let Ok(expected) = std::env::var("RBITNET_TEST_NATIVE_MMQ_SHA256") {
        assert_eq!(digest, expected);
    }
    assert!(score.within_tolerance());
}
