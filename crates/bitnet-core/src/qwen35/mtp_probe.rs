use std::path::PathBuf;

use crate::gguf::GgufValue;
use crate::timings::GenerationFinishReason;

use super::*;

struct NextnHead {
    weights: Weights,
    cfg: Qwen35Config,
    kv: AttnKvCache,
    layer: usize,
    embedding: GgufTensorInfo,
    output: GgufTensorInfo,
    hidden_norm: GgufTensorInfo,
    embedding_norm: GgufTensorInfo,
    input_norm: GgufTensorInfo,
    post_attn_norm: GgufTensorInfo,
    shared_norm: GgufTensorInfo,
    query: GgufTensorInfo,
    key: GgufTensorInfo,
    value: GgufTensorInfo,
    attn_out: GgufTensorInfo,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
}

fn same_metadata(left: &GgufValue, right: &GgufValue) -> bool {
    use GgufValue::*;
    match (left, right) {
        (String(a), String(b)) => a == b,
        (U32(a), U32(b)) => a == b,
        (I32(a), I32(b)) => a == b,
        (Array(a), Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_metadata(a, b))
        }
        _ => false,
    }
}

fn tensor_with_shape(archive: &GgufArchive, name: &str, dims: &[usize]) -> Result<GgufTensorInfo> {
    let tensor = must_tensor(archive, name)?;
    if !tensor
        .dimensions
        .iter()
        .copied()
        .eq(dims.iter().map(|&x| x as u64))
    {
        return Err(BitNetError::Inference(format!(
            "unexpected shape of NextN tensor {name}"
        )));
    }
    // Fail while loading when a quantization or an offset is invalid.
    archive.tensor_payload(&tensor)?;
    Ok(tensor)
}

impl NextnHead {
    fn load(target: &Qwen35Runtime, archive: Arc<GgufArchive>) -> Result<Self> {
        let layer = target.cfg.n_layer;
        let md = &archive.metadata;
        if target.cfg.arch_label != "qwen35"
            || archive.normalized_architecture().as_deref() != Some("qwen35")
            || !md
                .get("qwen35.nextn_predict_layers")
                .is_some_and(|v| matches!(v, GgufValue::U32(1)))
            || !md
                .get("qwen35.block_count")
                .is_some_and(|v| matches!(v, GgufValue::U32(n) if *n as usize == layer + 1))
            || archive.tensor_by_name("blk.0.attn_norm.weight").is_some()
        {
            return Err(BitNetError::Inference(
                "expected a separate dense Qwen3.5 GGUF with one NextN block".into(),
            ));
        }
        for field in [
            "model",
            "pre",
            "tokens",
            "merges",
            "token_type",
            "eos_token_id",
        ] {
            let key = format!("tokenizer.ggml.{field}");
            let equal = md
                .get(&key)
                .zip(target.archive.metadata.get(&key))
                .is_some_and(|(a, b)| same_metadata(a, b));
            if !equal {
                return Err(BitNetError::Inference(format!(
                    "NextN tokenizer mismatch for {key}"
                )));
            }
        }

        let mut cfg = target.cfg.clone();
        cfg.n_layer = 1;
        cfg.recurrent_layers = vec![false];
        let width = cfg.n_embd;
        let vocab = cfg.n_vocab;
        let q = cfg.n_head * cfg.head_dim;
        let kv = cfg.n_head_kv * cfg.head_dim;
        let ffn = cfg.feed_forward_length;
        let tensor = |name: &str, shape: &[usize]| tensor_with_shape(&archive, name, shape);
        let block = |suffix: &str, shape: &[usize]| tensor(&format!("blk.{layer}.{suffix}"), shape);
        block("nextn.eh_proj.weight", &[2 * width, width])?;
        block("ffn_gate.weight", &[width, ffn])?;
        block("ffn_up.weight", &[width, ffn])?;
        block("ffn_down.weight", &[ffn, width])?;
        let embedding = tensor("token_embd.weight", &[width, vocab])?;
        let shared_output = format!("blk.{layer}.nextn.shared_head_head.weight");
        let output = if archive.tensor_by_name(&shared_output).is_some() {
            tensor(&shared_output, &[width, vocab])?
        } else {
            let output = resolve_lm_head(&archive, &embedding)?;
            tensor(&output.name, &[width, vocab])?
        };
        let head = Self {
            weights: Weights::new(Arc::clone(&archive), BackendKind::Cpu)?,
            kv: AttnKvCache::new(&cfg, cfg.max_seq),
            layer,
            embedding,
            output,
            hidden_norm: block("nextn.hnorm.weight", &[width])?,
            embedding_norm: block("nextn.enorm.weight", &[width])?,
            input_norm: block("attn_norm.weight", &[width])?,
            post_attn_norm: block("post_attention_norm.weight", &[width])?,
            shared_norm: block("nextn.shared_head_norm.weight", &[width])?,
            query: block("attn_q.weight", &[width, 2 * q])?,
            key: block("attn_k.weight", &[width, kv])?,
            value: block("attn_v.weight", &[width, kv])?,
            attn_out: block("attn_output.weight", &[q, width])?,
            query_norm: tensor_f32_flat(&archive, &block("attn_q_norm.weight", &[cfg.head_dim])?)?,
            key_norm: tensor_f32_flat(&archive, &block("attn_k_norm.weight", &[cfg.head_dim])?)?,
            cfg,
        };
        Ok(head)
    }

    fn forward(
        &mut self,
        token: u32,
        previous_hidden: &[f32],
        position: usize,
        need_proposal: bool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        if inference_cancelled() {
            return Err(BitNetError::Inference("inference cancelled".into()));
        }
        let archive = &self.weights.archive;
        let cfg = &self.cfg;
        let normalize = |x: &[f32], w: &GgufTensorInfo| rms_combine(x, w, archive, cfg.norm_eps);
        let embedding = token_embedding_row(
            archive,
            &self.embedding,
            token as usize,
            cfg.n_embd,
            cfg.n_vocab,
        )?;
        let mut input = normalize(&embedding, &self.embedding_norm)?;
        input.extend(normalize(previous_hidden, &self.hidden_norm)?);
        let mut hidden = self
            .weights
            .matvec(&format!("blk.{}.nextn.eh_proj.weight", self.layer), &input)?;
        let normalized = normalize(&hidden, &self.input_norm)?;
        let q = cfg.n_head * cfg.head_dim;
        let kv = cfg.n_head_kv * cfg.head_dim;
        let attn = block_full_attention(
            &self.weights,
            cfg,
            &mut self.kv,
            0,
            position,
            &normalized,
            archive.tensor_payload(&self.query)?,
            self.query.ggml_type,
            cfg.n_embd,
            2 * q,
            archive.tensor_payload(&self.key)?,
            self.key.ggml_type,
            cfg.n_embd,
            kv,
            archive.tensor_payload(&self.value)?,
            self.value.ggml_type,
            cfg.n_embd,
            kv,
            archive.tensor_payload(&self.attn_out)?,
            self.attn_out.ggml_type,
            q,
            cfg.n_embd,
            &self.query_norm,
            &self.key_norm,
        )?;
        if !need_proposal {
            // The projections have already appended the one-layer KV row.
            return Ok(None);
        }
        for (residual, delta) in hidden.iter_mut().zip(attn) {
            *residual += delta;
        }
        let ffn_input = normalize(&hidden, &self.post_attn_norm)?;
        for (residual, delta) in
            hidden
                .iter_mut()
                .zip(dense_ffn(&self.weights, self.layer, &ffn_input)?)
        {
            *residual += delta;
        }
        let hidden = normalize(&hidden, &self.shared_norm)?;
        let logits = self.weights.matvec(&self.output.name, &hidden)?;
        Ok(Some((hidden, logits)))
    }
}

struct ProbeRun {
    ids: Vec<u32>,
    finish_reason: GenerationFinishReason,
    proposed: usize,
    accepted: usize,
    rejected_rounds: usize,
    prefill_ms: f64,
    draft_ms: f64,
    verification_ms: f64,
    total_ms: f64,
}

fn verify_greedy(
    target: &mut Qwen35Runtime,
    prompt: &[u32],
    max_tokens: usize,
    depth: usize,
    mut head: Option<&mut NextnHead>,
) -> Result<ProbeRun> {
    crate::context_capacity::check_request(prompt.len(), max_tokens as u32, target.cfg.max_seq)?;
    assert!(!prompt.is_empty());
    let start = Instant::now();
    target.attn_kv.clear();
    for state in &mut target.rec {
        state.conv_hist.fill(0.0);
        state.ssm_state.fill(0.0);
    }
    if let Some(head) = head.as_deref_mut() {
        head.kv.clear();
    }
    let archive = Arc::clone(&target.archive);
    let mut hidden = vec![0.0; target.cfg.n_embd];
    let mut logits = Vec::new();
    for (pos, &token) in prompt.iter().enumerate() {
        if let Some(head) = head.as_deref_mut() {
            head.forward(token, &hidden, pos, false)?;
        }
        (logits, _) = target.forward_with_host_hidden(
            token,
            pos,
            &archive,
            pos + 1 == prompt.len(),
            false,
            Some(&mut hidden),
        )?;
    }
    let mut run = ProbeRun {
        ids: Vec::new(),
        finish_reason: GenerationFinishReason::Length,
        proposed: 0,
        accepted: 0,
        rejected_rounds: 0,
        prefill_ms: start.elapsed().as_secs_f64() * 1000.0,
        draft_ms: 0.0,
        verification_ms: 0.0,
        total_ms: 0.0,
    };
    let eos = target.tokenizer.eos_token_ids();
    let options = SamplingOptions::from_temperature(0.0);
    let mut rng = seeded_rng(Some(42));
    let mut pos = prompt.len();
    'decode: while run.ids.len() < max_tokens {
        let anchor = sample_token(&logits, &options, &run.ids, &mut rng);
        if eos.contains(&anchor) {
            run.finish_reason = GenerationFinishReason::Stop;
            break;
        }
        let mut proposals = Vec::new();
        if let Some(head) = head.as_deref_mut() {
            let drafting = Instant::now();
            let available = depth.min(max_tokens - run.ids.len() - 1);
            let mut last = anchor;
            let mut last_hidden = hidden.clone();
            for offset in 0..available {
                let (draft_hidden, draft_logits) = head
                    .forward(last, &last_hidden, pos + offset, true)?
                    .expect("NextN forward requested proposal logits");
                last = sample_token(&draft_logits, &options, &[], &mut rng);
                last_hidden = draft_hidden;
                proposals.push(last);
                if eos.contains(&last) {
                    break;
                }
            }
            run.draft_ms += drafting.elapsed().as_secs_f64() * 1000.0;
        }
        run.proposed += proposals.len();
        let verification = Instant::now();
        for candidate in std::iter::once(None).chain(proposals.into_iter().map(Some)) {
            let token = sample_token(&logits, &options, &run.ids, &mut rng);
            let rejected = candidate.is_some_and(|proposed| proposed != token);
            run.accepted += usize::from(candidate == Some(token));
            run.rejected_rounds += usize::from(rejected);
            if eos.contains(&token) {
                run.finish_reason = GenerationFinishReason::Stop;
                run.verification_ms += verification.elapsed().as_secs_f64() * 1000.0;
                break 'decode;
            }
            run.ids.push(token);
            if run.ids.len() == max_tokens {
                run.verification_ms += verification.elapsed().as_secs_f64() * 1000.0;
                break 'decode;
            }
            if let Some(head) = head.as_deref_mut() {
                // Commit only verified tokens and recondition their KV on the
                // corresponding target hidden. Later rows are overwritten
                // before attention can read them. Target state never speculates.
                head.forward(token, &hidden, pos, false)?;
            }
            (logits, _) = target.forward_with_host_hidden(
                token,
                pos,
                &archive,
                true,
                false,
                Some(&mut hidden),
            )?;
            pos += 1;
            if rejected {
                break;
            }
        }
        run.verification_ms += verification.elapsed().as_secs_f64() * 1000.0;
    }
    run.total_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(run)
}

#[test]
#[ignore = "requires the Qwen3.5-4B target, separate NextN GGUF and tokenizer"]
fn real_nextn_proposals_preserve_cpu_greedy_ids() {
    fn env_path(key: &str) -> PathBuf {
        std::env::var_os(key)
            .unwrap_or_else(|| panic!("set {key}"))
            .into()
    }
    let target_archive =
        Arc::new(GgufArchive::mmap_path(&env_path("RBITNET_TEST_QWEN_TARGET")).unwrap());
    let draft_archive =
        Arc::new(GgufArchive::mmap_path(&env_path("RBITNET_TEST_QWEN_NEXTN")).unwrap());
    let mut target = Qwen35Runtime::load_without_draft(
        target_archive,
        &env_path("RBITNET_TEST_QWEN_TOKENIZER"),
        BackendKind::Cpu,
    )
    .unwrap();
    let draft_bytes = std::fs::metadata(env_path("RBITNET_TEST_QWEN_NEXTN"))
        .unwrap()
        .len();
    let mut head = NextnHead::load(&target, draft_archive).unwrap();
    let mut total_proposed = 0;
    let mut total_accepted = 0;
    let mut total_rejected = 0;
    for (case, input) in [
        (
            "sequence",
            "Complete the sequence with one number per line: 1, 2, 3, 4, 5,",
        ),
        (
            "tool inventory",
            "List four tools a bicycle mechanic keeps nearby, one per line.",
        ),
    ] {
        let prompt = target.tokenizer.encode_ids(input, true).unwrap();
        let control = verify_greedy(&mut target, &prompt, 24, 0, None).unwrap();
        let proposal = verify_greedy(&mut target, &prompt, 24, 4, Some(&mut head)).unwrap();
        assert_eq!(control.ids, proposal.ids, "greedy output for {case}");
        assert_eq!(control.finish_reason, proposal.finish_reason);
        assert!(
            proposal.proposed > 4,
            "expected several NextN rounds for {case}"
        );
        total_proposed += proposal.proposed;
        total_accepted += proposal.accepted;
        total_rejected += proposal.rejected_rounds;
        println!(
            "{}",
            serde_json::json!({
                "case": case,
                "prompt_tokens": prompt.len(),
                "output_tokens": proposal.ids.len(),
                "finish_reason": format!("{:?}", proposal.finish_reason),
                "proposed": proposal.proposed,
                "accepted": proposal.accepted,
                "rejected_rounds": proposal.rejected_rounds,
                "control_prefill_ms": control.prefill_ms,
                "control_total_ms": control.total_ms,
                "nextn_prefill_ms": proposal.prefill_ms,
                "nextn_draft_ms": proposal.draft_ms,
                "nextn_verification_ms": proposal.verification_ms,
                "nextn_total_ms": proposal.total_ms,
                "head_file_bytes": draft_bytes,
            })
        );
    }
    assert!(total_proposed > total_accepted);
    assert!(
        total_accepted > 0,
        "the native head must match at least one target proposal"
    );
    assert!(
        total_rejected > 0,
        "the replay must exercise a rejected proposal"
    );
}
