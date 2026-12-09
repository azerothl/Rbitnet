use std::{env, path::Path, process::Command};

use serde_json::{json, Value};

use super::*;

const MODES: [(&str, &str, &str, &str); 4] = [
    ("serial", "0", "0", "8"),
    ("pld8", "1", "0", "8"),
    ("pld15", "1", "0", "15"),
    ("indexed", "1", "1", "15"),
];

#[test]
#[ignore = "requires a native CUDA library and real Llama GGUF"]
fn measure_speculative_lookup_on_cuda() {
    let gguf = env::var("RBITNET_TEST_GGUF").unwrap();
    let tokenizer = env::var("RBITNET_TOKENIZER").unwrap();
    let archive = Arc::new(GgufArchive::mmap_path(Path::new(&gguf)).unwrap());
    let mut runtime =
        LlamaRuntime::load(archive, Path::new(&tokenizer), BackendKind::Cuda).unwrap();
    assert!(runtime.resident.as_ref().unwrap().supports_verification());

    let edit = r#"Rename the variable `warehouse` to `stockroom` throughout this Python module.
Return the complete updated Python source without markdown. Keep the existing logic and formatting.

from collections import Counter

def reserve(warehouse, order):
    for sku, quantity in order.items():
        if warehouse.get(sku, 0) < quantity:
            return False
    for sku, quantity in order.items():
        warehouse[sku] -= quantity
    return True

def release(warehouse, order):
    for sku, quantity in order.items():
        warehouse[sku] += quantity
    return warehouse

def summarize(warehouse):
    positive = {sku: qty for sku, qty in warehouse.items() if qty > 0}
    return {"items": len(positive), "units": sum(positive.values())}

def restock(warehouse, rows):
    additions = Counter()
    for sku, quantity in rows:
        additions[sku] += quantity
    warehouse.update(additions)
    return summarize(warehouse)

def ship(warehouse, orders):
    shipped = []
    for order_id, order in orders:
        if reserve(warehouse, order):
            shipped.append(order_id)
    return shipped"#;
    let cases = [
        ("edit", edit, 384),
        (
            "json",
            "Convert the CSV deliveries to a JSON array of objects. Start with [ and end with ]. \
            No headings, markdown, or commentary. The row AP-20,Lyon,17 becomes \
            {\"sku\":\"AP-20\",\"city\":\"Lyon\",\"quantity\":17}. Include all rows below.\n\
            sku,city,quantity\nAP-20,Lyon,17\nBX-31,Paris,4\nCT-14,Lille,61\nDS-09,Dijon,8\n\
            EP-54,Bordeaux,15\nFX-73,Nantes,29",
            384,
        ),
        (
            "prose",
            "Write a vivid 250-word story about two municipal workers who discover that a clock \
            in a disused railway station shows tomorrow's weather. Include a disagreement and a \
            concrete decision. Begin directly with the story.",
            384,
        ),
    ];
    let prompts = cases.map(|(name, content, limit)| {
        let rendered = format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        println!(
            "{}",
            json!({"fixture": name, "prompt": rendered, "max_tokens": limit})
        );
        (name, rendered, limit)
    });
    let mut baseline = std::collections::HashMap::new();
    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    let mut mismatches = 0;
    for round in 0..10 {
        let gpu = Command::new("nvidia-smi")
            .args([
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()
            .filter(|result| result.status.success())
            .map(|result| String::from_utf8_lossy(&result.stdout).trim().to_owned());
        let warmup = round < 2;
        for &idx in &orders[round % orders.len()] {
            let (mode, enabled, indexed, width) = MODES[idx];
            env::set_var("RBITNET_SPECULATIVE_PLD", enabled);
            env::set_var("RBITNET_SPECULATIVE_INDEXED", indexed);
            env::set_var("RBITNET_SPECULATIVE_TOKENS", width);
            for case_offset in 0..prompts.len() {
                let (name, prompt, limit) = &prompts[(round + case_offset) % prompts.len()];
                let mut row = measure(&mut runtime, prompt, *limit);
                let ids = &runtime.last_resident_token_ids;
                if mode == "serial" {
                    baseline.entry(*name).or_insert_with(|| ids.clone());
                }
                let matches = baseline.get(name).is_some_and(|expected| expected == ids);
                mismatches += usize::from(!matches);
                row["mode"] = json!(mode);
                row["case"] = json!(name);
                row["warmup"] = json!(warmup);
                row["round"] = json!(round);
                row["same_token_ids"] = json!(matches);
                row["token_ids"] = json!(ids);
                row["gpu_before_round_percent_mib"] = json!(gpu);
                println!("{row}");
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "draft verification changed generated token IDs"
    );
}

fn measure(runtime: &mut LlamaRuntime, prompt: &str, limit: u32) -> Value {
    runtime.last_resident_token_ids.clear();
    let before = crate::perf::snapshot();
    let start = Instant::now();
    let mut first_delta_ms = None;
    let mut result = None;
    runtime
        .generate_streaming(
            prompt,
            limit,
            SamplingOptions::from_temperature(0.0),
            &mut |event| {
                match event {
                    StreamEvent::Delta { .. } => {
                        first_delta_ms
                            .get_or_insert_with(|| start.elapsed().as_secs_f64() * 1_000.0);
                    }
                    StreamEvent::Done(output) => result = Some(output),
                    StreamEvent::FirstToken { .. } => {}
                }
                Ok(())
            },
        )
        .unwrap();
    let total_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let after = crate::perf::snapshot();
    let output = result.unwrap();
    assert_eq!(
        runtime.last_resident_token_ids.len(),
        output.stats.completion_tokens as usize
    );
    assert!(!output.text.is_empty());
    json!({
        "text": output.text,
        "finish_reason": format!("{:?}", output.stats.finish_reason),
        "prompt_tokens": output.stats.prompt_tokens,
        "completion_tokens": output.stats.completion_tokens,
        "ttft_ms": first_delta_ms.unwrap(),
        "total_ms": total_ms,
        "prefill_ms": output.stats.prefill_ms,
        "decode_ms": output.stats.decode_ms,
        "blocks": after.speculative_verify_blocks - before.speculative_verify_blocks,
        "accepted": after.speculative_accepted_tokens - before.speculative_accepted_tokens,
        "proposed": after.speculative_draft_tokens - before.speculative_draft_tokens,
        "rollbacks": after.speculative_rollbacks - before.speculative_rollbacks,
        "draft_us": (after.speculative_draft_ns - before.speculative_draft_ns) / 1_000,
        "verify_us": (after.speculative_verify_ns - before.speculative_verify_ns) / 1_000,
    })
}
