use std::io::{BufWriter, Write};
use std::path::PathBuf;

use super::*;

pub(super) const TARGET_BLOCKS: [usize; 8] = [1, 5, 9, 13, 17, 21, 25, 29];

#[test]
#[ignore = "requires a pinned Qwen3.5-4B GGUF and associated tokenizer"]
fn capture_dflash_target_features() {
    fn env_path(key: &str) -> PathBuf {
        std::env::var_os(key)
            .unwrap_or_else(|| panic!("set {key}"))
            .into()
    }
    let archive = Arc::new(GgufArchive::mmap_path(&env_path("RBITNET_TEST_QWEN_TARGET")).unwrap());
    let mut target = Qwen35Runtime::load_without_draft(
        Arc::clone(&archive),
        &env_path("RBITNET_TEST_QWEN_TOKENIZER"),
        BackendKind::Cpu,
    )
    .unwrap();
    assert_eq!(target.cfg.arch_label, "qwen35");
    assert_eq!((target.cfg.n_layer, target.cfg.n_embd), (32, 2560));
    let input = "Continue the pattern with one item per line:\nred\nblue\nred\nblue\n";
    let ids = target.tokenizer.encode_ids(input, true).unwrap();
    assert!(!ids.is_empty());
    crate::context_capacity::check_request(ids.len(), 9, target.cfg.max_seq).unwrap();

    let value_count = ids.len() * TARGET_BLOCKS.len() * target.cfg.n_embd;
    target.dflash_taps = Some(Vec::with_capacity(value_count));
    let mut logits = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        (logits, _) = target
            .forward_inner(id, pos, &archive, pos + 1 == ids.len(), false)
            .unwrap();
    }
    let features = target.dflash_taps.take().unwrap();
    assert_eq!(features.len(), value_count);
    assert!(features.iter().all(|value| value.is_finite()));

    let options = SamplingOptions::from_temperature(0.0);
    let mut rng = seeded_rng(Some(42));
    let mut reference = Vec::new();
    for offset in 0..9 {
        let id = sample_token(&logits, &options, &reference, &mut rng);
        reference.push(id);
        if target.tokenizer.eos_token_ids().contains(&id) || offset == 8 {
            break;
        }
        (logits, _) = target
            .forward_inner(id, ids.len() + offset, &archive, true, false)
            .unwrap();
    }

    let dir = env_path("RBITNET_TEST_DFLASH_DIR");
    std::fs::create_dir_all(&dir).unwrap();
    let mut writer = BufWriter::new(std::fs::File::create(dir.join("features.f32le")).unwrap());
    for value in features {
        writer.write_all(&value.to_le_bytes()).unwrap();
    }
    writer.flush().unwrap();
    let metadata = serde_json::json!({
        "feature_shape": [ids.len(), TARGET_BLOCKS.len(), target.cfg.n_embd],
        "target_blocks": TARGET_BLOCKS,
        "anchor_id": reference[0],
        "target_ids_after_anchor": &reference[1..],
    });
    let meta_file = std::fs::File::create(dir.join("fixture.json")).unwrap();
    serde_json::to_writer_pretty(meta_file, &metadata).unwrap();
}
