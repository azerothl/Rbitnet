use std::fs;

use super::*;

fn write_string(data: &mut Vec<u8>, value: &str) {
    data.extend((value.len() as u64).to_le_bytes());
    data.extend(value.as_bytes());
}

fn write_shard(path: &Path, metadata: &[(&str, GgufValue)], name: &str, rows: u64, payload: &[u8]) {
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        write_string(&mut data, key);
        match value {
            GgufValue::String(value) => {
                data.extend(8u32.to_le_bytes());
                write_string(&mut data, value);
            }
            GgufValue::U16(value) => {
                data.extend(2u32.to_le_bytes());
                data.extend(value.to_le_bytes());
            }
            GgufValue::U32(value) => {
                data.extend(4u32.to_le_bytes());
                data.extend(value.to_le_bytes());
            }
            GgufValue::I32(value) => {
                data.extend(5u32.to_le_bytes());
                data.extend(value.to_le_bytes());
            }
            GgufValue::Array(values) => {
                data.extend(9u32.to_le_bytes());
                data.extend(10u32.to_le_bytes());
                data.extend((values.len() as u64).to_le_bytes());
                for value in values {
                    let GgufValue::U64(value) = value else {
                        panic!("expected U64 fixture array");
                    };
                    data.extend(value.to_le_bytes());
                }
            }
            _ => panic!("unsupported fixture metadata"),
        }
    }
    write_string(&mut data, name);
    data.extend(2u32.to_le_bytes());
    data.extend(32u64.to_le_bytes());
    data.extend(rows.to_le_bytes());
    data.extend(20u32.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    data.resize(data.len().next_multiple_of(32), 0);
    data.extend(payload);
    fs::write(path, data).unwrap();
}

fn metadata(index: u16, count: u16, total: i32) -> Vec<(&'static str, GgufValue)> {
    let mut fields = vec![
        ("split.no", GgufValue::U16(index)),
        ("split.count", GgufValue::U16(count)),
        ("split.tensors.count", GgufValue::I32(total)),
    ];
    if index == 0 {
        fields.extend([
            ("general.architecture", GgufValue::String("qwen4exp".into())),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufValue::U32(32),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufValue::Array(vec![GgufValue::U64(0), GgufValue::U64(2)]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufValue::Array(vec![GgufValue::U64(2), GgufValue::U64(3)]),
            ),
        ]);
    }
    fields
}

fn fixture_paths() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let trunk_path = dir.path().join("test-00001-of-00002.gguf");
    let ple_path = dir.path().join("test-00002-of-00002.gguf");
    (dir, trunk_path, ple_path)
}

#[test]
fn maps_split_ple_payload_from_the_companion() {
    let (_dir, trunk_path, ple_path) = fixture_paths();
    write_shard(&trunk_path, &metadata(0, 2, 2), "trunk", 1, &[0; 18]);
    write_shard(&ple_path, &metadata(1, 2, 2), PLE_TENSOR, 6, &[0x47; 108]);

    let trunk = GgufArchive::mmap_path(&trunk_path).unwrap();
    let companion = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap().unwrap();
    assert!(companion.architecture().is_none());
    let table = companion.tensor_by_name(PLE_TENSOR).unwrap();
    assert_eq!(companion.tensor_payload(table).unwrap(), &[0x47; 108]);
}

#[test]
fn leaves_a_single_archive_in_place() {
    let (_dir, trunk_path, _) = fixture_paths();
    write_shard(&trunk_path, &[], PLE_TENSOR, 5, &[0; 90]);
    let trunk = GgufArchive::mmap_path(&trunk_path).unwrap();
    assert!(open_qwen4_ple_shard(&trunk_path, &trunk).unwrap().is_none());
}

#[test]
fn rejects_missing_or_inconsistent_companion() {
    let (_dir, trunk_path, ple_path) = fixture_paths();
    write_shard(&trunk_path, &metadata(0, 2, 2), "trunk", 1, &[0; 18]);
    let trunk = GgufArchive::mmap_path(&trunk_path).unwrap();
    let missing = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap_err();
    assert!(missing.to_string().contains("test-00002-of-00002.gguf"));

    write_shard(&ple_path, &metadata(1, 2, 3), PLE_TENSOR, 5, &[0; 90]);
    let inconsistent = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap_err();
    assert!(inconsistent
        .to_string()
        .contains("inconsistent split metadata"));
}

#[test]
fn rejects_wrong_shape_and_short_payload() {
    let (_dir, trunk_path, ple_path) = fixture_paths();
    write_shard(&trunk_path, &metadata(0, 2, 2), "trunk", 1, &[0; 18]);
    let trunk = GgufArchive::mmap_path(&trunk_path).unwrap();

    write_shard(&ple_path, &metadata(1, 2, 2), PLE_TENSOR, 4, &[0; 72]);
    let shape = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap_err();
    assert!(shape
        .to_string()
        .contains("expected width 32 and at least 5 rows"));

    write_shard(&ple_path, &metadata(1, 2, 2), PLE_TENSOR, 5, &[0; 89]);
    let short = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap_err();
    assert!(short.to_string().contains("out of range"));
}

#[test]
fn rejects_a_tensor_name_present_in_both_shards() {
    let (_dir, trunk_path, ple_path) = fixture_paths();
    write_shard(&trunk_path, &metadata(0, 2, 2), PLE_TENSOR, 5, &[0; 90]);
    write_shard(&ple_path, &metadata(1, 2, 2), PLE_TENSOR, 5, &[0; 90]);
    let trunk = GgufArchive::mmap_path(&trunk_path).unwrap();
    let duplicate = open_qwen4_ple_shard(&trunk_path, &trunk).unwrap_err();
    assert!(duplicate
        .to_string()
        .contains("duplicate Qwen4 split tensor"));
}
