//! Two-file Qwen4 GGUF layout with a separate PLE embedding table.

use std::collections::HashSet;
use std::path::Path;

use super::{GgufArchive, GgufValue};
use crate::error::{BitNetError, Result};

const PLE_TENSOR: &str = "per_layer_token_embd.weight";
const SPLIT_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];

/// Maps the PLE companion of a Qwen4 trunk, if the trunk declares a split.
/// The second file may omit the first file's architecture and model metadata.
pub(crate) fn open_qwen4_ple_shard(
    model_path: &Path,
    trunk: &GgufArchive,
) -> Result<Option<GgufArchive>> {
    if SPLIT_KEYS
        .iter()
        .all(|key| !trunk.metadata.contains_key(*key))
    {
        return Ok(None);
    }

    let [index, count, tensors] = split_metadata(trunk)?;
    if index != 0 {
        return Err(BitNetError::InvalidGguf(
            "open Qwen4 from the first GGUF shard (split.no = 0)".into(),
        ));
    }
    if count == 1 {
        return if tensors == trunk.tensor_count() as u64 {
            Ok(None)
        } else {
            Err(BitNetError::InvalidGguf(
                "Qwen4 GGUF tensor count does not match split.tensors.count".into(),
            ))
        };
    }
    if count != 2 {
        return Err(BitNetError::InvalidGguf(format!(
            "Qwen4 PLE expects one or two GGUF shards, found {count}"
        )));
    }

    const FIRST_SUFFIX: &str = "-00001-of-00002.gguf";
    let base = model_path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(FIRST_SUFFIX))
        .filter(|base| !base.is_empty())
        .ok_or_else(|| {
            BitNetError::InvalidGguf(format!(
                "Qwen4 first split filename must end in {FIRST_SUFFIX}"
            ))
        })?;
    let companion_path = model_path.with_file_name(format!("{base}-00002-of-00002.gguf"));
    let companion = GgufArchive::mmap_path(&companion_path).map_err(|error| {
        BitNetError::InvalidGguf(format!(
            "cannot open Qwen4 PLE companion {}: {error}",
            companion_path.display()
        ))
    })?;

    if split_metadata(&companion)? != [1, count, tensors]
        || tensors != (trunk.tensor_count() + companion.tensor_count()) as u64
        || trunk.version != companion.version
        || companion
            .architecture()
            .is_some_and(|architecture| Some(architecture) != trunk.architecture())
    {
        return Err(BitNetError::InvalidGguf(
            "Qwen4 GGUF shards have inconsistent split metadata or tensor totals".into(),
        ));
    }

    let mut names = HashSet::new();
    for tensor in trunk.tensors.iter().chain(&companion.tensors) {
        if !names.insert(&tensor.name) {
            return Err(BitNetError::InvalidGguf(format!(
                "duplicate Qwen4 split tensor {}",
                tensor.name
            )));
        }
    }
    let table = companion
        .tensor_by_name(PLE_TENSOR)
        .filter(|_| companion.tensor_count() == 1)
        .ok_or_else(|| {
            BitNetError::InvalidGguf(format!(
                "Qwen4 PLE companion must contain only {PLE_TENSOR}"
            ))
        })?;
    let [width, min_rows] = ple_shape(trunk)?;
    // The converter may pad the table past the last addressable PLE row.
    if !matches!(table.dimensions.as_slice(), [actual_width, rows]
        if *actual_width == width && *rows >= min_rows)
    {
        return Err(BitNetError::InvalidGguf(format!(
            "{PLE_TENSOR} has shape {:?}, expected width {width} and at least {min_rows} rows",
            table.dimensions
        )));
    }
    companion.tensor_payload(table)?;
    Ok(Some(companion))
}

fn split_metadata(archive: &GgufArchive) -> Result<[u64; 3]> {
    let required = |key| {
        archive.metadata_u64(key).ok_or_else(|| {
            BitNetError::InvalidGguf(format!("missing or invalid Qwen4 GGUF metadata {key}"))
        })
    };
    Ok([
        required(SPLIT_KEYS[0])?,
        required(SPLIT_KEYS[1])?,
        required(SPLIT_KEYS[2])?,
    ])
}

fn ple_shape(trunk: &GgufArchive) -> Result<[u64; 2]> {
    let invalid_shape = || BitNetError::InvalidGguf("invalid Qwen4 PLE table metadata".into());
    let width = trunk
        .metadata_u64("qwen4exp.embedding_length_per_layer_input")
        .filter(|width| *width > 0)
        .ok_or_else(invalid_shape)?;
    let (Some(GgufValue::Array(offsets)), Some(GgufValue::Array(sizes))) = (
        trunk.metadata.get("qwen4exp.ple.head_offsets"),
        trunk.metadata.get("qwen4exp.ple.head_vocab_sizes"),
    ) else {
        return Err(invalid_shape());
    };
    if offsets.is_empty() || offsets.len() != sizes.len() {
        return Err(invalid_shape());
    }
    let mut rows = 0;
    for (offset, size) in offsets.iter().zip(sizes) {
        let (GgufValue::U64(offset), GgufValue::U64(size)) = (offset, size) else {
            return Err(invalid_shape());
        };
        let end = offset
            .checked_add(*size)
            .filter(|end| *size > 0 && *end <= i32::MAX as u64)
            .ok_or_else(invalid_shape)?;
        rows = rows.max(end);
    }
    Ok([width, rows])
}

#[cfg(test)]
mod tests;
