use crate::error::{BitNetError, Result};
use crate::ggml::{ggml_nbytes, ggml_row_size, tensor_to_f32};
use crate::gguf::{GgufArchive, GgufValue};
use crate::qwen35::qmatvec::quant_matmul_vec;

use super::cuda_dense::CudaDense;

pub(super) struct Projections<'a> {
    pub(super) archive: &'a GgufArchive,
    pub(super) cuda: Option<&'a CudaDense>,
}

pub(super) fn invalid(message: impl Into<String>) -> BitNetError {
    BitNetError::InvalidGguf(message.into())
}

pub(super) fn number(gguf: &GgufArchive, key: &str) -> Result<usize> {
    let name = format!("qwen4exp.{key}");
    gguf.metadata_u64(&name)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value != 0)
        .ok_or_else(|| invalid(format!("missing or invalid {name}")))
}

pub(super) fn float(gguf: &GgufArchive, key: &str) -> Option<f32> {
    let name = format!("qwen4exp.{key}");
    match gguf.metadata.get(&name) {
        Some(GgufValue::F32(value)) => Some(*value),
        Some(GgufValue::F64(value)) => Some(*value as f32),
        _ => None,
    }
}

pub(super) fn tensor_vector(
    gguf: &GgufArchive,
    name: &str,
    dimensions: &[u64],
) -> Result<Vec<f32>> {
    let tensor = gguf
        .tensor_by_name(name)
        .ok_or_else(|| invalid(format!("Qwen4 is missing {name}")))?;
    if tensor.dimensions != dimensions {
        return Err(invalid(format!(
            "Qwen4 tensor {name} has shape {:?}, expected {dimensions:?}",
            tensor.dimensions
        )));
    }
    tensor_to_f32(gguf.tensor_payload(tensor)?, tensor.ggml_type, dimensions)
}

pub(super) struct Matrix {
    offset: usize,
    row_bytes: usize,
    cols: usize,
    rows: usize,
    slabs: usize,
    ggml_type: u32,
}

impl Matrix {
    pub(super) fn offset(&self) -> usize {
        self.offset
    }

    pub(super) fn load(gguf: &GgufArchive, name: &str, dims: &[usize]) -> Result<Self> {
        let tensor = gguf
            .tensor_by_name(name)
            .ok_or_else(|| invalid(format!("Qwen4 is missing {name}")))?;
        if tensor.dimensions.len() != dims.len()
            || !tensor
                .dimensions
                .iter()
                .zip(dims)
                .all(|(&actual, &expected)| actual == expected as u64)
        {
            return Err(invalid(format!(
                "Qwen4 tensor {name} has shape {:?}, expected {dims:?}",
                tensor.dimensions
            )));
        }
        let offset = usize::try_from(tensor.offset)
            .map_err(|_| invalid(format!("Qwen4 tensor {name} offset overflows")))?;
        let bytes = ggml_nbytes(&tensor.dimensions, tensor.ggml_type)?;
        if !offset
            .checked_add(bytes)
            .is_some_and(|end| end <= gguf.tensor_data().len())
        {
            return Err(invalid(format!("Qwen4 tensor {name} exceeds mapped shard")));
        }
        Ok(Self {
            offset,
            row_bytes: ggml_row_size(tensor.ggml_type, tensor.dimensions[0])?,
            cols: dims[0],
            rows: dims.get(1).copied().unwrap_or(1),
            slabs: dims.get(2).copied().unwrap_or(1),
            ggml_type: tensor.ggml_type,
        })
    }

    pub(super) fn apply(&self, projections: &Projections<'_>, input: &[f32]) -> Result<Vec<f32>> {
        if let Some(result) = projections
            .cuda
            .and_then(|cuda| cuda.project(self.offset, input))
        {
            return result;
        }
        self.apply_slab(projections.archive, input, 0)
    }

    pub(super) fn apply_slab(
        &self,
        gguf: &GgufArchive,
        input: &[f32],
        expert: usize,
    ) -> Result<Vec<f32>> {
        if expert >= self.slabs {
            return Err(invalid("Qwen4 expert out of range"));
        }
        let stride = self.rows * self.row_bytes;
        let start = self.offset + expert * stride;
        quant_matmul_vec(
            &gguf.tensor_data()[start..start + stride],
            self.ggml_type,
            self.cols,
            self.rows,
            input,
        )
    }

    pub(super) fn row(&self, gguf: &GgufArchive, row: usize) -> Result<Vec<f32>> {
        if row >= self.rows {
            return Err(invalid("Qwen4 token outside embedding table"));
        }
        let start = self.offset + row * self.row_bytes;
        tensor_to_f32(
            &gguf.tensor_data()[start..start + self.row_bytes],
            self.ggml_type,
            &[self.cols as u64],
        )
    }
}

pub(super) fn rms_norm(values: &mut [f32], weights: &[f32], eps: f32) {
    let squares = values
        .iter()
        .map(|&value| f64::from(value * value))
        .sum::<f64>() as f32;
    let scale = (squares / values.len() as f32 + eps).sqrt().recip();
    for (value, &weight) in values.iter_mut().zip(weights) {
        *value = (*value * scale) * weight;
    }
}

pub(super) fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}
