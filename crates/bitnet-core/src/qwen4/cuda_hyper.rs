//! Device-resident weights and a fused projection for Qwen4 HyperConnections.

use std::{ffi::c_void, sync::OnceLock};

use crate::backend::{CudaDeviceBuffer, CudaDeviceQuantMatrix, CudaRuntime};
use crate::ggml::load_cuda_quant_library;

use super::cuda_dense::CudaDense;

#[repr(C)]
struct Matrix {
    weights: *const c_void,
    row_bytes: usize,
    ty: u32,
    cols: u32,
    rows: u32,
}

#[repr(C)]
pub(super) struct HyperDescriptor {
    matrices: [Matrix; 2],
    norm: *const f32,
    pub(super) width: u32,
    pub(super) streams: u32,
    epsilon: f32,
}

type Mix = unsafe extern "C" fn(
    *const Matrix,
    *const f32,
    u32,
    u32,
    f32,
    u32,
    u32,
    *const f32,
    *mut f32,
) -> i32;

pub(super) struct CudaHyper {
    norm: CudaDeviceBuffer,
    weights: [CudaDeviceQuantMatrix; 2],
    mix: Mix,
}

impl CudaHyper {
    pub(super) fn load(dense: &CudaDense, offsets: [usize; 2], norm: &[f32]) -> Option<Self> {
        static MIX: OnceLock<Option<Mix>> = OnceLock::new();
        let mix = *MIX
            .get_or_init(|| unsafe {
                load_cuda_quant_library()?
                    .get::<Mix>(b"rbitnet_cuda_qwen4_hyper_mix\0")
                    .ok()
                    .map(|symbol| *symbol)
            })
            .as_ref()?;
        let weights = [dense.matrix(offsets[0])?, dense.matrix(offsets[1])?];
        if weights
            .iter()
            .any(|matrix| !matches!(matrix.ggml_type(), 0 | 2 | 6 | 8 | 12 | 13 | 14 | 39))
            || weights[0].in_cols() > 131072
            || weights[1].in_cols() > 8192
        {
            return None;
        }
        let norm = CudaRuntime::try_load()?.upload_f32(norm)?;
        Some(Self { norm, weights, mix })
    }

    pub(super) fn describe(
        &self,
        width: usize,
        streams: usize,
        epsilon: f32,
    ) -> Option<HyperDescriptor> {
        if width == 0 || width > 32768 || streams == 0 || streams > 64 {
            return None;
        }
        let describe = |matrix: &CudaDeviceQuantMatrix| {
            Some(Matrix {
                weights: matrix.device_address()? as *const c_void,
                row_bytes: matrix.row_bytes(),
                ty: matrix.ggml_type(),
                cols: matrix.in_cols().try_into().ok()?,
                rows: matrix.out_rows().try_into().ok()?,
            })
        };
        Some(HyperDescriptor {
            matrices: [describe(&self.weights[0])?, describe(&self.weights[1])?],
            norm: self.norm.as_device_ptr().cast(),
            width: width.try_into().ok()?,
            streams: streams.try_into().ok()?,
            epsilon,
        })
    }

    pub(super) fn apply(
        &self,
        residual: &[f32],
        width: usize,
        streams: usize,
        epsilon: f32,
        scatter: bool,
        count: usize,
    ) -> Option<Vec<f32>> {
        if residual.len() != width.checked_mul(streams)?.checked_mul(count)? {
            return None;
        }
        let extra = if scatter { streams } else { 0 };
        let mut output = vec![0.0; (width + extra).checked_mul(count)?];
        let desc = self.describe(width, streams, epsilon)?;
        // The buffers live through the synchronous call and native scratch is thread-local.
        let status = unsafe {
            (self.mix)(
                desc.matrices.as_ptr(),
                desc.norm,
                desc.width,
                desc.streams,
                desc.epsilon,
                u32::from(scatter),
                count.try_into().ok()?,
                residual.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        if status != 0 {
            return None;
        }
        crate::perf::record_gpu_transfer(
            std::mem::size_of_val(residual) as u64,
            std::mem::size_of_val(output.as_slice()) as u64,
            2,
        );
        Some(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the native CUDA quant library and a CUDA device"]
    fn chunk_preserves_injections_and_compact_rank_rows() {
        let runtime = CudaRuntime::try_load().expect("CUDA runtime");
        let library = load_cuda_quant_library().expect("CUDA quant library");
        let mix = *unsafe {
            library
                .get::<Mix>(b"rbitnet_cuda_qwen4_hyper_mix\0")
                .expect("HyperConnection CUDA entry point")
        };
        let (width, streams, rank) = (32, 3, 32);
        let span = width * streams;
        let matrix = |rows, cols| {
            let coefficients = (0..rows * cols)
                .flat_map(|i| (((i % 31) as f32 - 15.0) / 64.0).to_le_bytes())
                .collect();
            CudaDeviceQuantMatrix::from_payload(Some(&runtime), 0, coefficients, rows, cols)
                .expect("CUDA test matrix")
        };
        let cuda = CudaHyper {
            norm: runtime
                .upload_f32(&vec![1.0; span])
                .expect("CUDA test norm"),
            weights: [matrix(rank + streams, span), matrix(span, rank)],
            mix,
        };
        let input: Vec<f32> = (0..span * 3)
            .map(|i| ((i * 13 + 19) % 103) as f32 / 64.0 - 0.5)
            .collect();
        let grouped = cuda
            .apply(&input, width, streams, 1e-5, true, 3)
            .expect("batched HyperConnection");
        let singles: Vec<f32> = input
            .chunks_exact(span)
            .flat_map(|row| {
                cuda.apply(row, width, streams, 1e-5, true, 1)
                    .expect("scalar HyperConnection")
            })
            .collect();
        assert_eq!(grouped, singles);
    }
}
