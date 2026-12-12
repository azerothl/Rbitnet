//! Qwen4's fused final HyperConnection and vocabulary projection.

use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    ptr::null_mut,
    sync::OnceLock,
};

use crate::backend::CudaDeviceQuantMatrix;
use crate::error::{BitNetError, Result};
use crate::ggml::load_cuda_quant_library;

use super::{cuda_hyper::HyperDescriptor, cuda_segment::StackLayer};

pub(super) enum Prediction {
    Logits(Vec<f32>),
    Greedy(u32),
}

#[repr(C)]
struct Matrix {
    weights: *const c_void,
    row_bytes: usize,
    ty: u32,
    cols: u32,
    rows: u32,
}

type Head = unsafe extern "C" fn(
    *const HyperDescriptor,
    *const Matrix,
    *const f32,
    *mut f32,
    *mut u32,
) -> i32;

type StackHead = unsafe extern "C" fn(
    *const StackLayer,
    u32,
    u32,
    *const HyperDescriptor,
    *const Matrix,
    *const f32,
    *mut f32,
    *mut u32,
) -> i32;

struct Functions {
    head: Head,
    stack_head: Option<StackHead>,
}

fn functions() -> Option<&'static Functions> {
    static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(|| {
            let library = load_cuda_quant_library()?;
            Some(unsafe {
                Functions {
                    head: *library.get::<Head>(b"rbitnet_cuda_qwen4_head\0").ok()?,
                    stack_head: library
                        .get::<StackHead>(b"rbitnet_cuda_qwen4_layer_stack_head\0")
                        .ok()
                        .map(|symbol| *symbol),
                }
            })
        })
        .as_ref()
}

pub(super) struct CudaHead {
    weights: CudaDeviceQuantMatrix,
    functions: &'static Functions,
}

impl CudaHead {
    pub(super) fn load(weights: CudaDeviceQuantMatrix) -> Option<Self> {
        if std::env::var("RBITNET_QWEN4_CUDA_HEAD").as_deref() == Ok("0")
            || !weights.is_device_resident()
            || !matches!(weights.ggml_type(), 0 | 2 | 6 | 8 | 12 | 13 | 14 | 39)
        {
            return None;
        }
        Some(Self {
            weights,
            functions: functions()?,
        })
    }

    pub(super) fn predict(
        &self,
        hyper: &HyperDescriptor,
        residual: &[f32],
        greedy: bool,
        stack: Option<(&[StackLayer], usize)>,
    ) -> Option<Result<Prediction>> {
        let rows = self.weights.out_rows();
        let matrix = Matrix {
            weights: self.weights.device_address()? as *const c_void,
            row_bytes: self.weights.row_bytes(),
            ty: self.weights.ggml_type(),
            cols: self.weights.in_cols().try_into().ok()?,
            rows: rows.try_into().ok()?,
        };
        let span = (hyper.width as usize).checked_mul(hyper.streams as usize)?;
        if residual.len() != span || matrix.cols != hyper.width {
            return None;
        }

        let mut logits = if greedy { Vec::new() } else { vec![0.0; rows] };
        let mut selected = u32::MAX;
        let scores = if greedy {
            null_mut()
        } else {
            logits.as_mut_ptr()
        };
        let token: *mut u32 = if greedy { &mut selected } else { null_mut() };
        // The model's borrowed descriptors and the host buffers live until
        // the synchronous native call completes.
        let (status, gemvs) = if let Some((layers, position)) = stack {
            let run = self.functions.stack_head?;
            if layers.len() < 2 {
                return None;
            }
            let status = unsafe {
                run(
                    layers.as_ptr(),
                    layers.len().try_into().ok()?,
                    position.try_into().ok()?,
                    hyper,
                    &matrix,
                    residual.as_ptr(),
                    scores,
                    token,
                )
            };
            (
                status,
                3 + layers.iter().map(StackLayer::gemvs).sum::<u64>(),
            )
        } else {
            (
                unsafe { (self.functions.head)(hyper, &matrix, residual.as_ptr(), scores, token) },
                3,
            )
        };
        if status != 0 {
            return if stack.is_none() || status == 3 {
                None
            } else {
                Some(Err(BitNetError::Inference(format!(
                    "Qwen4 CUDA stack and output head failed: {status}"
                ))))
            };
        }
        if greedy && selected as usize >= rows {
            return Some(Err(BitNetError::Inference(
                "Qwen4 CUDA output head returned an invalid token".into(),
            )));
        }
        let position_bytes = if stack.is_some() { size_of::<u32>() } else { 0 };
        let output_bytes = if greedy {
            size_of::<u32>()
        } else {
            size_of_val(logits.as_slice())
        };
        crate::perf::record_gpu_transfer(
            (size_of_val(residual) + position_bytes) as u64,
            output_bytes as u64,
            gemvs,
        );
        Some(Ok(if greedy {
            Prediction::Greedy(selected)
        } else {
            Prediction::Logits(logits)
        }))
    }
}
