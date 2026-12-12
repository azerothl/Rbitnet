//! Optional device state for a single Qwen4 DeltaNet layer of a sequence.

use std::{ffi::c_void, sync::OnceLock};

use crate::backend::CudaDeviceQuantMatrix;
use crate::error::{BitNetError, Result};
use crate::ggml::load_cuda_quant_library;

use super::blocks::DeltaParams;
use super::cuda_dense::CudaDense;
use super::cuda_experts::JointDescriptor;
use super::cuda_hyper::HyperDescriptor;
use super::cuda_segment::Mixer;

#[repr(C)]
struct Config {
    width: u32,
    head: u32,
    key_heads: u32,
    value_heads: u32,
    conv: u32,
    epsilon: f32,
}

#[repr(C)]
struct Matrix {
    weights: *const c_void,
    row_bytes: usize,
    ty: u32,
    cols: u32,
    rows: u32,
}

type Create = unsafe extern "C" fn(
    *const Config,
    *const Matrix,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Step = unsafe extern "C" fn(*mut c_void, *const f32, u32, *mut f32) -> i32;
type Chunk = unsafe extern "C" fn(*mut c_void, *const f32, u32, u32, *mut f32) -> i32;

struct Functions {
    create: Create,
    destroy: Destroy,
    step: Step,
    chunk: Option<Chunk>,
}

fn functions() -> Option<&'static Functions> {
    static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(|| {
            let library = load_cuda_quant_library()?;
            // The global CUDA quant library retains the exports for the process lifetime.
            Some(unsafe {
                Functions {
                    create: *library
                        .get::<Create>(b"rbitnet_cuda_qwen4_delta_create\0")
                        .ok()?,
                    destroy: *library
                        .get::<Destroy>(b"rbitnet_cuda_qwen4_delta_destroy\0")
                        .ok()?,
                    step: *library
                        .get::<Step>(b"rbitnet_cuda_qwen4_delta_step\0")
                        .ok()?,
                    chunk: library
                        .get::<Chunk>(b"rbitnet_cuda_qwen4_delta_chunk\0")
                        .ok()
                        .map(|symbol| *symbol),
                }
            })
        })
        .as_ref()
}

pub(super) struct CudaDelta {
    context: usize,
    functions: &'static Functions,
    width: usize,
    // These handles keep the borrowed device matrices alive until after destroy.
    _weights: [CudaDeviceQuantMatrix; 3],
}

impl CudaDelta {
    pub(super) fn available(dense: &CudaDense, offsets: [usize; 3]) -> bool {
        functions().is_some() && offsets.iter().all(|&offset| dense.matrix(offset).is_some())
    }

    pub(super) fn new(
        dense: &CudaDense,
        offsets: [usize; 3],
        params: DeltaParams,
        conv: &[f32],
        dt: &[f32],
        decay: &[f32],
        norm: &[f32],
    ) -> Option<Self> {
        let functions = functions()?;
        let weights = [
            dense.matrix(offsets[0])?,
            dense.matrix(offsets[1])?,
            dense.matrix(offsets[2])?,
        ];
        let width = weights[0].in_cols();
        let config = Config {
            width: width.try_into().ok()?,
            head: params.head_dim.try_into().ok()?,
            key_heads: params.key_heads.try_into().ok()?,
            value_heads: params.value_heads.try_into().ok()?,
            conv: params.taps.try_into().ok()?,
            epsilon: params.eps,
        };
        let describe = |matrix: &CudaDeviceQuantMatrix| {
            Some(Matrix {
                weights: matrix.device_address()? as *const c_void,
                row_bytes: matrix.row_bytes(),
                ty: matrix.ggml_type(),
                cols: matrix.in_cols().try_into().ok()?,
                rows: matrix.out_rows().try_into().ok()?,
            })
        };
        let descriptors = [
            describe(&weights[0])?,
            describe(&weights[1])?,
            describe(&weights[2])?,
        ];
        let context = unsafe {
            (functions.create)(
                &config,
                descriptors.as_ptr(),
                conv.as_ptr(),
                dt.as_ptr(),
                decay.as_ptr(),
                norm.as_ptr(),
            )
        };
        if context.is_null() {
            return None;
        }
        Some(Self {
            context: context as usize,
            functions,
            width,
            _weights: weights,
        })
    }

    pub(super) fn apply(&mut self, input: &[f32], position: usize) -> Result<Vec<f32>> {
        if input.len() != self.width || position > u32::MAX as usize {
            return Err(BitNetError::Inference(
                "Invalid Qwen4 DeltaNet activation or position".into(),
            ));
        }
        let mut output = vec![0.0; self.width];
        let status = unsafe {
            (self.functions.step)(
                self.context as *mut c_void,
                input.as_ptr(),
                position as u32,
                output.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(BitNetError::Inference(format!(
                "Qwen4 CUDA DeltaNet step failed: {status}"
            )));
        }
        let bytes = std::mem::size_of_val(input) as u64;
        crate::perf::record_gpu_transfer(bytes, bytes, 3);
        Ok(output)
    }

    pub(super) fn stack_context(&mut self) -> usize {
        self.context
    }

    pub(super) fn full_layer(
        &mut self,
        descriptors: &[HyperDescriptor; 2],
        experts: &JointDescriptor,
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<()>> {
        Mixer::Delta.full(self.context, descriptors, experts, residual, position)
    }

    pub(super) fn mix_segment(
        &mut self,
        descriptors: &[HyperDescriptor; 2],
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        Mixer::Delta.mix(self.context, descriptors, residual, position)
    }

    pub(super) fn apply_chunk(
        &mut self,
        inputs: &[Vec<f32>],
        position: usize,
    ) -> Option<Result<Vec<Vec<f32>>>> {
        let chunk = self.functions.chunk?;
        if !(2..=32).contains(&inputs.len()) || inputs.iter().any(|input| input.len() != self.width)
        {
            return None;
        }
        let input: Vec<f32> = inputs.iter().flatten().copied().collect();
        let mut output = vec![0.0; input.len()];
        let status = unsafe {
            chunk(
                self.context as *mut c_void,
                input.as_ptr(),
                position.try_into().ok()?,
                inputs.len().try_into().ok()?,
                output.as_mut_ptr(),
            )
        };
        if status == 3 {
            return None;
        }
        if status != 0 {
            return Some(Err(BitNetError::Inference(format!(
                "Qwen4 CUDA DeltaNet prefill failed: {status}"
            ))));
        }
        let bytes = std::mem::size_of_val(input.as_slice()) as u64;
        crate::perf::record_gpu_transfer(bytes, bytes, 3 * inputs.len() as u64);
        Some(Ok(output
            .chunks_exact(self.width)
            .map(<[f32]>::to_vec)
            .collect()))
    }
}

impl Drop for CudaDelta {
    fn drop(&mut self) {
        unsafe { (self.functions.destroy)(self.context as *mut c_void) }
    }
}
