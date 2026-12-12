//! Optional device state for a single Qwen4 full-attention layer of a sequence.

use std::{ffi::c_void, ptr, sync::OnceLock};

use crate::backend::CudaDeviceQuantMatrix;
use crate::error::{BitNetError, Result};
use crate::ggml::load_cuda_quant_library;

use super::super::cuda_dense::CudaDense;
use super::super::cuda_experts::JointDescriptor;
use super::super::cuda_hyper::HyperDescriptor;
use super::super::cuda_segment::Mixer;
use super::AttentionParams;

#[repr(C)]
struct Config {
    width: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary: u32,
    capacity: u32,
    epsilon: f32,
    scale: f32,
}

#[repr(C)]
struct Matrix {
    weights: *const c_void,
    row_bytes: usize,
    ty: u32,
    cols: u32,
    rows: u32,
}

impl Matrix {
    fn describe(matrix: &CudaDeviceQuantMatrix) -> Option<Self> {
        Some(Self {
            weights: matrix.device_address()? as *const c_void,
            row_bytes: matrix.row_bytes(),
            ty: matrix.ggml_type(),
            cols: matrix.in_cols().try_into().ok()?,
            rows: matrix.out_rows().try_into().ok()?,
        })
    }
}

type Create = unsafe extern "C" fn(
    *const Config,
    *const Matrix,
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
            // The quant library stays loaded for the process lifetime.
            Some(unsafe {
                Functions {
                    create: *library
                        .get::<Create>(b"rbitnet_cuda_qwen4_attention_create\0")
                        .ok()?,
                    destroy: *library
                        .get::<Destroy>(b"rbitnet_cuda_qwen4_attention_destroy\0")
                        .ok()?,
                    step: *library
                        .get::<Step>(b"rbitnet_cuda_qwen4_attention_step\0")
                        .ok()?,
                    chunk: library
                        .get::<Chunk>(b"rbitnet_cuda_qwen4_attention_chunk\0")
                        .ok()
                        .map(|symbol| *symbol),
                }
            })
        })
        .as_ref()
}

pub(super) struct CudaAttention {
    context: usize,
    functions: &'static Functions,
    width: usize,
    // The CUDA context borrows these device buffers until destroy.
    _weights: [CudaDeviceQuantMatrix; 4],
}

impl CudaAttention {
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
        Mixer::Attention.full(self.context, descriptors, experts, residual, position)
    }

    pub(super) fn mix_segment(
        &mut self,
        descriptors: &[HyperDescriptor; 2],
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        Mixer::Attention.mix(self.context, descriptors, residual, position)
    }

    pub(super) fn available(dense: &CudaDense, offsets: [usize; 4]) -> bool {
        functions().is_some() && offsets.iter().all(|&offset| dense.matrix(offset).is_some())
    }

    pub(super) fn new(
        dense: &CudaDense,
        offsets: [usize; 4],
        params: AttentionParams,
        capacity: usize,
        query_norm: &[f32],
        key_norm: &[f32],
        frequency: &[f32],
    ) -> Option<Self> {
        let functions = functions()?;
        let weights = [
            dense.matrix(offsets[0])?,
            dense.matrix(offsets[1])?,
            dense.matrix(offsets[2])?,
            dense.matrix(offsets[3])?,
        ];
        let width = weights[0].in_cols();
        let config = Config {
            width: width.try_into().ok()?,
            heads: params.heads.try_into().ok()?,
            kv_heads: params.kv_heads.try_into().ok()?,
            head_dim: params.head_dim.try_into().ok()?,
            rotary: params.rope_dims.try_into().ok()?,
            capacity: capacity.try_into().ok()?,
            epsilon: params.eps,
            scale: params.scale,
        };
        let matrices = [
            Matrix::describe(&weights[0])?,
            Matrix::describe(&weights[1])?,
            Matrix::describe(&weights[2])?,
            Matrix::describe(&weights[3])?,
        ];
        let context = unsafe {
            (functions.create)(
                &config,
                matrices.as_ptr(),
                query_norm.as_ptr(),
                key_norm.as_ptr(),
                frequency.as_ptr(),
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
        let mut output = vec![0.0; self.width];
        self.step(input, position, Some(&mut output))?;
        Ok(output)
    }

    pub(super) fn advance(&mut self, input: &[f32], position: usize) -> Result<()> {
        self.step(input, position, None)
    }

    pub(super) fn chunk(
        &mut self,
        inputs: &[Vec<f32>],
        position: usize,
        cache_only: bool,
    ) -> Option<Result<Vec<Vec<f32>>>> {
        let chunk = self.functions.chunk?;
        let count = inputs.len();
        if !(2..=32).contains(&count) {
            return None;
        }
        if position > u32::MAX as usize || inputs.iter().any(|row| row.len() != self.width) {
            return Some(Err(BitNetError::Inference(
                "Invalid Qwen4 attention chunk activations or position".into(),
            )));
        }
        let input: Vec<f32> = inputs.iter().flatten().copied().collect();
        let mut output = if cache_only {
            Vec::new()
        } else {
            vec![0.0; input.len()]
        };
        let output_ptr = if cache_only {
            ptr::null_mut()
        } else {
            output.as_mut_ptr()
        };
        let status = unsafe {
            chunk(
                self.context as *mut c_void,
                input.as_ptr(),
                position as u32,
                count as u32,
                output_ptr,
            )
        };
        if status == 5 {
            // Native workspace refusal leaves the cache unchanged.
            return None;
        }
        if status != 0 {
            return Some(Err(BitNetError::Inference(format!(
                "Qwen4 CUDA attention chunk failed: {status}"
            ))));
        }
        let position_bytes = std::mem::size_of::<u32>() as u64;
        crate::perf::record_gpu_transfer(
            std::mem::size_of_val(input.as_slice()) as u64 + position_bytes,
            std::mem::size_of_val(output.as_slice()) as u64,
            if cache_only { 2 } else { 4 },
        );
        Some(Ok(output
            .chunks_exact(self.width)
            .map(<[f32]>::to_vec)
            .collect()))
    }

    fn step(&mut self, input: &[f32], position: usize, output: Option<&mut [f32]>) -> Result<()> {
        if input.len() != self.width || position > u32::MAX as usize {
            return Err(BitNetError::Inference(
                "Invalid Qwen4 attention activation or position".into(),
            ));
        }
        let produces_output = output.is_some();
        let output = output.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr);
        let status = unsafe {
            (self.functions.step)(
                self.context as *mut c_void,
                input.as_ptr(),
                position as u32,
                output,
            )
        };
        if status != 0 {
            return Err(BitNetError::Inference(format!(
                "Qwen4 CUDA attention step failed: {status}"
            )));
        }
        let bytes = std::mem::size_of_val(input) as u64;
        let position_bytes = std::mem::size_of::<u32>() as u64;
        let (download, gemvs) = if produces_output { (bytes, 4) } else { (0, 2) };
        crate::perf::record_gpu_transfer(bytes + position_bytes, download, gemvs);
        Ok(())
    }
}

impl Drop for CudaAttention {
    fn drop(&mut self) {
        unsafe { (self.functions.destroy)(self.context as *mut c_void) }
    }
}
