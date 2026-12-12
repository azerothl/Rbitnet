//! Batched CPU-gathered embeddings through the resident PLE projections.

use std::{
    ffi::c_void,
    ptr::null_mut,
    sync::{Arc, OnceLock},
};

use crate::backend::{CudaDeviceBuffer, CudaDeviceQuantMatrix, CudaRuntime};
use crate::error::{BitNetError, Result};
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

type Project = unsafe extern "C" fn(*const Matrix, *const f32, u32, *mut f32) -> i32;

pub(super) struct CudaPle {
    weights: [CudaDeviceQuantMatrix; 2],
    project: Project,
}

impl CudaPle {
    pub(super) fn load(dense: &CudaDense, key: u64, value: u64) -> Option<Self> {
        static PROJECT: OnceLock<Option<Project>> = OnceLock::new();
        let project = *PROJECT
            .get_or_init(|| {
                if std::env::var("RBITNET_QWEN4_CUDA_BATCH_PLE").as_deref() == Ok("0") {
                    return None;
                }
                unsafe {
                    load_cuda_quant_library()?
                        .get::<Project>(b"rbitnet_cuda_qwen4_ple_project_chunk\0")
                        .ok()
                        .map(|symbol| *symbol)
                }
            })
            .as_ref()?;
        let weights = [
            dense.matrix(key.try_into().ok()?)?,
            dense.matrix(value.try_into().ok()?)?,
        ];
        if weights.iter().any(|matrix| matrix.ggml_type() != 30) {
            return None;
        }
        Some(Self { weights, project })
    }

    pub(super) fn project(&self, input: &[f32], count: usize) -> Option<Result<Vec<f32>>> {
        let cols = self.weights[0].in_cols();
        if !(2..=32).contains(&count) || input.len() != cols.checked_mul(count)? {
            return None;
        }
        let matrices = [
            Matrix::describe(&self.weights[0])?,
            Matrix::describe(&self.weights[1])?,
        ];
        let mut output = vec![
            0.0;
            count.checked_mul(
                self.weights[0]
                    .out_rows()
                    .checked_add(self.weights[1].out_rows())?
            )?
        ];
        let status = unsafe {
            (self.project)(
                matrices.as_ptr(),
                input.as_ptr(),
                count as u32,
                output.as_mut_ptr(),
            )
        };
        if status == 3 {
            return None;
        }
        if status != 0 {
            return Some(Err(BitNetError::Inference(format!(
                "Qwen4 CUDA PLE prefill failed: {status}"
            ))));
        }
        crate::perf::record_gpu_transfer(
            std::mem::size_of_val(input) as u64,
            std::mem::size_of_val(output.as_slice()) as u64,
            2 * count as u64,
        );
        Some(Ok(output))
    }
}

type HistoryCreate = unsafe extern "C" fn(usize) -> *mut c_void;
type HistoryDestroy = unsafe extern "C" fn(*mut c_void);

struct HistoryFunctions {
    create: HistoryCreate,
    destroy: HistoryDestroy,
}

fn history_functions() -> Option<&'static HistoryFunctions> {
    static FUNCTIONS: OnceLock<Option<HistoryFunctions>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(|| {
            let library = load_cuda_quant_library()?;
            Some(unsafe {
                HistoryFunctions {
                    create: *library
                        .get::<HistoryCreate>(b"rbitnet_cuda_qwen4_ple_history_create\0")
                        .ok()?,
                    destroy: *library
                        .get::<HistoryDestroy>(b"rbitnet_cuda_qwen4_ple_history_destroy\0")
                        .ok()?,
                }
            })
        })
        .as_ref()
}

pub(super) struct CudaPleHistory {
    pointer: usize,
    cells: usize,
    destroy: HistoryDestroy,
}

impl Drop for CudaPleHistory {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.pointer as *mut c_void) }
    }
}

pub(super) struct CudaPleDeviceConfig {
    pub(super) width: u32,
    pub(super) streams: u32,
    pub(super) taps: u32,
    pub(super) dilation: u32,
    pub(super) epsilon: f32,
}

#[repr(C)]
pub(super) struct CudaPleDeviceDescriptor {
    matrices: [Matrix; 2],
    norms: *const f32,
    conv: *const f32,
    history: *mut f32,
    embeddings: *const f32,
    width: u32,
    streams: u32,
    taps: u32,
    dilation: u32,
    oldest: u32,
    epsilon: f32,
    score_scale: f32,
}

pub(super) struct CudaPleDevice {
    weights: [CudaDeviceQuantMatrix; 2],
    constants: CudaDeviceBuffer,
    runtime: Arc<CudaRuntime>,
    history_api: &'static HistoryFunctions,
    config: CudaPleDeviceConfig,
}

impl CudaPleDevice {
    pub(super) fn load(
        dense: &CudaDense,
        offsets: [u64; 2],
        config: CudaPleDeviceConfig,
        norms: [&[f32]; 3],
        conv: &[f32],
    ) -> Option<Self> {
        let history_api = history_functions()?;
        let span = config.width.checked_mul(config.streams)? as usize;
        let (key, value) = (offsets[0].try_into().ok()?, offsets[1].try_into().ok()?);
        let weights = [dense.matrix(key)?, dense.matrix(value)?];
        if !(1..=4096).contains(&config.width)
            || !(1..=32).contains(&config.streams)
            || !(1..=16).contains(&config.taps)
            || !(1..=16).contains(&config.dilation)
            || span > 32768
            || norms.iter().any(|norm| norm.len() != span)
            || conv.len() != span * config.taps as usize
            || weights.iter().any(|matrix| matrix.ggml_type() != 30)
            || weights[0].out_rows() != span
            || weights[1].out_rows() != config.width as usize
            || weights[0].in_cols() != weights[1].in_cols()
            || !(4..=32768).contains(&weights[0].in_cols())
            || weights[0].in_cols() % 4 != 0
        {
            return None;
        }
        let constant_values: Vec<_> = norms.into_iter().chain([conv]).flatten().copied().collect();
        let runtime = CudaRuntime::try_load()?;
        let constants = runtime.upload_f32(&constant_values)?;
        Some(Self {
            weights,
            constants,
            runtime,
            history_api,
            config,
        })
    }

    pub(super) fn allocate_history(&self, cells: usize) -> Option<CudaPleHistory> {
        let pointer = unsafe { (self.history_api.create)(cells) };
        (!pointer.is_null()).then(|| CudaPleHistory {
            pointer: pointer as usize,
            cells,
            destroy: self.history_api.destroy,
        })
    }

    pub(super) fn upload_history(&self, history: &CudaPleHistory, data: &[f32]) -> bool {
        history.cells == data.len()
            && self.runtime.copy_host_to_device(
                history.pointer as *mut c_void,
                data.as_ptr().cast(),
                std::mem::size_of_val(data),
            )
    }

    pub(super) fn download_history(&self, history: &CudaPleHistory, data: &mut [f32]) -> bool {
        history.cells == data.len()
            && self.runtime.copy_device_to_host(
                data.as_mut_ptr().cast(),
                history.pointer as *const c_void,
                std::mem::size_of_val(data),
            )
    }

    pub(super) fn describe(
        &self,
        history: Option<&CudaPleHistory>,
        oldest: usize,
        embeddings: &[f32],
    ) -> Option<CudaPleDeviceDescriptor> {
        let norms: *const f32 = self.constants.as_device_ptr().cast();
        let span = self.config.width as usize * self.config.streams as usize;
        Some(CudaPleDeviceDescriptor {
            matrices: [
                Matrix::describe(&self.weights[0])?,
                Matrix::describe(&self.weights[1])?,
            ],
            norms,
            conv: norms.wrapping_add(3 * span),
            history: history.map_or(null_mut(), |buffer| buffer.pointer as *mut f32),
            embeddings: embeddings.as_ptr(),
            width: self.config.width,
            streams: self.config.streams,
            taps: self.config.taps,
            dilation: self.config.dilation,
            oldest: oldest.try_into().ok()?,
            epsilon: self.config.epsilon,
            score_scale: (self.config.width as f32).sqrt().recip(),
        })
    }
}
