//! CUDA layer work from the input residual through the FFN hyperconnection.

use std::{ffi::c_void, sync::OnceLock};

use crate::error::{BitNetError, Result};
use crate::ggml::load_cuda_quant_library;

use super::cuda_experts::JointDescriptor;
use super::cuda_hyper::HyperDescriptor;
use super::cuda_ple::CudaPleDeviceDescriptor;
use super::ple::PleDeviceChunk;
use super::prefill::{MAX_CHUNK_TOKENS, MAX_RESIDENT_CHUNK_TOKENS};

type Run =
    unsafe extern "C" fn(*mut c_void, *const HyperDescriptor, u32, *const f32, *mut f32) -> i32;

type FullRun = unsafe extern "C" fn(
    *mut c_void,
    *const HyperDescriptor,
    *const JointDescriptor,
    u32,
    *const f32,
    *mut f32,
) -> i32;

type StackRun = unsafe extern "C" fn(*const StackLayer, u32, u32, *const f32, *mut f32) -> i32;

#[repr(C)]
pub(super) struct StackLayer {
    context: *mut c_void,
    kind: u32,
    mixers: [HyperDescriptor; 2],
    experts: JointDescriptor,
}

impl StackLayer {
    pub(super) fn gemvs(&self) -> u64 {
        15 + u64::from(self.kind)
    }

    pub(super) fn new(
        context: usize,
        mixer: Mixer,
        mixers: [HyperDescriptor; 2],
        experts: JointDescriptor,
    ) -> Self {
        Self {
            context: context as *mut c_void,
            kind: match mixer {
                Mixer::Delta => 0,
                Mixer::Attention => 1,
            },
            mixers,
            experts,
        }
    }
}

fn stack_function() -> Option<StackRun> {
    static RUN: OnceLock<Option<StackRun>> = OnceLock::new();
    *RUN.get_or_init(|| {
        if std::env::var("RBITNET_QWEN4_CUDA_STACK").as_deref() == Ok("0") {
            return None;
        }
        unsafe {
            load_cuda_quant_library()?
                .get::<StackRun>(b"rbitnet_cuda_qwen4_layer_stack\0")
                .ok()
                .map(|symbol| *symbol)
        }
    })
}

pub(super) fn stack_available() -> bool {
    stack_function().is_some()
}

pub(super) fn run_stack(
    layers: &[StackLayer],
    residual: &mut Vec<f32>,
    position: usize,
) -> Option<Result<()>> {
    let run = stack_function()?;
    let first = layers.first()?;
    let span = (first.mixers[0].width as usize).checked_mul(first.mixers[0].streams as usize)?;
    if layers.len() < 2 || residual.len() != span {
        return None;
    }
    let input = residual.as_mut_ptr();
    // Model::forward keeps the sequence mutably borrowed and all model buffers
    // alive until the synchronous native call completes.
    let status = unsafe {
        run(
            layers.as_ptr(),
            layers.len().try_into().ok()?,
            position.try_into().ok()?,
            input.cast_const(),
            input,
        )
    };
    if status == 3 {
        return None;
    }
    if status != 0 {
        return Some(Err(BitNetError::Inference(format!(
            "Qwen4 CUDA layer stack failed: {status}"
        ))));
    }
    let gemvs = layers.iter().map(StackLayer::gemvs).sum();
    let bytes = std::mem::size_of_val(residual.as_slice()) as u64;
    crate::perf::record_gpu_transfer(bytes, bytes, gemvs);
    Some(Ok(()))
}

type PrefillRun =
    unsafe extern "C" fn(*const StackLayer, u32, u32, u32, *const f32, *mut f32) -> i32;

fn prefill_stack_function() -> Option<PrefillRun> {
    static RUN: OnceLock<Option<PrefillRun>> = OnceLock::new();
    *RUN.get_or_init(|| {
        if std::env::var("RBITNET_QWEN4_CUDA_PREFILL_STACK").as_deref() == Ok("0") {
            return None;
        }
        unsafe {
            load_cuda_quant_library()?
                .get::<PrefillRun>(b"rbitnet_cuda_qwen4_prefill_stack\0")
                .ok()
                .map(|symbol| *symbol)
        }
    })
}

pub(super) fn prefill_stack_available() -> bool {
    prefill_stack_function().is_some()
}

type PrefillPleRun = unsafe extern "C" fn(
    *const StackLayer,
    u32,
    u32,
    u32,
    *const f32,
    *mut f32,
    *const CudaPleDeviceDescriptor,
    u32,
) -> i32;

fn prefill_ple_function() -> Option<PrefillPleRun> {
    static RUN: OnceLock<Option<PrefillPleRun>> = OnceLock::new();
    *RUN.get_or_init(|| {
        if !prefill_stack_available()
            || std::env::var("RBITNET_QWEN4_CUDA_PREFILL_STACK_PLE").as_deref() == Ok("0")
        {
            return None;
        }
        unsafe {
            load_cuda_quant_library()?
                .get::<PrefillPleRun>(b"rbitnet_cuda_qwen4_prefill_stack_ple\0")
                .ok()
                .map(|symbol| *symbol)
        }
    })
}

fn compact_ple_function() -> Option<PrefillPleRun> {
    static RUN: OnceLock<Option<PrefillPleRun>> = OnceLock::new();
    *RUN.get_or_init(|| {
        prefill_ple_function()?;
        unsafe {
            load_cuda_quant_library()?
                .get::<PrefillPleRun>(b"rbitnet_cuda_qwen4_prefill_stack_ple_compact\0")
                .ok()
                .map(|symbol| *symbol)
        }
    })
}

pub(super) fn compact_ple_available() -> bool {
    compact_ple_function().is_some()
}

pub(super) fn prefill_ple_available() -> bool {
    prefill_ple_function().is_some()
}

pub(super) fn run_prefill_stack(
    layers: &[StackLayer],
    residuals: &mut [Vec<f32>],
    position: usize,
    cache_only: bool,
    ple: Option<(usize, &PleDeviceChunk)>,
) -> Option<Result<()>> {
    let run = prefill_stack_function()?;
    let first = layers.first()?;
    let span = (first.mixers[0].width as usize).checked_mul(first.mixers[0].streams as usize)?;
    let compact = cache_only && ple.is_some() && compact_ple_available();
    let input_width = if compact {
        first.mixers[0].width as usize
    } else {
        span
    };
    let capacity = if ple.is_some() {
        MAX_RESIDENT_CHUNK_TOKENS
    } else {
        MAX_CHUNK_TOKENS
    };
    if !(2..=capacity).contains(&residuals.len())
        || residuals.iter().any(|row| row.len() != input_width)
    {
        return None;
    }
    let mut buffer = Vec::with_capacity(input_width.checked_mul(residuals.len())?);
    for row in residuals.iter() {
        buffer.extend_from_slice(row);
    }
    let output = if cache_only {
        std::ptr::null_mut()
    } else {
        buffer.as_mut_ptr()
    };
    // The calling model retains its borrowed weights and mutable sequence through the
    // synchronous call. The native entry point stages the input before writing output.
    let count = layers.len().try_into().ok()?;
    let position = position.try_into().ok()?;
    let tokens = residuals.len().try_into().ok()?;
    let status = unsafe {
        if let Some((layer, prepared)) = ple {
            let run_ple = if compact {
                compact_ple_function()?
            } else {
                prefill_ple_function()?
            };
            run_ple(
                layers.as_ptr(),
                count,
                position,
                tokens,
                buffer.as_ptr(),
                output,
                prepared.descriptor(),
                layer.try_into().ok()?,
            )
        } else {
            run(
                layers.as_ptr(),
                count,
                position,
                tokens,
                buffer.as_ptr(),
                output,
            )
        }
    };
    if status == 3 {
        return None;
    }
    if status != 0 {
        return Some(Err(BitNetError::Inference(format!(
            "Qwen4 CUDA prefill stack failed: {status}"
        ))));
    }
    let bytes = std::mem::size_of_val(buffer.as_slice()) as u64;
    let projections = layers
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            if cache_only && index + 1 == layers.len() {
                if layer.kind == 0 {
                    5
                } else {
                    4
                }
            } else {
                layer.gemvs()
            }
        })
        .sum::<u64>()
        * residuals.len() as u64;
    crate::perf::record_gpu_transfer(
        bytes + if compact { 0 } else { 8 },
        if cache_only { 0 } else { bytes },
        projections,
    );
    if !cache_only {
        for (residual, row) in residuals.iter_mut().zip(buffer.chunks_exact(span)) {
            residual.copy_from_slice(row);
        }
    }
    Some(Ok(()))
}

pub(super) enum Mixer {
    Delta,
    Attention,
}

impl Mixer {
    pub(super) fn full(
        self,
        context: usize,
        descriptors: &[HyperDescriptor; 2],
        experts: &JointDescriptor,
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<()>> {
        static DELTA: OnceLock<Option<FullRun>> = OnceLock::new();
        static ATTENTION: OnceLock<Option<FullRun>> = OnceLock::new();
        let (function, symbol) = match self {
            Self::Delta => (&DELTA, b"rbitnet_cuda_qwen4_delta_full_layer\0".as_slice()),
            Self::Attention => (
                &ATTENTION,
                b"rbitnet_cuda_qwen4_attention_full_layer\0".as_slice(),
            ),
        };
        let run = *function
            .get_or_init(|| {
                if matches!(
                    std::env::var("RBITNET_QWEN4_CUDA_FULL_LAYER").as_deref(),
                    Ok("0")
                ) {
                    return None;
                }
                unsafe {
                    load_cuda_quant_library()?
                        .get::<FullRun>(symbol)
                        .ok()
                        .map(|symbol| *symbol)
                }
            })
            .as_ref()?;
        let span = (descriptors[0].width as usize).checked_mul(descriptors[0].streams as usize)?;
        if residual.len() != span {
            return None;
        }
        let buffer = residual.as_mut_ptr();
        // Native code stages the input before writing back to the same host buffer.
        // The borrowed expert runtime workspace stays locked for the whole call.
        let status = unsafe {
            run(
                context as *mut c_void,
                descriptors.as_ptr(),
                experts,
                position.try_into().ok()?,
                buffer.cast_const(),
                buffer,
            )
        };
        if status == 3 {
            return None;
        }
        if status != 0 {
            return Some(Err(BitNetError::Inference(format!(
                "Qwen4 CUDA full layer failed: {status}"
            ))));
        }
        let gemvs = match self {
            Self::Delta => 15,
            Self::Attention => 16,
        };
        let bytes = std::mem::size_of_val(residual.as_slice()) as u64;
        crate::perf::record_gpu_transfer(bytes, bytes, gemvs);
        Some(Ok(()))
    }

    fn function(&self) -> Option<Run> {
        static DELTA: OnceLock<Option<Run>> = OnceLock::new();
        static ATTENTION: OnceLock<Option<Run>> = OnceLock::new();
        let (function, symbol) = match self {
            Self::Delta => (&DELTA, b"rbitnet_cuda_qwen4_delta_segment\0".as_slice()),
            Self::Attention => (
                &ATTENTION,
                b"rbitnet_cuda_qwen4_attention_segment\0".as_slice(),
            ),
        };
        *function.get_or_init(|| {
            if matches!(
                std::env::var("RBITNET_QWEN4_CUDA_SEGMENT").as_deref(),
                Ok("0")
            ) {
                return None;
            }
            // The globally loaded library owns the function for the process lifetime.
            unsafe {
                load_cuda_quant_library()?
                    .get::<Run>(symbol)
                    .ok()
                    .map(|symbol| *symbol)
            }
        })
    }

    pub(super) fn mix(
        self,
        context: usize,
        descriptors: &[HyperDescriptor; 2],
        residual: &mut Vec<f32>,
        position: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        let run = self.function()?;
        let width = descriptors[0].width as usize;
        let streams = descriptors[0].streams as usize;
        let span = width.checked_mul(streams)?;
        if residual.len() != span {
            return None;
        }
        let mut output = vec![0.0; span + width + streams];
        // Callers borrow the state mutably and retain both HyperConnections through the call.
        let status = unsafe {
            run(
                context as *mut c_void,
                descriptors.as_ptr(),
                position.try_into().ok()?,
                residual.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        if status == 3 {
            return None;
        }
        if status != 0 {
            return Some(Err(BitNetError::Inference(format!(
                "Qwen4 CUDA layer segment failed: {status}"
            ))));
        }
        let gemvs = match self {
            Self::Delta => 7,
            Self::Attention => 8,
        };
        crate::perf::record_gpu_transfer(
            std::mem::size_of_val(residual.as_slice()) as u64,
            std::mem::size_of_val(output.as_slice()) as u64,
            gemvs,
        );
        let mut mixed = output.split_off(span);
        let inject = mixed.split_off(width);
        *residual = output;
        Some(Ok((mixed, inject)))
    }
}
