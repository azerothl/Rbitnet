//! Device-resident routed expert banks for Qwen4 I-quant GGUFs.

use std::{
    ffi::c_void,
    ptr::null_mut,
    sync::{Arc, Mutex, OnceLock},
};

use crate::backend::{CudaDeviceBuffer, CudaDeviceQuantMatrix, CudaRuntime};
use crate::error::{BitNetError, Result};
use crate::ggml::{cuda_iquant_codebooks, load_cuda_quant_library};
use crate::gguf::{GgufArchive, GgufTensorInfo};
use crate::qwen35::gdn::silu_inplace;

use super::blocks::ExpertParams;
use super::cuda_dense::CudaDense;

type GroupedGemv = unsafe extern "C" fn(
    u32,
    *const c_void,
    *const c_void,
    usize,
    u32,
    u32,
    u32,
    *const u32,
    u32,
    *const f32,
    u32,
    *mut f32,
    *mut c_void,
) -> i32;

// Host descriptors compatible with RbitnetMoeConfig / RbitnetLlamaMatrix.
#[repr(C)]
struct MoeConfig {
    width: u32,
    hidden: u32,
    experts: u32,
    selected: u32,
    oai: u32,
}

#[repr(C)]
struct MoeMatrix {
    weights: *const c_void,
    row_bytes: usize,
    ggml_type: u32,
    columns: u32,
    rows: u32,
}

type GroupedMoe = unsafe extern "C" fn(
    *const MoeConfig,
    *const MoeMatrix,
    *const c_void,
    *const u32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut c_void,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
struct JointConfig {
    width: u32,
    routed_hidden: u32,
    shared_hidden: u32,
    experts: u32,
    selected: u32,
    expert_scale: f32,
}

// Host layout shared with RbitnetQwen4FfnDescriptor.
#[repr(C)]
pub(super) struct JointDescriptor {
    config: JointConfig,
    matrices: [MoeMatrix; 8],
    codebooks: *const c_void,
    router_bias: *const f32,
    workspace: *mut c_void,
    workspace_bytes: usize,
}

type JointWorkspace = unsafe extern "C" fn(*const JointConfig) -> usize;
type JointSubmit = unsafe extern "C" fn(
    *const JointConfig,
    *const MoeMatrix,
    *const c_void,
    *const f32,
    *const f32,
    *mut c_void,
    usize,
    *mut f32,
    *mut c_void,
) -> i32;

type JointChunk = unsafe extern "C" fn(*const JointDescriptor, *const f32, u32, *mut f32) -> i32;

struct JointFunctions {
    workspace_bytes: JointWorkspace,
    submit: JointSubmit,
    submit_chunk: Option<JointChunk>,
}

fn joint_functions() -> Option<&'static JointFunctions> {
    static FUNCTIONS: OnceLock<Option<JointFunctions>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(|| {
            let library = load_cuda_quant_library()?;
            let batch_enabled = std::env::var("RBITNET_QWEN4_CUDA_BATCH_FFN").as_deref() != Ok("0");
            Some(unsafe {
                JointFunctions {
                    workspace_bytes: *library
                        .get::<JointWorkspace>(b"rbitnet_cuda_qwen4_joint_ffn_workspace_bytes\0")
                        .ok()?,
                    submit: *library
                        .get::<JointSubmit>(b"rbitnet_cuda_qwen4_joint_ffn\0")
                        .ok()?,
                    submit_chunk: if batch_enabled {
                        library
                            .get::<JointChunk>(b"rbitnet_cuda_qwen4_joint_ffn_chunk\0")
                            .ok()
                            .map(|symbol| *symbol)
                    } else {
                        None
                    },
                }
            })
        })
        .as_ref()
}

struct JointExperts {
    config: JointConfig,
    submit: JointSubmit,
    submit_chunk: Option<JointChunk>,
    workspace_bytes: usize,
    // Routed banks are owned by CudaExperts. These handles retain the rest.
    routers: [CudaDeviceQuantMatrix; 2],
    shared: [CudaDeviceQuantMatrix; 3],
}

// The optional CUDA extension binds precomputed signed fragments to the
// canonical device codebooks. Unbind before either allocation is freed.
type PackIq = unsafe extern "C" fn(*const c_void, *mut c_void, usize) -> i32;

pub(super) struct CudaExpertRuntime {
    packed_iq: Option<(PackIq, CudaDeviceBuffer)>,
    device: Arc<CudaRuntime>,
    codebooks: CudaDeviceBuffer,
    gemv: GroupedGemv,
    width: u32,
    hidden: u32,
    selected: u32,
    scratch: Mutex<Scratch>,
}

impl Drop for CudaExpertRuntime {
    fn drop(&mut self) {
        if let Some((pack, _)) = &self.packed_iq {
            unsafe { pack(self.codebooks.as_device_ptr(), null_mut(), 0) };
        }
    }
}

struct Scratch {
    input: CudaDeviceBuffer,
    gate_up: CudaDeviceBuffer,
    down: CudaDeviceBuffer,
    exchange: Exchange,
    joint: Option<CudaDeviceBuffer>,
}

enum Exchange {
    Fused {
        submit: GroupedMoe,
        host_input_ids_and_weights: Vec<u32>,
    },
    Staged {
        ids: CudaDeviceBuffer,
        host_ids: Vec<u32>,
        host_gate_up: Vec<f32>,
        host_down: Vec<f32>,
    },
}

pub(super) struct CudaExperts {
    runtime: Arc<CudaExpertRuntime>,
    count: u32,
    gate: Bank,
    up: Bank,
    down: Bank,
    joint: Option<JointExperts>,
}

struct Bank {
    owner: CudaDeviceQuantMatrix,
    address: usize,
    columns: u32,
    rows: u32,
}

impl CudaExpertRuntime {
    pub(super) fn load(width: usize, hidden: usize, selected: usize) -> Result<Option<Arc<Self>>> {
        let Some(lib) = load_cuda_quant_library() else {
            return Ok(None);
        };
        let Ok(gemv) = (unsafe { lib.get::<GroupedGemv>(b"rbitnet_cuda_iquant_grouped_gemv\0") })
        else {
            return Ok(None);
        };
        let Some(device) = CudaRuntime::try_load() else {
            return Ok(None);
        };
        let gate_cells = hidden
            .checked_mul(selected)
            .ok_or_else(|| error("scratch size overflow"))?;
        let gate_up_cells = gate_cells
            .checked_mul(2)
            .ok_or_else(|| error("scratch size overflow"))?;
        let down_cells = width
            .checked_mul(selected)
            .ok_or_else(|| error("scratch size overflow"))?;
        let (width_dim, hidden_dim, selected_dim) = (dim(width)?, dim(hidden)?, dim(selected)?);
        if width % 256 != 0 || hidden % 256 != 0 || selected > u16::MAX as usize {
            return Ok(None);
        }
        let Some(codebooks) = device.upload_u8(&cuda_iquant_codebooks()) else {
            return Ok(None);
        };
        let fused = unsafe { lib.get::<GroupedMoe>(b"rbitnet_cuda_iquant_grouped_moe\0") }.ok();
        let (exchange, input_cells) = if let Some(submit) = fused {
            let cells = selected
                .checked_mul(2)
                .and_then(|route_cells| width.checked_add(route_cells))
                .ok_or_else(|| error("input size overflow"))?;
            (
                Exchange::Fused {
                    submit: *submit,
                    host_input_ids_and_weights: vec![0; cells],
                },
                cells,
            )
        } else {
            let host_ids = vec![0u32; selected];
            let Some(ids) = device.upload_raw(
                host_ids.as_ptr().cast(),
                std::mem::size_of_val(host_ids.as_slice()),
            ) else {
                return Ok(None);
            };
            (
                Exchange::Staged {
                    ids,
                    host_ids,
                    host_gate_up: vec![0.0; gate_up_cells],
                    host_down: vec![0.0; down_cells],
                },
                width.max(gate_cells),
            )
        };
        let Some(input) = device.upload_f32(&vec![0.0; input_cells]) else {
            return Ok(None);
        };
        let Some(gate_up) = device.upload_f32(&vec![0.0; gate_up_cells]) else {
            return Ok(None);
        };
        let Some(down) = device.upload_f32(&vec![0.0; down_cells]) else {
            return Ok(None);
        };
        tracing::info!(
            fused = matches!(&exchange, Exchange::Fused { .. }),
            "Qwen4 CUDA routed experts initialized"
        );
        let packed_iq = (|| {
            if std::env::var("RBITNET_QWEN4_CUDA_IQ_PREPACK").as_deref() != Ok("1")
                || std::env::var("RBITNET_QWEN4_CUDA_EXPERT_MMA").as_deref() != Ok("1")
                || std::env::var("RBITNET_QWEN4_CUDA_MMQ").as_deref() != Ok("1")
                || (width, hidden, selected) != (2048, 512, 8)
            {
                return None;
            }
            let pack = unsafe { *lib.get::<PackIq>(b"rbitnet_cuda_qwen4_pack_iq_v1 ").ok()? };
            let buffer = device.upload_u8(&vec![0; 240 * 1024])?;
            // Both buffers are runtime-owned. The initializer is synchronous.
            let status = unsafe {
                pack(
                    codebooks.as_device_ptr(),
                    buffer.as_device_ptr(),
                    buffer.nbytes(),
                )
            };
            if status != 0 {
                return None;
            }
            tracing::info!(bytes = buffer.nbytes(), "Qwen4 signed IQ fragments ready");
            Some((pack, buffer))
        })();
        Ok(Some(Arc::new(Self {
            packed_iq,
            device,
            codebooks,
            gemv: *gemv,
            width: width_dim,
            hidden: hidden_dim,
            selected: selected_dim,
            scratch: Mutex::new(Scratch {
                input,
                gate_up,
                down,
                exchange,
                joint: None,
            }),
        })))
    }
}

impl CudaExperts {
    pub(super) fn load(
        runtime: Arc<CudaExpertRuntime>,
        archive: Arc<GgufArchive>,
        layer: usize,
        expert_count: usize,
        remaining_vram: usize,
    ) -> Result<Option<Self>> {
        let width = runtime.width;
        let hidden = runtime.hidden;
        let count = dim(expert_count)?;
        if count < runtime.selected {
            return Err(error("bank has fewer experts than the routing width"));
        }
        let gate = expert_tensor(&archive, layer, "gate", width, hidden, count)?;
        let up = expert_tensor(&archive, layer, "up", width, hidden, count)?;
        let down = expert_tensor(&archive, layer, "down", hidden, width, count)?;
        let mut bytes = 0usize;
        for tensor in [gate, up, down] {
            if !matches!(tensor.ggml_type, 16 | 17 | 18 | 22) {
                return Ok(None);
            }
            bytes = bytes
                .checked_add(archive.tensor_payload(tensor)?.len())
                .ok_or_else(|| error("resident bank size overflow"))?;
        }
        if bytes > remaining_vram {
            return Ok(None);
        }

        // Admission is all or nothing for one layer. On failure the already
        // uploaded banks are dropped before the CPU path is selected.
        let Some(gate) = Bank::upload(&runtime.device, &archive, gate, width, hidden, count)?
        else {
            return Ok(None);
        };
        let Some(up) = Bank::upload(&runtime.device, &archive, up, width, hidden, count)? else {
            return Ok(None);
        };
        let Some(down) = Bank::upload(&runtime.device, &archive, down, hidden, width, count)?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            runtime,
            count,
            gate,
            up,
            down,
            joint: None,
        }))
    }

    pub(super) fn resident_bytes(&self) -> usize {
        self.gate.owner.bytes() + self.up.owner.bytes() + self.down.owner.bytes()
    }

    pub(super) fn place_joint(
        &mut self,
        dense: &CudaDense,
        archive: &Arc<GgufArchive>,
        layer: usize,
        shared_offsets: [usize; 3],
        params: ExpertParams,
        remaining_vram: usize,
    ) -> Result<Option<usize>> {
        let Some(functions) = joint_functions() else {
            return Ok(None);
        };
        let [Some(gate), Some(up), Some(down)] = shared_offsets.map(|offset| dense.matrix(offset))
        else {
            return Ok(None);
        };
        let shared = [gate, up, down];
        if shared
            .iter()
            .any(|matrix| !matches!(matrix.ggml_type(), 0 | 2 | 6 | 8 | 12 | 13 | 14 | 39))
        {
            return Ok(None);
        }
        let routed_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let shared_name = format!("blk.{layer}.ffn_gate_inp_shexp.weight");
        let (Some(router), Some(shared_router)) = (
            archive.tensor_by_name(&routed_name),
            archive.tensor_by_name(&shared_name),
        ) else {
            return Ok(None);
        };
        if router.ggml_type != 0 || shared_router.ggml_type != 0 {
            return Ok(None);
        }
        let runtime = &self.runtime;
        let config = JointConfig {
            width: runtime.width,
            routed_hidden: runtime.hidden,
            shared_hidden: dim(params.shared_hidden)?,
            experts: self.count,
            selected: runtime.selected,
            expert_scale: params.scale,
        };
        let workspace_bytes = unsafe { (functions.workspace_bytes)(&config) };
        if workspace_bytes == 0 {
            return Ok(None);
        }
        let mut scratch = runtime
            .scratch
            .lock()
            .map_err(|_| error("workspace lock poisoned"))?;
        let extra_workspace = match &scratch.joint {
            None => workspace_bytes,
            Some(workspace) if workspace.nbytes() >= workspace_bytes => 0,
            Some(_) => return Ok(None),
        };
        let bytes = archive
            .tensor_payload(router)?
            .len()
            .checked_add(archive.tensor_payload(shared_router)?.len())
            .and_then(|bytes| bytes.checked_add(extra_workspace))
            .ok_or_else(|| error("joint FFN resident size overflow"))?;
        if bytes > remaining_vram {
            return Ok(None);
        }
        let project_router = |tensor, rows| {
            CudaDeviceQuantMatrix::from_archive_range(
                Some(&runtime.device),
                Arc::clone(archive),
                tensor,
                0,
                rows,
                runtime.width as usize,
                false,
            )
        };
        let routers = [
            project_router(router, self.count as usize)?,
            project_router(shared_router, 1)?,
        ];
        if routers.iter().any(|matrix| !matrix.is_device_resident()) {
            return Ok(None);
        }
        if extra_workspace != 0 {
            let Some(workspace) = runtime.device.upload_u8(&vec![0; extra_workspace]) else {
                return Ok(None);
            };
            scratch.joint = Some(workspace);
        }
        self.joint = Some(JointExperts {
            config,
            submit: functions.submit,
            submit_chunk: functions.submit_chunk,
            workspace_bytes,
            routers,
            shared,
        });
        Ok(Some(bytes))
    }

    pub(super) fn apply_joint(&self, input: &[f32]) -> Option<Result<Vec<f32>>> {
        let joint = self.joint.as_ref()?;
        Some(self.run_joint(joint, input))
    }

    pub(super) fn apply_chunk(&self, inputs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        let submit = self.joint.as_ref()?.submit_chunk?;
        if !(2..=32).contains(&inputs.len()) {
            return None;
        }
        let width = self.runtime.width as usize;
        if inputs.iter().any(|input| input.len() != width) {
            return Some(Err(error("joint FFN chunk activation shape mismatch")));
        }
        let packed_input: Vec<f32> = inputs.iter().flatten().copied().collect();
        let mut packed_output = vec![0.0; packed_input.len()];
        self.with_joint_descriptor(|descriptor| {
            let status = unsafe {
                submit(
                    descriptor,
                    packed_input.as_ptr(),
                    inputs.len() as u32,
                    packed_output.as_mut_ptr(),
                )
            };
            if status == 3 {
                return None;
            }
            if status != 0 {
                return Some(Err(error(format!(
                    "joint FFN chunk failed (status {status})"
                ))));
            }
            let projections = 8 * inputs.len() as u64;
            for _ in 0..projections {
                self.runtime.device.record_device_resident_quant_gemv();
            }
            let bytes = std::mem::size_of_val(packed_input.as_slice()) as u64;
            crate::perf::record_gpu_transfer(bytes, bytes, projections);
            Some(Ok(packed_output
                .chunks_exact(width)
                .map(<[f32]>::to_vec)
                .collect()))
        })
    }

    /// The native stack supplies its own workspace. The model must retain the weights
    /// and codebooks for the duration of the stack call.
    pub(super) fn stack_descriptor(&self) -> Option<JointDescriptor> {
        let joint = self.joint.as_ref()?;
        self.describe_joint(joint, null_mut(), joint.workspace_bytes)
            .ok()
    }

    /// The callback must complete native use of the workspace before returning.
    pub(super) fn with_joint_descriptor<T>(
        &self,
        callback: impl FnOnce(&JointDescriptor) -> Option<Result<T>>,
    ) -> Option<Result<T>> {
        let joint = self.joint.as_ref()?;
        let scratch = match self.runtime.scratch.lock() {
            Ok(scratch) => scratch,
            Err(_) => return Some(Err(error("workspace lock poisoned"))),
        };
        let descriptor = match self.describe_joint_with_scratch(joint, &scratch) {
            Ok(descriptor) => descriptor,
            Err(error) => return Some(Err(error)),
        };
        callback(&descriptor)
    }

    fn describe_joint_with_scratch(
        &self,
        joint: &JointExperts,
        scratch: &Scratch,
    ) -> Result<JointDescriptor> {
        let workspace = scratch
            .joint
            .as_ref()
            .ok_or_else(|| error("joint FFN workspace missing"))?;
        self.describe_joint(joint, workspace.as_device_ptr(), workspace.nbytes())
    }

    fn describe_joint(
        &self,
        joint: &JointExperts,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> Result<JointDescriptor> {
        let resident = |matrix| {
            MoeMatrix::from_device(matrix)
                .ok_or_else(|| error("joint FFN expects resident weights"))
        };
        Ok(JointDescriptor {
            config: joint.config,
            matrices: [
                resident(&joint.routers[0])?,
                resident(&joint.routers[1])?,
                self.gate.description()?,
                self.up.description()?,
                self.down.description()?,
                resident(&joint.shared[0])?,
                resident(&joint.shared[1])?,
                resident(&joint.shared[2])?,
            ],
            codebooks: self.runtime.codebooks.as_device_ptr(),
            router_bias: std::ptr::null(),
            workspace,
            workspace_bytes,
        })
    }

    fn run_joint(&self, joint: &JointExperts, input: &[f32]) -> Result<Vec<f32>> {
        let runtime = &self.runtime;
        if input.len() != runtime.width as usize {
            return Err(error("joint FFN activation shape mismatch"));
        }
        let scratch = runtime
            .scratch
            .lock()
            .map_err(|_| error("workspace lock poisoned"))?;
        let descriptor = self.describe_joint_with_scratch(joint, &scratch)?;
        let io = scratch.input.as_device_ptr().cast::<f32>();
        upload(&runtime.device, io.cast(), input)?;
        let status = unsafe {
            (joint.submit)(
                &descriptor.config,
                descriptor.matrices.as_ptr(),
                descriptor.codebooks,
                descriptor.router_bias,
                io,
                descriptor.workspace,
                descriptor.workspace_bytes,
                io,
                null_mut(),
            )
        };
        let mut output = vec![0.0; input.len()];
        // Complete the default stream before the workspace can be reused, even if a launch failed.
        let completed = download(&runtime.device, &mut output, io.cast());
        if status != 0 {
            return Err(error(format!("joint FFN failed (status {status})")));
        }
        completed?;
        for _ in 0..8 {
            runtime.device.record_device_resident_quant_gemv();
        }
        crate::perf::record_gpu_transfer(0, 0, 8);
        Ok(output)
    }

    pub(super) fn apply(
        &self,
        input: &[f32],
        selected: &[usize],
        routed_weights: &[f32],
    ) -> Result<Vec<f32>> {
        let runtime = &self.runtime;
        let width = runtime.width as usize;
        if input.len() != width
            || selected.len() != runtime.selected as usize
            || selected.len() != routed_weights.len()
            || selected.iter().any(|&expert| expert >= self.count as usize)
        {
            return Err(error("activation or routing shape mismatch"));
        }
        let device = &runtime.device;
        let mut scratch = runtime
            .scratch
            .lock()
            .map_err(|_| error("workspace lock poisoned"))?;
        let Scratch {
            input: device_input,
            gate_up,
            down,
            exchange,
            ..
        } = &mut *scratch;
        let input_ptr = device_input.as_device_ptr().cast::<f32>();
        let gate = gate_up.as_device_ptr().cast::<f32>();
        let gate_cells = selected.len() * runtime.hidden as usize;
        let up = gate.wrapping_add(gate_cells);
        let down = down.as_device_ptr().cast::<f32>();
        let mut result = vec![0.0; width];

        match exchange {
            Exchange::Fused {
                submit,
                host_input_ids_and_weights,
            } => {
                let (host_input, host_routes) = host_input_ids_and_weights.split_at_mut(width);
                let (host_ids, host_weights) = host_routes.split_at_mut(selected.len());
                for (dst, &activation) in host_input.iter_mut().zip(input) {
                    *dst = activation.to_bits();
                }
                for (dst, &expert) in host_ids.iter_mut().zip(selected) {
                    *dst = expert as u32;
                }
                for (dst, &weight) in host_weights.iter_mut().zip(routed_weights) {
                    *dst = weight.to_bits();
                }
                upload(device, input_ptr.cast(), host_input_ids_and_weights)?;
                let ids_ptr = input_ptr.wrapping_add(width).cast();
                let weights_ptr = input_ptr.wrapping_add(width + selected.len());
                let config = MoeConfig {
                    width: runtime.width,
                    hidden: runtime.hidden,
                    experts: self.count,
                    selected: runtime.selected,
                    oai: 0,
                };
                let matrices = [
                    self.gate.description()?,
                    self.up.description()?,
                    self.down.description()?,
                ];
                // The kernels run in order on one stream. The final output
                // can reuse the input prefix once gate/up has finished.
                let status = unsafe {
                    submit(
                        &config,
                        matrices.as_ptr(),
                        runtime.codebooks.as_device_ptr(),
                        ids_ptr,
                        weights_ptr,
                        input_ptr,
                        gate,
                        up,
                        down,
                        input_ptr,
                        null_mut(),
                    )
                };
                if status != 0 {
                    return Err(error(format!("fused routed FFN failed (status {status})")));
                }
                download(device, &mut result, input_ptr.cast())?;
            }
            Exchange::Staged {
                ids,
                host_ids,
                host_gate_up,
                host_down,
            } => {
                for (dst, &expert) in host_ids.iter_mut().zip(selected) {
                    *dst = expert as u32;
                }
                let ids_ptr = ids.as_device_ptr();
                upload(device, ids_ptr, host_ids)?;
                upload(device, input_ptr.cast(), input)?;
                self.launch(&self.gate, ids_ptr.cast(), input_ptr, 0, gate)?;
                self.launch(&self.up, ids_ptr.cast(), input_ptr, 0, up)?;
                download(device, host_gate_up, gate.cast())?;
                let (host_gate, host_up) = host_gate_up.split_at_mut(gate_cells);
                silu_inplace(host_gate);
                for (g, &u) in host_gate.iter_mut().zip(host_up.iter()) {
                    *g *= u;
                }
                upload(device, input_ptr.cast(), host_gate)?;
                self.launch(&self.down, ids_ptr.cast(), input_ptr, runtime.hidden, down)?;
                download(device, host_down, down.cast())?;
                for (expert, &weight) in host_down.chunks_exact(width).zip(routed_weights) {
                    for (sum, &value) in result.iter_mut().zip(expert) {
                        *sum += weight * value;
                    }
                }
            }
        }
        for _ in 0..3 {
            device.record_device_resident_quant_gemv();
        }
        crate::perf::record_gpu_transfer(0, 0, 3);
        Ok(result)
    }

    fn launch(
        &self,
        bank: &Bank,
        ids: *const u32,
        input: *const f32,
        input_stride: u32,
        output: *mut f32,
    ) -> Result<()> {
        let runtime = &self.runtime;
        // The bank and workspace own every device pointer used by this launch.
        let status = unsafe {
            (runtime.gemv)(
                bank.owner.ggml_type(),
                runtime.codebooks.as_device_ptr(),
                bank.address as *const c_void,
                bank.owner.row_bytes(),
                bank.columns,
                bank.rows,
                self.count,
                ids,
                runtime.selected,
                input,
                input_stride,
                output,
                null_mut(),
            )
        };
        if status != 0 {
            return Err(error(format!(
                "grouped GEMV failed for type {} (status {status})",
                bank.owner.ggml_type()
            )));
        }
        Ok(())
    }
}

// All three matrices must have been placed by the dense residency planner.
// A missing DLL export or unsupported quantization uses the existing FFN path.
pub(super) fn apply_shared_cuda(
    dense: &CudaDense,
    offsets: [usize; 3],
    input: &[f32],
) -> Option<Result<Vec<f32>>> {
    type SharedFfn = unsafe extern "C" fn(*const MoeMatrix, *const f32, *mut f32) -> i32;
    static SHARED_FFN: OnceLock<Option<SharedFfn>> = OnceLock::new();
    let submit = (*SHARED_FFN.get_or_init(|| {
        let library = load_cuda_quant_library()?;
        unsafe {
            library
                .get::<SharedFfn>(b"rbitnet_cuda_qwen4_shared_ffn\0")
                .ok()
                .map(|symbol| *symbol)
        }
    }))?;
    let weights = [
        dense.matrix(offsets[0])?,
        dense.matrix(offsets[1])?,
        dense.matrix(offsets[2])?,
    ];
    if input.len() != weights[0].in_cols() {
        return Some(Err(error("shared FFN activation shape mismatch")));
    }
    let matrices = [
        MoeMatrix::from_device(&weights[0])?,
        MoeMatrix::from_device(&weights[1])?,
        MoeMatrix::from_device(&weights[2])?,
    ];
    let mut output = vec![0.0; weights[2].out_rows()];
    // The local weights keep the device buffers alive for this synchronous call.
    let status = unsafe { submit(matrices.as_ptr(), input.as_ptr(), output.as_mut_ptr()) };
    if status == 1 {
        return None;
    }
    if status != 0 {
        return Some(Err(error(format!("shared FFN failed (status {status})"))));
    }
    if let Some(device) = CudaRuntime::try_load() {
        for _ in 0..3 {
            device.record_device_resident_quant_gemv();
        }
    }
    crate::perf::record_gpu_transfer(
        std::mem::size_of_val(input) as u64,
        std::mem::size_of_val(output.as_slice()) as u64,
        3,
    );
    Some(Ok(output))
}

impl MoeMatrix {
    fn from_device(matrix: &CudaDeviceQuantMatrix) -> Option<Self> {
        Some(Self {
            weights: matrix.device_address()? as *const c_void,
            row_bytes: matrix.row_bytes(),
            ggml_type: matrix.ggml_type(),
            columns: dim(matrix.in_cols()).ok()?,
            rows: dim(matrix.out_rows()).ok()?,
        })
    }
}

impl Bank {
    fn description(&self) -> Result<MoeMatrix> {
        Ok(MoeMatrix {
            weights: self.address as *const c_void,
            row_bytes: self.owner.row_bytes(),
            ggml_type: self.owner.ggml_type(),
            columns: self.columns,
            rows: dim(self.owner.out_rows())?,
        })
    }

    fn upload(
        device: &Arc<CudaRuntime>,
        archive: &Arc<GgufArchive>,
        tensor: &GgufTensorInfo,
        columns: u32,
        rows: u32,
        count: u32,
    ) -> Result<Option<Self>> {
        let flattened_rows = (rows as usize)
            .checked_mul(count as usize)
            .ok_or_else(|| error("resident bank row count overflow"))?;
        let owner = CudaDeviceQuantMatrix::from_archive_range(
            Some(device),
            Arc::clone(archive),
            tensor,
            0,
            flattened_rows,
            columns as usize,
            true,
        )?;
        let Some(address) = owner.device_address() else {
            return Ok(None);
        };
        Ok(Some(Self {
            owner,
            address,
            columns,
            rows,
        }))
    }
}

fn expert_tensor<'a>(
    archive: &'a GgufArchive,
    layer: usize,
    projection: &str,
    columns: u32,
    rows: u32,
    count: u32,
) -> Result<&'a GgufTensorInfo> {
    let name = format!("blk.{layer}.ffn_{projection}_exps.weight");
    let tensor = archive
        .tensor_by_name(&name)
        .ok_or_else(|| BitNetError::InvalidGguf(format!("Qwen4 is missing {name}")))?;
    if tensor.dimensions != [u64::from(columns), u64::from(rows), u64::from(count)] {
        return Err(BitNetError::InvalidGguf(format!(
            "Qwen4 expert bank {name} has unexpected dimensions {:?}",
            tensor.dimensions,
        )));
    }
    Ok(tensor)
}

fn dim(value: usize) -> Result<u32> {
    u32::try_from(value)
        .ok()
        .filter(|&n| n != 0)
        .ok_or_else(|| error("invalid CUDA dimension"))
}

fn upload<T>(device: &CudaRuntime, ptr: *mut c_void, data: &[T]) -> Result<()> {
    device
        .copy_host_to_device(ptr, data.as_ptr().cast(), std::mem::size_of_val(data))
        .then_some(())
        .ok_or_else(|| error("activation upload failed"))
}

fn download(device: &CudaRuntime, data: &mut [f32], ptr: *const c_void) -> Result<()> {
    device
        .copy_device_to_host(data.as_mut_ptr().cast(), ptr, std::mem::size_of_val(data))
        .then_some(())
        .ok_or_else(|| error("activation download failed"))
}

fn error(message: impl std::fmt::Display) -> BitNetError {
    BitNetError::Inference(format!("Qwen4 CUDA experts: {message}"))
}
