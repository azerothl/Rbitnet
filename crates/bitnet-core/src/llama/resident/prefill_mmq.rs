//! Optional resident CUDA prefill extensions. All symbols are looked up dynamically
//! so earlier CUDA libraries and the default projection paths continue to work.
use super::{c_void, BitNetError, Layer, LlamaModel, Result};

type ConfigureQ6KQ8 = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;

const Q6K_AUTO_LONG_PROMPT_TOKENS: usize = 128;
const Q6K_AUTO_DOWN_LAYOUT: u64 = 0xf929244f;
const Q6K_AUTO_SHORT_DOWN: u64 = 0xf9292440;
const Q6K_AUTO_LONG_DOWN: u64 = 0xf929244c;

pub(super) struct Q6KAutoScope {
    configure: ConfigureQ6KQ8,
    active_long: bool,
}

#[derive(Default)]
pub(super) struct PrefillMmq {
    pub(super) wide_prefill: bool,
    pub(super) tiled_attention: bool,
    pub(super) q4k_q8_calls: Option<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>,
    pub(super) q4k_q8_attention_calls: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub(super) q4k_mmq_calls: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub(super) q4k_mmq_fused_calls: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub(super) q4k_q8_down_calls: Option<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>,
    pub(super) q4k_mmq_down_calls: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub(super) q6k_q8_calls: Option<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>,
    pub(super) q6k_mmq_down_calls: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub(super) q6k_auto_scope: Option<Q6KAutoScope>,
}

// Reserve bare 0 for disabling the option. Layer zero is still available as 0:64.
fn mmq_scope(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.is_empty() && v != "0")
}

impl PrefillMmq {
    pub(super) fn configure(
        lib: &libloading::Library,
        context: usize,
        model: &LlamaModel,
        layers: &[Layer],
    ) -> Self {
        let c = &model.cfg;
        let wide_prefill = if std::env::var("RBITNET_CUDA_PREFILL_TOKENS").as_deref() == Ok("256") {
            type EnableWidePrefill = unsafe extern "C" fn(*mut c_void) -> i32;
            let enabled = unsafe {
                lib.get::<EnableWidePrefill>(b"rbitnet_cuda_llama_enable_prefill_256\0")
                    .is_ok_and(|enable| enable(context as *mut c_void) == 0)
            };
            if !enabled {
                tracing::warn!("256-token CUDA prefill unavailable for this context or library; using 128-token blocks");
            }
            enabled
        } else {
            false
        };
        let tiled_attention =
            if std::env::var("RBITNET_CUDA_PREFILL_TILED_ATTN").as_deref() == Ok("1") {
                type Enable = unsafe extern "C" fn(*mut c_void) -> i32;
                let enabled = unsafe {
                    lib.get::<Enable>(b"rbitnet_cuda_llama_enable_tiled_attention\0")
                        .is_ok_and(|enable| enable(context as *mut c_void) == 0)
                };
                if !enabled {
                    tracing::warn!(
                        "Experimental tiled Llama attention unavailable; keeping existing kernels"
                    );
                }
                enabled
            } else {
                false
            };
        let mut q4k_q8_calls = None;
        if let Ok(value) = std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8") {
            type Configure = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32;
            let scope = (|| {
                let mut fields = value.split(':');
                let projection = fields.next()?;
                let layers: u32 = fields.next()?.parse().ok()?;
                let first = (u32::try_from(c.n_layer).ok()?.checked_sub(layers)?) / 2;
                let up_layers = match (projection, fields.next()) {
                    ("gate", None) => 0,
                    ("gate-up", None) => layers,
                    ("gate-up", Some(count)) => count.parse().ok()?,
                    _ => return None,
                };
                fields
                    .next()
                    .is_none()
                    .then_some((first, layers, up_layers))
            })();
            q4k_q8_calls = scope.and_then(|(first, layers, up_layers)| unsafe {
                let configure = lib
                    .get::<Configure>(b"rbitnet_cuda_llama_configure_q4k_q8_ffn\0")
                    .ok()?;
                let read = lib
                    .get::<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>(
                        b"rbitnet_cuda_llama_q4k_q8_probe_results\0",
                    )
                    .ok()?;
                if configure(context as *mut c_void, first, layers, 2, 0, up_layers) != 0 {
                    return None;
                }
                if std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_TILE32").as_deref() == Ok("1") {
                    type EnableTile32 = unsafe extern "C" fn(*mut c_void) -> i32;
                    let enabled = lib
                        .get::<EnableTile32>(b"rbitnet_cuda_llama_enable_q4k_q8_tile32\0")
                        .is_ok_and(|enable| enable(context as *mut c_void) == 0);
                    if !enabled {
                        tracing::warn!(
                            "Q4_K gate/up 32-token tile unavailable; using the 16-token tile"
                        );
                    }
                    let shared_groups =
                        match std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_SHARED").as_deref() {
                            Ok("4") => Some(4),
                            Ok("8") => Some(8),
                            _ => None,
                        };
                    if let Some(groups) = shared_groups {
                        type ConfigureShared = unsafe extern "C" fn(*mut c_void, u32) -> i32;
                        let configured = lib
                            .get::<ConfigureShared>(b"rbitnet_cuda_llama_configure_q4k_q8_shared\0")
                            .is_ok_and(|configure| configure(context as *mut c_void, groups) == 0);
                        if !configured {
                            tracing::warn!(
                                "Shared Q8 activation tile unavailable; using direct loads"
                            );
                        }
                    }
                }
                if let Ok(mode) = std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_TILE64") {
                    let tile = match mode.as_str() {
                        "direct" => Some(1),
                        "shared2" => Some(2),
                        "shared4" => Some(4),
                        _ => None,
                    };
                    let configured = tile.is_some_and(|tile| {
                        lib.get::<unsafe extern "C" fn(*mut c_void, u32) -> i32>(
                            b"rbitnet_cuda_llama_configure_q4k_q8_tile64\0",
                        )
                        .is_ok_and(|configure| configure(context as *mut c_void, tile) == 0)
                    });
                    if !configured && mode != "0" {
                        tracing::warn!(
                            mode,
                            "Q4_K gate/up 64-token tile unavailable; keeping the configured tile"
                        );
                    }
                }
                Some(*read)
            });
            if q4k_q8_calls.is_none() {
                tracing::warn!(
                    scope = value,
                    "Q4_K × Q8 prefill scope unavailable; keeping existing kernels"
                );
            }
        }
        let mut q4k_q8_attention_calls = None;
        if q4k_q8_calls.is_some() {
            let passes = match std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_ATTN").as_deref() {
                Ok("2") => Some(2),
                Ok("3") => Some(3),
                _ => None,
            };
            if let Some(passes) = passes {
                type Configure = unsafe extern "C" fn(*mut c_void, u32) -> i32;
                type Read = unsafe extern "C" fn(*mut c_void) -> u32;
                q4k_q8_attention_calls = unsafe {
                    lib.get::<Configure>(b"rbitnet_cuda_llama_configure_q4k_q8_attention\0")
                        .ok()
                        .zip(
                            lib.get::<Read>(b"rbitnet_cuda_llama_q4k_q8_attention_calls\0")
                                .ok(),
                        )
                        .filter(|(configure, _)| configure(context as *mut c_void, passes) == 0)
                        .map(|(_, read)| *read)
                };
                if q4k_q8_attention_calls.is_none() {
                    tracing::warn!(
                        "Q4_K × Q8 query and attention output unavailable; using existing kernels"
                    );
                } else if passes == 3 {
                    let shared_groups =
                        match std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_ATTN_SHARED").as_deref() {
                            Ok("2") => Some(2),
                            Ok("4") => Some(4),
                            _ => None,
                        };
                    if let Some(groups) = shared_groups {
                        let enabled = unsafe {
                            lib.get::<Configure>(
                                b"rbitnet_cuda_llama_configure_q4k_q8_attention_shared\0",
                            )
                            .is_ok_and(|configure| configure(context as *mut c_void, groups) == 0)
                        };
                        if !enabled {
                            tracing::warn!("Shared Q8 activation tile for query and attention output unavailable; using direct loads");
                        }
                    }
                }
            }
        }
        let mut q4k_mmq_calls = None;
        if let Some(value) = mmq_scope(std::env::var("RBITNET_CUDA_PREFILL_Q4K_MMQ").ok()) {
            type Configure = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
            type Read = unsafe extern "C" fn(*mut c_void) -> u32;
            q4k_mmq_calls = (|| {
                let read =
                    unsafe { lib.get::<Read>(b"rbitnet_cuda_llama_q4k_mmq_calls\0") }.ok()?;
                let context = context as *mut c_void;
                let status = if value == "all" || value.starts_with("mask:") {
                    type Eligible = unsafe extern "C" fn(*mut c_void) -> u64;
                    type ConfigureScope = unsafe extern "C" fn(*mut c_void, u64, u32) -> i32;
                    let layers = if let Some(mask) = value.strip_prefix("mask:") {
                        u64::from_str_radix(mask, 16).ok()?
                    } else {
                        let eligible = unsafe {
                            lib.get::<Eligible>(b"rbitnet_cuda_llama_q4k_mmq_eligible_layers\0")
                        }
                        .ok()?;
                        unsafe { eligible(context) }
                    };
                    let configure = unsafe {
                        lib.get::<ConfigureScope>(b"rbitnet_cuda_llama_configure_q4k_mmq_scope\0")
                    }
                    .ok()?;
                    unsafe { configure(context, layers, 64) }
                } else {
                    let (layer, tile) = value.split_once(':').unwrap_or((&value, "64"));
                    let configure =
                        unsafe { lib.get::<Configure>(b"rbitnet_cuda_llama_configure_q4k_mmq\0") }
                            .ok()?;
                    unsafe { configure(context, layer.parse().ok()?, tile.parse().ok()?) }
                };
                (status == 0).then_some(*read)
            })();
            if q4k_mmq_calls.is_none() {
                tracing::warn!(scope = value, "Native Q4_K MMQ prefill unavailable");
            }
        }
        let mut q4k_mmq_fused_calls = None;
        if q4k_mmq_calls.is_some()
            && std::env::var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED").as_deref() == Ok("1")
        {
            type Enable = unsafe extern "C" fn(*mut c_void) -> i32;
            type EnableTile = unsafe extern "C" fn(*mut c_void, u32) -> i32;
            type Extend = unsafe extern "C" fn(*mut c_void, u32, u64) -> i32;
            type Read = unsafe extern "C" fn(*mut c_void) -> u32;
            q4k_mmq_fused_calls = (|| {
                let context = context as *mut c_void;
                let read =
                    unsafe { lib.get::<Read>(b"rbitnet_cuda_llama_q4k_mmq_fused_calls\0") }.ok()?;
                let tile = std::env::var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_TILE");
                let tile = match tile.as_deref() {
                    Ok("32") => 32,
                    Ok("64") | Err(std::env::VarError::NotPresent) => 64,
                    _ => return None,
                };
                let status = if let Ok(scope) =
                    std::env::var("RBITNET_CUDA_PREFILL_Q4K_MMQ_FUSED_SCOPE")
                {
                    let layers = if scope == "all" {
                        u64::MAX
                    } else {
                        u64::from_str_radix(scope.strip_prefix("mask:")?, 16).ok()?
                    };
                    let extend =
                        unsafe { lib.get::<Extend>(b"rbitnet_cuda_llama_extend_q4k_mmq_fused\0") }
                            .ok()?;
                    unsafe { extend(context, tile, layers) }
                } else if tile == 32 {
                    let enable = unsafe {
                        lib.get::<EnableTile>(b"rbitnet_cuda_llama_enable_q4k_mmq_fused_tile\0")
                    }
                    .ok()?;
                    unsafe { enable(context, tile) }
                } else {
                    let enable =
                        unsafe { lib.get::<Enable>(b"rbitnet_cuda_llama_enable_q4k_mmq_fused\0") }
                            .ok()?;
                    unsafe { enable(context) }
                };
                if status != 0 {
                    return None;
                }
                Some(*read)
            })();
            if q4k_mmq_fused_calls.is_none() {
                tracing::warn!("Fused Q4_K MMQ FFN unavailable");
            }
        }
        let mut q4k_q8_down_calls = None;
        if std::env::var("RBITNET_CUDA_PREFILL_Q4K_Q8_DOWN").as_deref() == Ok("1") {
            type ConfigureDown = unsafe extern "C" fn(*mut c_void, u64) -> i32;
            let enabled = unsafe {
                lib.get::<ConfigureDown>(b"rbitnet_cuda_llama_configure_q4k_q8_down_scope\0")
                    .ok()
                    .zip(
                        lib.get::<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>(
                            b"rbitnet_cuda_llama_q4k_q8_down_results\0",
                        )
                        .ok(),
                    )
                    .filter(|(configure, _)| configure(context as *mut c_void, u64::MAX) == 0)
            };
            q4k_q8_down_calls = enabled.map(|(_, read)| *read);
            if q4k_q8_down_calls.is_none() {
                tracing::warn!(
                    "Q4_K × Q8 down prefill unavailable for this CUDA library or context"
                );
            }
        }
        let mut q4k_mmq_down_calls = None;
        if q4k_q8_down_calls.is_some() {
            if let Some(value) = mmq_scope(std::env::var("RBITNET_CUDA_PREFILL_Q4K_MMQ_DOWN").ok())
            {
                type EnableAll = unsafe extern "C" fn(*mut c_void) -> i32;
                type Configure = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
                type Read = unsafe extern "C" fn(*mut c_void) -> u32;
                q4k_mmq_down_calls = (|| {
                    let read =
                        unsafe { lib.get::<Read>(b"rbitnet_cuda_llama_q4k_mmq_down_calls\0") }
                            .ok()?;
                    let context = context as *mut c_void;
                    let status = if value == "all" {
                        let enable = unsafe {
                            lib.get::<EnableAll>(b"rbitnet_cuda_llama_enable_q4k_mmq_down_all\0")
                        }
                        .ok()?;
                        unsafe { enable(context) }
                    } else {
                        let (layer, tile) = value.split_once(':')?;
                        let (layer, tile) = (layer.parse().ok()?, tile.parse().ok()?);
                        let configure = unsafe {
                            lib.get::<Configure>(b"rbitnet_cuda_llama_configure_q4k_mmq_down\0")
                        }
                        .ok()?;
                        unsafe { configure(context, layer, tile) }
                    };
                    (status == 0).then_some(*read)
                })();
                if q4k_mmq_down_calls.is_none() {
                    tracing::warn!(scope = value, "Shared-memory Q4_K MMQ down unavailable");
                }
            }
        }
        let mut q6k_q8_calls = None;
        let mut q6k_mmq_down_calls = None;
        let mut q6k_auto_scope = None;
        if let Ok(scope) = std::env::var("RBITNET_CUDA_PREFILL_Q6K_Q8") {
            let (projection, mask) = scope
                .split_once(':')
                .map_or((scope.as_str(), Some(u64::MAX)), |(projection, hex)| {
                    (projection, u64::from_str_radix(hex, 16).ok())
                });
            let masks = mask.and_then(|mask| match projection {
                "down" => Some((mask, 0)),
                "value" => Some((0, mask)),
                "1" if scope == "1" => Some((mask, mask)),
                "auto"
                    if scope == "auto"
                        && (c.n_embd, c.n_ff, c.n_head, c.n_kv, layers.len())
                            == (4096, 14336, 32, 8, 32)
                        && layers.iter().enumerate().all(|(i, layer)| {
                            // GGUF type 14 is Q6_K. Match the benchmark fixture's down layout.
                            (layer.down.ty == 14) == (Q6K_AUTO_DOWN_LAYOUT & (1u64 << i) != 0)
                        }) =>
                {
                    Some((Q6K_AUTO_SHORT_DOWN, 0))
                }
                _ => None,
            });
            q6k_q8_calls = masks.and_then(|(down, value)| unsafe {
                let configure = *lib
                    .get::<ConfigureQ6KQ8>(b"rbitnet_cuda_llama_configure_q6k_q8_scope\0")
                    .ok()?;
                let read = lib
                    .get::<unsafe extern "C" fn(*mut c_void, *mut f32) -> u32>(
                        b"rbitnet_cuda_llama_q6k_q8_probe_results\0",
                    )
                    .ok()?;
                if configure(context as *mut c_void, down, value) != 0 {
                    return None;
                }
                if scope == "auto" {
                    q6k_auto_scope = Some(Q6KAutoScope {
                        configure,
                        active_long: false,
                    });
                }
                Some(*read)
            });
            if q6k_q8_calls.is_none() && scope != "0" {
                tracing::warn!(
                    scope,
                    "Q6_K × Q8 prefill scope unavailable; keeping existing kernels"
                );
            }
        }
        if q6k_q8_calls.is_some() {
            if let Ok(mode) = std::env::var("RBITNET_CUDA_PREFILL_Q6K_Q8_TILE32") {
                let shared = match mode.as_str() {
                    "direct" => Some(0),
                    "shared" => Some(1),
                    _ => None,
                };
                let configured = shared.is_some_and(|shared| unsafe {
                    lib.get::<unsafe extern "C" fn(*mut c_void, u32) -> i32>(
                        b"rbitnet_cuda_llama_configure_q6k_q8_tile32\0",
                    )
                    .is_ok_and(|configure| configure(context as *mut c_void, shared) == 0)
                });
                if !configured && mode != "0" {
                    tracing::warn!(
                        mode,
                        "Q6_K × Q8 32-token tile unavailable; keeping the 16-token tile"
                    );
                }
            }
            if let Ok(value) = std::env::var("RBITNET_CUDA_PREFILL_Q6K_MMQ_DOWN") {
                type Configure = unsafe extern "C" fn(*mut c_void, u32) -> i32;
                type Read = unsafe extern "C" fn(*mut c_void) -> u32;
                q6k_mmq_down_calls = (|| {
                    let tile = value.parse().ok()?;
                    let configure = unsafe {
                        lib.get::<Configure>(b"rbitnet_cuda_llama_configure_q6k_mmq_down\0")
                    }
                    .ok()?;
                    let read =
                        unsafe { lib.get::<Read>(b"rbitnet_cuda_llama_q6k_mmq_down_calls\0") }
                            .ok()?;
                    (unsafe { configure(context as *mut c_void, tile) } == 0).then_some(*read)
                })();
                if q6k_mmq_down_calls.is_none() {
                    tracing::warn!(tile = value, "Shared-memory Q6_K MMQ down unavailable");
                }
            }
        }
        Self {
            wide_prefill,
            tiled_attention,
            q4k_q8_calls,
            q4k_q8_attention_calls,
            q4k_mmq_calls,
            q4k_mmq_fused_calls,
            q4k_q8_down_calls,
            q4k_mmq_down_calls,
            q6k_q8_calls,
            q6k_mmq_down_calls,
            q6k_auto_scope,
        }
    }

    // The CUDA setter already checked the model shape, window and KV cache.
    // The remaining per-block condition matches llama_prefill_impl with all=false.
    pub(super) fn uses_tiled_attention(&self, tokens: usize) -> bool {
        self.tiled_attention && tokens >= 128 && tokens.is_multiple_of(4)
    }

    pub(super) fn long_scope(&self, prompt_len: usize) -> bool {
        self.q6k_auto_scope.is_some() && prompt_len >= Q6K_AUTO_LONG_PROMPT_TOKENS
    }

    pub(super) fn select_prompt(&mut self, context: usize, prompt_len: usize) -> Result<()> {
        let long = self.long_scope(prompt_len);
        if let Some(scope) = &mut self.q6k_auto_scope {
            if long != scope.active_long {
                let mask = if long {
                    Q6K_AUTO_LONG_DOWN
                } else {
                    Q6K_AUTO_SHORT_DOWN
                };
                let status = unsafe { (scope.configure)(context as *mut c_void, mask, 0) };
                if status != 0 {
                    return Err(BitNetError::Inference(format!(
                        "CUDA Q6_K prefill scope switch failed: {status}"
                    )));
                }
                scope.active_long = long;
            }
        }
        Ok(())
    }

    pub(super) fn chunks<'a>(
        &self,
        tokens: &'a [u32],
        requested_size: usize,
    ) -> impl Iterator<Item = &'a [u32]> {
        let (chunk_size, full_tokens) = if self.wide_prefill && requested_size == 256 {
            (256, tokens.len() / 256 * 256)
        } else {
            (requested_size.clamp(1, 128), tokens.len())
        };
        let (full, tail) = tokens.split_at(full_tokens);
        // A wide block is used only when full. Keep the existing kernels and partition for the tail.
        full.chunks(chunk_size).chain(tail.chunks(128))
    }

    pub(super) fn snapshot(&self, context: usize) -> [u32; 8] {
        let ctx = context as *mut c_void;
        [
            self.q4k_q8_calls
                .map_or(0, |read| unsafe { read(ctx, std::ptr::null_mut()) }),
            self.q4k_q8_attention_calls
                .map_or(0, |read| unsafe { read(ctx) }),
            self.q4k_mmq_calls.map_or(0, |read| unsafe { read(ctx) }),
            self.q4k_mmq_fused_calls
                .map_or(0, |read| unsafe { read(ctx) }),
            self.q4k_q8_down_calls
                .map_or(0, |read| unsafe { read(ctx, std::ptr::null_mut()) }),
            self.q4k_mmq_down_calls
                .map_or(0, |read| unsafe { read(ctx) }),
            self.q6k_q8_calls
                .map_or(0, |read| unsafe { read(ctx, std::ptr::null_mut()) }),
            self.q6k_mmq_down_calls
                .map_or(0, |read| unsafe { read(ctx) }),
        ]
    }

    pub(super) fn record(&self, context: usize, before: [u32; 8]) {
        let after = self.snapshot(context);
        let delta = |i: usize| u64::from(after[i].wrapping_sub(before[i]));
        if self.q4k_q8_calls.is_some() {
            crate::perf::record_llama_q4k_q8(delta(0));
        }
        if self.q4k_q8_attention_calls.is_some() {
            crate::perf::record_llama_q4k_q8_attention(delta(1));
        }
        if self.q4k_mmq_calls.is_some() {
            crate::perf::record_llama_q4k_mmq(delta(2));
        }
        if self.q4k_mmq_fused_calls.is_some() {
            crate::perf::record_llama_q4k_mmq_fused(delta(3));
        }
        if self.q4k_q8_down_calls.is_some() {
            crate::perf::record_llama_q4k_q8_down(delta(4));
        }
        if self.q4k_mmq_down_calls.is_some() {
            crate::perf::record_llama_q4k_mmq_down(delta(5));
        }
        if self.q6k_q8_calls.is_some() {
            crate::perf::record_llama_q6k_q8(delta(6));
        }
        if self.q6k_mmq_down_calls.is_some() {
            crate::perf::record_llama_q6k_mmq_down(delta(7));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_scope_does_not_select_layer_zero() {
        assert_eq!(mmq_scope(None), None);
        assert_eq!(mmq_scope(Some("0".into())), None);
        assert_eq!(mmq_scope(Some("0:64".into())).as_deref(), Some("0:64"));
    }

    #[test]
    fn tiled_attention_excludes_short_and_unaligned_blocks() {
        let tiled = PrefillMmq {
            tiled_attention: true,
            ..Default::default()
        };
        assert!(!PrefillMmq::default().uses_tiled_attention(256));
        assert!(!tiled.uses_tiled_attention(64));
        assert!(!tiled.uses_tiled_attention(129));
        assert!(tiled.uses_tiled_attention(128));
        assert!(tiled.uses_tiled_attention(256));
    }

    #[test]
    fn auto_scope_tracks_total_prompt_length() {
        unsafe extern "C" fn check_mask(expected: *mut c_void, down: u64, value: u64) -> i32 {
            i32::from(down != expected as u64 || value != 0)
        }
        let mut profile = PrefillMmq {
            q6k_auto_scope: Some(Q6KAutoScope {
                configure: check_mask,
                active_long: false,
            }),
            ..Default::default()
        };
        profile.select_prompt(0, 127).unwrap();
        profile
            .select_prompt(Q6K_AUTO_LONG_DOWN as usize, 128)
            .unwrap();
        profile.select_prompt(0, 257).unwrap();
        assert!(profile.select_prompt(0, 64).is_err());
        profile
            .select_prompt(Q6K_AUTO_SHORT_DOWN as usize, 64)
            .unwrap();
        assert!(!profile.q6k_auto_scope.unwrap().active_long);
    }

    #[test]
    fn wide_prefill_only_groups_complete_blocks() {
        let narrow = PrefillMmq::default();
        let wide = PrefillMmq {
            wide_prefill: true,
            ..Default::default()
        };
        let tokens = [0; 512];
        let sizes = |profile: &PrefillMmq, len, size| {
            profile
                .chunks(&tokens[..len], size)
                .map(<[u32]>::len)
                .collect::<Vec<_>>()
        };
        assert_eq!(sizes(&narrow, 256, 256), [128, 128]);
        assert_eq!(sizes(&wide, 255, 256), [128, 127]);
        assert_eq!(sizes(&wide, 256, 256), [256]);
        assert_eq!(sizes(&wide, 385, 256), [256, 128, 1]);
        assert_eq!(sizes(&wide, 512, 256), [256, 256]);
        assert_eq!(sizes(&wide, 128, 64), [64, 64]);
    }
}
