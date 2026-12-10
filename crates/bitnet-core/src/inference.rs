//! High-level inference façade.
//!
//! - `RBITNET_STUB=1` — HTTP integration text (Akasha `BitNetProvider`).
//! - `RBITNET_TOY=1` — tiny in-process F32 toy LM (no GGUF).
//! - `RBITNET_MODEL` — load GGUF; full Llama-compatible forward + `tokenizer.json` / `tokenizer.model` / `RBITNET_TOKENIZER`.
//! - `RBITNET_ARCHITECTURE` — optional override for `general.architecture` dispatch (see `loaders/`).
//! - `RBITNET_MODEL_FAMILY` — `auto`, `bitnet`, or Llama-lineage overrides (`llama`, `mistral`, `deepseek`, …; see [`crate::loaders::family_override_token`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::backend::BackendKind;
use crate::error::{BitNetError, Result};
pub use crate::execution_profile::ExecutionProfile;
use crate::gguf::GgufArchive;
use crate::loaders::{
    dispatch_gguf_executor, dispatch_gguf_executor_for_load, family_override_token,
    normalize_architecture_slug, resolve_architecture_key, resolve_architecture_key_for_load,
    validate_gguf_serving_bundle,
};
use crate::memory_budget::check_load_memory_budget;
use crate::model::{ModelExecutor, ToyLlm};
use crate::paged_kv::PagedKvCache;
use crate::paths::validate_no_parent_components;
use crate::registry::KernelRegistry;
use crate::sampling::SamplingOptions;
use crate::scheduler::{
    ContinuousBatchScheduler, InferenceBatch, InferenceOutput, InferenceRequest, InferenceStats,
    ScheduledRequest,
};
use crate::stream::StreamEvent;

/// Metadata surfaced by the HTTP `/v1/models` endpoint.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EngineModelMetadata {
    pub summary: Option<String>,
    pub model_path: Option<String>,
    pub architecture: String,
    /// Training context recorded by GGUF; does not imply allocated capacity.
    pub context_length: Option<u64>,
    pub context_capacity: Option<usize>,
    pub quantization: Option<String>,
    pub backend: String,
    pub backend_accelerated: bool,
    pub execution_profile: ExecutionProfile,
    pub hybrid_offload: Option<String>,
    pub perf: crate::perf::PerfSnapshot,
    pub ready: bool,
    pub tensor_count: Option<usize>,
}

/// Whether stub responses are enabled (no model required).
pub fn stub_mode_enabled() -> bool {
    matches!(
        std::env::var("RBITNET_STUB").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

/// Tiny toy LM (`RBITNET_TOY=1`), no weights file.
pub fn toy_mode_enabled() -> bool {
    matches!(
        std::env::var("RBITNET_TOY").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

fn toy_seed() -> u64 {
    std::env::var("RBITNET_TOY_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42)
}

/// Path to GGUF from `RBITNET_MODEL` if set.
pub fn model_path_from_env() -> Option<PathBuf> {
    std::env::var_os("RBITNET_MODEL").map(PathBuf::from)
}

/// Shared engine state.
#[derive(Clone)]
pub struct Engine {
    inner: Arc<EngineInner>,
}

struct EngineInner {
    #[allow(dead_code)]
    model_path: Option<PathBuf>,
    tokenizer_dir: Option<PathBuf>,
    gguf: Option<Arc<GgufArchive>>,
    toy: Option<ToyLlm>,
    stub: bool,
    backend_kind: BackendKind,
    execution_profile: ExecutionProfile,
    model_family: String,
    scheduler: ContinuousBatchScheduler,
    prefix_cache_enabled: bool,
    prefix_cache_max_entries: usize,
    prefix_cache: Mutex<Vec<(String, InferenceOutput)>>,
    _kernel_registry: KernelRegistry,
    _paged_kv: PagedKvCache,
    executor: Option<Box<dyn ModelExecutor>>,
}

fn validate_model_path_for_gguf(p: &Path) -> Result<()> {
    validate_no_parent_components(p)?;
    match std::fs::metadata(p) {
        Ok(m) if m.is_dir() => Err(BitNetError::InvalidGguf(format!(
            "RBITNET_MODEL must be a single .gguf file, not a directory: {}. \
             Example: {}\\model.Q4_K_M.gguf",
            p.display(),
            p.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(BitNetError::InvalidGguf(format!(
            "RBITNET_MODEL path not found: {}. \
             Use the full path to one .gguf file (not a folder). If you downloaded with `rbitnet models install`, open the folder and pick the .gguf name.",
            p.display()
        ))),
        Err(e) => Err(e.into()),
    }
}

impl Engine {
    /// Load from env: optional GGUF path, optional toy LM.
    pub fn from_env() -> Result<Self> {
        let scheduler = ContinuousBatchScheduler::from_env();
        scheduler.validate_mtp()?;
        let load_start = Instant::now();
        let model_path = model_path_from_env();
        let tokenizer_dir =
            tokenizer_dir_for_load(model_path.as_deref(), tokenizer_path_from_env().as_deref());
        if let Some(ref p) = model_path {
            validate_model_path_for_gguf(p)?;
        }
        if let Ok(tok) = std::env::var("RBITNET_TOKENIZER") {
            validate_no_parent_components(Path::new(&tok))?;
        }
        let gguf = if let Some(ref p) = model_path {
            let g = Arc::new(GgufArchive::mmap_path(p)?);
            check_load_memory_budget(g.as_ref())?;
            validate_gguf_serving_bundle(g.as_ref(), p, tokenizer_dir.as_deref())?;
            Some(g)
        } else {
            None
        };
        let toy = if toy_mode_enabled() {
            Some(ToyLlm::new(toy_seed()))
        } else {
            None
        };
        let stub = stub_mode_enabled();
        let model_family = gguf
            .as_deref()
            .map(resolve_architecture_key)
            .unwrap_or_else(model_family_when_no_gguf);
        let (backend_kind, execution_profile) =
            ExecutionProfile::resolve(&model_family, gguf.as_deref(), stub || toy.is_some())?;
        let prefix_cache_enabled = matches!(
            std::env::var("RBITNET_PREFIX_CACHE").as_deref(),
            Ok("1") | Ok("true") | Ok("yes")
        );
        let prefix_cache_max_entries = std::env::var("RBITNET_PREFIX_CACHE_MAX_ENTRIES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(64);
        let kernel_registry = KernelRegistry::bootstrap_default();
        let paged_kv = PagedKvCache::from_env();
        let executor = build_executor(
            backend_kind,
            gguf.as_ref().map(Arc::clone),
            model_path.as_ref(),
            stub,
            toy.is_some(),
        )?;
        let engine = Self {
            inner: Arc::new(EngineInner {
                model_path,
                tokenizer_dir,
                gguf,
                toy,
                stub,
                backend_kind,
                execution_profile,
                model_family,
                scheduler,
                prefix_cache_enabled,
                prefix_cache_max_entries,
                prefix_cache: Mutex::new(Vec::new()),
                _kernel_registry: kernel_registry,
                _paged_kv: paged_kv,
                executor,
            }),
        };
        crate::perf::record_model_load(load_start.elapsed().as_millis() as u64);
        Ok(engine)
    }

    /// Load and parse a GGUF path.
    pub fn load_path(path: &Path) -> Result<Self> {
        let scheduler = ContinuousBatchScheduler::from_env();
        scheduler.validate_mtp()?;
        let load_start = Instant::now();
        let gguf = Arc::new(GgufArchive::mmap_path(path)?);
        check_load_memory_budget(gguf.as_ref())?;
        let model_family = resolve_architecture_key(&gguf);
        let (backend_kind, execution_profile) =
            ExecutionProfile::resolve(&model_family, Some(&gguf), false)?;
        let model_path = Some(path.to_path_buf());
        let tokenizer_dir = tokenizer_dir_for_load(Some(path), None);
        let executor = build_executor(
            backend_kind,
            Some(Arc::clone(&gguf)),
            model_path.as_ref(),
            false,
            false,
        )?;
        let engine = Self {
            inner: Arc::new(EngineInner {
                model_path,
                tokenizer_dir,
                gguf: Some(gguf),
                toy: None,
                stub: false,
                backend_kind,
                execution_profile,
                model_family,
                scheduler,
                prefix_cache_enabled: false,
                prefix_cache_max_entries: 0,
                prefix_cache: Mutex::new(Vec::new()),
                _kernel_registry: KernelRegistry::bootstrap_default(),
                _paged_kv: PagedKvCache::from_env(),
                executor,
            }),
        };
        crate::perf::record_model_load(load_start.elapsed().as_millis() as u64);
        Ok(engine)
    }

    /// Load a single GGUF file with optional tokenizer path and architecture slug overrides.
    ///
    /// Unlike [`Engine::load_path`], this does not read `RBITNET_TOKENIZER` or `RBITNET_ARCHITECTURE`
    /// from the environment, so multiple checkpoints can be loaded safely in one process
    /// (e.g. HTTP `model` selection from a registry).
    pub fn load_path_with_overrides(
        path: &Path,
        tokenizer_override: Option<&Path>,
        architecture_override: Option<&str>,
    ) -> Result<Self> {
        let scheduler = ContinuousBatchScheduler::from_env();
        scheduler.validate_mtp()?;
        let load_start = Instant::now();
        validate_model_path_for_gguf(path)?;
        if let Some(t) = tokenizer_override {
            crate::paths::validate_no_parent_components(t)?;
        }
        let gguf = Arc::new(GgufArchive::mmap_path(path)?);
        check_load_memory_budget(gguf.as_ref())?;
        let model_family = resolve_architecture_key_for_load(&gguf, architecture_override);
        let (backend_kind, execution_profile) =
            ExecutionProfile::resolve(&model_family, Some(&gguf), false)?;
        let model_path = Some(path.to_path_buf());
        let tokenizer_dir = tokenizer_dir_for_load(Some(path), tokenizer_override);
        let executor = build_executor_for_load(
            backend_kind,
            Arc::clone(&gguf),
            path,
            tokenizer_override,
            architecture_override,
        )?;
        let engine = Self {
            inner: Arc::new(EngineInner {
                model_path,
                tokenizer_dir,
                gguf: Some(gguf),
                toy: None,
                stub: false,
                backend_kind,
                execution_profile,
                model_family,
                scheduler,
                prefix_cache_enabled: false,
                prefix_cache_max_entries: 0,
                prefix_cache: Mutex::new(Vec::new()),
                _kernel_registry: KernelRegistry::bootstrap_default(),
                _paged_kv: PagedKvCache::from_env(),
                executor: Some(executor),
            }),
        };
        crate::perf::record_model_load(load_start.elapsed().as_millis() as u64);
        Ok(engine)
    }

    pub fn has_gguf(&self) -> bool {
        self.inner.gguf.is_some()
    }

    /// True when the loaded executor has a native mmproj vision encoder.
    pub fn supports_vision(&self) -> bool {
        self.inner
            .executor
            .as_ref()
            .is_some_and(|e| e.supports_vision())
    }

    /// Multimodal completion: encode one image and inject patches at `<image>`.
    pub fn complete_with_vision(
        &self,
        prompt: &str,
        image_bytes: &[u8],
        max_tokens: u32,
        sampling: SamplingOptions,
    ) -> Result<InferenceOutput> {
        sampling.validate_structured_output()?;
        if self.inner.stub || self.inner.toy.is_some() {
            return Err(BitNetError::NotImplemented(
                "vision is not available in stub/toy mode",
            ));
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        if !executor.supports_vision() {
            return Err(BitNetError::NotImplemented(
                "image inputs require a loaded mmproj vision encoder (set RBITNET_MMPROJ or place mmproj-*.gguf next to the model)",
            ));
        }
        let (text, phases) =
            executor.generate_with_vision(prompt, image_bytes, max_tokens, sampling)?;
        Ok(InferenceOutput {
            text,
            stats: InferenceStats::from_phases(phases, false),
        })
    }

    /// Multimodal completion from precomputed `[n_patches × n_embd]` embeddings.
    ///
    /// Useful when the mmproj encoder is run out-of-process / dropped before Llama
    /// prefill to reduce peak RSS on CPU hosts.
    pub fn complete_with_vision_patches(
        &self,
        prompt: &str,
        patches: &[f32],
        n_patches: usize,
        max_tokens: u32,
        sampling: SamplingOptions,
    ) -> Result<InferenceOutput> {
        sampling.validate_structured_output()?;
        if self.inner.stub || self.inner.toy.is_some() {
            return Err(BitNetError::NotImplemented(
                "vision is not available in stub/toy mode",
            ));
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        let (text, phases) = executor.generate_with_vision_patches(
            prompt,
            patches,
            n_patches,
            max_tokens,
            sampling,
        )?;
        Ok(InferenceOutput {
            text,
            stats: InferenceStats::from_phases(phases, false),
        })
    }

    pub fn tensor_count(&self) -> Option<usize> {
        self.inner.gguf.as_ref().map(|g| g.tensor_count())
    }

    pub fn model_summary(&self) -> Option<String> {
        self.inner.gguf.as_ref().map(|g| g.summary_line())
    }

    pub fn model_metadata(&self) -> EngineModelMetadata {
        let gguf = self.inner.gguf.as_deref();
        EngineModelMetadata {
            summary: gguf.map(|g| g.summary_line()),
            model_path: self
                .inner
                .model_path
                .as_ref()
                .map(|p| redact_path_for_display(&p.display().to_string())),
            architecture: gguf
                .and_then(|g| g.architecture().map(ToString::to_string))
                .unwrap_or_else(|| self.inner.model_family.clone()),
            context_length: gguf.and_then(|g| g.context_length()),
            context_capacity: self.context_capacity(),
            quantization: gguf.and_then(|g| g.quantization_summary()),
            backend: self.inner.backend_kind.as_str().to_string(),
            backend_accelerated: self.backend_accelerated(),
            execution_profile: self.execution_profile(),
            hybrid_offload: self
                .inner
                .executor
                .as_ref()
                .and_then(|e| e.offload_metadata()),
            perf: crate::perf::snapshot(),
            ready: self.is_ready(),
            tensor_count: gguf.map(|g| g.tensor_count()),
        }
    }

    /// Prefer the template embedded in the loaded GGUF, with tokenizer config as a fallback.
    pub fn tokenizer_chat_template(&self) -> Option<String> {
        if let Some(template) = self
            .inner
            .gguf
            .as_ref()
            .and_then(|g| g.metadata_str("tokenizer.chat_template"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(template.to_string());
        }
        let path = self
            .inner
            .tokenizer_dir
            .as_ref()?
            .join("tokenizer_config.json");
        let text = std::fs::read_to_string(path).ok()?;
        let value: serde_json::Value = serde_json::from_str(&text).ok()?;
        value
            .get("chat_template")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    }

    pub fn tensor_names_preview(&self, max: usize) -> Option<Vec<String>> {
        self.inner
            .gguf
            .as_ref()
            .map(|g| g.tensors.iter().take(max).map(|t| t.name.clone()).collect())
    }

    /// Whether chat can run without a missing-tokenizer configuration error.
    /// Stub and toy modes are always ready; GGUF mode requires a discoverable `tokenizer.json` or `tokenizer.model`.
    pub fn is_ready(&self) -> bool {
        if self.inner.stub || self.inner.toy.is_some() {
            return true;
        }
        self.inner
            .executor
            .as_ref()
            .map(|e| e.is_ready())
            .unwrap_or(false)
    }

    /// Label for `/v1/models`.
    pub fn openai_model_id(&self) -> Option<String> {
        if self.inner.stub {
            return None;
        }
        if self.inner.toy.is_some() {
            return Some("rbitnet-toy".into());
        }
        self.inner
            .executor
            .as_ref()
            .and_then(|e| e.openai_model_id(self.inner.gguf.as_deref()))
            .or_else(|| {
                self.inner
                    .gguf
                    .as_deref()
                    .map(|g| g.suggested_openai_model_id())
            })
    }

    pub fn backend_kind(&self) -> &'static str {
        self.inner.backend_kind.as_str()
    }

    pub fn execution_profile(&self) -> ExecutionProfile {
        self.inner.execution_profile
    }

    pub fn model_family(&self) -> &str {
        &self.inner.model_family
    }

    pub fn backend_accelerated(&self) -> bool {
        self.inner
            .executor
            .as_ref()
            .map(|e| e.backend_accelerated())
            .unwrap_or(false)
    }

    pub fn continuous_batching_enabled(&self) -> bool {
        self.inner.scheduler.enabled
    }

    pub fn context_capacity(&self) -> Option<usize> {
        self.inner
            .executor
            .as_ref()
            .and_then(|e| e.context_capacity())
    }
    /// Validate already encoded HTTP prompts before opening an SSE response.
    pub fn validate_context_tokens(&self, prompt_tokens: u32, max_tokens: u32) -> Result<()> {
        if let Some(capacity) = self.context_capacity() {
            crate::context_capacity::check_request(prompt_tokens as usize, max_tokens, capacity)?;
        }
        Ok(())
    }
    fn validate_prompt_context(&self, prompt: &str, max_tokens: u32) -> Result<()> {
        if self.context_capacity().is_some() {
            self.validate_context_tokens(self.count_prompt_tokens(prompt)?, max_tokens)?;
        }
        Ok(())
    }
    /// tokenizer-encoded prompt length (for HTTP guards). Stub/toy use a rough character heuristic.
    pub fn count_prompt_tokens(&self, prompt: &str) -> Result<u32> {
        if self.inner.stub || self.inner.toy.is_some() {
            return Ok(u32::try_from(prompt.len())
                .unwrap_or(u32::MAX)
                .saturating_div(4)
                .max(1));
        }
        let Some(ex) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        ex.count_prompt_tokens(prompt)
    }

    /// Generate completion text from a user-facing prompt string.
    pub fn complete(&self, prompt: &str, max_tokens: u32, temperature: f32) -> Result<String> {
        SamplingOptions::from_temperature(temperature).validate_structured_output()?;
        if self.inner.stub {
            return Ok(stub_response(prompt, max_tokens));
        }
        if let Some(ref t) = self.inner.toy {
            return Ok(t.generate(prompt, max_tokens, temperature));
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        self.validate_prompt_context(prompt, max_tokens)?;
        let req = InferenceRequest {
            prompt: prompt.to_string(),
            max_tokens,
            sampling: SamplingOptions::from_temperature(temperature),
        };
        self.inner
            .scheduler
            .run(executor, &req)
            .map(|output| output.text)
    }

    pub fn complete_detailed(
        &self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<InferenceOutput> {
        self.complete_detailed_with_options(
            prompt,
            max_tokens,
            SamplingOptions::from_temperature(temperature),
        )
    }

    pub fn complete_detailed_with_options(
        &self,
        prompt: &str,
        max_tokens: u32,
        sampling: SamplingOptions,
    ) -> Result<InferenceOutput> {
        sampling.validate_structured_output()?;
        if self.inner.stub {
            let text = stub_response(prompt, max_tokens);
            let completion_tokens = text.split_whitespace().count() as u32;
            return Ok(InferenceOutput {
                text,
                stats: InferenceStats {
                    ttft_ms: 1,
                    encode_ms: 0,
                    prefill_ms: 1,
                    decode_ms: 0,
                    total_wall_ms: 1,
                    itl_us: 1000,
                    tpot_us: 1000,
                    prompt_tokens: 0,
                    completion_tokens,
                    speculative_attempted: false,
                    finish_reason: crate::timings::GenerationFinishReason::Stop,
                },
            });
        }
        if let Some(ref t) = self.inner.toy {
            let text = t.generate(prompt, max_tokens, sampling.temperature);
            let completion_tokens = text.split_whitespace().count() as u32;
            return Ok(InferenceOutput {
                text,
                stats: InferenceStats {
                    ttft_ms: 1,
                    encode_ms: 0,
                    prefill_ms: 1,
                    decode_ms: 0,
                    total_wall_ms: 1,
                    itl_us: 1000,
                    tpot_us: 1000,
                    prompt_tokens: 0,
                    completion_tokens,
                    speculative_attempted: false,
                    finish_reason: Default::default(),
                },
            });
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        self.validate_prompt_context(prompt, max_tokens)?;
        let req = InferenceRequest {
            prompt: prompt.to_string(),
            max_tokens,
            sampling,
        };
        if self.inner.prefix_cache_enabled {
            let key = format!("{}|{}|{:?}", prompt, max_tokens, sampling);
            if let Ok(cache) = self.inner.prefix_cache.lock() {
                if let Some((_, hit)) = cache.iter().find(|(k, _)| k == &key) {
                    return Ok(hit.clone());
                }
            }
            let output = self.inner.scheduler.run(executor, &req)?;
            if let Ok(mut cache) = self.inner.prefix_cache.lock() {
                cache.push((key, output.clone()));
                if cache.len() > self.inner.prefix_cache_max_entries {
                    let overflow = cache.len() - self.inner.prefix_cache_max_entries;
                    cache.drain(0..overflow);
                }
            }
            return Ok(output);
        }
        self.inner.scheduler.run(executor, &req)
    }

    /// Stream token deltas through `on_event` (used by HTTP SSE).
    pub fn complete_streaming(
        &self,
        prompt: &str,
        max_tokens: u32,
        sampling: SamplingOptions,
        on_event: &mut (dyn FnMut(StreamEvent) -> Result<()> + Send),
    ) -> Result<()> {
        sampling.validate_structured_output()?;
        if self.inner.stub {
            let text = stub_response(prompt, max_tokens);
            if !text.is_empty() {
                for piece in text.split_inclusive(char::is_whitespace) {
                    on_event(StreamEvent::Delta {
                        text: piece.to_string(),
                    })?;
                }
            }
            let completion_tokens = text.split_whitespace().count() as u32;
            on_event(StreamEvent::Done(InferenceOutput {
                text,
                stats: InferenceStats {
                    ttft_ms: 1,
                    encode_ms: 0,
                    prefill_ms: 1,
                    decode_ms: 0,
                    total_wall_ms: 1,
                    itl_us: 1000,
                    tpot_us: 1000,
                    prompt_tokens: 0,
                    completion_tokens,
                    speculative_attempted: false,
                    finish_reason: crate::timings::GenerationFinishReason::Stop,
                },
            }))?;
            return Ok(());
        }
        if self.inner.toy.is_some() {
            let text =
                self.inner
                    .toy
                    .as_ref()
                    .unwrap()
                    .generate(prompt, max_tokens, sampling.temperature);
            let mut full = String::new();
            for w in text.split_whitespace() {
                let piece = if full.is_empty() {
                    w.to_string()
                } else {
                    format!(" {w}")
                };
                full.push_str(&piece);
                on_event(StreamEvent::Delta { text: piece })?;
            }
            let completion_tokens = full.split_whitespace().count() as u32;
            on_event(StreamEvent::Done(InferenceOutput {
                text: full.clone(),
                stats: InferenceStats {
                    ttft_ms: 1,
                    encode_ms: 0,
                    prefill_ms: 1,
                    decode_ms: 0,
                    total_wall_ms: 1,
                    itl_us: 1000,
                    tpot_us: 1000,
                    prompt_tokens: 0,
                    completion_tokens,
                    speculative_attempted: false,
                    finish_reason: Default::default(),
                },
            }))?;
            return Ok(());
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        self.validate_prompt_context(prompt, max_tokens)?;
        let req = InferenceRequest {
            prompt: prompt.to_string(),
            max_tokens,
            sampling,
        };
        self.inner.scheduler.run_streaming(executor, &req, on_event)
    }

    pub fn complete_batch_detailed(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<InferenceOutput>> {
        for request in requests {
            request.sampling.validate_structured_output()?;
        }
        if self.inner.stub || self.inner.toy.is_some() {
            let mut out = Vec::with_capacity(requests.len());
            for req in requests {
                out.push(self.complete_detailed_with_options(
                    &req.prompt,
                    req.max_tokens,
                    req.sampling,
                )?);
            }
            return Ok(out);
        }
        let Some(executor) = self.inner.executor.as_deref() else {
            return Err(BitNetError::ModelNotLoaded);
        };
        let batch = InferenceBatch {
            requests: requests
                .iter()
                .enumerate()
                .map(|(i, req)| ScheduledRequest {
                    id: i as u64,
                    request: req.clone(),
                })
                .collect(),
        };
        let mut rows = self.inner.scheduler.run_batch(executor, &batch)?;
        rows.sort_by_key(|(id, _)| *id);
        Ok(rows.into_iter().map(|(_, output)| output).collect())
    }
}

/// Stub engine: no GGUF, returns synthetic completions (same as `RBITNET_STUB=1`).
#[must_use]
pub fn stub_engine() -> Engine {
    Engine {
        inner: Arc::new(EngineInner {
            model_path: None,
            tokenizer_dir: None,
            gguf: None,
            toy: None,
            stub: true,
            backend_kind: BackendKind::Cpu,
            execution_profile: ExecutionProfile::STUB_OR_TOY,
            model_family: "stub".into(),
            scheduler: ContinuousBatchScheduler::from_env(),
            prefix_cache_enabled: false,
            prefix_cache_max_entries: 0,
            prefix_cache: Mutex::new(Vec::new()),
            _kernel_registry: KernelRegistry::bootstrap_default(),
            _paged_kv: PagedKvCache::from_env(),
            executor: None,
        }),
    }
}

/// Label for [`EngineInner::model_family`] when no GGUF is loaded (stub / toy / no `RBITNET_MODEL`).
fn model_family_when_no_gguf() -> String {
    if let Ok(v) = std::env::var("RBITNET_ARCHITECTURE") {
        let t = normalize_architecture_slug(&v);
        if !t.is_empty() {
            return t;
        }
    }
    match std::env::var("RBITNET_MODEL_FAMILY") {
        Ok(f) => {
            let fam = normalize_architecture_slug(&f);
            if fam == "bitnet" {
                return "bitnet".into();
            }
            family_override_token(&fam).unwrap_or("llama").to_string()
        }
        Err(_) => "llama".into(),
    }
}

fn redact_path_for_display(path: &str) -> String {
    let lower = path.to_ascii_lowercase();
    if lower.contains("hf_")
        || lower.contains("token=")
        || lower.contains("apikey")
        || lower.contains("api_key")
    {
        return "<redacted>".into();
    }
    path.to_string()
}

fn tokenizer_path_from_env() -> Option<PathBuf> {
    std::env::var_os("RBITNET_TOKENIZER").map(PathBuf::from)
}

fn tokenizer_dir_for_load(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
) -> Option<PathBuf> {
    tokenizer_path
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .or_else(|| model_path.and_then(Path::parent).map(Path::to_path_buf))
}

fn build_executor(
    backend_kind: BackendKind,
    gguf: Option<Arc<GgufArchive>>,
    model_path: Option<&PathBuf>,
    stub: bool,
    toy: bool,
) -> Result<Option<Box<dyn ModelExecutor>>> {
    if stub || toy {
        return Ok(None);
    }
    let gguf = gguf.ok_or(BitNetError::ModelNotLoaded)?;
    let model_path = model_path.ok_or(BitNetError::ModelNotLoaded)?;
    dispatch_gguf_executor(backend_kind, gguf, model_path.as_path()).map(Some)
}

fn build_executor_for_load(
    backend_kind: BackendKind,
    gguf: Arc<GgufArchive>,
    model_path: &Path,
    tokenizer_override: Option<&Path>,
    architecture_override: Option<&str>,
) -> Result<Box<dyn ModelExecutor>> {
    dispatch_gguf_executor_for_load(
        backend_kind,
        gguf,
        model_path,
        tokenizer_override,
        architecture_override,
    )
}

fn stub_response(prompt: &str, max_tokens: u32) -> String {
    let preview: String = prompt.chars().take(400).collect();
    format!(
        "[rbitnet stub] Integrated OK. Prompt (truncated): {preview}\n(max_tokens={max_tokens})"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ToyLlm;

    fn stub_engine() -> Engine {
        super::stub_engine()
    }

    fn toy_engine() -> Engine {
        Engine {
            inner: Arc::new(EngineInner {
                model_path: None,
                tokenizer_dir: None,
                gguf: None,
                toy: Some(ToyLlm::new(42)),
                stub: false,
                backend_kind: BackendKind::Cpu,
                execution_profile: ExecutionProfile::STUB_OR_TOY,
                model_family: "toy".into(),
                scheduler: ContinuousBatchScheduler::from_env(),
                prefix_cache_enabled: false,
                prefix_cache_max_entries: 0,
                prefix_cache: Mutex::new(Vec::new()),
                _kernel_registry: KernelRegistry::bootstrap_default(),
                _paged_kv: PagedKvCache::from_env(),
                executor: None,
            }),
        }
    }

    #[test]
    fn stub_always_works() {
        let e = stub_engine();
        assert!(e.complete("hi", 16, 0.7).unwrap().contains("stub"));
        assert_eq!(e.openai_model_id(), None);
    }

    #[test]
    fn unsupported_grammar_never_emits_events_or_enters_a_batch() {
        let sampling = SamplingOptions { structured_json: true, ..SamplingOptions::default() };
        for engine in [stub_engine(), toy_engine()] {
            assert!(matches!(engine.complete_detailed_with_options("hello", 0, sampling), Err(BitNetError::NotImplemented(_))));
            let mut events = 0;
            assert!(matches!(engine.complete_streaming("hello", 8, sampling, &mut |_| { events += 1; Ok(()) }), Err(BitNetError::NotImplemented(_))));
            assert_eq!(events, 0);
            let requests = [InferenceRequest { prompt: "ordinary first".into(), max_tokens: 8, sampling: SamplingOptions::default() }, InferenceRequest { prompt: "unsupported second".into(), max_tokens: 8, sampling }];
            assert!(matches!(engine.complete_batch_detailed(&requests), Err(BitNetError::NotImplemented(_))));
        }
        // Even an unavailable executor cannot consume work before the grammar guard.
        let mut unavailable = stub_engine();
        Arc::get_mut(&mut unavailable.inner).unwrap().stub = false;
        assert!(matches!(unavailable.complete_detailed_with_options("hello", 8, sampling), Err(BitNetError::NotImplemented(_))));
    }

    #[test]
    fn toy_mode_complete_and_model_id() {
        let e = toy_engine();
        assert_eq!(e.openai_model_id(), Some("rbitnet-toy".into()));
        let result = e.complete("hello", 8, 0.7).unwrap();
        assert!(!result.is_empty());
    }

    #[test]
    fn stub_engine_is_ready() {
        let e = stub_engine();
        assert!(e.is_ready());
    }

    #[test]
    fn embedded_gguf_chat_template_works_without_tokenizer_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.gguf");
        let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        let key = "tokenizer.chat_template";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF string value
        bytes.extend_from_slice(&(template.len() as u64).to_le_bytes());
        bytes.extend_from_slice(template.as_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        std::fs::write(&path, bytes).unwrap();
        let mut engine = stub_engine();
        let inner = Arc::get_mut(&mut engine.inner).unwrap();
        inner.gguf = Some(Arc::new(GgufArchive::mmap_path(&path).unwrap()));
        // No tokenizer directory is needed to discover the embedded template.
        assert_eq!(engine.tokenizer_chat_template().as_deref(), Some(template));
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template":"other template"}"#,
        )
        .unwrap();
        Arc::get_mut(&mut engine.inner).unwrap().tokenizer_dir = Some(dir.path().to_path_buf());
        assert_eq!(engine.tokenizer_chat_template().as_deref(), Some(template));
        Arc::get_mut(&mut engine.inner).unwrap().gguf = None;
        assert_eq!(
            engine.tokenizer_chat_template().as_deref(),
            Some("other template")
        );
    }
}
