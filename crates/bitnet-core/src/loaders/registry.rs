//! Dispatch `general.architecture` (and env overrides) to a concrete [`ModelExecutor`] builder.

use std::path::Path;
use std::sync::Arc;

use crate::backend::BackendKind;
use crate::error::{BitNetError, Result};
use crate::gguf::GgufArchive;
use crate::model::ModelExecutor;

use super::arch_key::{resolve_architecture_key, resolve_architecture_key_for_load};
use super::bitnet;
use super::llama;
use super::mixtral;
use super::qwen3;
use super::qwen35;
use super::spark25;

use crate::deepseek2;
use crate::glm4_moe;
use crate::gpt_oss;

fn unsupported_non_llama_gguf_architecture(key: &str) -> Option<&'static str> {
    match key {
        "qwen2" | "qwen2vl" | "qwen2_moe" | "gemma" | "gemma2" | "gemma3" | "phi3" | "phi4"
        | "bloom" | "gpt2" | "t5" | "rwkv" => Some(
            "GGUF `general.architecture` is not supported by Rbitnet's Llama-compatible loader. \
For Qwen3 MoE checkpoints use `qwen35moe` with `RBITNET_BACKEND=cuda`. \
If this file is actually Llama/Mistral-shaped (mis-tagged), set `RBITNET_ARCHITECTURE=llama`.",
        ),
        _ => None,
    }
}

/// Build a [`ModelExecutor`] for a memory-mapped GGUF (uses `RBITNET_*` env for tokenizer / architecture overrides).
pub fn dispatch_gguf_executor(
    backend_kind: BackendKind,
    gguf: Arc<GgufArchive>,
    model_path: &Path,
) -> Result<Box<dyn ModelExecutor>> {
    dispatch_gguf_executor_inner(backend_kind, gguf, model_path, false, None, None)
}

/// Same as [`dispatch_gguf_executor`] but does not use tokenizer/architecture from environment:
/// optional registry overrides plus GGUF-local tokenizer discovery only.
pub fn dispatch_gguf_executor_for_load(
    backend_kind: BackendKind,
    gguf: Arc<GgufArchive>,
    model_path: &Path,
    tokenizer_override: Option<&Path>,
    architecture_override: Option<&str>,
) -> Result<Box<dyn ModelExecutor>> {
    dispatch_gguf_executor_inner(
        backend_kind,
        gguf,
        model_path,
        true,
        tokenizer_override,
        architecture_override,
    )
}

fn dispatch_gguf_executor_inner(
    backend_kind: BackendKind,
    gguf: Arc<GgufArchive>,
    model_path: &Path,
    isolated_from_env: bool,
    tokenizer_override: Option<&Path>,
    architecture_override: Option<&str>,
) -> Result<Box<dyn ModelExecutor>> {
    let key = if isolated_from_env {
        resolve_architecture_key_for_load(&gguf, architecture_override)
    } else {
        resolve_architecture_key(&gguf)
    };

    if matches!(backend_kind, BackendKind::Vulkan | BackendKind::Metal) {
        return Err(BitNetError::Inference(format!(
            "GGUF `{key}`: {} GPU inference is not implemented; use cpu or an implemented CUDA/ROCm backend", backend_kind.as_str()
        )));
    }

    if key == "bitnet" {
        return bitnet::build_bitnet_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if matches!(key.as_str(), "qwen35" | "qwen35moe") {
        return qwen35::build_qwen35_moe_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if key == "qwen4exp" {
        return crate::qwen4::build_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if key == "qwen3" {
        return qwen3::build_qwen3_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if key == "mixtral" {
        return mixtral::build_mixtral_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if matches!(key.as_str(), "deepseek2" | "glm4moelite") {
        return deepseek2::build_deepseek2_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if matches!(key.as_str(), "gptoss" | "gpt-oss") {
        return gpt_oss::build_gptoss_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if matches!(key.as_str(), "glm4moe" | "glm4_moe") {
        if backend_kind != BackendKind::Cuda {
            return Err(BitNetError::Inference(format!(
                "GGUF `{key}`: CUDA backend required (`RBITNET_BACKEND=cuda`). See docs/ARCHITECTURE_GGUF_MATRIX.md."
            )));
        }
        return glm4_moe::build_glm4_moe_executor(
            key.as_str(),
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if matches!(
        key.as_str(),
        "spark2_5" | "spark2-5" | "spark25" | "spark_2_5"
    ) {
        return spark25::build_spark25_executor(
            backend_kind,
            gguf,
            model_path,
            isolated_from_env,
            tokenizer_override,
        );
    }

    if let Some(msg) = unsupported_non_llama_gguf_architecture(&key) {
        return Err(BitNetError::Inference(msg.into()));
    }

    llama::build_llama_executor(
        backend_kind,
        gguf,
        model_path,
        isolated_from_env,
        tokenizer_override,
    )
}

/// Validate GGUF path, `general.architecture` dispatch, and tokenizer files before serving.
pub fn validate_gguf_serving_bundle(
    gguf: &GgufArchive,
    model_path: &Path,
    tokenizer_dir: Option<&Path>,
) -> Result<()> {
    use std::fs;

    if !model_path.is_file() {
        return Err(BitNetError::InvalidGguf(format!(
            "model path is not a file: {}",
            model_path.display()
        )));
    }
    let len = fs::metadata(model_path)
        .map_err(|e| BitNetError::InvalidGguf(format!("stat model: {e}")))?
        .len();
    if len == 0 {
        return Err(BitNetError::InvalidGguf(format!(
            "GGUF file is empty: {}",
            model_path.display()
        )));
    }

    let key = resolve_architecture_key(gguf);
    if let Some(msg) = unsupported_non_llama_gguf_architecture(&key) {
        return Err(BitNetError::InvalidGguf(format!(
            "architecture `{key}` cannot be served: {msg}"
        )));
    }

    let tok_ok = tokenizer_dir
        .map(|d| d.join("tokenizer.json").is_file() || d.join("tokenizer.model").is_file())
        .unwrap_or(false)
        || model_path
            .parent()
            .map(|d| d.join("tokenizer.json").is_file() || d.join("tokenizer.model").is_file())
            .unwrap_or(false);
    if !tok_ok {
        return Err(BitNetError::TokenizerMissing);
    }

    if key == "bitnet" {
        tracing::info!(
            arch = %key,
            "BitNet b1.58 checkpoint — use RBITNET_ARCHITECTURE=bitnet and see docs/BITNET_NATIVE.md"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use crate::backend::BackendKind;
    use crate::error::BitNetError;
    use crate::loaders::test_lock::env_test_lock;

    fn write_minimal_gguf_with_arch(path: &Path, arch: &str) -> std::io::Result<()> {
        use std::fs::File;
        use std::io::Write;
        let mut f = File::create(path)?;
        fn u32_le(w: &mut File, x: u32) -> std::io::Result<()> {
            w.write_all(&x.to_le_bytes())
        }
        fn u64_le(w: &mut File, x: u64) -> std::io::Result<()> {
            w.write_all(&x.to_le_bytes())
        }
        f.write_all(b"GGUF")?;
        u32_le(&mut f, 3u32)?;
        u64_le(&mut f, 0u64)?;
        u64_le(&mut f, 1u64)?;
        let key_meta = "general.architecture";
        u64_le(&mut f, key_meta.len() as u64)?;
        f.write_all(key_meta.as_bytes())?;
        u32_le(&mut f, 8u32)?;
        u64_le(&mut f, arch.len() as u64)?;
        f.write_all(arch.as_bytes())?;
        let pos = f.metadata()?.len() as usize;
        let align = 32usize;
        let pad = (align - (pos % align)) % align;
        f.write_all(&vec![0u8; pad])?;
        Ok(())
    }

    #[test]
    fn dispatch_qwen35moe_cpu_requires_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.gguf");
        write_minimal_gguf_with_arch(&p, "qwen35moe").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cpu, Arc::clone(&g), &p) {
            Ok(_) => panic!("expected Cpu dispatch error for qwen35moe"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.to_ascii_lowercase().contains("tokenizer"), "msg={msg}");
    }

    #[test]
    fn dispatch_qwen35moe_cuda_requires_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        write_minimal_gguf_with_arch(&p, "qwen35moe").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        match dispatch_gguf_executor(BackendKind::Cuda, g, &p) {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected TokenizerMissing from qwen35moe builder, got {e}"),
            Ok(_) => panic!("expected Err without tokenizer beside GGUF"),
        }
    }

    #[test]
    fn dispatch_qwen3_cpu_requires_tokenizer_not_llama_metadata() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("qwen3.gguf");
        write_minimal_gguf_with_arch(&p, "qwen3").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected Qwen3 builder to resolve tokenizer first, got {e}"),
            Ok(_) => panic!("expected Err without tokenizer beside GGUF"),
        }
    }

    #[test]
    fn dispatch_bitnet_b158_alias_requires_tokenizer_not_llama_keys() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bitnet158.gguf");
        write_minimal_gguf_with_arch(&p, "bitnet-b1.58").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected BitNet loader, got {e}"),
            Ok(_) => panic!("expected Err without tokenizer beside GGUF"),
        }
    }

    #[test]
    fn dispatch_bitnet_native_requires_tokenizer_not_not_impl() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bitnet.gguf");
        write_minimal_gguf_with_arch(&p, "bitnet").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected native BitNet loader to resolve tokenizer first, got {e}"),
            Ok(_) => panic!("expected Err without tokenizer beside GGUF"),
        }
    }

    #[test]
    fn dispatch_glm4moe_requires_cuda_on_cpu() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("glm.gguf");
        write_minimal_gguf_with_arch(&p, "glm4moe").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Ok(_) => panic!("expected glm4moe Cpu dispatch to fail"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.to_ascii_lowercase().contains("cuda"), "msg={msg}");
    }

    #[test]
    fn dispatch_gptoss_cpu_requires_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("go.gguf");
        write_minimal_gguf_with_arch(&p, "gptoss").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Ok(_) => panic!("expected gptoss Cpu dispatch to fail"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.to_ascii_lowercase().contains("tokenizer"), "msg={msg}");
    }

    #[test]
    fn dispatch_deepseek2_cpu_requires_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ds.gguf");
        write_minimal_gguf_with_arch(&p, "deepseek2").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Ok(_) => panic!("expected deepseek2 Cpu dispatch to fail"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.to_ascii_lowercase().contains("tokenizer"), "msg={msg}");
    }

    #[test]
    fn dispatch_glm4moelite_uses_mla_loader_not_llama() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("glm4moelite.gguf");
        write_minimal_gguf_with_arch(&p, "glm4moelite").unwrap();
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cuda, g, &p) {
            Ok(_) => panic!("expected glm4moelite dispatch to fail without a tokenizer"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(
            !msg.contains("llama.embedding_length"),
            "must not fall through to the Llama loader: {msg}"
        );
        assert!(
            msg.to_ascii_lowercase().contains("tokenizer"),
            "MLA loader resolves the tokenizer before tensors: {msg}"
        );
    }

    #[test]
    fn dispatch_glm4moe_cuda_requires_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("glm.gguf");
        write_minimal_gguf_with_arch(&p, "glm4moe").unwrap();
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        match dispatch_gguf_executor(BackendKind::Cuda, g, &p) {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected TokenizerMissing for glm4moe dispatch, got {e}"),
            Ok(_) => panic!("expected Err without tokenizer beside GGUF"),
        }
    }

    #[test]
    fn dispatch_spark2_5_cuda_does_not_refuse_gpu_backend() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("spark.gguf");
        write_minimal_gguf_with_arch(&p, "spark2_5").unwrap();
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cuda, g, &p) {
            Ok(_) => panic!("expected spark2_5 CUDA dispatch to fail without full model"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        let lower = msg.to_ascii_lowercase();
        assert!(
            !lower.contains("gpu backend") && !lower.contains("unsupported"),
            "must not refuse CUDA backend at dispatch: {msg}"
        );
    }

    #[test]
    fn dispatch_spark2_5_routes_to_spark_builder_not_llama() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        std::env::remove_var("RBITNET_ARCHITECTURE");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("spark.gguf");
        write_minimal_gguf_with_arch(&p, "spark2_5").unwrap();
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let err = match dispatch_gguf_executor(BackendKind::Cpu, g, &p) {
            Ok(_) => panic!("expected spark2_5 dispatch to fail without tensors/tokenizer"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        let lower = msg.to_ascii_lowercase();
        // Spark builder runs (tokenizer or config/tensor path), not Llama token_embd fallthrough.
        assert!(
            lower.contains("tokenizer")
                || lower.contains("missing")
                || lower.contains("spark"),
            "msg={msg}"
        );
        assert!(
            !lower.contains("issues/142"),
            "must not hit refuse-only path anymore: {msg}"
        );
    }

    #[test]
    fn dispatch_llama_override_skips_block_but_needs_tokenizer() {
        let _g = env_test_lock();
        std::env::remove_var("RBITNET_TOKENIZER");
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.gguf");
        write_minimal_gguf_with_arch(&p, "qwen35moe").unwrap();
        std::env::set_var("RBITNET_ARCHITECTURE", "llama");
        std::env::remove_var("RBITNET_MODEL_FAMILY");
        let g = Arc::new(GgufArchive::mmap_path(&p).unwrap());
        let r = dispatch_gguf_executor(BackendKind::Cpu, g, &p);
        std::env::remove_var("RBITNET_ARCHITECTURE");
        match r {
            Err(BitNetError::TokenizerMissing) => {}
            Err(e) => panic!("expected TokenizerMissing after routing to Llama loader, got {e}"),
            Ok(_) => panic!("expected TokenizerMissing after routing to Llama loader, got Ok"),
        }
    }
}
