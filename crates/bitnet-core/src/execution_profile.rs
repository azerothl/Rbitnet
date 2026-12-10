//! Versioned execution policies based on GGUF metadata and supported backends.

use crate::backend::BackendKind;
use crate::error::{BitNetError, Result};
use crate::gguf::GgufArchive;

const GENERIC: &str = "generic-v1";
const BITNET_I2S_CPU: &str = "bitnet-i2s-cpu-v1";

/// Selected execution policy and its decision, exposed alongside the backend
/// and acceleration data for the loaded model.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ExecutionProfile {
    pub id: &'static str,
    pub reason: &'static str,
}

impl ExecutionProfile {
    pub(crate) const STUB_OR_TOY: Self = Self {
        id: GENERIC,
        reason: "stub-or-toy",
    };
    fn generic(reason: &'static str) -> Self {
        Self {
            id: GENERIC,
            reason,
        }
    }

    fn bitnet_i2s_cpu(reason: &'static str) -> Self {
        Self {
            id: BITNET_I2S_CPU,
            reason,
        }
    }

    pub(crate) fn resolve(
        family: &str,
        archive: Option<&GgufArchive>,
        force_cpu: bool,
    ) -> Result<(BackendKind, Self)> {
        if force_cpu {
            return Ok((BackendKind::Cpu, Self::STUB_OR_TOY));
        }
        let requested_backend = std::env::var("RBITNET_BACKEND").unwrap_or_else(|_| "auto".into());
        let backend =
            || BackendKind::select_from_value(&requested_backend, family, BackendKind::detect_best);
        let Some(archive) = archive else {
            return Ok((backend(), Self::generic("no-loaded-gguf")));
        };
        let mode = std::env::var("RBITNET_EXECUTION_PROFILE").unwrap_or_else(|_| "off".into());
        let i2s_bitnet =
            family == "bitnet" && archive.tensors.iter().any(|tensor| tensor.ggml_type == 36);
        Self::select(
            mode.trim(),
            i2s_bitnet,
            BackendKind::explicit_from_value(&requested_backend),
            backend,
        )
    }

    fn select(
        mode: &str,
        i2s_bitnet: bool,
        explicit_backend: Option<BackendKind>,
        backend: impl FnOnce() -> BackendKind,
    ) -> Result<(BackendKind, Self)> {
        match mode {
            "off" | "" => Ok((backend(), Self::generic("selection-disabled"))),
            "auto" => {
                if explicit_backend.is_some() {
                    return Ok((backend(), Self::generic("explicit-backend")));
                }
                if !i2s_bitnet {
                    return Ok((backend(), Self::generic("no-qualified-profile")));
                }
                let reason = match backend() {
                    BackendKind::Cpu => "no-supported-accelerator",
                    BackendKind::Cuda => "packed-cuda-i2s-unqualified",
                    _ => "accelerator-i2s-unsupported",
                };
                Ok((BackendKind::Cpu, Self::bitnet_i2s_cpu(reason)))
            }
            BITNET_I2S_CPU if i2s_bitnet && matches!(explicit_backend, None | Some(BackendKind::Cpu)) => {
                Ok((BackendKind::Cpu, Self::bitnet_i2s_cpu("forced")))
            }
            BITNET_I2S_CPU => Err(BitNetError::Inference(
                "RBITNET_EXECUTION_PROFILE=bitnet-i2s-cpu-v1 requires a BitNet I2_S GGUF and RBITNET_BACKEND=auto or cpu".into(),
            )),
            _ => Err(BitNetError::Inference(
                "RBITNET_EXECUTION_PROFILE must be off, auto or bitnet-i2s-cpu-v1".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_bitnet_i2s_uses_the_cpu_reference() {
        for (detected, reason) in [
            (BackendKind::Cpu, "no-supported-accelerator"),
            (BackendKind::Cuda, "packed-cuda-i2s-unqualified"),
            (BackendKind::Rocm, "accelerator-i2s-unsupported"),
        ] {
            let (backend, profile) =
                ExecutionProfile::select("auto", true, None, || detected).unwrap();
            assert_eq!(backend, BackendKind::Cpu);
            assert_eq!(profile.id, BITNET_I2S_CPU);
            assert_eq!(profile.reason, reason);
        }
    }

    #[test]
    fn automatic_generic_and_explicit_backends_keep_existing_dispatch() {
        for (mode, i2s, explicit, reason) in [
            ("off", true, None, "selection-disabled"),
            ("auto", false, None, "no-qualified-profile"),
            ("auto", true, Some(BackendKind::Cuda), "explicit-backend"),
        ] {
            let (backend, profile) =
                ExecutionProfile::select(mode, i2s, explicit, || BackendKind::Cuda).unwrap();
            assert_eq!(backend, BackendKind::Cuda);
            assert_eq!(profile.id, GENERIC);
            assert_eq!(profile.reason, reason);
        }
    }

    #[test]
    fn forcing_a_profile_checks_model_and_explicit_backend() {
        let (backend, profile) = ExecutionProfile::select(
            BITNET_I2S_CPU,
            true,
            Some(BackendKind::Cpu),
            || unreachable!(),
        )
        .unwrap();
        assert_eq!(backend, BackendKind::Cpu);
        assert_eq!(profile.reason, "forced");
        assert!(ExecutionProfile::select(BITNET_I2S_CPU, false, None, || unreachable!()).is_err());
        assert!(ExecutionProfile::select(
            BITNET_I2S_CPU,
            true,
            Some(BackendKind::Cuda),
            || unreachable!(),
        )
        .is_err());
        assert!(ExecutionProfile::select("invalid", true, None, || unreachable!()).is_err());
    }
}
