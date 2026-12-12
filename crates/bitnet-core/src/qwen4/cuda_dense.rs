use std::{collections::HashMap, sync::Arc};

use crate::{
    backend::{CudaDeviceQuantMatrix, CudaRuntime},
    error::Result,
    ggml::{
        cuda_device_quant_type_available, cuda_quant_library_available,
        ggml_type_supports_cuda_quant,
    },
    gguf::GgufArchive,
};

/// Selected dense projections in the Qwen4 trunk, uploaded within the
/// memory left by the routed expert cache and vocab head.
pub(super) struct CudaDense {
    matrices: HashMap<usize, CudaDeviceQuantMatrix>,
    resident_bytes: usize,
}

impl CudaDense {
    pub(super) fn load(
        archive: Arc<GgufArchive>,
        trunk_layers: usize,
        remaining_vram: usize,
    ) -> Result<Option<Self>> {
        if remaining_vram == 0 || !cuda_quant_library_available() {
            return Ok(None);
        }
        let Some(runtime) = CudaRuntime::try_load() else {
            return Ok(None);
        };
        let mut candidates: Vec<_> = archive
            .tensors
            .iter()
            .filter_map(|tensor| {
                projection_rank(&tensor.name, trunk_layers).map(|rank| (rank, tensor))
            })
            .collect();
        candidates.sort_unstable_by_key(|(rank, _)| *rank);

        let mut matrices = HashMap::with_capacity(candidates.len());
        let mut resident_bytes = 0;
        let mut delta_projections = vec![(false, false); trunk_layers];
        for ((projection, layer), tensor) in candidates {
            let delta = &mut delta_projections[layer];
            if projection == Projection::DeltaBetaAlpha && !matches!(*delta, (true, true)) {
                continue;
            }
            let ([cols, rows], Ok(offset)) =
                (tensor.dimensions.as_slice(), usize::try_from(tensor.offset))
            else {
                continue;
            };
            let (Ok(cols), Ok(rows)) = (usize::try_from(*cols), usize::try_from(*rows)) else {
                continue;
            };
            let supported = if tensor.ggml_type == 30 {
                cuda_device_quant_type_available(tensor.ggml_type)
            } else {
                ggml_type_supports_cuda_quant(tensor.ggml_type)
            };
            if cols == 0 || rows == 0 || !supported || matrices.contains_key(&offset) {
                continue;
            }
            let bytes = archive.tensor_payload(tensor)?.len();
            if bytes > remaining_vram - resident_bytes {
                continue;
            }
            let matrix = CudaDeviceQuantMatrix::from_archive_range(
                Some(&runtime),
                Arc::clone(&archive),
                tensor,
                0,
                rows,
                cols,
                false,
            )?;
            if matrix.is_device_resident() {
                resident_bytes += bytes;
                matrices.insert(offset, matrix);
                match projection {
                    Projection::DeltaQkv => delta.0 = true,
                    Projection::DeltaOut => delta.1 = true,
                    _ => (),
                }
            }
        }
        Ok((!matrices.is_empty()).then_some(Self {
            matrices,
            resident_bytes,
        }))
    }

    pub(super) fn project(&self, offset: usize, input: &[f32]) -> Option<Result<Vec<f32>>> {
        self.matrices
            .get(&offset)
            .map(|matrix| matrix.matvec(input))
    }

    pub(super) fn matrix(&self, offset: usize) -> Option<CudaDeviceQuantMatrix> {
        self.matrices.get(&offset).cloned()
    }

    pub(super) fn resident_count(&self) -> usize {
        self.matrices.len()
    }

    pub(super) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Projection {
    DeltaQkv,
    DeltaOut,
    DeltaBetaAlpha,
    AttentionQ,
    AttentionOut,
    AttentionKv,
    PerLayerEmbedding,
    HyperConnectionUp,
    HyperConnectionDown,
    SharedExpert,
    HeadHyperConnection,
}

fn projection_rank(name: &str, trunk_layers: usize) -> Option<(Projection, usize)> {
    if trunk_layers != 0 && matches!(name, "output_hc_down.weight" | "output_hc_up.weight") {
        return Some((Projection::HeadHyperConnection, 0));
    }
    let (layer, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = layer.parse().ok()?;
    if layer >= trunk_layers {
        return None;
    }
    let rank = match suffix {
        "attn_qkv_gate.weight" => Projection::DeltaQkv,
        "ssm_out.weight" => Projection::DeltaOut,
        "ssm_beta_alpha.weight" => Projection::DeltaBetaAlpha,
        "attn_q.weight" => Projection::AttentionQ,
        "attn_output.weight" => Projection::AttentionOut,
        "attn_k.weight" | "attn_v.weight" => Projection::AttentionKv,
        "ple_key.weight" | "ple_value.weight" => Projection::PerLayerEmbedding,
        "hc_attn_up.weight" | "hc_ffn_up.weight" => Projection::HyperConnectionUp,
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
            Projection::HyperConnectionDown
        }
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" => {
            Projection::SharedExpert
        }
        _ => return None,
    };
    Some((rank, layer))
}

#[cfg(test)]
mod tests {
    use super::{projection_rank, Projection};

    #[test]
    fn selects_only_supported_trunk_projections() {
        assert_eq!(
            projection_rank("blk.39.attn_qkv_gate.weight", 40),
            Some((Projection::DeltaQkv, 39))
        );
        assert_eq!(
            projection_rank("blk.2.ssm_out.weight", 40),
            Some((Projection::DeltaOut, 2))
        );
        assert_eq!(
            projection_rank("blk.3.attn_q.weight", 40),
            Some((Projection::AttentionQ, 3))
        );
        assert_eq!(
            projection_rank("blk.3.attn_output.weight", 40),
            Some((Projection::AttentionOut, 3))
        );
        assert_eq!(
            projection_rank("blk.2.ssm_beta_alpha.weight", 40),
            Some((Projection::DeltaBetaAlpha, 2))
        );
        for (name, projection) in [
            ("blk.3.attn_k.weight", Projection::AttentionKv),
            ("blk.3.attn_v.weight", Projection::AttentionKv),
            ("blk.3.ple_key.weight", Projection::PerLayerEmbedding),
            ("blk.3.ple_value.weight", Projection::PerLayerEmbedding),
            ("blk.3.hc_attn_up.weight", Projection::HyperConnectionUp),
            ("blk.3.hc_ffn_up.weight", Projection::HyperConnectionUp),
            (
                "blk.3.hc_attn_down_inject.weight",
                Projection::HyperConnectionDown,
            ),
            (
                "blk.3.hc_ffn_down_inject.weight",
                Projection::HyperConnectionDown,
            ),
            ("blk.3.ffn_gate_shexp.weight", Projection::SharedExpert),
            ("blk.3.ffn_up_shexp.weight", Projection::SharedExpert),
            ("blk.3.ffn_down_shexp.weight", Projection::SharedExpert),
        ] {
            assert_eq!(projection_rank(name, 40), Some((projection, 3)), "{name}");
            assert!(Projection::AttentionOut < projection, "{name}");
        }
        for name in ["output_hc_down.weight", "output_hc_up.weight"] {
            assert_eq!(
                projection_rank(name, 40),
                Some((Projection::HeadHyperConnection, 0))
            );
        }
        assert!(Projection::SharedExpert < Projection::HeadHyperConnection);

        for name in [
            "blk.40.attn_qkv_gate.weight",
            "blk.40.hc_ffn_up.weight",
            "blk.3.attn_k_norm.weight",
            "blk.3.ffn_gate_inp_shexp.weight",
            "blk.3.ffn_gate_inp.weight",
            "blk.3.attn_q.bias",
            "blk.3.ffn_down_exps.weight",
            "output.weight",
        ] {
            assert_eq!(projection_rank(name, 40), None, "{name}");
        }
    }
}
