//! I-quant dequant (llama.cpp `ggml-quants.c` layouts).
//! Wired: IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL and IQ4_XS.

use half::f16;

use crate::error::{BitNetError, Result};
use crate::ggml::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS,
};

const QK_K: usize = 256;
const IQ1S_DELTA: f32 = 0.125;
pub(super) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// GGML type ids used by GSQ-RCO mixed-precision GGUFs.
pub const IQ2_XXS: u32 = 16;
pub const IQ2_XS: u32 = 17;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ2_S: u32 = 22;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;

pub fn is_supported_iquant(ty: u32) -> bool {
    matches!(
        ty,
        IQ2_XXS | IQ2_XS | IQ3_XXS | IQ1_S | IQ4_NL | IQ3_S | IQ2_S | IQ4_XS | IQ1_M
    )
}

/// Device codebooks, in the field order of the native CUDA IQ GEMV ABI.
pub(crate) fn cuda_iquant_codebooks() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(15488);
    for grid in [&IQ2XXS_GRID[..], &IQ2XS_GRID, &IQ2S_GRID] {
        bytes.extend(grid.iter().flat_map(|entry| entry.to_le_bytes()));
    }
    bytes.extend(IQ3XXS_GRID.iter().flat_map(|entry| entry.to_le_bytes()));
    bytes.extend(KSIGNS_IQ2XS);
    bytes
}

fn fp16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

fn grid8_iq2xs(idx: usize) -> [u8; 8] {
    IQ2XS_GRID[idx].to_le_bytes()
}

fn grid8_iq2s(idx: usize) -> [u8; 8] {
    IQ2S_GRID[idx].to_le_bytes()
}

fn grid4_iq3xxs(idx: usize) -> [u8; 4] {
    IQ3XXS_GRID[idx].to_le_bytes()
}

fn grid4_iq3s(idx: usize) -> [u8; 4] {
    IQ3S_GRID[idx].to_le_bytes()
}

fn signed_grid(val: u8, signs: u8, bit: usize) -> f32 {
    let s = if signs & KMASK_IQ2XS[bit] != 0 {
        -1.0
    } else {
        1.0
    };
    val as f32 * s
}

/// Decode one I-quant block into `out`.
pub fn decode_iq_block(ty: u32, data: &[u8], out: &mut [f32]) -> Result<()> {
    let elements = if ty == IQ4_NL { 32 } else { QK_K };
    if out.len() != elements {
        return Err(BitNetError::InvalidGguf("i-quant block out len".into()));
    }
    match ty {
        IQ2_XXS => decode_iq2_xxs(data, out),
        IQ2_XS => decode_iq2_xs(data, out),
        IQ2_S => decode_iq2_s(data, out),
        IQ3_XXS => decode_iq3_xxs(data, out),
        IQ3_S => decode_iq3_s(data, out),
        IQ1_S => decode_iq1_s(data, out),
        IQ1_M => decode_iq1_m(data, out),
        IQ4_NL => decode_iq4_nl(data, out),
        IQ4_XS => decode_iq4_xs(data, out),
        _ => Err(BitNetError::UnsupportedGgmlType(ty)),
    }
}

pub fn dequant_iquant(ty: u32, data: &[u8], n: usize) -> Result<Vec<f32>> {
    let (elements, block) = crate::ggml::types::type_layout(ty)?;
    if n % elements != 0 {
        return Err(BitNetError::InvalidGguf(format!(
            "i-quant nelements must be divisible by {elements}"
        )));
    }
    let nb = n / elements;
    let need = nb
        .checked_mul(block)
        .ok_or_else(|| BitNetError::InvalidGguf("i-quant payload overflow".into()))?;
    if data.len() < need {
        return Err(BitNetError::InvalidGguf(format!(
            "i-quant data len {} < {}",
            data.len(),
            need
        )));
    }
    let mut y = vec![0.0f32; n];
    for i in 0..nb {
        decode_iq_block(
            ty,
            &data[i * block..(i + 1) * block],
            &mut y[i * elements..(i + 1) * elements],
        )?;
    }
    Ok(y)
}

fn decode_iq4_nl(data: &[u8], out: &mut [f32]) -> Result<()> {
    if data.len() != 18 {
        return Err(BitNetError::InvalidGguf("iq4_nl block len".into()));
    }
    let scale = fp16_to_f32(u16::from_le_bytes([data[0], data[1]]));
    for (i, &packed) in data[2..].iter().enumerate() {
        out[i] = scale * f32::from(KVALUES_IQ4NL[(packed & 15) as usize]);
        out[i + 16] = scale * f32::from(KVALUES_IQ4NL[(packed >> 4) as usize]);
    }
    Ok(())
}

fn grid8_iq2xxs(idx: usize) -> [u8; 8] {
    IQ2XXS_GRID[idx].to_le_bytes()
}

fn grid8_iq1s(idx: usize) -> [i8; 8] {
    IQ1S_GRID[idx].to_le_bytes().map(|byte| byte as i8)
}

fn decode_iq2_xxs(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 66 {
        return Err(BitNetError::InvalidGguf("iq2_xxs block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let mut yp = 0;
    for ib32 in 0..8 {
        let chunk = &data[2 + ib32 * 8..2 + ib32 * 8 + 8];
        let aux1 = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = grid8_iq2xxs(chunk[l] as usize);
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[yp] = db * signed_grid(grid[j], signs, j);
                yp += 1;
            }
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq2_xs(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 74 {
        return Err(BitNetError::InvalidGguf("iq2_xs block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let mut yp = 0;
    for ib32 in 0..8 {
        let scale = data[66 + ib32];
        let db0 = d * (0.5 + (scale & 0xf) as f32) * 0.25;
        let db1 = d * (0.5 + (scale >> 4) as f32) * 0.25;
        for l in 0..4 {
            let q = u16::from_le_bytes(
                data[2 + (4 * ib32 + l) * 2..2 + (4 * ib32 + l) * 2 + 2]
                    .try_into()
                    .unwrap(),
            );
            let grid = grid8_iq2xs((q & 511) as usize);
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let db = if l / 2 == 0 { db0 } else { db1 };
            for j in 0..8 {
                y[yp] = db * signed_grid(grid[j], signs, j);
                yp += 1;
            }
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq2_s(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 82 {
        return Err(BitNetError::InvalidGguf("iq2_s block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let qs = &data[2..34];
    let signs = &data[34..66];
    let qh = &data[66..74];
    let scales = &data[74..82];
    let mut yp = 0;
    for ib32 in 0..8 {
        let db0 = d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25;
        let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
        for l in 0..4 {
            let dl = if l / 2 == 0 { db0 } else { db1 };
            let shift = 8 - 2 * l;
            let idx = qs[ib32 * 4 + l] as usize
                | (((qh[ib32] as usize) << shift) & 0x300);
            let grid = grid8_iq2s(idx);
            let sg = signs[ib32 * 4 + l];
            for j in 0..8 {
                y[yp] = dl * signed_grid(grid[j], sg, j);
                yp += 1;
            }
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq3_xxs(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 98 {
        return Err(BitNetError::InvalidGguf("iq3_xxs block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let qs = &data[2..66];
    let scales_and_signs = &data[66..98];
    let mut yp = 0;
    for ib32 in 0..8 {
        let aux32 = u32::from_le_bytes(
            scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
        );
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = grid4_iq3xxs(qs[ib32 * 8 + 2 * l] as usize);
            let grid2 = grid4_iq3xxs(qs[ib32 * 8 + 2 * l + 1] as usize);
            for j in 0..4 {
                y[yp + j] = db * signed_grid(grid1[j], signs, j);
                y[yp + j + 4] = db * signed_grid(grid2[j], signs, j + 4);
            }
            yp += 8;
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq3_s(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 110 {
        return Err(BitNetError::InvalidGguf("iq3_s block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let qs_all = &data[2..66];
    let qh_all = &data[66..74];
    let signs_all = &data[74..106];
    let scales = &data[106..110];
    let mut yp = 0;
    let mut qs_off = 0;
    let mut signs_off = 0;
    let mut qh_off = 0;
    for ib32 in (0..8).step_by(2) {
        let db1 = d * (1.0 + 2.0 * (scales[ib32 / 2] & 0xf) as f32);
        let db2 = d * (1.0 + 2.0 * (scales[ib32 / 2] >> 4) as f32);
        let qh0 = qh_all[qh_off];
        for l in 0..4 {
            let grid1 = grid4_iq3s(
                qs_all[qs_off + 2 * l] as usize | (((qh0 as usize) << (8 - 2 * l)) & 256),
            );
            let grid2 = grid4_iq3s(
                qs_all[qs_off + 2 * l + 1] as usize | (((qh0 as usize) << (7 - 2 * l)) & 256),
            );
            let sg = signs_all[signs_off + l];
            for j in 0..4 {
                y[yp + j] = db1 * signed_grid(grid1[j], sg, j);
                y[yp + j + 4] = db1 * signed_grid(grid2[j], sg, j + 4);
            }
            yp += 8;
        }
        qs_off += 8;
        signs_off += 4;
        let qh1 = qh_all[qh_off + 1];
        for l in 0..4 {
            let grid1 = grid4_iq3s(
                qs_all[qs_off + 2 * l] as usize | (((qh1 as usize) << (8 - 2 * l)) & 256),
            );
            let grid2 = grid4_iq3s(
                qs_all[qs_off + 2 * l + 1] as usize | (((qh1 as usize) << (7 - 2 * l)) & 256),
            );
            let sg = signs_all[signs_off + l];
            for j in 0..4 {
                y[yp + j] = db2 * signed_grid(grid1[j], sg, j);
                y[yp + j + 4] = db2 * signed_grid(grid2[j], sg, j + 4);
            }
            yp += 8;
        }
        qh_off += 2;
        qs_off += 8;
        signs_off += 4;
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq1_s(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 50 {
        return Err(BitNetError::InvalidGguf("iq1_s block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let qs = &data[2..34];
    let mut yp = 0;
    for ib in 0..8 {
        let qh = u16::from_le_bytes(data[34 + ib * 2..36 + ib * 2].try_into().unwrap());
        let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
        let delta = if qh & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let idx = qs[ib * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let grid = grid8_iq1s(idx);
            for j in 0..8 {
                y[yp] = dl * (grid[j] as f32 + delta);
                yp += 1;
            }
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq1_m(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 56 {
        return Err(BitNetError::InvalidGguf("iq1_m block size".into()));
    }
    let qs = &data[0..32];
    let qh = &data[32..48];
    let mut sc = [0u16; 4];
    for (i, slot) in sc.iter_mut().enumerate() {
        *slot = u16::from_le_bytes(data[48 + i * 2..50 + i * 2].try_into().unwrap());
    }
    let packed =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = fp16_to_f32(packed);
    let mut yp = 0;
    for ib in 0..8 {
        let shift = 6 * (ib % 2);
        let dl1 = d * (2.0 * ((sc[ib / 2] >> shift) & 7) as f32 + 1.0);
        let dl2 = d * (2.0 * ((sc[ib / 2] >> (shift + 3)) & 7) as f32 + 1.0);
        let qh0 = qh[ib * 2];
        let qh1 = qh[ib * 2 + 1];
        let idx = [
            qs[ib * 4] as usize | (((qh0 as usize) << 8) & 0x700),
            qs[ib * 4 + 1] as usize | (((qh0 as usize) << 4) & 0x700),
            qs[ib * 4 + 2] as usize | (((qh1 as usize) << 8) & 0x700),
            qs[ib * 4 + 3] as usize | (((qh1 as usize) << 4) & 0x700),
        ];
        let delta = [
            if qh0 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh0 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh1 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh1 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
        ];
        for l in 0..2 {
            let grid = grid8_iq1s(idx[l]);
            for j in 0..8 {
                y[yp] = dl1 * (grid[j] as f32 + delta[l]);
                yp += 1;
            }
        }
        for l in 2..4 {
            let grid = grid8_iq1s(idx[l]);
            for j in 0..8 {
                y[yp] = dl2 * (grid[j] as f32 + delta[l]);
                yp += 1;
            }
        }
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

fn decode_iq4_xs(data: &[u8], y: &mut [f32]) -> Result<()> {
    if data.len() != 136 {
        return Err(BitNetError::InvalidGguf("iq4_xs block size".into()));
    }
    let d = fp16_to_f32(u16::from_le_bytes(data[0..2].try_into().unwrap()));
    let scales_h = u16::from_le_bytes(data[2..4].try_into().unwrap());
    let scales_l = &data[4..8];
    let qs = &data[8..136];
    let mut yp = 0;
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
            | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
        let dl = d * (ls - 32) as f32;
        let q = &qs[ib * 16..ib * 16 + 16];
        for j in 0..16 {
            y[yp + j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
            y[yp + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
        }
        yp += 32;
    }
    debug_assert_eq!(yp, QK_K);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp16_one() -> [u8; 2] {
        f16::from_f32(1.0).to_bits().to_le_bytes()
    }

    #[test]
    fn iquant_types_are_mmap_matvec() {
        for ty in [
            IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_NL, IQ4_XS,
        ] {
            assert!(crate::ggml::ggml_type_supported_mmap_matvec(ty), "ty={ty}");
            assert!(is_supported_iquant(ty));
        }
    }

    #[test]
    fn iq4_nl_row_uses_split_nibbles_and_independent_block_scales() {
        let expected_values = [
            -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
            69.0, 89.0, 113.0,
        ];
        let mut packed = Vec::new();
        let mut expected = Vec::new();
        for scale in [0.5, 2.0] {
            packed.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
            packed.extend((0u8..16).map(|i| ((15 - i) << 4) | i));
            expected.extend(
                expected_values
                    .iter()
                    .chain(expected_values.iter().rev())
                    .map(|v| v * scale),
            );
        }

        let mut row = [0.0; 64];
        crate::ggml::decode_row_to_f32(IQ4_NL, &packed, &mut row).unwrap();
        assert_eq!(row.as_slice(), expected);
        assert_eq!(
            crate::ggml::tensor_to_f32(&packed, IQ4_NL, &[64]).unwrap(),
            expected
        );

        let x: Vec<_> = (0..64).map(|i| (i as f32 - 24.0) / 8.0).collect();
        let expected_dot = expected
            .iter()
            .zip(&x)
            .map(|(weight, x)| weight * x)
            .sum::<f32>();
        let exact_dot = crate::ggml::dot_row(IQ4_NL, &packed, &x).unwrap();
        assert!((exact_dot - expected_dot).abs() < 1e-4);
        assert!(crate::ggml::decode_row_to_f32(IQ4_NL, &packed[1..], &mut row).is_err());
    }

    #[test]
    fn iq2_xs_zero_qs_matches_grid0() {
        let mut block = vec![0u8; 74];
        block[0..2].copy_from_slice(&fp16_one());
        let y = dequant_iquant(IQ2_XS, &block, 256).unwrap();
        // d=1, scale=0 → db = 0.125; qs=0 → grid 0, signs 0 (all +)
        let g = IQ2XS_GRID[0].to_le_bytes();
        for ib in 0..32 {
            for j in 0..8 {
                let expect = 0.125 * g[j] as f32;
                assert!(
                    (y[ib * 8 + j] - expect).abs() < 1e-6,
                    "idx {} {} vs {}",
                    ib * 8 + j,
                    y[ib * 8 + j],
                    expect
                );
            }
        }
        let x = [1.0f32; 256];
        let dot = crate::ggml::quant_dot::dot_row(IQ2_XS, &block, &x).unwrap();
        let sum: f32 = y.iter().sum();
        assert!((dot - sum).abs() < 1e-4);
    }

    #[test]
    fn iq3_s_nonzero_scale_is_finite() {
        let mut block = vec![0u8; 110];
        block[0..2].copy_from_slice(&fp16_one());
        block[106] = 0x31; // two 4-bit scales
        let y = dequant_iquant(IQ3_S, &block, 256).unwrap();
        assert_eq!(y.len(), 256);
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn quant_with_known_layout_but_without_decoder_is_rejected() {
        let err = crate::ggml::tensor_to_f32(&[0u8; 36], 40, &[64, 1]).unwrap_err();
        assert!(matches!(err, BitNetError::UnsupportedGgmlType(40)), "{err:?}");
    }

    #[test]
    #[ignore = "requires a CUDA device and a native quant DLL with grouped I-quant GEMV"]
    fn native_cuda_grouped_rows_match_cpu_for_supported_iquant_formats() {
        use std::{ffi::c_void, ptr};

        type Kernel = unsafe extern "C" fn(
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

        let lib = crate::ggml::load_cuda_quant_library().expect("native CUDA quant library");
        let kernel = unsafe {
            lib.get::<Kernel>(b"rbitnet_cuda_iquant_grouped_gemv\0")
                .unwrap()
        };
        let runtime = crate::backend::CudaRuntime::try_load().expect("CUDA device");

        let codebooks = cuda_iquant_codebooks();
        assert_eq!(codebooks.len(), 15488);
        let tables = runtime.upload_u8(&codebooks).unwrap();
        const COLS: usize = 512;
        const ROWS: usize = 9;
        const EXPERTS: usize = 3;
        let selected = [2_u32, 0];
        let selection = runtime
            .upload_raw(selected.as_ptr().cast(), std::mem::size_of_val(&selected))
            .unwrap();
        let x: Vec<_> = (0..COLS * selected.len())
            .map(|i| (i as f32 * 0.173).sin())
            .collect();
        let input = runtime.upload_f32(&x).unwrap();
        let output = runtime.upload_f32(&[f32::NAN; ROWS * 2]).unwrap();
        let selected_ptr = selection.as_device_ptr().cast();

        for ty in [IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S] {
            let (block, bytes) = super::super::types::type_layout(ty).unwrap();
            let row_bytes = COLS / block * bytes;
            let mut payload: Vec<_> = (0..EXPERTS * ROWS * row_bytes)
                .map(|i| (i * 37 + i / 17 * 11) as u8)
                .collect();
            for packed in payload.chunks_exact_mut(bytes) {
                packed[..2].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
            }
            let weights = runtime.upload_u8(&payload).unwrap();
            for stride in [0, COLS] {
                let status = unsafe {
                    kernel(
                        ty,
                        tables.as_device_ptr(),
                        weights.as_device_ptr(),
                        row_bytes,
                        COLS as u32,
                        ROWS as u32,
                        EXPERTS as u32,
                        selected_ptr,
                        selected.len() as u32,
                        input.as_device_ptr().cast(),
                        stride as u32,
                        output.as_device_ptr().cast(),
                        ptr::null_mut(),
                    )
                };
                assert_eq!(status, 0, "GGML type {ty}");
                let values = output.download_f32().unwrap();
                for (slot, &expert) in selected.iter().enumerate() {
                    let x = &x[slot * stride..slot * stride + COLS];
                    for row in 0..ROWS {
                        let start = (expert as usize * ROWS + row) * row_bytes;
                        let expected =
                            crate::ggml::dot_row(ty, &payload[start..start + row_bytes], x)
                                .unwrap();
                        let actual = values[slot * ROWS + row];
                        assert!(
                            (actual - expected).abs() <= 8e-5 * expected.abs().max(1.0),
                            "GGML type {ty}, expert {expert}, row {row}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn iq4_xs_zero_qs_is_finite() {
        let mut block = vec![0u8; 136];
        block[0..2].copy_from_slice(&fp16_one());
        let y = dequant_iquant(IQ4_XS, &block, 256).unwrap();
        assert_eq!(y.len(), 256);
        assert!(y.iter().all(|v| v.is_finite()));
        // d=1, ls=0 → dl=-32; qs=0 → kvalues[-127] → 4064
        assert!((y[0] - 4064.0).abs() < 1e-3);
    }
}
