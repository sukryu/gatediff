//! Multi-Plane Zero-Multiply Ternary (`2-Plane 3:1` + `4-Plane Balanced Core`) & Online
//! Fast Walsh-Hadamard Transform (`H_128`) Kernel Suite (CPU AVX2/Scalar + Embedded PTX 7.5 GPU).
//!
//! - **100% Pure Rust + Embedded PTX 7.5 (`sm_75+`, runs natively on RTX 20/30/40/50 `sm_120`)**
//!   with zero compile-time CUDA SDK / `nvcc` / C++ dependencies.
//! - **Strict Zero-Multiply Inner Loops**: both CPU AVX2 (`vpshufb + vpsignb`) and GPU PTX 7.5
//!   (`@%p_pos add.s32` / `@%p_neg sub.s32` + shift-add `((d << 1) + d)`) contain ZERO `mul.`,
//!   `mad.`, or `fma.` instructions across every trit accumulation and plane recombination step.

use anyhow::{bail, Result};
use cart_core::format::{pack_trits_160bpw, unpack_trits_160bpw};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::dot_row_avx2_nomul;
use crate::kernels::{
    dot_row_scalar_nomul, fwht_128_inplace, pack_row_2bpw_strided32, quantize_act_i8,
};

/// Exact `2-Plane 3:1` Zero-Multiply Ternary linear layer:
/// `W[r, c] = group_scales[r, c / g] * (3 * T1[r, c] + T2[r, c])`, `T1, T2 in {-1, 0, +1}`.
/// Supports both `group_size = 128` (`Stream-BitDistill v2`) and `group_size = 32` (`Qwen4-35B` Run D).
#[derive(Debug, Clone)]
pub struct MultiPlane2P3to1 {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    /// Strided-32 2-bit/trit packed Plane 1 (`[out_dim, in_dim / 4]`).
    pub plane1_2bpw: Vec<u8>,
    /// Strided-32 2-bit/trit packed Plane 2 (`[out_dim, in_dim / 4]`).
    pub plane2_2bpw: Vec<u8>,
    /// Per-group weight scales (`[out_dim, in_dim / group_size]`).
    pub group_scales: Vec<f32>,
}

/// Exact 0%-Clipping `4-Plane Balanced Ternary` Core linear layer:
/// `W[r, c] = row_step_scales[r] * (27 * T1 + 9 * T2 + 3 * T3 + T4)`, `Tp in {-1, 0, +1}`.
/// Matches `Gate 0` & `Run D` (`row_step = row_max / 40.0`, 0% outlier clipping even at 135x crest).
#[derive(Debug, Clone)]
pub struct Core4PlaneBalanced {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Four strided-32 2-bit/trit packed planes `[T1, T2, T3, T4]` (`[out_dim, in_dim / 4]` each).
    pub planes_2bpw: [Vec<u8>; 4],
    /// Per-row step scale `row_max / 40.0` (`[out_dim]`).
    pub row_step_scales: Vec<f32>,
}

/// Decompose integer `q in [-4..+4]` into exact `(t1, t2) in {-1, 0, +1}^2` with `3*t1 + t2 == q`.
#[inline]
pub fn decompose_q_to_2plane(q: i8) -> (i8, i8) {
    debug_assert!((-4..=4).contains(&q));
    const T1: [i8; 9] = [-1, -1, -1, 0, 0, 0, 1, 1, 1];
    const T2: [i8; 9] = [-1, 0, 1, -1, 0, 1, -1, 0, 1];
    let idx = (q + 4) as usize;
    (T1[idx], T2[idx])
}

/// Decompose integer `q in [-40..+40]` into exact balanced ternary `(t1, t2, t3, t4)` with
/// `27*t1 + 9*t2 + 3*t3 + t4 == q`.
#[inline]
pub fn decompose_q_to_4plane(q: i8) -> (i8, i8, i8, i8) {
    debug_assert!((-40..=40).contains(&q));
    let mut u = i32::from(q) + 40;
    let t4 = (u % 3 - 1) as i8;
    u /= 3;
    let t3 = (u % 3 - 1) as i8;
    u /= 3;
    let t2 = (u % 3 - 1) as i8;
    u /= 3;
    let t1 = (u - 1) as i8;
    debug_assert_eq!(
        27 * i32::from(t1) + 9 * i32::from(t2) + 3 * i32::from(t3) + i32::from(t4),
        i32::from(q)
    );
    (t1, t2, t3, t4)
}

/// Unpack one strided-32 2-bit/trit packed row (`in_dim / 4` bytes) back to `in_dim` `i8` trits.
pub fn unpack_row_2bpw_strided32(packed: &[u8], out: &mut [i8]) {
    let k = out.len();
    debug_assert_eq!(k % 128, 0);
    debug_assert_eq!(packed.len(), k / 4);
    let blocks = k / 128;
    for b in 0..blocks {
        let src = &packed[b * 32..(b + 1) * 32];
        let dst = &mut out[b * 128..(b + 1) * 128];
        for lane in 0..32 {
            let byte = src[lane];
            dst[lane] = ((byte & 0x03) as i8) - 1;
            dst[32 + lane] = (((byte >> 2) & 0x03) as i8) - 1;
            dst[64 + lane] = (((byte >> 4) & 0x03) as i8) - 1;
            dst[96 + lane] = (((byte >> 6) & 0x03) as i8) - 1;
        }
    }
}

impl MultiPlane2P3to1 {
    pub fn from_trit_planes(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        t1: &[i8],
        t2: &[i8],
        group_scales: Vec<f32>,
    ) -> Result<Self> {
        if in_dim % 128 != 0 {
            bail!("in_dim ({in_dim}) must be a multiple of 128");
        }
        if group_size != 128 && group_size != 32 {
            bail!("group_size ({group_size}) must be 32 or 128");
        }
        if t1.len() != out_dim * in_dim || t2.len() != out_dim * in_dim {
            bail!("trit plane length mismatch");
        }
        if group_scales.len() != out_dim * (in_dim / group_size) {
            bail!("group_scales length mismatch");
        }
        let row_bytes = in_dim / 4;
        let mut p1 = vec![0u8; out_dim * row_bytes];
        let mut p2 = vec![0u8; out_dim * row_bytes];
        for r in 0..out_dim {
            pack_row_2bpw_strided32(
                &t1[r * in_dim..(r + 1) * in_dim],
                &mut p1[r * row_bytes..(r + 1) * row_bytes],
            );
            pack_row_2bpw_strided32(
                &t2[r * in_dim..(r + 1) * in_dim],
                &mut p2[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Ok(Self {
            out_dim,
            in_dim,
            group_size,
            plane1_2bpw: p1,
            plane2_2bpw: p2,
            group_scales,
        })
    }

    pub fn quantize_from_f32(
        w: &[f32],
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<Self> {
        if in_dim % 128 != 0 || (group_size != 128 && group_size != 32) {
            bail!("invalid geometry out={out_dim} in={in_dim} g={group_size}");
        }
        if w.len() != out_dim * in_dim {
            bail!("weight slice length mismatch");
        }
        let ng = in_dim / group_size;
        let mut t1 = vec![0i8; out_dim * in_dim];
        let mut t2 = vec![0i8; out_dim * in_dim];
        let mut scales = vec![0.0f32; out_dim * ng];

        for r in 0..out_dim {
            for g in 0..ng {
                let base = r * in_dim + g * group_size;
                let slice = &w[base..base + group_size];
                let mut amax = 1e-8_f32;
                for &v in slice {
                    amax = amax.max(v.abs());
                }
                let mut s = (amax / 4.0).max(1e-8);
                for _ in 0..5 {
                    let mut num = 0.0_f32;
                    let mut den = 0.0_f32;
                    for &v in slice {
                        let q = (v / s).round().clamp(-4.0, 4.0);
                        num += v * q;
                        den += q * q;
                    }
                    s = (num / den.max(1.0)).max(1e-8);
                }
                scales[r * ng + g] = s;
                for i in 0..group_size {
                    let q = (slice[i] / s).round().clamp(-4.0, 4.0) as i8;
                    let (a, b) = decompose_q_to_2plane(q);
                    t1[base + i] = a;
                    t2[base + i] = b;
                }
            }
        }
        Self::from_trit_planes(out_dim, in_dim, group_size, &t1, &t2, scales)
    }

    /// Pack both ternary planes into base-3 `SBD1` format (5 trits/byte = `3.20 bpw`).
    pub fn pack_sbd1_trits(&self) -> (Vec<u8>, Vec<u8>) {
        let row_bytes = self.in_dim / 4;
        let mut t1 = vec![0i8; self.out_dim * self.in_dim];
        let mut t2 = vec![0i8; self.out_dim * self.in_dim];
        for r in 0..self.out_dim {
            unpack_row_2bpw_strided32(
                &self.plane1_2bpw[r * row_bytes..(r + 1) * row_bytes],
                &mut t1[r * self.in_dim..(r + 1) * self.in_dim],
            );
            unpack_row_2bpw_strided32(
                &self.plane2_2bpw[r * row_bytes..(r + 1) * row_bytes],
                &mut t2[r * self.in_dim..(r + 1) * self.in_dim],
            );
        }
        (pack_trits_160bpw(&t1), pack_trits_160bpw(&t2))
    }

    pub fn unpack_sbd1_trits(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        sbd1_p1: &[u8],
        sbd1_p2: &[u8],
        group_scales: Vec<f32>,
    ) -> Result<Self> {
        let n = out_dim * in_dim;
        let t1 = unpack_trits_160bpw(sbd1_p1, n)?;
        let t2 = unpack_trits_160bpw(sbd1_p2, n)?;
        Self::from_trit_planes(out_dim, in_dim, group_size, &t1, &t2, group_scales)
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let row_bytes = self.in_dim / 4;
        let ng = self.in_dim / self.group_size;
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        let mut r1 = vec![0i8; self.in_dim];
        let mut r2 = vec![0i8; self.in_dim];
        for r in 0..self.out_dim {
            unpack_row_2bpw_strided32(
                &self.plane1_2bpw[r * row_bytes..(r + 1) * row_bytes],
                &mut r1,
            );
            unpack_row_2bpw_strided32(
                &self.plane2_2bpw[r * row_bytes..(r + 1) * row_bytes],
                &mut r2,
            );
            for c in 0..self.in_dim {
                let s = self.group_scales[r * ng + c / self.group_size];
                let q = 3 * i32::from(r1[c]) + i32::from(r2[c]);
                out[r * self.in_dim + c] = (q as f32) * s;
            }
        }
        out
    }
}

impl Core4PlaneBalanced {
    pub fn from_trit_planes(
        out_dim: usize,
        in_dim: usize,
        planes: [&[i8]; 4],
        row_step_scales: Vec<f32>,
    ) -> Result<Self> {
        if in_dim % 128 != 0 {
            bail!("in_dim ({in_dim}) must be a multiple of 128");
        }
        if row_step_scales.len() != out_dim {
            bail!("row_step_scales length mismatch");
        }
        let row_bytes = in_dim / 4;
        let mut packed: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0u8; out_dim * row_bytes]);
        for p in 0..4 {
            if planes[p].len() != out_dim * in_dim {
                bail!("plane {p} length mismatch");
            }
            for r in 0..out_dim {
                pack_row_2bpw_strided32(
                    &planes[p][r * in_dim..(r + 1) * in_dim],
                    &mut packed[p][r * row_bytes..(r + 1) * row_bytes],
                );
            }
        }
        Ok(Self {
            out_dim,
            in_dim,
            planes_2bpw: packed,
            row_step_scales,
        })
    }

    pub fn quantize_from_f32(w: &[f32], out_dim: usize, in_dim: usize) -> Result<Self> {
        if in_dim % 128 != 0 || w.len() != out_dim * in_dim {
            bail!("invalid 4-plane core dimensions");
        }
        let mut p1 = vec![0i8; out_dim * in_dim];
        let mut p2 = vec![0i8; out_dim * in_dim];
        let mut p3 = vec![0i8; out_dim * in_dim];
        let mut p4 = vec![0i8; out_dim * in_dim];
        let mut steps = vec![0.0f32; out_dim];

        for r in 0..out_dim {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut rmax = 1e-8_f32;
            for &v in row {
                rmax = rmax.max(v.abs());
            }
            let step = rmax / 40.0;
            steps[r] = step;
            let base = r * in_dim;
            for c in 0..in_dim {
                let q = (row[c] / step).round().clamp(-40.0, 40.0) as i8;
                let (t1, t2, t3, t4) = decompose_q_to_4plane(q);
                p1[base + c] = t1;
                p2[base + c] = t2;
                p3[base + c] = t3;
                p4[base + c] = t4;
            }
        }
        Self::from_trit_planes(out_dim, in_dim, [&p1, &p2, &p3, &p4], steps)
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let row_bytes = self.in_dim / 4;
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        let mut rp: [Vec<i8>; 4] = std::array::from_fn(|_| vec![0i8; self.in_dim]);
        for r in 0..self.out_dim {
            for (p, rp_buf) in rp.iter_mut().enumerate() {
                unpack_row_2bpw_strided32(
                    &self.planes_2bpw[p][r * row_bytes..(r + 1) * row_bytes],
                    rp_buf,
                );
            }
            let step = self.row_step_scales[r];
            for c in 0..self.in_dim {
                let q = 27 * i32::from(rp[0][c])
                    + 9 * i32::from(rp[1][c])
                    + 3 * i32::from(rp[2][c])
                    + i32::from(rp[3][c]);
                out[r * self.in_dim + c] = (q as f32) * step;
            }
        }
        out
    }
}

/// In-place blockwise Online `H_128` Walsh-Hadamard transform over any multiple of 128 floats.
pub fn fwht_128_blocks_cpu(x: &mut [f32]) {
    debug_assert_eq!(x.len() % 128, 0);
    for chunk in x.chunks_exact_mut(128) {
        let arr: &mut [f32; 128] = chunk.try_into().expect("128-element chunk");
        fwht_128_inplace(arr);
    }
}

/// Per-group `g=128` symmetric `i8` activation quantization (`[-127, +127]`).
pub fn quantize_act_i8_g128_cpu(x: &[f32], xq: &mut [i8], scales: &mut [f32]) {
    debug_assert_eq!(x.len() % 128, 0);
    debug_assert_eq!(xq.len(), x.len());
    debug_assert_eq!(scales.len(), x.len() / 128);
    for (b, ((xc, qc), sc)) in x
        .chunks_exact(128)
        .zip(xq.chunks_exact_mut(128))
        .zip(scales.iter_mut())
        .enumerate()
    {
        let _ = b;
        *sc = quantize_act_i8(xc, qc);
    }
}

#[inline]
fn dot_128_nomul_cpu(packed_32: &[u8], xq_128: &[i8], use_avx2: bool) -> i32 {
    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `use_avx2` verified AVX2 support; `packed_32` has 32 bytes and `xq_128` has 128 bytes.
        return unsafe { dot_row_avx2_nomul(packed_32.as_ptr(), xq_128.as_ptr(), 1) };
    }
    dot_row_scalar_nomul(packed_32, xq_128)
}

#[inline]
fn dot_sub32_scalar_nomul(packed_32: &[u8], xq_32: &[i8], shift: u8) -> i32 {
    let mut acc = 0i32;
    for lane in 0..32 {
        let c = (packed_32[lane] >> shift) & 0x03;
        if c == 2 {
            acc += i32::from(xq_32[lane]);
        } else if c == 0 {
            acc -= i32::from(xq_32[lane]);
        }
    }
    acc
}

/// Strictly zero-multiply CPU `2-Plane 3:1` GEMV (`g=128` or `g=32`), using AVX2 `vpsignb` +
/// shift-add `((d1 << 1) + d1) + d2`.
pub fn gemv_2plane_3to1_cpu(
    w: &MultiPlane2P3to1,
    xq: &[i8],
    act_scales_g128: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(xq.len(), w.in_dim);
    debug_assert_eq!(act_scales_g128.len(), w.in_dim / 128);
    debug_assert_eq!(out.len(), w.out_dim);
    let row_bytes = w.in_dim / 4;
    let blocks_128 = w.in_dim / 128;
    let ng = w.in_dim / w.group_size;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    out.par_iter_mut().enumerate().for_each(|(row, dst)| {
        let p1_row = &w.plane1_2bpw[row * row_bytes..(row + 1) * row_bytes];
        let p2_row = &w.plane2_2bpw[row * row_bytes..(row + 1) * row_bytes];
        let ws_row = &w.group_scales[row * ng..(row + 1) * ng];
        let mut acc = 0.0_f32;
        if w.group_size == 128 {
            for b in 0..blocks_128 {
                let p1_blk = &p1_row[b * 32..(b + 1) * 32];
                let p2_blk = &p2_row[b * 32..(b + 1) * 32];
                let x_blk = &xq[b * 128..(b + 1) * 128];
                let d1 = dot_128_nomul_cpu(p1_blk, x_blk, use_avx2);
                let d2 = dot_128_nomul_cpu(p2_blk, x_blk, use_avx2);
                // Zero-multiply 3*d1 + d2 = ((d1 << 1) + d1) + d2
                let q = ((d1 << 1) + d1) + d2;
                acc += (q as f32) * (ws_row[b] * act_scales_g128[b]);
            }
        } else {
            for b in 0..blocks_128 {
                let p1_blk = &p1_row[b * 32..(b + 1) * 32];
                let p2_blk = &p2_row[b * 32..(b + 1) * 32];
                let x_blk = &xq[b * 128..(b + 1) * 128];
                let a_s = act_scales_g128[b];
                for sub in 0..4usize {
                    let sh = (sub * 2) as u8;
                    let x_sub = &x_blk[sub * 32..(sub + 1) * 32];
                    let d1 = dot_sub32_scalar_nomul(p1_blk, x_sub, sh);
                    let d2 = dot_sub32_scalar_nomul(p2_blk, x_sub, sh);
                    let q = ((d1 << 1) + d1) + d2;
                    acc += (q as f32) * (ws_row[b * 4 + sub] * a_s);
                }
            }
        }
        *dst = acc;
    });
}

/// Strictly zero-multiply CPU `4-Plane Balanced Ternary Core` GEMV using AVX2 `vpsignb` +
/// 3-step Horner shift-add (`27*d1 + 9*d2 + 3*d3 + d4`).
pub fn gemv_4plane_core_cpu(w: &Core4PlaneBalanced, xq: &[i8], act_scale: f32, out: &mut [f32]) {
    debug_assert_eq!(xq.len(), w.in_dim);
    debug_assert_eq!(out.len(), w.out_dim);
    let row_bytes = w.in_dim / 4;
    let blocks_128 = w.in_dim / 128;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    out.par_iter_mut().enumerate().for_each(|(row, dst)| {
        let mut ds = [0i32; 4];
        for (p, d_slot) in ds.iter_mut().enumerate() {
            let p_row = &w.planes_2bpw[p][row * row_bytes..(row + 1) * row_bytes];
            *d_slot = if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `use_avx2` checked; `p_row` has `blocks_128 * 32` bytes and `xq` has `blocks_128 * 128` bytes.
                unsafe {
                    dot_row_avx2_nomul(p_row.as_ptr(), xq.as_ptr(), blocks_128)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = blocks_128;
                    dot_row_scalar_nomul(p_row, xq)
                }
            } else {
                dot_row_scalar_nomul(p_row, xq)
            };
        }
        // Zero-multiply 3-step Horner: (((d1*3 + d2)*3 + d3)*3 + d4)
        let mut q = ds[0];
        q = (q << 1) + q + ds[1];
        q = (q << 1) + q + ds[2];
        q = (q << 1) + q + ds[3];
        *dst = (q as f32) * (w.row_step_scales[row] * act_scale);
    });
}

/// Full rotated SwiGLU MLP forward pass on CPU (`H_128 -> Gate/Up 2P -> SiLU*Up -> H_128 -> Down 2P`).
pub fn swiglu_2plane_cpu(
    gate: &MultiPlane2P3to1,
    up: &MultiPlane2P3to1,
    down: &MultiPlane2P3to1,
    x: &[f32],
    apply_h128: bool,
) -> Vec<f32> {
    let mut x_buf = x.to_vec();
    if apply_h128 {
        fwht_128_blocks_cpu(&mut x_buf);
    }
    let mut xq = vec![0i8; gate.in_dim];
    let mut x_sc = vec![0.0f32; gate.in_dim / 128];
    quantize_act_i8_g128_cpu(&x_buf, &mut xq, &mut x_sc);

    let mut g_out = vec![0.0f32; gate.out_dim];
    let mut u_out = vec![0.0f32; up.out_dim];
    gemv_2plane_3to1_cpu(gate, &xq, &x_sc, &mut g_out);
    gemv_2plane_3to1_cpu(up, &xq, &x_sc, &mut u_out);

    let mut mid = vec![0.0f32; gate.out_dim];
    for i in 0..mid.len() {
        let g = g_out[i];
        mid[i] = (g / (1.0 + (-g).exp())) * u_out[i];
    }
    if apply_h128 {
        fwht_128_blocks_cpu(&mut mid);
    }
    let mut mq = vec![0i8; down.in_dim];
    let mut m_sc = vec![0.0f32; down.in_dim / 128];
    quantize_act_i8_g128_cpu(&mid, &mut mq, &mut m_sc);

    let mut y = vec![0.0f32; down.out_dim];
    gemv_2plane_3to1_cpu(down, &mq, &m_sc, &mut y);
    y
}

/// Embedded PTX 7.5 (`sm_75+` -> RTX 5070 Ti `sm_120`) Zero-Multiply Multi-Plane + Online `H_128` Suite.
pub const MULTIPLANE_PTX_SRC: &str = r#"
.version 7.5
.target sm_75
.address_size 64

// 1. Standalone Online Sylvester H_128 Fast Walsh-Hadamard Transform (128 threads/CTA)
//    Stages 1-5: pure warp register shfl.sync.bfly.b32 (0 shared mem, 0 barriers)
//    Stages 6-7: shared memory s_fwht[128] (2 barriers) + 1/sqrt(128) scaling.
.visible .entry fwht_128_f32_kernel(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_n_blocks
) {
    .shared .align 4 .f32 s_fwht[128];
    .reg .pred %p_oob, %p_lo;
    .reg .u32 %r_cta, %r_nb, %r_tid, %r_lane, %r_bit, %r_pid, %r_gidx;
    .reg .b32 %b_v, %b_sh;
    .reg .u64 %rd_x, %rd_out, %rd_off, %rd_addr, %rd_sbase, %rd_s;
    .reg .f32 %f_v, %f_p, %f_add, %f_sub;

    mov.u32 %r_cta, %ctaid.x;
    ld.param.u32 %r_nb, [p_n_blocks];
    setp.ge.u32 %p_oob, %r_cta, %r_nb;
    @%p_oob bra L_FWHT_DONE;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_out, [p_out];

    shl.b32 %r_gidx, %r_cta, 7;
    add.u32 %r_gidx, %r_gidx, %r_tid;
    mul.wide.u32 %rd_off, %r_gidx, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_addr];

    // Stage 1: stride 1
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 1;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stage 2: stride 2
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 2;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stage 3: stride 4
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 4;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stage 4: stride 8
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 8;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stage 5: stride 16
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 16;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stage 6: stride 32 via shared memory
    mov.u64 %rd_sbase, s_fwht;
    mul.wide.u32 %rd_s, %r_tid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_v;
    bar.sync 0;

    xor.b32 %r_pid, %r_tid, 32;
    mul.wide.u32 %rd_s, %r_pid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_p, [%rd_s];
    and.b32 %r_bit, %r_tid, 32;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;
    bar.sync 0;

    // Stage 7: stride 64 via shared memory
    mul.wide.u32 %rd_s, %r_tid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_v;
    bar.sync 0;

    xor.b32 %r_pid, %r_tid, 64;
    mul.wide.u32 %rd_s, %r_pid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_p, [%rd_s];
    and.b32 %r_bit, %r_tid, 64;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Scale by 1/sqrt(128) = 0.088388347648 (IEEE754 0x3DB504F3)
    mul.f32 %f_v, %f_v, 0f3DB504F3;
    add.u64 %rd_addr, %rd_out, %rd_off;
    st.global.f32 [%rd_addr], %f_v;
L_FWHT_DONE:
    ret;
}

// 2. Fused Online H_128 + Per-Group g=128 Symmetric INT8 Quantization (0 extra DRAM roundtrip!)
.visible .entry fwht_128_quant_i8_group_kernel(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_act_scales,
    .param .u32 p_n_blocks
) {
    .shared .align 4 .f32 s_fq[128];
    .shared .align 4 .f32 s_max[4];
    .reg .pred %p_oob, %p_lo, %p_lane0, %p_tid0;
    .reg .u32 %r_cta, %r_nb, %r_tid, %r_lane, %r_warp, %r_bit, %r_pid, %r_gidx, %r_qu;
    .reg .s32 %r_q;
    .reg .b32 %b_v, %b_sh;
    .reg .u64 %rd_x, %rd_xq, %rd_as, %rd_off, %rd_addr, %rd_sbase, %rd_mbase, %rd_s;
    .reg .f32 %f_v, %f_p, %f_add, %f_sub, %f_max, %f_tmp, %f_amax, %f_inva, %f_sc;

    mov.u32 %r_cta, %ctaid.x;
    ld.param.u32 %r_nb, [p_n_blocks];
    setp.ge.u32 %p_oob, %r_cta, %r_nb;
    @%p_oob bra L_FQ_DONE;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_xq, [p_xq];
    ld.param.u64 %rd_as, [p_act_scales];

    shl.b32 %r_gidx, %r_cta, 7;
    add.u32 %r_gidx, %r_gidx, %r_tid;
    mul.wide.u32 %rd_off, %r_gidx, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_addr];

    // Stages 1-5 (warp butterfly)
    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 1;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 2;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 4;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 8;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    mov.b32 %b_v, %f_v;
    shfl.sync.bfly.b32 %b_sh, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_p, %b_sh;
    and.b32 %r_bit, %r_lane, 16;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    // Stages 6-7 (shared memory)
    mov.u64 %rd_sbase, s_fq;
    mul.wide.u32 %rd_s, %r_tid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_v;
    bar.sync 0;

    xor.b32 %r_pid, %r_tid, 32;
    mul.wide.u32 %rd_s, %r_pid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_p, [%rd_s];
    and.b32 %r_bit, %r_tid, 32;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;
    bar.sync 0;

    mul.wide.u32 %rd_s, %r_tid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_v;
    bar.sync 0;

    xor.b32 %r_pid, %r_tid, 64;
    mul.wide.u32 %rd_s, %r_pid, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_p, [%rd_s];
    and.b32 %r_bit, %r_tid, 64;
    setp.eq.u32 %p_lo, %r_bit, 0;
    add.f32 %f_add, %f_v, %f_p;
    sub.f32 %f_sub, %f_p, %f_v;
    selp.f32 %f_v, %f_add, %f_sub, %p_lo;

    mul.f32 %f_v, %f_v, 0f3DB504F3;

    // Group amax reduction across 128 threads (4 warps)
    abs.f32 %f_max, %f_v;
    max.f32 %f_max, %f_max, 0f3727C5AC; // 1e-5
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;

    mov.u64 %rd_mbase, s_max;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_mbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_max;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_FQ_WAIT;
    ld.shared.f32 %f_amax, [%rd_mbase];
    ld.shared.f32 %f_tmp, [%rd_mbase + 4];
    max.f32 %f_amax, %f_amax, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_mbase + 8];
    max.f32 %f_amax, %f_amax, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_mbase + 12];
    max.f32 %f_amax, %f_amax, %f_tmp;
    st.shared.f32 [%rd_mbase], %f_amax;
    div.rn.f32 %f_sc, %f_amax, 0f42FE0000; // amax / 127.0
    mul.wide.u32 %rd_off, %r_cta, 4;
    add.u64 %rd_addr, %rd_as, %rd_off;
    st.global.f32 [%rd_addr], %f_sc;

L_FQ_WAIT:
    bar.sync 0;
    ld.shared.f32 %f_amax, [%rd_mbase];
    div.rn.f32 %f_inva, 0f42FE0000, %f_amax;
    mul.f32 %f_tmp, %f_v, %f_inva;
    cvt.rni.s32.f32 %r_q, %f_tmp;
    min.s32 %r_q, %r_q, 127;
    max.s32 %r_q, %r_q, -127;
    mov.b32 %r_qu, %r_q;
    cvt.u64.u32 %rd_off, %r_gidx;
    add.u64 %rd_addr, %rd_xq, %rd_off;
    st.global.u8 [%rd_addr], %r_qu;
L_FQ_DONE:
    ret;
}

// 3. Per-Group g=128 Symmetric INT8 Quantization (without Hadamard, for non-rotated paths)
.visible .entry quant_i8_group128_kernel(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_act_scales,
    .param .u32 p_n_blocks
) {
    .shared .align 4 .f32 s_gmax[4];
    .reg .pred %p_oob, %p_lane0, %p_tid0;
    .reg .u32 %r_cta, %r_nb, %r_tid, %r_lane, %r_warp, %r_gidx, %r_qu;
    .reg .s32 %r_q;
    .reg .b32 %b_v, %b_sh;
    .reg .u64 %rd_x, %rd_xq, %rd_as, %rd_off, %rd_addr, %rd_mbase, %rd_s;
    .reg .f32 %f_v, %f_max, %f_tmp, %f_amax, %f_inva, %f_sc;

    mov.u32 %r_cta, %ctaid.x;
    ld.param.u32 %r_nb, [p_n_blocks];
    setp.ge.u32 %p_oob, %r_cta, %r_nb;
    @%p_oob bra L_GQ_DONE;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_xq, [p_xq];
    ld.param.u64 %rd_as, [p_act_scales];

    shl.b32 %r_gidx, %r_cta, 7;
    add.u32 %r_gidx, %r_gidx, %r_tid;
    mul.wide.u32 %rd_off, %r_gidx, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_addr];

    abs.f32 %f_max, %f_v;
    max.f32 %f_max, %f_max, 0f3727C5AC;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;

    mov.u64 %rd_mbase, s_gmax;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_mbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_max;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_GQ_WAIT;
    ld.shared.f32 %f_amax, [%rd_mbase];
    ld.shared.f32 %f_tmp, [%rd_mbase + 4];
    max.f32 %f_amax, %f_amax, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_mbase + 8];
    max.f32 %f_amax, %f_amax, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_mbase + 12];
    max.f32 %f_amax, %f_amax, %f_tmp;
    st.shared.f32 [%rd_mbase], %f_amax;
    div.rn.f32 %f_sc, %f_amax, 0f42FE0000;
    mul.wide.u32 %rd_off, %r_cta, 4;
    add.u64 %rd_addr, %rd_as, %rd_off;
    st.global.f32 [%rd_addr], %f_sc;

L_GQ_WAIT:
    bar.sync 0;
    ld.shared.f32 %f_amax, [%rd_mbase];
    div.rn.f32 %f_inva, 0f42FE0000, %f_amax;
    mul.f32 %f_tmp, %f_v, %f_inva;
    cvt.rni.s32.f32 %r_q, %f_tmp;
    min.s32 %r_q, %r_q, 127;
    max.s32 %r_q, %r_q, -127;
    mov.b32 %r_qu, %r_q;
    cvt.u64.u32 %rd_off, %r_gidx;
    add.u64 %rd_addr, %rd_xq, %rd_off;
    st.global.u8 [%rd_addr], %r_qu;
L_GQ_DONE:
    ret;
}

// 4. Per-Token Symmetric INT8 Quantization (single CTA of 256 threads, for 4-Plane Core)
.visible .entry quant_i8_per_token_kernel(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_act_scale,
    .param .u32 p_n
) {
    .shared .align 4 .f32 s_tmax[8];
    .reg .pred %p_loop, %p_lane0, %p_tid0;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_n, %r_i, %r_k, %r_qu;
    .reg .s32 %r_q;
    .reg .b32 %b_v, %b_sh;
    .reg .u64 %rd_x, %rd_xq, %rd_as, %rd_off, %rd_addr, %rd_sbase, %rd_s;
    .reg .f32 %f_v, %f_abs, %f_max, %f_tmp, %f_amax, %f_inva, %f_sc;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_xq, [p_xq];
    ld.param.u64 %rd_as, [p_act_scale];
    ld.param.u32 %r_n, [p_n];

    mov.f32 %f_max, 0f3727C5AC;
    mov.u32 %r_i, %r_tid;
L_PT_MAX:
    setp.ge.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_PT_RED;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_addr];
    abs.f32 %f_abs, %f_v;
    max.f32 %f_max, %f_max, %f_abs;
    add.u32 %r_i, %r_i, 256;
    bra L_PT_MAX;

L_PT_RED:
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_sh, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;

    mov.u64 %rd_sbase, s_tmax;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_max;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_PT_WAIT;
    mov.f32 %f_amax, 0f3727C5AC;
    mov.u32 %r_k, 0;
L_PT_S:
    setp.ge.u32 %p_loop, %r_k, 8;
    @%p_loop bra L_PT_SE;
    mul.wide.u32 %rd_s, %r_k, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    max.f32 %f_amax, %f_amax, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_PT_S;
L_PT_SE:
    st.shared.f32 [%rd_sbase], %f_amax;
    div.rn.f32 %f_sc, %f_amax, 0f42FE0000;
    st.global.f32 [%rd_as], %f_sc;

L_PT_WAIT:
    bar.sync 0;
    ld.shared.f32 %f_amax, [%rd_sbase];
    div.rn.f32 %f_inva, 0f42FE0000, %f_amax;
    mov.u32 %r_i, %r_tid;
L_PT_Q:
    setp.ge.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_PT_DONE;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_addr];
    mul.f32 %f_tmp, %f_v, %f_inva;
    cvt.rni.s32.f32 %r_q, %f_tmp;
    min.s32 %r_q, %r_q, 127;
    max.s32 %r_q, %r_q, -127;
    mov.b32 %r_qu, %r_q;
    cvt.u64.u32 %rd_off, %r_i;
    add.u64 %rd_addr, %rd_xq, %rd_off;
    st.global.u8 [%rd_addr], %r_qu;
    add.u32 %r_i, %r_i, 256;
    bra L_PT_Q;
L_PT_DONE:
    ret;
}

// 5. Strict Zero-Multiply 2-Plane 3:1 GEMV (g=128) — ZERO mul/mad/fma in LOOP_2P128_B..LOOP_2P128_SCALE
.visible .entry gemv_2plane_3to1_g128_0mul(
    .param .u64 p_w1,
    .param .u64 p_w2,
    .param .u64 p_wscales,
    .param .u64 p_xq,
    .param .u64 p_ascales,
    .param .u64 p_out,
    .param .u32 p_out_dim,
    .param .u32 p_blocks_128
) {
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_warp, %r_lane, %r_wpb, %r_row, %r_od, %r_nblk, %r_b;
    .reg .u32 %r_row_bytes, %r_woff, %r_xoff, %r_b1, %r_b2, %r_c, %r_sh;
    .reg .s32 %r_d1, %r_d2, %r_xv, %r_tmp, %r_q;
    .reg .u64 %rd_w1, %rd_w2, %rd_ws, %rd_x, %rd_as, %rd_out, %rd_off, %rd_a1, %rd_a2, %rd_ax;
    .reg .f32 %f_acc, %f_q, %f_ws, %f_as, %f_sc;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.b32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_wpb, %r_ntid, 5;
    mad.lo.u32 %r_row, %r_ctaid, %r_wpb, %r_warp;

    ld.param.u32 %r_od, [p_out_dim];
    setp.ge.u32 %p_oob, %r_row, %r_od;
    @%p_oob bra L_2P128_DONE;

    ld.param.u64 %rd_w1, [p_w1];
    ld.param.u64 %rd_w2, [p_w2];
    ld.param.u64 %rd_ws, [p_wscales];
    ld.param.u64 %rd_x, [p_xq];
    ld.param.u64 %rd_as, [p_ascales];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_nblk, [p_blocks_128];

    shl.b32 %r_row_bytes, %r_nblk, 5;
    mul.wide.u32 %rd_off, %r_row, %r_row_bytes;
    add.u64 %rd_w1, %rd_w1, %rd_off;
    add.u64 %rd_w2, %rd_w2, %rd_off;

    mul.wide.u32 %rd_off, %r_row, %r_nblk;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_ws, %rd_ws, %rd_off;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_b, 0;
    setp.eq.u32 %p_lane0, %r_lane, 0;

LOOP_2P128_B:
    setp.ge.u32 %p_loop, %r_b, %r_nblk;
    @%p_loop bra L_2P128_STORE;

    shl.b32 %r_woff, %r_b, 5;
    add.u32 %r_woff, %r_woff, %r_lane;
    cvt.u64.u32 %rd_off, %r_woff;
    add.u64 %rd_a1, %rd_w1, %rd_off;
    add.u64 %rd_a2, %rd_w2, %rd_off;
    ld.global.u8 %r_b1, [%rd_a1];
    ld.global.u8 %r_b2, [%rd_a2];

    shl.b32 %r_xoff, %r_b, 7;
    add.u32 %r_xoff, %r_xoff, %r_lane;
    cvt.u64.u32 %rd_off, %r_xoff;
    add.u64 %rd_ax, %rd_x, %rd_off;

    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;

    // Sub-block 0 (x[0..32])
    ld.global.s8 %r_xv, [%rd_ax];
    and.b32 %r_c, %r_b1, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    and.b32 %r_c, %r_b2, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;

    // Sub-block 1 (x[32..64])
    ld.global.s8 %r_xv, [%rd_ax + 32];
    shr.b32 %r_sh, %r_b1, 2;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 2;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;

    // Sub-block 2 (x[64..96])
    ld.global.s8 %r_xv, [%rd_ax + 64];
    shr.b32 %r_sh, %r_b1, 4;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 4;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;

    // Sub-block 3 (x[96..128])
    ld.global.s8 %r_xv, [%rd_ax + 96];
    shr.b32 %r_sh, %r_b1, 6;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 6;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;

    // Warp reduce d1 and d2
    shfl.sync.down.b32 %r_tmp, %r_d1, 16, 31, 0xffffffff;
    add.s32 %r_d1, %r_d1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d1, 8, 31, 0xffffffff;
    add.s32 %r_d1, %r_d1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d1, 4, 31, 0xffffffff;
    add.s32 %r_d1, %r_d1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d1, 2, 31, 0xffffffff;
    add.s32 %r_d1, %r_d1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d1, 1, 31, 0xffffffff;
    add.s32 %r_d1, %r_d1, %r_tmp;

    shfl.sync.down.b32 %r_tmp, %r_d2, 16, 31, 0xffffffff;
    add.s32 %r_d2, %r_d2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d2, 8, 31, 0xffffffff;
    add.s32 %r_d2, %r_d2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d2, 4, 31, 0xffffffff;
    add.s32 %r_d2, %r_d2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d2, 2, 31, 0xffffffff;
    add.s32 %r_d2, %r_d2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_d2, 1, 31, 0xffffffff;
    add.s32 %r_d2, %r_d2, %r_tmp;

    // Zero-multiply 3:1 plane recombination: q = ((d1 << 1) + d1) + d2
    shl.b32 %r_q, %r_d1, 1;
    add.s32 %r_q, %r_q, %r_d1;
    add.s32 %r_q, %r_q, %r_d2;

LOOP_2P128_SCALE:
    @!%p_lane0 bra L_2P128_NEXT;
    cvt.u64.u32 %rd_off, %r_b;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_a1, %rd_ws, %rd_off;
    add.u64 %rd_a2, %rd_as, %rd_off;
    ld.global.f32 %f_ws, [%rd_a1];
    ld.global.f32 %f_as, [%rd_a2];
    mul.f32 %f_sc, %f_ws, %f_as;
    cvt.rn.f32.s32 %f_q, %r_q;
    fma.rn.f32 %f_acc, %f_q, %f_sc, %f_acc;

L_2P128_NEXT:
    add.u32 %r_b, %r_b, 1;
    bra LOOP_2P128_B;

L_2P128_STORE:
    @!%p_lane0 bra L_2P128_DONE;
    mul.wide.u32 %rd_off, %r_row, 4;
    add.u64 %rd_a1, %rd_out, %rd_off;
    st.global.f32 [%rd_a1], %f_acc;
L_2P128_DONE:
    ret;
}

// 6. Strict Zero-Multiply 2-Plane 3:1 GEMV (g=32, matching Qwen4-35B Run D)
//    ZERO mul/mad/fma in LOOP_2P32_B..LOOP_2P32_SCALE
.visible .entry gemv_2plane_3to1_g32_0mul(
    .param .u64 p_w1,
    .param .u64 p_w2,
    .param .u64 p_wscales,
    .param .u64 p_xq,
    .param .u64 p_ascales,
    .param .u64 p_out,
    .param .u32 p_out_dim,
    .param .u32 p_blocks_128
) {
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_warp, %r_lane, %r_wpb, %r_row, %r_od, %r_nblk, %r_b;
    .reg .u32 %r_row_bytes, %r_woff, %r_xoff, %r_b1, %r_b2, %r_c, %r_sh, %r_ng;
    .reg .s32 %r_d1, %r_d2, %r_xv, %r_tmp, %r_q0, %r_q1, %r_q2, %r_q3;
    .reg .u64 %rd_w1, %rd_w2, %rd_ws, %rd_x, %rd_as, %rd_out, %rd_off, %rd_a1, %rd_a2, %rd_ax;
    .reg .f32 %f_acc, %f_q, %f_ws, %f_as, %f_sub;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.b32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_wpb, %r_ntid, 5;
    mad.lo.u32 %r_row, %r_ctaid, %r_wpb, %r_warp;

    ld.param.u32 %r_od, [p_out_dim];
    setp.ge.u32 %p_oob, %r_row, %r_od;
    @%p_oob bra L_2P32_DONE;

    ld.param.u64 %rd_w1, [p_w1];
    ld.param.u64 %rd_w2, [p_w2];
    ld.param.u64 %rd_ws, [p_wscales];
    ld.param.u64 %rd_x, [p_xq];
    ld.param.u64 %rd_as, [p_ascales];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_nblk, [p_blocks_128];

    shl.b32 %r_row_bytes, %r_nblk, 5;
    mul.wide.u32 %rd_off, %r_row, %r_row_bytes;
    add.u64 %rd_w1, %rd_w1, %rd_off;
    add.u64 %rd_w2, %rd_w2, %rd_off;

    shl.b32 %r_ng, %r_nblk, 2;
    mul.wide.u32 %rd_off, %r_row, %r_ng;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_ws, %rd_ws, %rd_off;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_b, 0;
    setp.eq.u32 %p_lane0, %r_lane, 0;

LOOP_2P32_B:
    setp.ge.u32 %p_loop, %r_b, %r_nblk;
    @%p_loop bra L_2P32_STORE;

    shl.b32 %r_woff, %r_b, 5;
    add.u32 %r_woff, %r_woff, %r_lane;
    cvt.u64.u32 %rd_off, %r_woff;
    add.u64 %rd_a1, %rd_w1, %rd_off;
    add.u64 %rd_a2, %rd_w2, %rd_off;
    ld.global.u8 %r_b1, [%rd_a1];
    ld.global.u8 %r_b2, [%rd_a2];

    shl.b32 %r_xoff, %r_b, 7;
    add.u32 %r_xoff, %r_xoff, %r_lane;
    cvt.u64.u32 %rd_off, %r_xoff;
    add.u64 %rd_ax, %rd_x, %rd_off;

    // Sub-group 0 (x[0..32])
    ld.global.s8 %r_xv, [%rd_ax];
    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;
    and.b32 %r_c, %r_b1, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    and.b32 %r_c, %r_b2, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shl.b32 %r_q0, %r_d1, 1;
    add.s32 %r_q0, %r_q0, %r_d1;
    add.s32 %r_q0, %r_q0, %r_d2;
    shfl.sync.down.b32 %r_tmp, %r_q0, 16, 31, 0xffffffff;
    add.s32 %r_q0, %r_q0, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q0, 8, 31, 0xffffffff;
    add.s32 %r_q0, %r_q0, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q0, 4, 31, 0xffffffff;
    add.s32 %r_q0, %r_q0, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q0, 2, 31, 0xffffffff;
    add.s32 %r_q0, %r_q0, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q0, 1, 31, 0xffffffff;
    add.s32 %r_q0, %r_q0, %r_tmp;

    // Sub-group 1 (x[32..64])
    ld.global.s8 %r_xv, [%rd_ax + 32];
    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;
    shr.b32 %r_sh, %r_b1, 2;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 2;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shl.b32 %r_q1, %r_d1, 1;
    add.s32 %r_q1, %r_q1, %r_d1;
    add.s32 %r_q1, %r_q1, %r_d2;
    shfl.sync.down.b32 %r_tmp, %r_q1, 16, 31, 0xffffffff;
    add.s32 %r_q1, %r_q1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q1, 8, 31, 0xffffffff;
    add.s32 %r_q1, %r_q1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q1, 4, 31, 0xffffffff;
    add.s32 %r_q1, %r_q1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q1, 2, 31, 0xffffffff;
    add.s32 %r_q1, %r_q1, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q1, 1, 31, 0xffffffff;
    add.s32 %r_q1, %r_q1, %r_tmp;

    // Sub-group 2 (x[64..96])
    ld.global.s8 %r_xv, [%rd_ax + 64];
    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;
    shr.b32 %r_sh, %r_b1, 4;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 4;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shl.b32 %r_q2, %r_d1, 1;
    add.s32 %r_q2, %r_q2, %r_d1;
    add.s32 %r_q2, %r_q2, %r_d2;
    shfl.sync.down.b32 %r_tmp, %r_q2, 16, 31, 0xffffffff;
    add.s32 %r_q2, %r_q2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q2, 8, 31, 0xffffffff;
    add.s32 %r_q2, %r_q2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q2, 4, 31, 0xffffffff;
    add.s32 %r_q2, %r_q2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q2, 2, 31, 0xffffffff;
    add.s32 %r_q2, %r_q2, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q2, 1, 31, 0xffffffff;
    add.s32 %r_q2, %r_q2, %r_tmp;

    // Sub-group 3 (x[96..128])
    ld.global.s8 %r_xv, [%rd_ax + 96];
    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;
    shr.b32 %r_sh, %r_b1, 6;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d1, %r_d1, %r_xv;
    @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 6;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_d2, %r_d2, %r_xv;
    @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shl.b32 %r_q3, %r_d1, 1;
    add.s32 %r_q3, %r_q3, %r_d1;
    add.s32 %r_q3, %r_q3, %r_d2;
    shfl.sync.down.b32 %r_tmp, %r_q3, 16, 31, 0xffffffff;
    add.s32 %r_q3, %r_q3, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q3, 8, 31, 0xffffffff;
    add.s32 %r_q3, %r_q3, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q3, 4, 31, 0xffffffff;
    add.s32 %r_q3, %r_q3, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q3, 2, 31, 0xffffffff;
    add.s32 %r_q3, %r_q3, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q3, 1, 31, 0xffffffff;
    add.s32 %r_q3, %r_q3, %r_tmp;

LOOP_2P32_SCALE:
    @!%p_lane0 bra L_2P32_NEXT;
    cvt.u64.u32 %rd_off, %r_b;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_a2, %rd_as, %rd_off;
    ld.global.f32 %f_as, [%rd_a2];
    shl.b64 %rd_off, %rd_off, 2; // b * 16 bytes (4 f32 scales)
    add.u64 %rd_a1, %rd_ws, %rd_off;

    mov.f32 %f_sub, 0f00000000;
    ld.global.f32 %f_ws, [%rd_a1];
    cvt.rn.f32.s32 %f_q, %r_q0;
    fma.rn.f32 %f_sub, %f_q, %f_ws, %f_sub;
    ld.global.f32 %f_ws, [%rd_a1 + 4];
    cvt.rn.f32.s32 %f_q, %r_q1;
    fma.rn.f32 %f_sub, %f_q, %f_ws, %f_sub;
    ld.global.f32 %f_ws, [%rd_a1 + 8];
    cvt.rn.f32.s32 %f_q, %r_q2;
    fma.rn.f32 %f_sub, %f_q, %f_ws, %f_sub;
    ld.global.f32 %f_ws, [%rd_a1 + 12];
    cvt.rn.f32.s32 %f_q, %r_q3;
    fma.rn.f32 %f_sub, %f_q, %f_ws, %f_sub;

    fma.rn.f32 %f_acc, %f_sub, %f_as, %f_acc;

L_2P32_NEXT:
    add.u32 %r_b, %r_b, 1;
    bra LOOP_2P32_B;

L_2P32_STORE:
    @!%p_lane0 bra L_2P32_DONE;
    mul.wide.u32 %rd_off, %r_row, 4;
    add.u64 %rd_a1, %rd_out, %rd_off;
    st.global.f32 [%rd_a1], %f_acc;
L_2P32_DONE:
    ret;
}

// 7. Strict Zero-Multiply 4-Plane Balanced Ternary Core GEMV
//    ZERO mul/mad/fma in LOOP_4P_B..L_4P_FINAL_SCALE (3-step Horner shift-add!)
.visible .entry gemv_4plane_core_0mul(
    .param .u64 p_w1,
    .param .u64 p_w2,
    .param .u64 p_w3,
    .param .u64 p_w4,
    .param .u64 p_row_steps,
    .param .u64 p_xq,
    .param .u64 p_ascale_ptr,
    .param .u64 p_out,
    .param .u32 p_out_dim,
    .param .u32 p_blocks_128
) {
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_warp, %r_lane, %r_wpb, %r_row, %r_od, %r_nblk, %r_b;
    .reg .u32 %r_row_bytes, %r_woff, %r_xoff, %r_b1, %r_b2, %r_b3, %r_b4, %r_c, %r_sh;
    .reg .s32 %r_d1, %r_d2, %r_d3, %r_d4, %r_xv, %r_tmp, %r_q;
    .reg .u64 %rd_w1, %rd_w2, %rd_w3, %rd_w4, %rd_rs, %rd_x, %rd_as, %rd_out, %rd_off, %rd_a, %rd_ax;
    .reg .f32 %f_q, %f_step, %f_as, %f_sc, %f_out;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.b32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_wpb, %r_ntid, 5;
    mad.lo.u32 %r_row, %r_ctaid, %r_wpb, %r_warp;

    ld.param.u32 %r_od, [p_out_dim];
    setp.ge.u32 %p_oob, %r_row, %r_od;
    @%p_oob bra L_4P_DONE;

    ld.param.u64 %rd_w1, [p_w1];
    ld.param.u64 %rd_w2, [p_w2];
    ld.param.u64 %rd_w3, [p_w3];
    ld.param.u64 %rd_w4, [p_w4];
    ld.param.u64 %rd_rs, [p_row_steps];
    ld.param.u64 %rd_x, [p_xq];
    ld.param.u64 %rd_as, [p_ascale_ptr];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_nblk, [p_blocks_128];

    shl.b32 %r_row_bytes, %r_nblk, 5;
    mul.wide.u32 %rd_off, %r_row, %r_row_bytes;
    add.u64 %rd_w1, %rd_w1, %rd_off;
    add.u64 %rd_w2, %rd_w2, %rd_off;
    add.u64 %rd_w3, %rd_w3, %rd_off;
    add.u64 %rd_w4, %rd_w4, %rd_off;

    mov.s32 %r_d1, 0;
    mov.s32 %r_d2, 0;
    mov.s32 %r_d3, 0;
    mov.s32 %r_d4, 0;
    mov.u32 %r_b, 0;

LOOP_4P_B:
    setp.ge.u32 %p_loop, %r_b, %r_nblk;
    @%p_loop bra L_4P_REDUCE;

    shl.b32 %r_woff, %r_b, 5;
    add.u32 %r_woff, %r_woff, %r_lane;
    cvt.u64.u32 %rd_off, %r_woff;
    add.u64 %rd_a, %rd_w1, %rd_off; ld.global.u8 %r_b1, [%rd_a];
    add.u64 %rd_a, %rd_w2, %rd_off; ld.global.u8 %r_b2, [%rd_a];
    add.u64 %rd_a, %rd_w3, %rd_off; ld.global.u8 %r_b3, [%rd_a];
    add.u64 %rd_a, %rd_w4, %rd_off; ld.global.u8 %r_b4, [%rd_a];

    shl.b32 %r_xoff, %r_b, 7;
    add.u32 %r_xoff, %r_xoff, %r_lane;
    cvt.u64.u32 %rd_off, %r_xoff;
    add.u64 %rd_ax, %rd_x, %rd_off;

    // Sub 0 (x[0..32]) — loaded ONCE, reused across all 4 planes!
    ld.global.s8 %r_xv, [%rd_ax];
    and.b32 %r_c, %r_b1, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d1, %r_d1, %r_xv; @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    and.b32 %r_c, %r_b2, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d2, %r_d2, %r_xv; @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    and.b32 %r_c, %r_b3, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d3, %r_d3, %r_xv; @%p_neg sub.s32 %r_d3, %r_d3, %r_xv;
    and.b32 %r_c, %r_b4, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d4, %r_d4, %r_xv; @%p_neg sub.s32 %r_d4, %r_d4, %r_xv;

    // Sub 1 (x[32..64])
    ld.global.s8 %r_xv, [%rd_ax + 32];
    shr.b32 %r_sh, %r_b1, 2; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d1, %r_d1, %r_xv; @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 2; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d2, %r_d2, %r_xv; @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shr.b32 %r_sh, %r_b3, 2; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d3, %r_d3, %r_xv; @%p_neg sub.s32 %r_d3, %r_d3, %r_xv;
    shr.b32 %r_sh, %r_b4, 2; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d4, %r_d4, %r_xv; @%p_neg sub.s32 %r_d4, %r_d4, %r_xv;

    // Sub 2 (x[64..96])
    ld.global.s8 %r_xv, [%rd_ax + 64];
    shr.b32 %r_sh, %r_b1, 4; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d1, %r_d1, %r_xv; @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 4; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d2, %r_d2, %r_xv; @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shr.b32 %r_sh, %r_b3, 4; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d3, %r_d3, %r_xv; @%p_neg sub.s32 %r_d3, %r_d3, %r_xv;
    shr.b32 %r_sh, %r_b4, 4; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d4, %r_d4, %r_xv; @%p_neg sub.s32 %r_d4, %r_d4, %r_xv;

    // Sub 3 (x[96..128])
    ld.global.s8 %r_xv, [%rd_ax + 96];
    shr.b32 %r_sh, %r_b1, 6; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d1, %r_d1, %r_xv; @%p_neg sub.s32 %r_d1, %r_d1, %r_xv;
    shr.b32 %r_sh, %r_b2, 6; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d2, %r_d2, %r_xv; @%p_neg sub.s32 %r_d2, %r_d2, %r_xv;
    shr.b32 %r_sh, %r_b3, 6; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d3, %r_d3, %r_xv; @%p_neg sub.s32 %r_d3, %r_d3, %r_xv;
    shr.b32 %r_sh, %r_b4, 6; and.b32 %r_c, %r_sh, 3; setp.eq.u32 %p_pos, %r_c, 2; setp.eq.u32 %p_neg, %r_c, 0; @%p_pos add.s32 %r_d4, %r_d4, %r_xv; @%p_neg sub.s32 %r_d4, %r_d4, %r_xv;

    add.u32 %r_b, %r_b, 1;
    bra LOOP_4P_B;

L_4P_REDUCE:
    // Zero-multiply 3-step Horner recombination per lane BEFORE warp reduction (4x fewer shfl!)
    shl.b32 %r_q, %r_d1, 1;
    add.s32 %r_q, %r_q, %r_d1;
    add.s32 %r_q, %r_q, %r_d2;
    shl.b32 %r_tmp, %r_q, 1;
    add.s32 %r_q, %r_tmp, %r_q;
    add.s32 %r_q, %r_q, %r_d3;
    shl.b32 %r_tmp, %r_q, 1;
    add.s32 %r_q, %r_tmp, %r_q;
    add.s32 %r_q, %r_q, %r_d4;

    shfl.sync.down.b32 %r_tmp, %r_q, 16, 31, 0xffffffff;
    add.s32 %r_q, %r_q, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q, 8, 31, 0xffffffff;
    add.s32 %r_q, %r_q, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q, 4, 31, 0xffffffff;
    add.s32 %r_q, %r_q, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q, 2, 31, 0xffffffff;
    add.s32 %r_q, %r_q, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_q, 1, 31, 0xffffffff;
    add.s32 %r_q, %r_q, %r_tmp;

L_4P_FINAL_SCALE:
    setp.ne.u32 %p_oob, %r_lane, 0;
    @%p_oob bra L_4P_DONE;
    mul.wide.u32 %rd_off, %r_row, 4;
    add.u64 %rd_a, %rd_rs, %rd_off;
    ld.global.f32 %f_step, [%rd_a];
    ld.global.f32 %f_as, [%rd_as];
    mul.f32 %f_sc, %f_step, %f_as;
    cvt.rn.f32.s32 %f_q, %r_q;
    mul.f32 %f_out, %f_q, %f_sc;
    add.u64 %rd_a, %rd_out, %rd_off;
    st.global.f32 [%rd_a], %f_out;
L_4P_DONE:
    ret;
}

// 8. SwiGLU activation: mid[i] = silu(gate[i]) * up[i]
.visible .entry silu_mul_f32_kernel(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_mid,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_g, %rd_u, %rd_m, %rd_off, %rd_a;
    .reg .f32 %f_g, %f_u, %f_neg, %f_e, %f_sig, %f_out;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_SM_DONE;

    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u64 %rd_m, [p_mid];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_a, %rd_g, %rd_off; ld.global.f32 %f_g, [%rd_a];
    add.u64 %rd_a, %rd_u, %rd_off; ld.global.f32 %f_u, [%rd_a];

    // exp(-g) = 2^(-g * log2(e)), log2(e) = 1.4426950408889634 (0x3FB8AA3B)
    neg.f32 %f_neg, %f_g;
    mul.f32 %f_neg, %f_neg, 0f3FB8AA3B;
    ex2.approx.f32 %f_e, %f_neg;
    add.f32 %f_e, %f_e, 0f3F800000;
    rcp.rn.f32 %f_sig, %f_e;
    mul.f32 %f_out, %f_g, %f_sig;
    mul.f32 %f_out, %f_out, %f_u;

    add.u64 %rd_a, %rd_m, %rd_off;
    st.global.f32 [%rd_a], %f_out;
L_SM_DONE:
    ret;
}
"#;

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
mod gpu {
    use super::*;
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};
    use std::time::Instant;

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuDevicePtr = u64;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuStream = *mut c_void;

    const CUDA_SUCCESS: CuResult = 0;
    const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
    const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

    struct CudaApi {
        _lib: *mut c_void,
        cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
        cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
        cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
        cu_ctx_create_v2: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
        cu_ctx_destroy_v2: unsafe extern "C" fn(CuContext) -> CuResult,
        cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
        cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
        cu_module_load_data_ex: unsafe extern "C" fn(
            *mut CuModule,
            *const c_void,
            c_uint,
            *mut c_int,
            *mut *mut c_void,
        ) -> CuResult,
        cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
        cu_module_get_function:
            unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
        cu_mem_alloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
        cu_mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
        cu_memcpy_htod_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
        cu_memcpy_dtoh_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
        cu_launch_kernel: unsafe extern "C" fn(
            CuFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            CuStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult,
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name)?;
        let ptr = libc::dlsym(lib, cname.as_ptr());
        if ptr.is_null() {
            bail!("libcuda.so.1 missing symbol `{name}`");
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    fn check(rc: CuResult, ctx: &str) -> Result<()> {
        if rc != CUDA_SUCCESS {
            bail!("CUDA driver error {rc} in {ctx}");
        }
        Ok(())
    }

    pub struct CudaMultiPlaneEngine {
        api: CudaApi,
        ctx: CuContext,
        module: CuModule,
        pub device_name: String,
        fn_fwht: CuFunction,
        fn_fwht_q8: CuFunction,
        fn_q8_g128: CuFunction,
        fn_q8_tok: CuFunction,
        fn_gemv_2p_g128: CuFunction,
        fn_gemv_2p_g32: CuFunction,
        fn_gemv_4p_core: CuFunction,
        fn_silu_mul: CuFunction,
    }

    impl CudaMultiPlaneEngine {
        pub fn try_new() -> Result<Option<Self>> {
            let lib_name = CString::new("libcuda.so.1")?;
            let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
            if lib.is_null() {
                return Ok(None);
            }
            let api = unsafe {
                CudaApi {
                    _lib: lib,
                    cu_init: sym(lib, "cuInit")?,
                    cu_device_get: sym(lib, "cuDeviceGet")?,
                    cu_device_get_name: sym(lib, "cuDeviceGetName")?,
                    cu_ctx_create_v2: sym(lib, "cuCtxCreate_v2")?,
                    cu_ctx_destroy_v2: sym(lib, "cuCtxDestroy_v2")?,
                    cu_ctx_set_current: sym(lib, "cuCtxSetCurrent")?,
                    cu_ctx_synchronize: sym(lib, "cuCtxSynchronize")?,
                    cu_module_load_data_ex: sym(lib, "cuModuleLoadDataEx")?,
                    cu_module_unload: sym(lib, "cuModuleUnload")?,
                    cu_module_get_function: sym(lib, "cuModuleGetFunction")?,
                    cu_mem_alloc_v2: sym(lib, "cuMemAlloc_v2")?,
                    cu_mem_free_v2: sym(lib, "cuMemFree_v2")?,
                    cu_memcpy_htod_v2: sym(lib, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_dtoh_v2: sym(lib, "cuMemcpyDtoH_v2")?,
                    cu_launch_kernel: sym(lib, "cuLaunchKernel")?,
                }
            };
            if unsafe { (api.cu_init)(0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut dev: CuDevice = 0;
            if unsafe { (api.cu_device_get)(&mut dev, 0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut name_buf = [0u8; 128];
            check(
                unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev) },
                "cuDeviceGetName",
            )?;
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).to_string();

            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                unsafe { (api.cu_ctx_create_v2)(&mut ctx, 0, dev) },
                "cuCtxCreate_v2",
            )?;

            let ptx_c = CString::new(MULTIPLANE_PTX_SRC)?;
            let mut err_buf = vec![0u8; 8192];
            let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
            let mut opt_vals: [*mut c_void; 2] = [
                err_buf.as_mut_ptr() as *mut c_void,
                err_buf.len() as usize as *mut c_void,
            ];
            let mut module: CuModule = std::ptr::null_mut();
            let rc = unsafe {
                (api.cu_module_load_data_ex)(
                    &mut module,
                    ptx_c.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    opt_vals.as_mut_ptr(),
                )
            };
            if rc != CUDA_SUCCESS {
                let nul_e = err_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(err_buf.len());
                let log = String::from_utf8_lossy(&err_buf[..nul_e]);
                unsafe {
                    let _ = (api.cu_ctx_destroy_v2)(ctx);
                }
                bail!("MULTIPLANE_PTX_SRC JIT failed (rc={rc}): {log}");
            }

            let get_fn = |name: &str| -> Result<CuFunction> {
                let cn = CString::new(name)?;
                let mut f: CuFunction = std::ptr::null_mut();
                check(
                    unsafe { (api.cu_module_get_function)(&mut f, module, cn.as_ptr()) },
                    name,
                )?;
                Ok(f)
            };

            Ok(Some(Self {
                fn_fwht: get_fn("fwht_128_f32_kernel")?,
                fn_fwht_q8: get_fn("fwht_128_quant_i8_group_kernel")?,
                fn_q8_g128: get_fn("quant_i8_group128_kernel")?,
                fn_q8_tok: get_fn("quant_i8_per_token_kernel")?,
                fn_gemv_2p_g128: get_fn("gemv_2plane_3to1_g128_0mul")?,
                fn_gemv_2p_g32: get_fn("gemv_2plane_3to1_g32_0mul")?,
                fn_gemv_4p_core: get_fn("gemv_4plane_core_0mul")?,
                fn_silu_mul: get_fn("silu_mul_f32_kernel")?,
                api,
                ctx,
                module,
                device_name,
            }))
        }

        fn alloc(&self, bytes: usize) -> Result<CuDevicePtr> {
            let mut ptr: CuDevicePtr = 0;
            check(
                unsafe { (self.api.cu_mem_alloc_v2)(&mut ptr, bytes.max(4)) },
                "cuMemAlloc",
            )?;
            Ok(ptr)
        }

        fn upload_slice<T>(&self, data: &[T]) -> Result<CuDevicePtr> {
            let bytes = std::mem::size_of_val(data);
            let ptr = self.alloc(bytes)?;
            if bytes > 0 {
                check(
                    unsafe {
                        (self.api.cu_memcpy_htod_v2)(ptr, data.as_ptr() as *const c_void, bytes)
                    },
                    "cuMemcpyHtoD",
                )?;
            }
            Ok(ptr)
        }

        fn download_vec<T: Clone + Default>(&self, ptr: CuDevicePtr, len: usize) -> Result<Vec<T>> {
            let mut out = vec![T::default(); len];
            let bytes = std::mem::size_of_val(out.as_slice());
            if bytes > 0 {
                check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_v2)(out.as_mut_ptr() as *mut c_void, ptr, bytes)
                    },
                    "cuMemcpyDtoH",
                )?;
            }
            Ok(out)
        }

        fn free(&self, ptr: CuDevicePtr) {
            if ptr != 0 {
                unsafe {
                    let _ = (self.api.cu_mem_free_v2)(ptr);
                }
            }
        }

        fn sync(&self) -> Result<()> {
            check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize",
            )
        }

        pub fn fwht_128_gpu(&self, x: &[f32]) -> Result<Vec<f32>> {
            if x.len() % 128 != 0 {
                bail!("fwht_128_gpu len must be multiple of 128");
            }
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let nb = (x.len() / 128) as u32;
            let d_x = self.upload_slice(x)?;
            let d_out = self.alloc(x.len() * 4)?;
            let mut p_x = d_x;
            let mut p_out = d_out;
            let mut p_nb = nb;
            let mut params: [*mut c_void; 3] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_nb as *mut _ as *mut c_void,
            ];
            let res = (|| {
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_fwht,
                            nb,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "fwht_128_f32_kernel",
                )?;
                self.sync()?;
                self.download_vec::<f32>(d_out, x.len())
            })();
            self.free(d_x);
            self.free(d_out);
            res
        }

        pub fn gemv_2plane_gpu(
            &self,
            w: &MultiPlane2P3to1,
            x: &[f32],
            apply_h128: bool,
        ) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let nb = (w.in_dim / 128) as u32;
            let od = w.out_dim as u32;
            let d_w1 = self.upload_slice(&w.plane1_2bpw)?;
            let d_w2 = self.upload_slice(&w.plane2_2bpw)?;
            let d_ws = self.upload_slice(&w.group_scales)?;
            let d_x = self.upload_slice(x)?;
            let d_xq = self.alloc(w.in_dim)?;
            let d_as = self.alloc((nb as usize) * 4)?;
            let d_out = self.alloc(w.out_dim * 4)?;

            let res = (|| {
                let mut px = d_x;
                let mut pxq = d_xq;
                let mut pas = d_as;
                let mut pnb = nb;
                let mut qparams: [*mut c_void; 4] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pxq as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pnb as *mut _ as *mut c_void,
                ];
                let qfn = if apply_h128 {
                    self.fn_fwht_q8
                } else {
                    self.fn_q8_g128
                };
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            qfn,
                            nb,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            qparams.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "quant_act_g128",
                )?;

                let mut pw1 = d_w1;
                let mut pw2 = d_w2;
                let mut pws = d_ws;
                let mut pxq2 = d_xq;
                let mut pas2 = d_as;
                let mut pout = d_out;
                let mut pod = od;
                let mut pnb2 = nb;
                let mut gparams: [*mut c_void; 8] = [
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut pxq2 as *mut _ as *mut c_void,
                    &mut pas2 as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut pod as *mut _ as *mut c_void,
                    &mut pnb2 as *mut _ as *mut c_void,
                ];
                let gfn = if w.group_size == 128 {
                    self.fn_gemv_2p_g128
                } else {
                    self.fn_gemv_2p_g32
                };
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            gfn,
                            od.div_ceil(8),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            gparams.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "gemv_2plane_3to1_0mul",
                )?;
                self.sync()?;
                self.download_vec::<f32>(d_out, w.out_dim)
            })();

            for p in [d_w1, d_w2, d_ws, d_x, d_xq, d_as, d_out] {
                self.free(p);
            }
            res
        }

        pub fn gemv_4plane_core_gpu(&self, w: &Core4PlaneBalanced, x: &[f32]) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let nb = (w.in_dim / 128) as u32;
            let od = w.out_dim as u32;
            let n_in = w.in_dim as u32;
            let d_w1 = self.upload_slice(&w.planes_2bpw[0])?;
            let d_w2 = self.upload_slice(&w.planes_2bpw[1])?;
            let d_w3 = self.upload_slice(&w.planes_2bpw[2])?;
            let d_w4 = self.upload_slice(&w.planes_2bpw[3])?;
            let d_rs = self.upload_slice(&w.row_step_scales)?;
            let d_x = self.upload_slice(x)?;
            let d_xq = self.alloc(w.in_dim)?;
            let d_as = self.alloc(4)?;
            let d_out = self.alloc(w.out_dim * 4)?;

            let res = (|| {
                let mut px = d_x;
                let mut pxq = d_xq;
                let mut pas = d_as;
                let mut pn = n_in;
                let mut qparams: [*mut c_void; 4] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pxq as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_q8_tok,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            qparams.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "quant_i8_per_token_kernel",
                )?;

                let mut pw1 = d_w1;
                let mut pw2 = d_w2;
                let mut pw3 = d_w3;
                let mut pw4 = d_w4;
                let mut prs = d_rs;
                let mut pxq2 = d_xq;
                let mut pas2 = d_as;
                let mut pout = d_out;
                let mut pod = od;
                let mut pnb = nb;
                let mut gparams: [*mut c_void; 10] = [
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void,
                    &mut pw3 as *mut _ as *mut c_void,
                    &mut pw4 as *mut _ as *mut c_void,
                    &mut prs as *mut _ as *mut c_void,
                    &mut pxq2 as *mut _ as *mut c_void,
                    &mut pas2 as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut pod as *mut _ as *mut c_void,
                    &mut pnb as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_gemv_4p_core,
                            od.div_ceil(8),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            gparams.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "gemv_4plane_core_0mul",
                )?;
                self.sync()?;
                self.download_vec::<f32>(d_out, w.out_dim)
            })();

            for p in [d_w1, d_w2, d_w3, d_w4, d_rs, d_x, d_xq, d_as, d_out] {
                self.free(p);
            }
            res
        }

        /// Full rotated SwiGLU MLP forward pass on GPU (zero host round-trips between Gate/Up/SiLU/Down!).
        pub fn swiglu_2plane_gpu(
            &self,
            gate: &MultiPlane2P3to1,
            up: &MultiPlane2P3to1,
            down: &MultiPlane2P3to1,
            x: &[f32],
            apply_h128: bool,
        ) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let nb_in = (gate.in_dim / 128) as u32;
            let nb_mid = (down.in_dim / 128) as u32;
            let ff = gate.out_dim as u32;
            let d = down.out_dim as u32;

            let d_gw1 = self.upload_slice(&gate.plane1_2bpw)?;
            let d_gw2 = self.upload_slice(&gate.plane2_2bpw)?;
            let d_gws = self.upload_slice(&gate.group_scales)?;
            let d_uw1 = self.upload_slice(&up.plane1_2bpw)?;
            let d_uw2 = self.upload_slice(&up.plane2_2bpw)?;
            let d_uws = self.upload_slice(&up.group_scales)?;
            let d_dw1 = self.upload_slice(&down.plane1_2bpw)?;
            let d_dw2 = self.upload_slice(&down.plane2_2bpw)?;
            let d_dws = self.upload_slice(&down.group_scales)?;

            let d_x = self.upload_slice(x)?;
            let d_xq = self.alloc(gate.in_dim)?;
            let d_xas = self.alloc((nb_in as usize) * 4)?;
            let d_gout = self.alloc(gate.out_dim * 4)?;
            let d_uout = self.alloc(up.out_dim * 4)?;
            let d_mid = self.alloc(gate.out_dim * 4)?;
            let d_mq = self.alloc(down.in_dim)?;
            let d_mas = self.alloc((nb_mid as usize) * 4)?;
            let d_y = self.alloc(down.out_dim * 4)?;

            let qfn = if apply_h128 {
                self.fn_fwht_q8
            } else {
                self.fn_q8_g128
            };
            let gfn_gu = if gate.group_size == 128 {
                self.fn_gemv_2p_g128
            } else {
                self.fn_gemv_2p_g32
            };
            let gfn_d = if down.group_size == 128 {
                self.fn_gemv_2p_g128
            } else {
                self.fn_gemv_2p_g32
            };

            let res = (|| {
                // 1. Online H_128 + quant(x)
                {
                    let (mut a, mut b, mut c, mut n) = (d_x, d_xq, d_xas, nb_in);
                    let mut ps: [*mut c_void; 4] = [
                        &mut a as *mut _ as *mut c_void,
                        &mut b as *mut _ as *mut c_void,
                        &mut c as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                qfn,
                                nb_in,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "q_in",
                    )?;
                }
                // 2. Gate + Up 2-Plane 0-Mul GEMV
                for (w1, w2, ws, out_p) in
                    [(d_gw1, d_gw2, d_gws, d_gout), (d_uw1, d_uw2, d_uws, d_uout)]
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
                        (w1, w2, ws, d_xq, d_xas, out_p, ff, nb_in);
                    let mut ps: [*mut c_void; 8] = [
                        &mut a1 as *mut _ as *mut c_void,
                        &mut a2 as *mut _ as *mut c_void,
                        &mut a3 as *mut _ as *mut c_void,
                        &mut a4 as *mut _ as *mut c_void,
                        &mut a5 as *mut _ as *mut c_void,
                        &mut a6 as *mut _ as *mut c_void,
                        &mut a7 as *mut _ as *mut c_void,
                        &mut a8 as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                gfn_gu,
                                ff.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "gemv_gu",
                    )?;
                }
                // 3. SiLU(gate) * up
                {
                    let (mut a, mut b, mut c, mut n) = (d_gout, d_uout, d_mid, ff);
                    let mut ps: [*mut c_void; 4] = [
                        &mut a as *mut _ as *mut c_void,
                        &mut b as *mut _ as *mut c_void,
                        &mut c as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_silu_mul,
                                ff.div_ceil(256),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "silu_mul",
                    )?;
                }
                // 4. Online H_128 + quant(mid)
                {
                    let (mut a, mut b, mut c, mut n) = (d_mid, d_mq, d_mas, nb_mid);
                    let mut ps: [*mut c_void; 4] = [
                        &mut a as *mut _ as *mut c_void,
                        &mut b as *mut _ as *mut c_void,
                        &mut c as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                qfn,
                                nb_mid,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "q_mid",
                    )?;
                }
                // 5. Down 2-Plane 0-Mul GEMV
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
                        (d_dw1, d_dw2, d_dws, d_mq, d_mas, d_y, d, nb_mid);
                    let mut ps: [*mut c_void; 8] = [
                        &mut a1 as *mut _ as *mut c_void,
                        &mut a2 as *mut _ as *mut c_void,
                        &mut a3 as *mut _ as *mut c_void,
                        &mut a4 as *mut _ as *mut c_void,
                        &mut a5 as *mut _ as *mut c_void,
                        &mut a6 as *mut _ as *mut c_void,
                        &mut a7 as *mut _ as *mut c_void,
                        &mut a8 as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                gfn_d,
                                d.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "gemv_down",
                    )?;
                }
                self.sync()?;
                self.download_vec::<f32>(d_y, down.out_dim)
            })();

            for p in [
                d_gw1, d_gw2, d_gws, d_uw1, d_uw2, d_uws, d_dw1, d_dw2, d_dws, d_x, d_xq, d_xas,
                d_gout, d_uout, d_mid, d_mq, d_mas, d_y,
            ] {
                self.free(p);
            }
            res
        }

        /// Real-GPU latency & bandwidth micro-benchmarks (persistent VRAM weights, 200 timed iters).
        pub fn bench_v2_kernels(&self) -> Result<serde_json::Value> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let iters = 200usize;
            let warmup = 30usize;

            // 1. Online H_128 + g=128 i8 quant (d=2048 & ff=6144)
            let mut fwht_results = Vec::new();
            for dim in [2048usize, 6144usize] {
                let nb = (dim / 128) as u32;
                let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.017).sin()).collect();
                let d_x = self.upload_slice(&x)?;
                let d_xq = self.alloc(dim)?;
                let d_as = self.alloc((nb as usize) * 4)?;
                let (mut a, mut b, mut c, mut n) = (d_x, d_xq, d_as, nb);
                let mut ps: [*mut c_void; 4] = [
                    &mut a as *mut _ as *mut c_void,
                    &mut b as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                for _ in 0..warmup {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_fwht_q8,
                                nb,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "w_fwht",
                    )?;
                }
                self.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_fwht_q8,
                                nb,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "t_fwht",
                    )?;
                }
                self.sync()?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                self.free(d_x);
                self.free(d_xq);
                self.free(d_as);
                fwht_results.push(serde_json::json!({
                    "op": format!("fwht_128_quant_i8_d{dim}"),
                    "dim": dim,
                    "latency_us": (us * 100.0).round() / 100.0,
                }));
            }

            // 2. 2-Plane 3:1 GEMV on Qwen4-35B Expert (512x2048 g=32) & Qwen3.5-2B MLP (6144x2048 g=128)
            let mut gemv_results = Vec::new();
            for (label, out_d, in_d, g) in [
                (
                    "qwen4_expert_gate_512x2048_g32",
                    512usize,
                    2048usize,
                    32usize,
                ),
                (
                    "qwen4_expert_down_2048x512_g32",
                    2048usize,
                    512usize,
                    32usize,
                ),
                (
                    "qwen35_2b_mlp_gate_6144x2048_g128",
                    6144usize,
                    2048usize,
                    128usize,
                ),
                (
                    "qwen35_2b_mlp_down_2048x6144_g128",
                    2048usize,
                    6144usize,
                    128usize,
                ),
            ] {
                let w_f32: Vec<f32> = (0..out_d * in_d)
                    .map(|i| (((i * 17) % 1000) as f32 - 500.0) * 0.001)
                    .collect();
                let mp = MultiPlane2P3to1::quantize_from_f32(&w_f32, out_d, in_d, g)?;
                let x: Vec<f32> = (0..in_d).map(|i| ((i as f32) * 0.013).cos()).collect();
                let nb = (in_d / 128) as u32;
                let od = out_d as u32;
                let d_w1 = self.upload_slice(&mp.plane1_2bpw)?;
                let d_w2 = self.upload_slice(&mp.plane2_2bpw)?;
                let d_ws = self.upload_slice(&mp.group_scales)?;
                let d_x = self.upload_slice(&x)?;
                let d_xq = self.alloc(in_d)?;
                let d_as = self.alloc((nb as usize) * 4)?;
                let d_out = self.alloc(out_d * 4)?;

                let (mut qx, mut qxq, mut qas, mut qnb) = (d_x, d_xq, d_as, nb);
                let mut qps: [*mut c_void; 4] = [
                    &mut qx as *mut _ as *mut c_void,
                    &mut qxq as *mut _ as *mut c_void,
                    &mut qas as *mut _ as *mut c_void,
                    &mut qnb as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_fwht_q8,
                            nb,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            qps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "q_bench",
                )?;

                let gfn = if g == 128 {
                    self.fn_gemv_2p_g128
                } else {
                    self.fn_gemv_2p_g32
                };
                let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
                    (d_w1, d_w2, d_ws, d_xq, d_as, d_out, od, nb);
                let mut ps: [*mut c_void; 8] = [
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                    &mut a7 as *mut _ as *mut c_void,
                    &mut a8 as *mut _ as *mut c_void,
                ];
                for _ in 0..warmup {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                gfn,
                                od.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "w_2p",
                    )?;
                }
                self.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                gfn,
                                od.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "t_2p",
                    )?;
                }
                self.sync()?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                let weight_bytes = (mp.plane1_2bpw.len()
                    + mp.plane2_2bpw.len()
                    + mp.group_scales.len() * 4) as f64;
                let gbps = (weight_bytes / (us * 1e-6)) / 1e9;
                for p in [d_w1, d_w2, d_ws, d_x, d_xq, d_as, d_out] {
                    self.free(p);
                }
                gemv_results.push(serde_json::json!({
                    "op": label,
                    "shape": [out_d, in_d],
                    "group_size": g,
                    "latency_us": (us * 100.0).round() / 100.0,
                    "effective_gbps": (gbps * 10.0).round() / 10.0,
                }));
            }

            // 3. 4-Plane Balanced Core GEMV on Qwen4-35B attn_qkv (8192x2048)
            {
                let (out_d, in_d) = (8192usize, 2048usize);
                let w_f32: Vec<f32> = (0..out_d * in_d)
                    .map(|i| (((i * 29) % 1000) as f32 - 500.0) * 0.001)
                    .collect();
                let core = Core4PlaneBalanced::quantize_from_f32(&w_f32, out_d, in_d)?;
                let x: Vec<f32> = (0..in_d).map(|i| ((i as f32) * 0.011).sin()).collect();
                let nb = (in_d / 128) as u32;
                let od = out_d as u32;
                let d_w1 = self.upload_slice(&core.planes_2bpw[0])?;
                let d_w2 = self.upload_slice(&core.planes_2bpw[1])?;
                let d_w3 = self.upload_slice(&core.planes_2bpw[2])?;
                let d_w4 = self.upload_slice(&core.planes_2bpw[3])?;
                let d_rs = self.upload_slice(&core.row_step_scales)?;
                let d_x = self.upload_slice(&x)?;
                let d_xq = self.alloc(in_d)?;
                let d_as = self.alloc(4)?;
                let d_out = self.alloc(out_d * 4)?;

                let (mut qx, mut qxq, mut qas, mut qn) = (d_x, d_xq, d_as, in_d as u32);
                let mut qps: [*mut c_void; 4] = [
                    &mut qx as *mut _ as *mut c_void,
                    &mut qxq as *mut _ as *mut c_void,
                    &mut qas as *mut _ as *mut c_void,
                    &mut qn as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_q8_tok,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            qps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "q_4p",
                )?;

                let (
                    mut a1,
                    mut a2,
                    mut a3,
                    mut a4,
                    mut a5,
                    mut a6,
                    mut a7,
                    mut a8,
                    mut a9,
                    mut a10,
                ) = (d_w1, d_w2, d_w3, d_w4, d_rs, d_xq, d_as, d_out, od, nb);
                let mut ps: [*mut c_void; 10] = [
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                    &mut a7 as *mut _ as *mut c_void,
                    &mut a8 as *mut _ as *mut c_void,
                    &mut a9 as *mut _ as *mut c_void,
                    &mut a10 as *mut _ as *mut c_void,
                ];
                for _ in 0..warmup {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_gemv_4p_core,
                                od.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "w_4p",
                    )?;
                }
                self.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_gemv_4p_core,
                                od.div_ceil(8),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "t_4p",
                    )?;
                }
                self.sync()?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                let weight_bytes =
                    (4 * core.planes_2bpw[0].len() + core.row_step_scales.len() * 4) as f64;
                let gbps = (weight_bytes / (us * 1e-6)) / 1e9;
                for p in [d_w1, d_w2, d_w3, d_w4, d_rs, d_x, d_xq, d_as, d_out] {
                    self.free(p);
                }
                gemv_results.push(serde_json::json!({
                    "op": "qwen4_core4p_attn_qkv_8192x2048",
                    "shape": [out_d, in_d],
                    "group_size": in_d,
                    "latency_us": (us * 100.0).round() / 100.0,
                    "effective_gbps": (gbps * 10.0).round() / 10.0,
                }));
            }

            Ok(serde_json::json!({
                "device": self.device_name,
                "iters": iters,
                "fwht_128": fwht_results,
                "zero_mul_gemv": gemv_results,
            }))
        }
    }

    impl Drop for CudaMultiPlaneEngine {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                let _ = (self.api.cu_module_unload)(self.module);
                let _ = (self.api.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
mod gpu {
    use super::*;

    pub struct CudaMultiPlaneEngine {
        pub device_name: String,
    }

    impl CudaMultiPlaneEngine {
        pub fn try_new() -> Result<Option<Self>> {
            Ok(None)
        }

        pub fn fwht_128_gpu(&self, _x: &[f32]) -> Result<Vec<f32>> {
            bail!("CUDA unavailable on this target")
        }

        pub fn gemv_2plane_gpu(
            &self,
            _w: &MultiPlane2P3to1,
            _x: &[f32],
            _apply_h128: bool,
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable on this target")
        }

        pub fn gemv_4plane_core_gpu(
            &self,
            _w: &Core4PlaneBalanced,
            _x: &[f32],
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable on this target")
        }

        pub fn swiglu_2plane_gpu(
            &self,
            _gate: &MultiPlane2P3to1,
            _up: &MultiPlane2P3to1,
            _down: &MultiPlane2P3to1,
            _x: &[f32],
            _apply_h128: bool,
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable on this target")
        }

        pub fn bench_v2_kernels(&self) -> Result<serde_json::Value> {
            bail!("CUDA unavailable on this target")
        }
    }
}

pub use gpu::CudaMultiPlaneEngine;

/// Compute `(snr_db, cosine_similarity)` between reference and estimated slices.
pub fn snr_cos_f32(reference: &[f32], est: &[f32]) -> (f64, f64) {
    assert_eq!(reference.len(), est.len());
    let mut sig = 0.0_f64;
    let mut mse = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut n_est = 0.0_f64;
    for (&r, &e) in reference.iter().zip(est.iter()) {
        let rf = f64::from(r);
        let ef = f64::from(e);
        sig += rf * rf;
        mse += (rf - ef) * (rf - ef);
        dot += rf * ef;
        n_est += ef * ef;
    }
    let snr = 10.0 * (sig.max(1e-12) / mse.max(1e-12)).log10();
    let cos = dot / (sig.sqrt().max(1e-12) * n_est.sqrt().max(1e-12));
    (
        (snr * 1000.0).round() / 1000.0,
        (cos * 100_000.0).round() / 100_000.0,
    )
}

/// Binary fixture verifier (`CV2F0001` magic) for real `Qwen/Qwen3.5-2B` Layer-11 standalone Rust parity.
pub fn verify_real_layer_fixture(path: &std::path::Path) -> Result<serde_json::Value> {
    let raw = std::fs::read(path)?;
    if raw.len() < 32 || &raw[0..8] != b"CV2F0001" {
        bail!("invalid CV2F0001 fixture header");
    }
    let mut cur = 8usize;
    let read_u32 = |c: &mut usize| -> u32 {
        let v = u32::from_le_bytes(raw[*c..*c + 4].try_into().unwrap());
        *c += 4;
        v
    };
    let read_i8s = |c: &mut usize, n: usize| -> Vec<i8> {
        let v: Vec<i8> = raw[*c..*c + n].iter().map(|&b| b as i8).collect();
        *c += n;
        v
    };
    let read_f32s = |c: &mut usize, n: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f32::from_le_bytes(raw[*c..*c + 4].try_into().unwrap()));
            *c += 4;
        }
        v
    };

    let d = read_u32(&mut cur) as usize;
    let ff = read_u32(&mut cur) as usize;
    let g = read_u32(&mut cur) as usize;
    let core_out = read_u32(&mut cur) as usize;
    let n_tokens = read_u32(&mut cur) as usize;

    // MLP 2-Plane 3:1 (Gate, Up, Down)
    let mut load_2p = |out_d: usize, in_d: usize| -> Result<MultiPlane2P3to1> {
        let t1 = read_i8s(&mut cur, out_d * in_d);
        let t2 = read_i8s(&mut cur, out_d * in_d);
        let sc = read_f32s(&mut cur, out_d * (in_d / g));
        MultiPlane2P3to1::from_trit_planes(out_d, in_d, g, &t1, &t2, sc)
    };
    let gate = load_2p(ff, d)?;
    let up = load_2p(ff, d)?;
    let down = load_2p(d, ff)?;

    // 4-Plane Core
    let c_t1 = read_i8s(&mut cur, core_out * d);
    let c_t2 = read_i8s(&mut cur, core_out * d);
    let c_t3 = read_i8s(&mut cur, core_out * d);
    let c_t4 = read_i8s(&mut cur, core_out * d);
    let c_steps = read_f32s(&mut cur, core_out);
    let core =
        Core4PlaneBalanced::from_trit_planes(core_out, d, [&c_t1, &c_t2, &c_t3, &c_t4], c_steps)?;

    let x_tokens = read_f32s(&mut cur, n_tokens * d);
    let y_mlp_ref = read_f32s(&mut cur, n_tokens * d);
    let y_core_ref = read_f32s(&mut cur, n_tokens * core_out);

    // Run CPU AVX2/Scalar
    let mut cpu_mlp_all = Vec::with_capacity(n_tokens * d);
    let mut cpu_core_all = Vec::with_capacity(n_tokens * core_out);
    let mut xq_tok = vec![0i8; d];
    let mut core_out_buf = vec![0.0f32; core_out];
    for t in 0..n_tokens {
        let xt = &x_tokens[t * d..(t + 1) * d];
        cpu_mlp_all.extend_from_slice(&swiglu_2plane_cpu(&gate, &up, &down, xt, true));
        let asc = quantize_act_i8(xt, &mut xq_tok);
        gemv_4plane_core_cpu(&core, &xq_tok, asc, &mut core_out_buf);
        cpu_core_all.extend_from_slice(&core_out_buf);
    }
    let (cpu_mlp_snr, cpu_mlp_cos) = snr_cos_f32(&y_mlp_ref, &cpu_mlp_all);
    let (cpu_core_snr, cpu_core_cos) = snr_cos_f32(&y_core_ref, &cpu_core_all);

    // Run GPU PTX 7.5 if available
    let gpu_res = if let Some(eng) = CudaMultiPlaneEngine::try_new()? {
        let mut gpu_mlp_all = Vec::with_capacity(n_tokens * d);
        let mut gpu_core_all = Vec::with_capacity(n_tokens * core_out);
        for t in 0..n_tokens {
            let xt = &x_tokens[t * d..(t + 1) * d];
            gpu_mlp_all.extend_from_slice(&eng.swiglu_2plane_gpu(&gate, &up, &down, xt, true)?);
            gpu_core_all.extend_from_slice(&eng.gemv_4plane_core_gpu(&core, xt)?);
        }
        let (gpu_mlp_snr, gpu_mlp_cos) = snr_cos_f32(&y_mlp_ref, &gpu_mlp_all);
        let (gpu_core_snr, gpu_core_cos) = snr_cos_f32(&y_core_ref, &gpu_core_all);
        let (_, cpu_gpu_mlp_cos) = snr_cos_f32(&cpu_mlp_all, &gpu_mlp_all);
        let (_, cpu_gpu_core_cos) = snr_cos_f32(&cpu_core_all, &gpu_core_all);
        serde_json::json!({
            "device": eng.device_name,
            "mlp_2p_h128_snr_db": gpu_mlp_snr,
            "mlp_2p_h128_cos": gpu_mlp_cos,
            "core_4p_snr_db": gpu_core_snr,
            "core_4p_cos": gpu_core_cos,
            "cpu_vs_gpu_mlp_cos": cpu_gpu_mlp_cos,
            "cpu_vs_gpu_core_cos": cpu_gpu_core_cos,
        })
    } else {
        serde_json::json!(null)
    };

    Ok(serde_json::json!({
        "geometry": { "d": d, "ff": ff, "group_size": g, "core_out": core_out, "n_tokens": n_tokens },
        "cpu": {
            "backend": crate::kernels::active_zero_mul_backend(),
            "mlp_2p_h128_snr_db": cpu_mlp_snr,
            "mlp_2p_h128_cos": cpu_mlp_cos,
            "core_4p_snr_db": cpu_core_snr,
            "core_4p_cos": cpu_core_cos,
        },
        "gpu": gpu_res,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_multiplane_inner_loops_have_zero_multiply_instructions() {
        for (start_lbl, end_lbl) in [
            ("LOOP_2P128_B:", "LOOP_2P128_SCALE:"),
            ("LOOP_2P32_B:", "LOOP_2P32_SCALE:"),
            ("LOOP_4P_B:", "L_4P_FINAL_SCALE:"),
        ] {
            let s = MULTIPLANE_PTX_SRC
                .find(start_lbl)
                .unwrap_or_else(|| panic!("missing {start_lbl}"));
            let e = MULTIPLANE_PTX_SRC[s..]
                .find(end_lbl)
                .unwrap_or_else(|| panic!("missing {end_lbl}"))
                + s;
            let body = &MULTIPLANE_PTX_SRC[s..e];
            for forbidden in ["mul.", "mad.", "fma."] {
                assert!(
                    !body.contains(forbidden),
                    "forbidden `{forbidden}` inside {start_lbl}..{end_lbl}"
                );
            }
            assert!(body.contains("add.s32"));
            assert!(body.contains("sub.s32"));
        }
    }

    #[test]
    fn sbd1_2plane_roundtrip_is_bit_exact() {
        let (out_d, in_d) = (64usize, 256usize);
        let w: Vec<f32> = (0..out_d * in_d)
            .map(|i| (((i * 31) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let mp = MultiPlane2P3to1::quantize_from_f32(&w, out_d, in_d, 128).unwrap();
        let (s1, s2) = mp.pack_sbd1_trits();
        let rt = MultiPlane2P3to1::unpack_sbd1_trits(
            out_d,
            in_d,
            128,
            &s1,
            &s2,
            mp.group_scales.clone(),
        )
        .unwrap();
        assert_eq!(mp.dequantize_f32(), rt.dequantize_f32());
    }

    #[test]
    fn cpu_vs_gpu_fwht_128_and_multiplane_exact() {
        let (out_d, in_d) = (128usize, 512usize);
        let x: Vec<f32> = (0..in_d)
            .map(|i| ((i as f32) * 0.037).sin() * 2.5)
            .collect();

        // 1. Online H_128 CPU vs GPU
        let mut x_cpu = x.clone();
        fwht_128_blocks_cpu(&mut x_cpu);
        let mut x_inv = x_cpu.clone();
        fwht_128_blocks_cpu(&mut x_inv);
        for i in 0..in_d {
            assert!((x_inv[i] - x[i]).abs() < 1e-4);
        }

        // 2. 2-Plane g=128 & g=32
        let w: Vec<f32> = (0..out_d * in_d)
            .map(|i| (((i * 19 + 7) % 1000) as f32 - 500.0) * 0.002)
            .collect();
        let mp128 = MultiPlane2P3to1::quantize_from_f32(&w, out_d, in_d, 128).unwrap();
        let mp32 = MultiPlane2P3to1::quantize_from_f32(&w, out_d, in_d, 32).unwrap();

        let mut xq = vec![0i8; in_d];
        let mut asc = vec![0.0f32; in_d / 128];
        quantize_act_i8_g128_cpu(&x_cpu, &mut xq, &mut asc);
        let mut y128_cpu = vec![0.0f32; out_d];
        let mut y32_cpu = vec![0.0f32; out_d];
        gemv_2plane_3to1_cpu(&mp128, &xq, &asc, &mut y128_cpu);
        gemv_2plane_3to1_cpu(&mp32, &xq, &asc, &mut y32_cpu);

        // FP32 reference against dequantized weights
        let w128_dq = mp128.dequantize_f32();
        let mut y128_ref = vec![0.0f32; out_d];
        for r in 0..out_d {
            let mut s = 0.0f32;
            for c in 0..in_d {
                s += w128_dq[r * in_d + c] * x_cpu[c];
            }
            y128_ref[r] = s;
        }
        let (snr_cpu, cos_cpu) = snr_cos_f32(&y128_ref, &y128_cpu);
        assert!(
            snr_cpu > 35.0 && cos_cpu > 0.9998,
            "2P CPU mismatch: {snr_cpu} dB / {cos_cpu}"
        );

        // 3. 4-Plane Core with 135x crest-factor outlier
        let mut w_out = w.clone();
        w_out[0] = 67.5; // ~135x mean abs
        let core = Core4PlaneBalanced::quantize_from_f32(&w_out, out_d, in_d).unwrap();
        let dq = core.dequantize_f32();
        let (w_snr, w_cos) = snr_cos_f32(&w_out, &dq);
        assert!(
            w_snr > 21.0 && w_cos > 0.997 && (dq[0] - 67.5).abs() < 1e-4,
            "4P Core 135x outlier failed: {w_snr} dB / cos={w_cos} / dq[0]={}",
            dq[0]
        );

        let mut xq_tok = vec![0i8; in_d];
        let asc_tok = quantize_act_i8(&x, &mut xq_tok);
        let mut y4p_cpu = vec![0.0f32; out_d];
        gemv_4plane_core_cpu(&core, &xq_tok, asc_tok, &mut y4p_cpu);

        if let Some(eng) = CudaMultiPlaneEngine::try_new().unwrap() {
            let x_gpu = eng.fwht_128_gpu(&x).unwrap();
            let max_h_diff = x_cpu
                .iter()
                .zip(x_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_h_diff < 1e-5, "fwht_128 CPU vs GPU diff={max_h_diff}");

            let y128_gpu = eng.gemv_2plane_gpu(&mp128, &x, true).unwrap();
            let y32_gpu = eng.gemv_2plane_gpu(&mp32, &x, true).unwrap();
            let y4p_gpu = eng.gemv_4plane_core_gpu(&core, &x).unwrap();

            for (name, a, b) in [
                ("2P_g128", &y128_cpu, &y128_gpu),
                ("2P_g32", &y32_cpu, &y32_gpu),
                ("4P_core", &y4p_cpu, &y4p_gpu),
            ] {
                let (snr, cos) = snr_cos_f32(a, b);
                assert!(
                    snr > 55.0 && cos > 0.99999,
                    "{name} CPU vs GPU parity failed: {snr} dB / {cos}"
                );
            }
        }
    }
}
