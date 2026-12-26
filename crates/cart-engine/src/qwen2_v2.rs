//! Full-Model Standalone Pure-Rust `TBASE02` Loader & 28-Layer Zero-Multiply `Qwen2.5` Inference
//! Engine (`4-Plane Balanced Core` + `2-Plane 3:1 + Online H_128` SwiGLU MLPs).
//!
//! - **Zero PyTorch / Zero Basalt / Zero C++ / Zero CUDA SDK**: dynamically loads `libcuda.so.1`
//!   and reuses the verified zero-multiply PTX 7.5 kernels from `cuda::PTX_SRC` and
//!   `multiplane::MULTIPLANE_PTX_SRC`, with a bit-compatible CPU AVX2 fallback.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{compiler_fence, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use cart_core::amnesia::{AmnesiaReceipt, CryptographicAmnesiaGuard, MlockedArena};
use cart_core::format::{
    decode_tpatch_158b, sha256_hex, unpack_trits_160bpw, verify_and_unpack_cartridge,
    DecodedTernaryPatch, UnpackedCartridge, TPATCH_MAGIC,
};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroize;

use crate::bitnet::DevicePreference;

use crate::kernels::{quantize_act_i8, rms_norm};
use crate::multiplane::{
    gemv_4plane_core_cpu, snr_cos_f32, swiglu_2plane_cpu, Core4PlaneBalanced, MultiPlane2P3to1,
};
use crate::tbase::TbaseBlob;
use crate::tokenizer::BpeTokenizer;

pub const TBASE2_MAGIC: &[u8; 8] = b"TBASE02\0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase2Core4P {
    pub out_dim: usize,
    pub in_dim: usize,
    pub planes_sbd1: [TbaseBlob; 4],
    pub row_step_scales: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase2Mlp2P {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub plane1_sbd1: TbaseBlob,
    pub plane2_sbd1: TbaseBlob,
    pub group_scales: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase2LayerMeta {
    pub input_layernorm: TbaseBlob,
    pub post_attention_layernorm: TbaseBlob,
    pub q_bias: Option<TbaseBlob>,
    pub k_bias: Option<TbaseBlob>,
    pub v_bias: Option<TbaseBlob>,
    pub q_proj: Tbase2Core4P,
    pub k_proj: Tbase2Core4P,
    pub v_proj: Tbase2Core4P,
    pub o_proj: Tbase2Core4P,
    pub gate_proj: Tbase2Mlp2P,
    pub up_proj: Tbase2Mlp2P,
    pub down_proj: Tbase2Mlp2P,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase2Manifest {
    pub schema: String,
    pub model_id: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub group_size: usize,
    pub apply_h128: bool,
    pub effective_bpw: f32,
    pub tokenizer_json: TbaseBlob,
    pub embed_q8_scales: TbaseBlob,
    pub embed_q8_data: TbaseBlob,
    pub final_norm: TbaseBlob,
    pub layers: Vec<Tbase2LayerMeta>,
}

pub struct LoadedQwen2Layer {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub q_bias: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub v_bias: Vec<f32>,
    pub q_proj: Core4PlaneBalanced,
    pub k_proj: Core4PlaneBalanced,
    pub v_proj: Core4PlaneBalanced,
    pub o_proj: Core4PlaneBalanced,
    pub gate_proj: MultiPlane2P3to1,
    pub up_proj: MultiPlane2P3to1,
    pub down_proj: MultiPlane2P3to1,
}

pub struct LoadedQwen2V2Model {
    pub manifest: Tbase2Manifest,
    pub sha256: String,
    pub tokenizer: BpeTokenizer,
    pub embed_q8_scales: Vec<f32>,
    pub embed_q8_data: Vec<i8>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<LoadedQwen2Layer>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen2V2Receipt {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub backend: String,
}

fn read_blob<'a>(payload: &'a [u8], blob: &TbaseBlob) -> Result<&'a [u8]> {
    let s = blob.offset as usize;
    let e = s + blob.length as usize;
    if e > payload.len() {
        bail!("TBASE02 blob out of bounds ({s}..{e} > {})", payload.len());
    }
    Ok(&payload[s..e])
}

fn read_f32_blob(payload: &[u8], blob: &TbaseBlob) -> Result<Vec<f32>> {
    let raw = read_blob(payload, blob)?;
    if raw.len() % 4 != 0 {
        bail!("TBASE02 f32 blob not aligned to 4 bytes");
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn unpack_core4p(payload: &[u8], meta: &Tbase2Core4P) -> Result<Core4PlaneBalanced> {
    let n = meta.out_dim * meta.in_dim;
    let p0 = unpack_trits_160bpw(read_blob(payload, &meta.planes_sbd1[0])?, n)?;
    let p1 = unpack_trits_160bpw(read_blob(payload, &meta.planes_sbd1[1])?, n)?;
    let p2 = unpack_trits_160bpw(read_blob(payload, &meta.planes_sbd1[2])?, n)?;
    let p3 = unpack_trits_160bpw(read_blob(payload, &meta.planes_sbd1[3])?, n)?;
    let steps = read_f32_blob(payload, &meta.row_step_scales)?;
    Core4PlaneBalanced::from_trit_planes(meta.out_dim, meta.in_dim, [&p0, &p1, &p2, &p3], steps)
}

fn unpack_mlp2p(payload: &[u8], meta: &Tbase2Mlp2P) -> Result<MultiPlane2P3to1> {
    let n = meta.out_dim * meta.in_dim;
    let t1 = unpack_trits_160bpw(read_blob(payload, &meta.plane1_sbd1)?, n)?;
    let t2 = unpack_trits_160bpw(read_blob(payload, &meta.plane2_sbd1)?, n)?;
    let scales = read_f32_blob(payload, &meta.group_scales)?;
    MultiPlane2P3to1::from_trit_planes(meta.out_dim, meta.in_dim, meta.group_size, &t1, &t2, scales)
}

pub fn load_tbase2(path: &Path) -> Result<LoadedQwen2V2Model> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    // SAFETY: read-only memory map of immutable TBASE02 model file.
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < 16 || &mmap[0..8] != TBASE2_MAGIC {
        bail!("invalid TBASE02 magic header");
    }
    let mlen = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
    if 16 + mlen > mmap.len() {
        bail!("truncated TBASE02 manifest");
    }
    let manifest: Tbase2Manifest = serde_json::from_slice(&mmap[16..16 + mlen])?;
    let payload_off = (16 + mlen).div_ceil(64) * 64;
    if payload_off > mmap.len() {
        bail!("truncated TBASE02 payload alignment");
    }
    let payload = &mmap[payload_off..];

    let mut hasher = Sha256::new();
    hasher.update(&mmap[..16 + mlen]);
    let sha256 = sha256_hex(&hasher.finalize());

    let tokenizer = BpeTokenizer::from_json_bytes(read_blob(payload, &manifest.tokenizer_json)?)?;
    let embed_q8_scales = read_f32_blob(payload, &manifest.embed_q8_scales)?;
    let embed_q8_data: Vec<i8> = read_blob(payload, &manifest.embed_q8_data)?
        .iter()
        .map(|&b| b as i8)
        .collect();
    let final_norm = read_f32_blob(payload, &manifest.final_norm)?;

    let layers: Result<Vec<LoadedQwen2Layer>> = manifest
        .layers
        .par_iter()
        .map(|lm| {
            let q_bias = match &lm.q_bias {
                Some(b) => read_f32_blob(payload, b)?,
                None => vec![0.0f32; lm.q_proj.out_dim],
            };
            let k_bias = match &lm.k_bias {
                Some(b) => read_f32_blob(payload, b)?,
                None => vec![0.0f32; lm.k_proj.out_dim],
            };
            let v_bias = match &lm.v_bias {
                Some(b) => read_f32_blob(payload, b)?,
                None => vec![0.0f32; lm.v_proj.out_dim],
            };
            Ok(LoadedQwen2Layer {
                input_layernorm: read_f32_blob(payload, &lm.input_layernorm)?,
                post_attention_layernorm: read_f32_blob(payload, &lm.post_attention_layernorm)?,
                q_bias,
                k_bias,
                v_bias,
                q_proj: unpack_core4p(payload, &lm.q_proj)?,
                k_proj: unpack_core4p(payload, &lm.k_proj)?,
                v_proj: unpack_core4p(payload, &lm.v_proj)?,
                o_proj: unpack_core4p(payload, &lm.o_proj)?,
                gate_proj: unpack_mlp2p(payload, &lm.gate_proj)?,
                up_proj: unpack_mlp2p(payload, &lm.up_proj)?,
                down_proj: unpack_mlp2p(payload, &lm.down_proj)?,
            })
        })
        .collect();

    Ok(LoadedQwen2V2Model {
        manifest,
        sha256,
        tokenizer,
        embed_q8_scales,
        embed_q8_data,
        final_norm,
        layers: layers?,
    })
}

fn build_rope_tables(max_seq: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_tab = vec![0.0f32; max_seq * half];
    let mut sin_tab = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for i in 0..half {
            let inv_freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let ang = (pos as f32) * inv_freq;
            cos_tab[pos * half + i] = ang.cos();
            sin_tab[pos * half + i] = ang.sin();
        }
    }
    (cos_tab, sin_tab)
}

/// Portable CPU AVX2/Scalar reference engine for `LoadedQwen2V2Model`.
pub struct Qwen2V2CpuEngine<'a> {
    model: &'a LoadedQwen2V2Model,
    max_seq: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
}

impl<'a> Qwen2V2CpuEngine<'a> {
    pub fn new(model: &'a LoadedQwen2V2Model, max_seq: usize) -> Self {
        let m = &model.manifest;
        let (rope_cos, rope_sin) = build_rope_tables(max_seq, m.head_dim, m.rope_theta);
        let cap = m.num_key_value_heads * max_seq * m.head_dim;
        Self {
            model,
            max_seq,
            rope_cos,
            rope_sin,
            kv_k: vec![vec![0.0f32; cap]; m.num_hidden_layers],
            kv_v: vec![vec![0.0f32; cap]; m.num_hidden_layers],
        }
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Vec<f32> {
        let m = &self.model.manifest;
        let d = m.hidden_size;
        let n_h = m.num_attention_heads;
        let n_kv = m.num_key_value_heads;
        let hd = m.head_dim;
        let half = hd / 2;
        let gqa_rep = n_h / n_kv;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // 1. Embed Q8_0
        let vid = (token_id as usize).min(m.vocab_size - 1);
        let esc = self.model.embed_q8_scales[vid];
        let mut h: Vec<f32> = self.model.embed_q8_data[vid * d..(vid + 1) * d]
            .iter()
            .map(|&q| (q as f32) * esc)
            .collect();

        let mut xnorm = vec![0.0f32; d];
        let mut xq = vec![0i8; d];
        let mut q = vec![0.0f32; n_h * hd];
        let mut k = vec![0.0f32; n_kv * hd];
        let mut v = vec![0.0f32; n_kv * hd];
        let mut attn_out = vec![0.0f32; n_h * hd];
        let mut o_out = vec![0.0f32; d];

        for (l_idx, layer) in self.model.layers.iter().enumerate() {
            // Attention pre-norm + 4P Core Q/K/V + bias
            rms_norm(&h, &layer.input_layernorm, m.rms_norm_eps, &mut xnorm);
            let asc = quantize_act_i8(&xnorm, &mut xq);
            gemv_4plane_core_cpu(&layer.q_proj, &xq, asc, &mut q);
            gemv_4plane_core_cpu(&layer.k_proj, &xq, asc, &mut k);
            gemv_4plane_core_cpu(&layer.v_proj, &xq, asc, &mut v);
            for (dst, &b) in q.iter_mut().zip(layer.q_bias.iter()) {
                *dst += b;
            }
            for i in 0..k.len() {
                k[i] += layer.k_bias[i];
                v[i] += layer.v_bias[i];
            }

            // NeoX RoPE on Q & K
            let c_row = &self.rope_cos[pos * half..(pos + 1) * half];
            let s_row = &self.rope_sin[pos * half..(pos + 1) * half];
            for head in 0..n_h {
                let base = head * hd;
                for i in 0..half {
                    let x1 = q[base + i];
                    let x2 = q[base + i + half];
                    q[base + i] = x1 * c_row[i] - x2 * s_row[i];
                    q[base + i + half] = x2 * c_row[i] + x1 * s_row[i];
                }
            }
            for head in 0..n_kv {
                let base = head * hd;
                for i in 0..half {
                    let x1 = k[base + i];
                    let x2 = k[base + i + half];
                    k[base + i] = x1 * c_row[i] - x2 * s_row[i];
                    k[base + i + half] = x2 * c_row[i] + x1 * s_row[i];
                }
                if pos < self.max_seq {
                    let dst = (head * self.max_seq + pos) * hd;
                    self.kv_k[l_idx][dst..dst + hd].copy_from_slice(&k[base..base + hd]);
                    self.kv_v[l_idx][dst..dst + hd].copy_from_slice(&v[base..base + hd]);
                }
            }

            // GQA Attention
            let seq_len = (pos + 1).min(self.max_seq);
            for qh in 0..n_h {
                let kvh = qh / gqa_rep;
                let q_row = &q[qh * hd..(qh + 1) * hd];
                let mut scores = vec![0.0f32; seq_len];
                let mut smax = f32::NEG_INFINITY;
                for (t, slot) in scores.iter_mut().enumerate() {
                    let k_off = (kvh * self.max_seq + t) * hd;
                    let k_row = &self.kv_k[l_idx][k_off..k_off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_row[j] * k_row[j];
                    }
                    let sc = dot * attn_scale;
                    *slot = sc;
                    if sc > smax {
                        smax = sc;
                    }
                }
                let mut ssum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - smax).exp();
                    ssum += *s;
                }
                let inv = 1.0 / ssum.max(1e-12);
                let out_slice = &mut attn_out[qh * hd..(qh + 1) * hd];
                out_slice.fill(0.0);
                for (t, &p_raw) in scores.iter().enumerate() {
                    let prob = p_raw * inv;
                    let v_off = (kvh * self.max_seq + t) * hd;
                    let v_row = &self.kv_v[l_idx][v_off..v_off + hd];
                    for j in 0..hd {
                        out_slice[j] += prob * v_row[j];
                    }
                }
            }

            let asc_o = quantize_act_i8(&attn_out, &mut xq);
            gemv_4plane_core_cpu(&layer.o_proj, &xq, asc_o, &mut o_out);
            for i in 0..d {
                h[i] += o_out[i];
            }

            // Post-attention norm + Rotated 2-Plane SwiGLU MLP
            rms_norm(
                &h,
                &layer.post_attention_layernorm,
                m.rms_norm_eps,
                &mut xnorm,
            );
            let mlp_out = swiglu_2plane_cpu(
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
                &xnorm,
                m.apply_h128,
            );
            for i in 0..d {
                h[i] += mlp_out[i];
            }
        }

        if !compute_logits {
            return Vec::new();
        }
        rms_norm(&h, &self.model.final_norm, m.rms_norm_eps, &mut xnorm);
        (0..m.vocab_size)
            .into_par_iter()
            .map(|v_idx| {
                let row = &self.model.embed_q8_data[v_idx * d..(v_idx + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += (row[i] as f32) * xnorm[i];
                }
                dot * self.model.embed_q8_scales[v_idx]
            })
            .collect()
    }

    /// Volatilely zeroizes CPU KV cache buffers and verifies zero residual bytes.
    pub fn wipe_session_cpu(&mut self) -> (usize, u8) {
        let mut total_bytes = 0usize;
        let mut residual_or = 0u8;
        for buf in self.kv_k.iter_mut().chain(self.kv_v.iter_mut()) {
            let n_bytes = std::mem::size_of_val(buf.as_slice());
            total_bytes += n_bytes;
            buf.zeroize();
            compiler_fence(Ordering::SeqCst);
            let raw_ptr = buf.as_ptr() as *const u8;
            for i in 0..n_bytes {
                // SAFETY: `raw_ptr` points to `n_bytes` valid bytes inside `buf`.
                residual_or |= unsafe { std::ptr::read_volatile(raw_ptr.add(i)) };
            }
        }
        (total_bytes, residual_or)
    }
}

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
mod gpu_qwen2 {
    use super::*;
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};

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
        cu_memset_d8_v2: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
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
            bail!("libcuda.so.1 missing `{name}`");
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    fn check(rc: CuResult, ctx: &str) -> Result<()> {
        if rc != CUDA_SUCCESS {
            bail!("CUDA error {rc} in {ctx}");
        }
        Ok(())
    }

    fn load_ptx(api: &CudaApi, src: &str, label: &str) -> Result<CuModule> {
        let ptx_c = CString::new(src)?;
        let mut err_buf = vec![0u8; 8192];
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
        ];
        let mut m: CuModule = std::ptr::null_mut();
        let rc = unsafe {
            (api.cu_module_load_data_ex)(
                &mut m,
                ptx_c.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let nul = err_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(err_buf.len());
            bail!(
                "{label} PTX JIT failed (rc={rc}): {}",
                String::from_utf8_lossy(&err_buf[..nul])
            );
        }
        Ok(m)
    }

    fn get_fn(api: &CudaApi, m: CuModule, name: &str) -> Result<CuFunction> {
        let c = CString::new(name)?;
        let mut f: CuFunction = std::ptr::null_mut();
        check(
            unsafe { (api.cu_module_get_function)(&mut f, m, c.as_ptr()) },
            name,
        )?;
        Ok(f)
    }

    fn alloc_dev(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        bytes: usize,
    ) -> Result<CuDevicePtr> {
        let mut p: CuDevicePtr = 0;
        check(
            unsafe { (api.cu_mem_alloc_v2)(&mut p, bytes.max(4)) },
            "cuMemAlloc",
        )?;
        all_allocs.push(p);
        Ok(p)
    }

    fn upload_dev(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        bytes: &[u8],
    ) -> Result<CuDevicePtr> {
        let p = alloc_dev(api, all_allocs, bytes.len())?;
        if !bytes.is_empty() {
            check(
                unsafe { (api.cu_memcpy_htod_v2)(p, bytes.as_ptr() as *const c_void, bytes.len()) },
                "cuMemcpyHtoD",
            )?;
        }
        Ok(p)
    }

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: f32 slice viewed as read-only bytes for HtoD upload.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    fn i8_as_bytes(s: &[i8]) -> &[u8] {
        // SAFETY: i8 slice viewed as read-only bytes for HtoD upload.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()) }
    }

    fn upload_4p(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        c: &Core4PlaneBalanced,
    ) -> Result<GpuCore4P> {
        Ok(GpuCore4P {
            d_w: [
                upload_dev(api, all_allocs, &c.planes_2bpw[0])?,
                upload_dev(api, all_allocs, &c.planes_2bpw[1])?,
                upload_dev(api, all_allocs, &c.planes_2bpw[2])?,
                upload_dev(api, all_allocs, &c.planes_2bpw[3])?,
            ],
            d_steps: upload_dev(api, all_allocs, f32_as_bytes(&c.row_step_scales))?,
            out_dim: c.out_dim as u32,
            blocks_128: (c.in_dim / 128) as u32,
        })
    }

    fn upload_2p(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        mp: &MultiPlane2P3to1,
    ) -> Result<GpuMlp2P> {
        Ok(GpuMlp2P {
            d_w1: upload_dev(api, all_allocs, &mp.plane1_2bpw)?,
            d_w2: upload_dev(api, all_allocs, &mp.plane2_2bpw)?,
            d_ws: upload_dev(api, all_allocs, f32_as_bytes(&mp.group_scales))?,
            out_dim: mp.out_dim as u32,
            blocks_128: (mp.in_dim / 128) as u32,
        })
    }

    struct GpuCore4P {
        d_w: [CuDevicePtr; 4],
        d_steps: CuDevicePtr,
        out_dim: u32,
        blocks_128: u32,
    }

    struct GpuMlp2P {
        d_w1: CuDevicePtr,
        d_w2: CuDevicePtr,
        d_ws: CuDevicePtr,
        out_dim: u32,
        blocks_128: u32,
    }

    struct GpuQwen2Layer {
        d_in_norm: CuDevicePtr,
        d_post_norm: CuDevicePtr,
        d_q_bias: CuDevicePtr,
        d_k_bias: CuDevicePtr,
        d_v_bias: CuDevicePtr,
        q_proj: GpuCore4P,
        k_proj: GpuCore4P,
        v_proj: GpuCore4P,
        o_proj: GpuCore4P,
        gate_proj: GpuMlp2P,
        up_proj: GpuMlp2P,
        down_proj: GpuMlp2P,
        d_kv_k: CuDevicePtr,
        d_kv_v: CuDevicePtr,
    }

    pub struct Qwen2V2GpuEngine {
        api: CudaApi,
        ctx: CuContext,
        mod_base: CuModule,
        mod_mp: CuModule,
        pub device_name: String,

        fn_embed: CuFunction,
        fn_rmsnorm_q8: CuFunction,
        fn_rope_kv: CuFunction,
        fn_gqa: CuFunction,
        fn_res_add: CuFunction,
        fn_lm_head: CuFunction,
        fn_fwht_q8: CuFunction,
        fn_q8_g128: CuFunction,
        fn_q8_tok: CuFunction,
        fn_gemv_2p: CuFunction,
        fn_gemv_4p: CuFunction,
        fn_silu_mul: CuFunction,
        fn_verify_zero: CuFunction,

        vocab_size: u32,
        d: u32,
        ff: u32,
        n_h: u32,
        n_kv: u32,
        hd: u32,
        max_seq: u32,
        rms_eps: f32,
        apply_h128: bool,

        d_embed_q8: CuDevicePtr,
        d_embed_scales: CuDevicePtr,
        d_final_norm: CuDevicePtr,
        d_rope_cos: CuDevicePtr,
        d_rope_sin: CuDevicePtr,
        layers: Vec<GpuQwen2Layer>,

        // Scratch buffers
        d_h: CuDevicePtr,
        d_xnorm: CuDevicePtr,
        d_xq: CuDevicePtr,
        d_act_scale: CuDevicePtr,
        d_xas: CuDevicePtr,
        d_q: CuDevicePtr,
        d_k: CuDevicePtr,
        d_v: CuDevicePtr,
        d_attn_out: CuDevicePtr,
        d_o_out: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_up: CuDevicePtr,
        d_mid: CuDevicePtr,
        d_mq: CuDevicePtr,
        d_mas: CuDevicePtr,
        d_down_out: CuDevicePtr,
        d_logits: CuDevicePtr,
        d_zero_flag: CuDevicePtr,
        ephemeral_regions: Vec<(CuDevicePtr, usize)>,

        all_allocs: Vec<CuDevicePtr>,
    }

    // SAFETY: Every CUDA call binds `self.ctx` via `cuCtxSetCurrent`, and `Qwen2V2GpuEngine`
    // is owned behind a `Mutex` when shared across connections.
    unsafe impl Send for Qwen2V2GpuEngine {}

    impl Qwen2V2GpuEngine {
        pub fn try_new(model: &LoadedQwen2V2Model, max_seq: usize) -> Result<Option<Self>> {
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
                    cu_memset_d8_v2: sym(lib, "cuMemsetD8_v2")?,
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
            let mut nbuf = [0u8; 128];
            check(
                unsafe { (api.cu_device_get_name)(nbuf.as_mut_ptr() as *mut c_char, 128, dev) },
                "name",
            )?;
            let nul = nbuf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&nbuf[..nul]).to_string();

            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                unsafe { (api.cu_ctx_create_v2)(&mut ctx, 0, dev) },
                "ctx_create",
            )?;

            let mod_base = load_ptx(&api, crate::cuda::PTX_SRC, "PTX_SRC")?;
            let mod_mp = load_ptx(
                &api,
                crate::multiplane::MULTIPLANE_PTX_SRC,
                "MULTIPLANE_PTX_SRC",
            )?;

            let mut all_allocs = Vec::new();
            let m = &model.manifest;
            let (rope_cos, rope_sin) = build_rope_tables(max_seq, m.head_dim, m.rope_theta);
            let d_embed_q8 = upload_dev(&api, &mut all_allocs, i8_as_bytes(&model.embed_q8_data))?;
            let d_embed_scales =
                upload_dev(&api, &mut all_allocs, f32_as_bytes(&model.embed_q8_scales))?;
            let d_final_norm = upload_dev(&api, &mut all_allocs, f32_as_bytes(&model.final_norm))?;
            let d_rope_cos = upload_dev(&api, &mut all_allocs, f32_as_bytes(&rope_cos))?;
            let d_rope_sin = upload_dev(&api, &mut all_allocs, f32_as_bytes(&rope_sin))?;

            let kv_bytes = m.num_key_value_heads * max_seq * m.head_dim * 4;
            let mut layers = Vec::with_capacity(model.layers.len());
            for l in &model.layers {
                layers.push(GpuQwen2Layer {
                    d_in_norm: upload_dev(&api, &mut all_allocs, f32_as_bytes(&l.input_layernorm))?,
                    d_post_norm: upload_dev(
                        &api,
                        &mut all_allocs,
                        f32_as_bytes(&l.post_attention_layernorm),
                    )?,
                    d_q_bias: upload_dev(&api, &mut all_allocs, f32_as_bytes(&l.q_bias))?,
                    d_k_bias: upload_dev(&api, &mut all_allocs, f32_as_bytes(&l.k_bias))?,
                    d_v_bias: upload_dev(&api, &mut all_allocs, f32_as_bytes(&l.v_bias))?,
                    q_proj: upload_4p(&api, &mut all_allocs, &l.q_proj)?,
                    k_proj: upload_4p(&api, &mut all_allocs, &l.k_proj)?,
                    v_proj: upload_4p(&api, &mut all_allocs, &l.v_proj)?,
                    o_proj: upload_4p(&api, &mut all_allocs, &l.o_proj)?,
                    gate_proj: upload_2p(&api, &mut all_allocs, &l.gate_proj)?,
                    up_proj: upload_2p(&api, &mut all_allocs, &l.up_proj)?,
                    down_proj: upload_2p(&api, &mut all_allocs, &l.down_proj)?,
                    d_kv_k: alloc_dev(&api, &mut all_allocs, kv_bytes)?,
                    d_kv_v: alloc_dev(&api, &mut all_allocs, kv_bytes)?,
                });
            }

            let d = m.hidden_size;
            let ff = m.intermediate_size;
            let d_h = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_xnorm = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_xq = alloc_dev(&api, &mut all_allocs, d)?;
            let d_act_scale = alloc_dev(&api, &mut all_allocs, 4)?;
            let d_xas = alloc_dev(&api, &mut all_allocs, (d / 128) * 4)?;
            let d_q = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_attention_heads * m.head_dim * 4,
            )?;
            let d_k = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_key_value_heads * m.head_dim * 4,
            )?;
            let d_v = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_key_value_heads * m.head_dim * 4,
            )?;
            let d_attn_out = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_attention_heads * m.head_dim * 4,
            )?;
            let d_o_out = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_gate = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_up = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_mid = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_mq = alloc_dev(&api, &mut all_allocs, ff)?;
            let d_mas = alloc_dev(&api, &mut all_allocs, (ff / 128) * 4)?;
            let d_down_out = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_logits = alloc_dev(&api, &mut all_allocs, m.vocab_size * 4)?;
            let d_zero_flag = alloc_dev(&api, &mut all_allocs, 4)?;

            let mut ephemeral_regions = Vec::with_capacity(layers.len() * 2 + 17);
            for l in &layers {
                ephemeral_regions.push((l.d_kv_k, kv_bytes));
                ephemeral_regions.push((l.d_kv_v, kv_bytes));
            }
            ephemeral_regions.extend_from_slice(&[
                (d_h, d * 4),
                (d_xnorm, d * 4),
                (d_xq, d),
                (d_act_scale, 4),
                (d_xas, (d / 128) * 4),
                (d_q, m.num_attention_heads * m.head_dim * 4),
                (d_k, m.num_key_value_heads * m.head_dim * 4),
                (d_v, m.num_key_value_heads * m.head_dim * 4),
                (d_attn_out, m.num_attention_heads * m.head_dim * 4),
                (d_o_out, d * 4),
                (d_gate, ff * 4),
                (d_up, ff * 4),
                (d_mid, ff * 4),
                (d_mq, ff),
                (d_mas, (ff / 128) * 4),
                (d_down_out, d * 4),
                (d_logits, m.vocab_size * 4),
            ]);

            Ok(Some(Self {
                fn_embed: get_fn(&api, mod_base, "embed_q8_kernel")?,
                fn_rmsnorm_q8: get_fn(&api, mod_base, "rmsnorm_quant_i8_kernel")?,
                fn_rope_kv: get_fn(&api, mod_base, "rope_kv_push_kernel")?,
                fn_gqa: get_fn(&api, mod_base, "gqa_attn_kernel")?,
                fn_res_add: get_fn(&api, mod_base, "residual_add_kernel")?,
                fn_lm_head: get_fn(&api, mod_base, "lm_head_q8_kernel")?,
                fn_fwht_q8: get_fn(&api, mod_mp, "fwht_128_quant_i8_group_kernel")?,
                fn_q8_g128: get_fn(&api, mod_mp, "quant_i8_group128_kernel")?,
                fn_q8_tok: get_fn(&api, mod_mp, "quant_i8_per_token_kernel")?,
                fn_gemv_2p: get_fn(&api, mod_mp, "gemv_2plane_3to1_g128_0mul")?,
                fn_gemv_4p: get_fn(&api, mod_mp, "gemv_4plane_core_0mul")?,
                fn_silu_mul: get_fn(&api, mod_mp, "silu_mul_f32_kernel")?,
                fn_verify_zero: get_fn(&api, mod_base, "verify_zero_slab_kernel")?,
                api,
                ctx,
                mod_base,
                mod_mp,
                device_name,
                vocab_size: m.vocab_size as u32,
                d: d as u32,
                ff: ff as u32,
                n_h: m.num_attention_heads as u32,
                n_kv: m.num_key_value_heads as u32,
                hd: m.head_dim as u32,
                max_seq: max_seq as u32,
                rms_eps: m.rms_norm_eps,
                apply_h128: m.apply_h128,
                d_embed_q8,
                d_embed_scales,
                d_final_norm,
                d_rope_cos,
                d_rope_sin,
                layers,
                d_h,
                d_xnorm,
                d_xq,
                d_act_scale,
                d_xas,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_o_out,
                d_gate,
                d_up,
                d_mid,
                d_mq,
                d_mas,
                d_down_out,
                d_logits,
                d_zero_flag,
                ephemeral_regions,
                all_allocs,
            }))
        }

        /// Hardware-verified GPU Cryptographic Amnesia across ALL KV-cache layers and ephemeral
        /// scratch buffers: `cuMemsetD8_v2(0x00)` + L1-bypassing `ld.global.cg.u32`
        /// `verify_zero_slab_kernel` proving `gpu_residual_or == 0`.
        pub fn wipe_session_vram(&self) -> Result<(usize, u32)> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current(wipe)",
            )?;
            check(
                unsafe { (self.api.cu_memset_d8_v2)(self.d_zero_flag, 0, 4) },
                "zero d_zero_flag",
            )?;

            let mut total_wiped = 0usize;
            for &(ptr, bytes) in &self.ephemeral_regions {
                if bytes == 0 {
                    continue;
                }
                check(
                    unsafe { (self.api.cu_memset_d8_v2)(ptr, 0, bytes) },
                    "cuMemsetD8_v2(ephemeral)",
                )?;
                let n_u32 = (bytes / 4) as u32;
                if n_u32 > 0 {
                    let mut p_ptr = ptr;
                    let mut p_n = n_u32;
                    let mut p_out = self.d_zero_flag;
                    let mut params: [*mut c_void; 3] = [
                        &mut p_ptr as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                    ];
                    let grid = n_u32.div_ceil(256).clamp(1, 1024);
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_verify_zero,
                                grid,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "verify_zero_slab_kernel",
                    )?;
                }
                total_wiped += bytes;
            }

            check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize(wipe)",
            )?;
            let mut residual_or: u32 = 0;
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        &mut residual_or as *mut u32 as *mut c_void,
                        self.d_zero_flag,
                        4,
                    )
                },
                "dtoh gpu_residual_or",
            )?;
            Ok((total_wiped, residual_or))
        }

        fn launch_4p(
            &self,
            w: &GpuCore4P,
            d_xq: CuDevicePtr,
            d_as: CuDevicePtr,
            d_out: CuDevicePtr,
        ) -> Result<()> {
            let (mut w0, mut w1, mut w2, mut w3, mut rs, mut xq, mut asc, mut out, mut od, mut nb) = (
                w.d_w[0],
                w.d_w[1],
                w.d_w[2],
                w.d_w[3],
                w.d_steps,
                d_xq,
                d_as,
                d_out,
                w.out_dim,
                w.blocks_128,
            );
            let mut ps: [*mut c_void; 10] = [
                &mut w0 as *mut _ as *mut c_void,
                &mut w1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut w3 as *mut _ as *mut c_void,
                &mut rs as *mut _ as *mut c_void,
                &mut xq as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut nb as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_gemv_4p,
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
                "gemv_4plane_core_0mul",
            )
        }

        fn launch_2p(
            &self,
            w: &GpuMlp2P,
            d_xq: CuDevicePtr,
            d_as: CuDevicePtr,
            d_out: CuDevicePtr,
        ) -> Result<()> {
            let (mut w1, mut w2, mut ws, mut xq, mut asc, mut out, mut od, mut nb) = (
                w.d_w1,
                w.d_w2,
                w.d_ws,
                d_xq,
                d_as,
                d_out,
                w.out_dim,
                w.blocks_128,
            );
            let mut ps: [*mut c_void; 8] = [
                &mut w1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void,
                &mut xq as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut nb as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_gemv_2p,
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
                "gemv_2plane_3to1_g128_0mul",
            )
        }

        fn launch_add(&self, d_dst: CuDevicePtr, d_src: CuDevicePtr, n: u32) -> Result<()> {
            let (mut a, mut b, mut c) = (d_dst, d_src, n);
            let mut ps: [*mut c_void; 3] = [
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut c as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_res_add,
                        n.div_ceil(256),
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
                "residual_add",
            )
        }

        fn launch_rmsnorm_q8(&self, d_x: CuDevicePtr, d_w: CuDevicePtr, n: u32) -> Result<()> {
            let (mut x, mut w, mut nn, mut eps, mut xn, mut xq, mut asc) = (
                d_x,
                d_w,
                n,
                self.rms_eps,
                self.d_xnorm,
                self.d_xq,
                self.d_act_scale,
            );
            let mut ps: [*mut c_void; 7] = [
                &mut x as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut nn as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut xn as *mut _ as *mut c_void,
                &mut xq as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_rmsnorm_q8,
                        1,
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
                "rmsnorm_quant_i8",
            )
        }

        pub fn forward_token(
            &self,
            token_id: u32,
            pos: usize,
            compute_logits: bool,
        ) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let vid = token_id.min(self.vocab_size - 1);
            // 1. Embed
            {
                let (mut e, mut s, mut v, mut d, mut o) =
                    (self.d_embed_q8, self.d_embed_scales, vid, self.d, self.d_h);
                let mut ps: [*mut c_void; 5] = [
                    &mut e as *mut _ as *mut c_void,
                    &mut s as *mut _ as *mut c_void,
                    &mut v as *mut _ as *mut c_void,
                    &mut d as *mut _ as *mut c_void,
                    &mut o as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_embed,
                            1,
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
                    "embed",
                )?;
            }

            let qfn = if self.apply_h128 {
                self.fn_fwht_q8
            } else {
                self.fn_q8_g128
            };
            let nb_d = self.d / 128;
            let nb_ff = self.ff / 128;
            let gqa_rep = self.n_h / self.n_kv;
            let seq_len = ((pos + 1) as u32).min(self.max_seq);
            let attn_scale = 1.0f32 / (self.hd as f32).sqrt();
            let smem_gqa = (self.max_seq + 4) * 4;

            for layer in &self.layers {
                // Attention
                self.launch_rmsnorm_q8(self.d_h, layer.d_in_norm, self.d)?;
                self.launch_4p(&layer.q_proj, self.d_xq, self.d_act_scale, self.d_q)?;
                self.launch_4p(&layer.k_proj, self.d_xq, self.d_act_scale, self.d_k)?;
                self.launch_4p(&layer.v_proj, self.d_xq, self.d_act_scale, self.d_v)?;
                self.launch_add(self.d_q, layer.d_q_bias, layer.q_proj.out_dim)?;
                self.launch_add(self.d_k, layer.d_k_bias, layer.k_proj.out_dim)?;
                self.launch_add(self.d_v, layer.d_v_bias, layer.v_proj.out_dim)?;

                // RoPE + KV cache push
                {
                    let (
                        mut pq,
                        mut pk,
                        mut pv,
                        mut pc,
                        mut psin,
                        mut kvk,
                        mut kvv,
                        mut nh,
                        mut nkv,
                        mut hd,
                        mut ms,
                        mut ppos,
                    ) = (
                        self.d_q,
                        self.d_k,
                        self.d_v,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        layer.d_kv_k,
                        layer.d_kv_v,
                        self.n_h,
                        self.n_kv,
                        self.hd,
                        self.max_seq,
                        pos as u32,
                    );
                    let mut ps: [*mut c_void; 12] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut psin as *mut _ as *mut c_void,
                        &mut kvk as *mut _ as *mut c_void,
                        &mut kvv as *mut _ as *mut c_void,
                        &mut nh as *mut _ as *mut c_void,
                        &mut nkv as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut ms as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_rope_kv,
                                1,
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
                        "rope_kv",
                    )?;
                }

                // GQA Attention
                {
                    let (
                        mut pq,
                        mut kvk,
                        mut kvv,
                        mut pout,
                        mut rep,
                        mut hd,
                        mut ms,
                        mut sl,
                        mut sc,
                    ) = (
                        self.d_q,
                        layer.d_kv_k,
                        layer.d_kv_v,
                        self.d_attn_out,
                        gqa_rep,
                        self.hd,
                        self.max_seq,
                        seq_len,
                        attn_scale,
                    );
                    let mut ps: [*mut c_void; 9] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut kvk as *mut _ as *mut c_void,
                        &mut kvv as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut rep as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut ms as *mut _ as *mut c_void,
                        &mut sl as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_gqa,
                                self.n_h,
                                1,
                                1,
                                128,
                                1,
                                1,
                                smem_gqa,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "gqa",
                    )?;
                }

                // o_proj (4P Core) + residual
                {
                    let (mut px, mut pxq, mut pas, mut pn) =
                        (self.d_attn_out, self.d_xq, self.d_act_scale, self.d);
                    let mut ps: [*mut c_void; 4] = [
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
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "q8_tok_o",
                    )?;
                }
                self.launch_4p(&layer.o_proj, self.d_xq, self.d_act_scale, self.d_o_out)?;
                self.launch_add(self.d_h, self.d_o_out, self.d)?;

                // Rotated 2-Plane 3:1 SwiGLU MLP
                self.launch_rmsnorm_q8(self.d_h, layer.d_post_norm, self.d)?;
                {
                    let (mut px, mut pxq, mut pas, mut pnb) =
                        (self.d_xnorm, self.d_xq, self.d_xas, nb_d);
                    let mut ps: [*mut c_void; 4] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pxq as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pnb as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                qfn,
                                nb_d,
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
                        "fwht_in",
                    )?;
                }
                self.launch_2p(&layer.gate_proj, self.d_xq, self.d_xas, self.d_gate)?;
                self.launch_2p(&layer.up_proj, self.d_xq, self.d_xas, self.d_up)?;
                {
                    let (mut pg, mut pu, mut pm, mut pn) =
                        (self.d_gate, self.d_up, self.d_mid, self.ff);
                    let mut ps: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_silu_mul,
                                self.ff.div_ceil(256),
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
                {
                    let (mut px, mut pxq, mut pas, mut pnb) =
                        (self.d_mid, self.d_mq, self.d_mas, nb_ff);
                    let mut ps: [*mut c_void; 4] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pxq as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pnb as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                qfn,
                                nb_ff,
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
                        "fwht_mid",
                    )?;
                }
                self.launch_2p(&layer.down_proj, self.d_mq, self.d_mas, self.d_down_out)?;
                self.launch_add(self.d_h, self.d_down_out, self.d)?;
            }

            if !compute_logits {
                return Ok(Vec::new());
            }

            self.launch_rmsnorm_q8(self.d_h, self.d_final_norm, self.d)?;
            {
                let (mut pe, mut ps_, mut pxn, mut plog, mut pv, mut pd) = (
                    self.d_embed_q8,
                    self.d_embed_scales,
                    self.d_xnorm,
                    self.d_logits,
                    self.vocab_size,
                    self.d,
                );
                let mut ps: [*mut c_void; 6] = [
                    &mut pe as *mut _ as *mut c_void,
                    &mut ps_ as *mut _ as *mut c_void,
                    &mut pxn as *mut _ as *mut c_void,
                    &mut plog as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_lm_head,
                            self.vocab_size.div_ceil(8),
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
                    "lm_head",
                )?;
            }
            check(unsafe { (self.api.cu_ctx_synchronize)() }, "sync")?;
            let mut host = vec![0.0f32; self.vocab_size as usize];
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        host.as_mut_ptr() as *mut c_void,
                        self.d_logits,
                        host.len() * 4,
                    )
                },
                "dtoh_logits",
            )?;
            Ok(host)
        }
    }

    impl Drop for Qwen2V2GpuEngine {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                for &p in &self.all_allocs {
                    let _ = (self.api.cu_mem_free_v2)(p);
                }
                let _ = (self.api.cu_module_unload)(self.mod_base);
                let _ = (self.api.cu_module_unload)(self.mod_mp);
                let _ = (self.api.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
mod gpu_qwen2 {
    use super::*;

    pub struct Qwen2V2GpuEngine {
        pub device_name: String,
    }

    unsafe impl Send for Qwen2V2GpuEngine {}

    impl Qwen2V2GpuEngine {
        pub fn try_new(_model: &LoadedQwen2V2Model, _max_seq: usize) -> Result<Option<Self>> {
            Ok(None)
        }

        pub fn wipe_session_vram(&self) -> Result<(usize, u32)> {
            Ok((0, 0))
        }

        pub fn forward_token(
            &self,
            _token_id: u32,
            _pos: usize,
            _compute_logits: bool,
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable")
        }
    }
}

pub use gpu_qwen2::Qwen2V2GpuEngine;

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

/// High-level greedy generator + optional BF16 reference logit parity check.
pub fn run_qwen2_v2_prompt(
    model: &LoadedQwen2V2Model,
    prompt: &str,
    max_tokens: usize,
    max_seq: usize,
    raw: bool,
    check_logits_path: Option<&Path>,
) -> Result<(Qwen2V2Receipt, Option<serde_json::Value>)> {
    let formatted = if raw || prompt.contains("<|im_start|>") {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    };
    let prompt_ids = model.tokenizer.encode(&formatted);
    if prompt_ids.is_empty() {
        bail!("empty prompt token sequence");
    }

    let gpu_opt = Qwen2V2GpuEngine::try_new(model, max_seq)?;
    let mut cpu_opt = if gpu_opt.is_none() {
        Some(Qwen2V2CpuEngine::new(model, max_seq))
    } else {
        None
    };
    let backend = match &gpu_opt {
        Some(g) => format!("rust-qwen2-v2-ptx75-0mul ({})", g.device_name),
        None => format!(
            "rust-qwen2-v2-cpu ({})",
            crate::kernels::active_zero_mul_backend()
        ),
    };

    let t_pre = Instant::now();
    let mut logits = Vec::new();
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        let want = pos + 1 == prompt_ids.len();
        logits = match &gpu_opt {
            Some(g) => g.forward_token(tid, pos, want)?,
            None => cpu_opt.as_mut().unwrap().forward_token(tid, pos, want),
        };
    }
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let parity_json = if let Some(ref_path) = check_logits_path {
        let raw_ref = std::fs::read(ref_path)?;
        let ref_f32: Vec<f32> = raw_ref
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (snr_db, cos) = snr_cos_f32(&ref_f32, &logits);
        let ref_top1 = argmax_f32(&ref_f32);
        let got_top1 = argmax_f32(&logits);
        Some(serde_json::json!({
            "logits_snr_db": snr_db,
            "logits_cos": cos,
            "ref_top1_id": ref_top1,
            "got_top1_id": got_top1,
            "top1_match": ref_top1 == got_top1,
            "ref_top1_text": model.tokenizer.decode(&[ref_top1], false),
            "got_top1_text": model.tokenizer.decode(&[got_top1], false),
        }))
    } else {
        None
    };

    let mut gen_ids = Vec::with_capacity(max_tokens);
    let mut pos = prompt_ids.len();
    let t_dec = Instant::now();
    for step in 0..max_tokens {
        let next = argmax_f32(&logits);
        if next == model.tokenizer.eos_id || next == model.tokenizer.eot_id {
            break;
        }
        gen_ids.push(next);
        if step + 1 == max_tokens || pos >= max_seq {
            break;
        }
        logits = match &gpu_opt {
            Some(g) => g.forward_token(next, pos, true)?,
            None => cpu_opt.as_mut().unwrap().forward_token(next, pos, true),
        };
        pos += 1;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let tok_s = if gen_ids.len() > 1 && decode_ms > 0.0 {
        ((gen_ids.len() - 1) as f64) / (decode_ms / 1000.0)
    } else if !gen_ids.is_empty() && decode_ms > 0.0 {
        (gen_ids.len() as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };

    let text = model.tokenizer.decode(&gen_ids, true);
    Ok((
        Qwen2V2Receipt {
            text,
            token_ids: gen_ids.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            prefill_ms: (prefill_ms * 100.0).round() / 100.0,
            decode_ms: (decode_ms * 100.0).round() / 100.0,
            decode_tok_per_sec: (tok_s * 10.0).round() / 10.0,
            backend,
        },
        parity_json,
    ))
}

pub struct MountedCartridgeV2 {
    pub cartridge_id: String,
    pub version: String,
    pub cart_sha256: String,
    pub mount_ms: f64,
    pub dsl_bytes: usize,
    pub mlock_protected: bool,
    pub unpacked: UnpackedCartridge,
    pub dsl_arena: MlockedArena,
    pub routing_arena: MlockedArena,
    pub tpatch_v1: Option<DecodedTernaryPatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen2V2ChatResult {
    pub receipt: Qwen2V2Receipt,
    pub gpu_vram_wiped_bytes: usize,
    pub gpu_residual_or: u32,
    pub vram_wipe_verified: bool,
    pub mounted_cartridge_id: Option<String>,
}

/// Persistent `Qwen2V2` inference session holding GPU weights warm across OpenAI requests,
/// supporting zero-restart `.cart` hot-swap and per-request hardware-verified GPU VRAM amnesia.
pub struct Qwen2V2Session {
    pub model: LoadedQwen2V2Model,
    gpu: Option<Qwen2V2GpuEngine>,
    pub max_seq: usize,
    pub mounted: Option<MountedCartridgeV2>,
    pub total_requests: u64,
    pub last_gpu_vram_wiped_bytes: usize,
    pub last_gpu_residual_or: Option<u32>,
}

impl Qwen2V2Session {
    pub fn new(model: LoadedQwen2V2Model, max_seq: usize, pref: DevicePreference) -> Result<Self> {
        let gpu = match pref {
            DevicePreference::Cpu => None,
            DevicePreference::Cuda => Some(
                Qwen2V2GpuEngine::try_new(&model, max_seq)?
                    .context("CUDA driver unavailable for --device cuda")?,
            ),
            DevicePreference::Auto => Qwen2V2GpuEngine::try_new(&model, max_seq)?,
        };
        Ok(Self {
            model,
            gpu,
            max_seq,
            mounted: None,
            total_requests: 0,
            last_gpu_vram_wiped_bytes: 0,
            last_gpu_residual_or: None,
        })
    }

    pub fn is_cuda_active(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn active_backend_name(&self) -> String {
        match &self.gpu {
            Some(g) => format!("rust-qwen2-v2-ptx75-0mul ({})", g.device_name),
            None => format!(
                "rust-qwen2-v2-cpu ({})",
                crate::kernels::active_zero_mul_backend()
            ),
        }
    }

    pub fn mount_cartridge(
        &mut self,
        raw_cart: &[u8],
    ) -> Result<(String, String, String, f64, usize, bool)> {
        if self.mounted.is_some() {
            let _ = self.evict_cartridge();
        }
        let t0 = Instant::now();
        let unpacked = verify_and_unpack_cartridge(raw_cart, None, None)?;
        let cartridge_id = unpacked.manifest.cartridge_id.clone();
        let version = unpacked.manifest.version.clone();
        let cart_sha256 = unpacked.cart_sha256.clone();
        let dsl_bytes = unpacked.invariants_dsl_yaml_bytes.len();
        let dsl_arena = MlockedArena::from_slice(&unpacked.invariants_dsl_yaml_bytes);
        let routing_arena = MlockedArena::from_slice(&unpacked.routing_prof_bytes);
        let mlock_protected = dsl_arena.is_mlocked() || routing_arena.is_mlocked();
        let tpatch_v1 = if unpacked.skill_158b_tpatch_bytes.starts_with(TPATCH_MAGIC) {
            decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes).ok()
        } else {
            None
        };
        let mount_ms = (t0.elapsed().as_micros() as f64) / 1000.0;
        self.mounted = Some(MountedCartridgeV2 {
            cartridge_id: cartridge_id.clone(),
            version: version.clone(),
            cart_sha256: cart_sha256.clone(),
            mount_ms,
            dsl_bytes,
            mlock_protected,
            unpacked,
            dsl_arena,
            routing_arena,
            tpatch_v1,
        });
        Ok((
            cartridge_id,
            version,
            cart_sha256,
            mount_ms,
            dsl_bytes,
            mlock_protected,
        ))
    }

    pub fn evict_cartridge(&mut self) -> AmnesiaReceipt {
        let base_anchor = self.model.sha256.clone();
        let (gpu_wiped, gpu_res_or) = if let Some(g) = &self.gpu {
            g.wipe_session_vram().unwrap_or((0, 0xFFFF_FFFF))
        } else {
            (0, 0)
        };
        self.last_gpu_vram_wiped_bytes = gpu_wiped;
        self.last_gpu_residual_or = Some(gpu_res_or);

        if let Some(mut m) = self.mounted.take() {
            let (dsl_wiped, dsl_or) = m.dsl_arena.wipe_and_verify();
            let (rt_wiped, rt_or) = m.routing_arena.wipe_and_verify();
            let mut patch = m.tpatch_v1.take().unwrap_or(DecodedTernaryPatch {
                metadata: serde_json::json!({}),
                num_layers: 0,
                payload_bytes: 0,
                total_trits: 0,
                nonzero_trits: 0,
                sparsity_zero_pct: 0.0,
                layers: Vec::new(),
            });
            let mut rec = CryptographicAmnesiaGuard::wipe(
                &mut m.unpacked,
                &mut patch,
                base_anchor.as_bytes(),
            );
            rec.zeroed_bytes += dsl_wiped + rt_wiped;
            rec.residual_byte_or |= dsl_or | rt_or;
            rec.gpu_vram_wiped_bytes = gpu_wiped;
            rec.gpu_residual_or = gpu_res_or;
            rec
        } else {
            let prefix = sha256_hex(base_anchor.as_bytes())
                .chars()
                .take(16)
                .collect();
            AmnesiaReceipt {
                wipe_us: 0,
                wipe_ms: 0.0,
                zeroed_trits: 0,
                zeroed_bytes: 0,
                residual_trit_sum: 0,
                residual_byte_or: 0,
                mlock_protected: cfg!(target_os = "linux"),
                base_sha256_intact: true,
                base_sha256_prefix: prefix,
                gpu_vram_wiped_bytes: gpu_wiped,
                gpu_residual_or: gpu_res_or,
            }
        }
    }

    pub fn chat_completions(
        &mut self,
        messages: &[(String, String)],
        max_tokens: usize,
        wipe_after: bool,
        use_cartridge_context: bool,
    ) -> Result<Qwen2V2ChatResult> {
        let mut formatted = String::new();
        if use_cartridge_context {
            if let Some(m) = &self.mounted {
                if let Ok(dsl_text) = std::str::from_utf8(m.dsl_arena.as_slice()) {
                    let snippet: String = dsl_text.chars().take(512).collect();
                    if !snippet.trim().is_empty() {
                        formatted.push_str(&format!(
                            "<|im_start|>system\nMounted cartridge ({} v{}) policy context:\n{}<|im_end|>\n",
                            m.cartridge_id, m.version, snippet
                        ));
                    }
                }
            }
        }
        for (role, content) in messages {
            let r = match role.trim().to_ascii_lowercase().as_str() {
                "system" => "system",
                "assistant" => "assistant",
                _ => "user",
            };
            formatted.push_str(&format!("<|im_start|>{r}\n{content}<|im_end|>\n"));
        }
        formatted.push_str("<|im_start|>assistant\n");

        let mut prompt_ids = self.model.tokenizer.encode(&formatted);
        if prompt_ids.is_empty() {
            bail!("empty prompt token sequence");
        }

        let gen_budget = max_tokens.clamp(1, (self.max_seq / 2).max(1));
        let max_prompt = self.max_seq.saturating_sub(gen_budget.min(64)).max(1);
        if prompt_ids.len() > max_prompt {
            let head_n = max_prompt / 3;
            let tail_n = max_prompt - head_n;
            let mut trimmed = Vec::with_capacity(max_prompt);
            trimmed.extend_from_slice(&prompt_ids[..head_n]);
            trimmed.extend_from_slice(&prompt_ids[prompt_ids.len() - tail_n..]);
            prompt_ids = trimmed;
        }

        let backend = self.active_backend_name();
        let mut cpu_opt = if self.gpu.is_none() {
            Some(Qwen2V2CpuEngine::new(&self.model, self.max_seq))
        } else {
            None
        };

        let t_pre = Instant::now();
        let mut logits = Vec::new();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let want = pos + 1 == prompt_ids.len();
            logits = match &self.gpu {
                Some(g) => g.forward_token(tid, pos, want)?,
                None => cpu_opt.as_mut().unwrap().forward_token(tid, pos, want),
            };
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut gen_ids = Vec::with_capacity(gen_budget);
        let mut pos = prompt_ids.len();
        let t_dec = Instant::now();
        for step in 0..gen_budget {
            let next = argmax_f32(&logits);
            if next == self.model.tokenizer.eos_id || next == self.model.tokenizer.eot_id {
                break;
            }
            gen_ids.push(next);
            if step + 1 == gen_budget || pos >= self.max_seq {
                break;
            }
            logits = match &self.gpu {
                Some(g) => g.forward_token(next, pos, true)?,
                None => cpu_opt.as_mut().unwrap().forward_token(next, pos, true),
            };
            pos += 1;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let tok_s = if gen_ids.len() > 1 && decode_ms > 0.0 {
            ((gen_ids.len() - 1) as f64) / (decode_ms / 1000.0)
        } else if !gen_ids.is_empty() && decode_ms > 0.0 {
            (gen_ids.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let (gpu_vram_wiped_bytes, gpu_residual_or, vram_wipe_verified) = if wipe_after {
            if let Some(g) = &self.gpu {
                let (wiped, res_or) = g.wipe_session_vram()?;
                (wiped, res_or, wiped > 0 && res_or == 0)
            } else {
                if let Some(cpu) = cpu_opt.as_mut() {
                    let _ = cpu.wipe_session_cpu();
                }
                (0, 0, false)
            }
        } else {
            if let Some(cpu) = cpu_opt.as_mut() {
                let _ = cpu.wipe_session_cpu();
            }
            (0, 0, false)
        };

        self.total_requests += 1;
        if wipe_after && self.gpu.is_some() {
            self.last_gpu_vram_wiped_bytes = gpu_vram_wiped_bytes;
            self.last_gpu_residual_or = Some(gpu_residual_or);
        }

        let text = self.model.tokenizer.decode(&gen_ids, true);
        Ok(Qwen2V2ChatResult {
            receipt: Qwen2V2Receipt {
                text,
                token_ids: gen_ids.clone(),
                prompt_tokens: prompt_ids.len(),
                generated_tokens: gen_ids.len(),
                prefill_ms: (prefill_ms * 100.0).round() / 100.0,
                decode_ms: (decode_ms * 100.0).round() / 100.0,
                decode_tok_per_sec: (tok_s * 10.0).round() / 10.0,
                backend,
            },
            gpu_vram_wiped_bytes,
            gpu_residual_or,
            vram_wipe_verified,
            mounted_cartridge_id: self.mounted.as_ref().map(|m| m.cartridge_id.clone()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_v2_tiny_cpu_gpu_parity() {
        let (d, ff, n_h, n_kv, hd, vocab) = (128usize, 256usize, 2usize, 1usize, 64usize, 64usize);
        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| ((((i * 37 + seed * 13) % 1000) as f32) - 500.0) * 0.001)
                .collect()
        };
        let layer = LoadedQwen2Layer {
            input_layernorm: vec![1.0f32; d],
            post_attention_layernorm: vec![1.0f32; d],
            q_bias: (0..n_h * hd).map(|i| (i as f32) * 0.001).collect(),
            k_bias: (0..n_kv * hd).map(|i| (i as f32) * -0.001).collect(),
            v_bias: (0..n_kv * hd).map(|i| (i as f32) * 0.002).collect(),
            q_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_h * hd, d, 1), n_h * hd, d)
                .unwrap(),
            k_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_kv * hd, d, 2), n_kv * hd, d)
                .unwrap(),
            v_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_kv * hd, d, 3), n_kv * hd, d)
                .unwrap(),
            o_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(d, n_h * hd, 4), d, n_h * hd)
                .unwrap(),
            gate_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, 5), ff, d, 128).unwrap(),
            up_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, 6), ff, d, 128).unwrap(),
            down_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(d, ff, 7), d, ff, 128).unwrap(),
        };
        let tok_json = br#"{"added_tokens":[],"model":{"vocab":{"a":0,"b":1},"merges":[]}}"#;
        let model = LoadedQwen2V2Model {
            manifest: Tbase2Manifest {
                schema: "tbase02-test".to_string(),
                model_id: "tiny-qwen2-v2".to_string(),
                hidden_size: d,
                intermediate_size: ff,
                num_hidden_layers: 1,
                num_attention_heads: n_h,
                num_key_value_heads: n_kv,
                head_dim: hd,
                vocab_size: vocab,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                group_size: 128,
                apply_h128: true,
                effective_bpw: 3.5,
                tokenizer_json: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                embed_q8_scales: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                embed_q8_data: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                final_norm: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                layers: vec![],
            },
            sha256: "test".to_string(),
            tokenizer: BpeTokenizer::from_json_bytes(tok_json).unwrap(),
            embed_q8_scales: vec![0.02f32; vocab],
            embed_q8_data: (0..vocab * d)
                .map(|i| ((i % 200) as i32 - 100) as i8)
                .collect(),
            final_norm: vec![1.0f32; d],
            layers: vec![layer],
        };

        let mut cpu = Qwen2V2CpuEngine::new(&model, 32);
        let _ = cpu.forward_token(1, 0, false);
        let cpu_logits = cpu.forward_token(2, 1, true);

        if let Some(gpu) = Qwen2V2GpuEngine::try_new(&model, 32).unwrap() {
            let _ = gpu.forward_token(1, 0, false).unwrap();
            let gpu_logits = gpu.forward_token(2, 1, true).unwrap();
            let (snr, cos) = snr_cos_f32(&cpu_logits, &gpu_logits);
            assert!(
                snr > 45.0 && cos > 0.9999,
                "Qwen2V2 tiny CPU vs GPU mismatch: {snr} dB / cos={cos}"
            );
        }
    }

    #[test]
    fn qwen2_v2_gpu_vram_amnesia_verifies_zero() {
        let (d, ff, n_h, n_kv, hd, vocab) = (128usize, 256usize, 2usize, 1usize, 64usize, 64usize);
        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| ((((i * 37 + seed * 13) % 1000) as f32) - 500.0) * 0.001)
                .collect()
        };
        let layer = LoadedQwen2Layer {
            input_layernorm: vec![1.0f32; d],
            post_attention_layernorm: vec![1.0f32; d],
            q_bias: vec![0.0f32; n_h * hd],
            k_bias: vec![0.0f32; n_kv * hd],
            v_bias: vec![0.0f32; n_kv * hd],
            q_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_h * hd, d, 1), n_h * hd, d)
                .unwrap(),
            k_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_kv * hd, d, 2), n_kv * hd, d)
                .unwrap(),
            v_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(n_kv * hd, d, 3), n_kv * hd, d)
                .unwrap(),
            o_proj: Core4PlaneBalanced::quantize_from_f32(&mk_w(d, n_h * hd, 4), d, n_h * hd)
                .unwrap(),
            gate_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, 5), ff, d, 128).unwrap(),
            up_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, 6), ff, d, 128).unwrap(),
            down_proj: MultiPlane2P3to1::quantize_from_f32(&mk_w(d, ff, 7), d, ff, 128).unwrap(),
        };
        let tok_json = br#"{"added_tokens":[],"model":{"vocab":{"a":0,"b":1},"merges":[]}}"#;
        let model = LoadedQwen2V2Model {
            manifest: Tbase2Manifest {
                schema: "tbase02-test".to_string(),
                model_id: "tiny-qwen2-v2-amnesia".to_string(),
                hidden_size: d,
                intermediate_size: ff,
                num_hidden_layers: 1,
                num_attention_heads: n_h,
                num_key_value_heads: n_kv,
                head_dim: hd,
                vocab_size: vocab,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                group_size: 128,
                apply_h128: true,
                effective_bpw: 3.5,
                tokenizer_json: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                embed_q8_scales: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                embed_q8_data: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                final_norm: TbaseBlob {
                    offset: 0,
                    length: 0,
                },
                layers: vec![],
            },
            sha256: "test-amnesia".to_string(),
            tokenizer: BpeTokenizer::from_json_bytes(tok_json).unwrap(),
            embed_q8_scales: vec![0.02f32; vocab],
            embed_q8_data: (0..vocab * d)
                .map(|i| ((i % 200) as i32 - 100) as i8)
                .collect(),
            final_norm: vec![1.0f32; d],
            layers: vec![layer],
        };

        let mut session = Qwen2V2Session::new(model, 32, DevicePreference::Auto).unwrap();
        let res = session
            .chat_completions(&[("user".to_string(), "ab".to_string())], 4, true, false)
            .unwrap();
        assert!(res.receipt.generated_tokens > 0);
        if session.is_cuda_active() {
            assert!(res.gpu_vram_wiped_bytes > 0);
            assert_eq!(res.gpu_residual_or, 0);
            assert!(res.vram_wipe_verified);
        }
    }
}
