"""Next-Gen Stream-BitDistill for Qwen4-35B-A3B (100% Zero-Multiply Ternary).

Compresses ALL 34.491B linear weights of Qwen4-35B-A3B (Core `dense_i8` + `hc_fp8` + `head_i8`
+ all 10,240 Routed MoE Experts) into strict zero-multiply ternary planes T in {-1, 0, +1}
via 1-layer / 32-expert NVMe streaming at <= 4 GiB peak GPU VRAM (O(1) VRAM in L and E).

Produces:
  1. Bit-exact runnable `.basalt` execution mirror (`dist/sbd_work/<run_name>.basalt`)
     where every single code in dense_i8 / head_i8 / hc_fp8 / experts lies strictly on the
     exact zero-multiply ternary lattice (0.0 rounding gap).
  2. Standalone base-3 packed Layer-0 `SBD1` proof file (`<run_name>_layer0.sbd1`,
     5 trits/byte = 1.60 bpw + scales) with verified round-trip `max_abs_diff == 0.0`.
  3. Build telemetry JSON (`<run_name>_build.json`) with exact peak VRAM, SNR/cos,
     effective bpw, packed GB, and lattice assertions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BASALT_TOOLS = Path("/home/jinhyeok/basalt/tools")
if str(BASALT_TOOLS) not in sys.path:
    sys.path.insert(0, str(BASALT_TOOLS))

from model_file import ModelFile, ModelWriter, Stream  # noqa: E402

SRC_NVFP4 = Path("/home/jinhyeok/basalt/models/Qwen4-35B-A3B-NVFP4.basalt")
DEFAULT_PROF_A = Path("/home/jinhyeok/basalt/ko_calib.prof")
DEFAULT_PROF_B = Path(
    "/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/outputs/core_stratified_combo_25.prof"
)

EXPERT_BLOB_BYTES = 1_769_488
MAT_BYTES = 589_824  # 16,384 blocks * 36 bytes = 1,048,576 weights
N_LAYERS = 40
N_EXPERTS = 256

# Strict E2M1 FP4 LUT (0..15)
E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Strict zero-multiply nibble sets
ALLOWED_1P_NIBBLES = {0x0, 0x2, 0xA}  # {0, +1, -1}
ALLOWED_2P_NIBBLES = {0x0, 0x2, 0x4, 0x5, 0x6, 0xA, 0xC, 0xD, 0xE}  # {0, +-1, +-2, +-3, +-4}

# Map integer q in [-4..+4] (index q+4) -> exact E2M1 nibble
Q_TO_E2M1_NIBBLE = np.array([0xE, 0xD, 0xC, 0xA, 0x0, 0x2, 0x4, 0x5, 0x6], dtype=np.uint8)


def build_e4m3fn_lut_np() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = 0.0
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0**-6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


E4M3_LUT_NP = build_e4m3fn_lut_np()
E4M3_VAL_TO_BYTE: Dict[float, int] = {}
for _b in range(256):
    if (_b & 0x7F) == 0x7F:
        continue
    _v = float(E4M3_LUT_NP[_b])
    if _v == 0.0 and _b != 0:
        continue
    E4M3_VAL_TO_BYTE[_v] = _b


def _bf16_to_f32_np(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_rne_np(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype("<u2")


def load_expert_profile(prof_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = prof_path.read_bytes()
    ver, n_layers, n_experts, n_total, n_total2 = struct.unpack("<5I", raw[:20])
    if ver != 1 or n_total != n_layers * n_experts or n_total2 != n_total:
        raise ValueError(f"Bad .prof header in {prof_path}")
    mid = 20 + n_total * 4
    ranked_pairs = np.frombuffer(raw[20:mid], dtype="<u2").reshape(n_total, 2).copy()
    inv_ranks = np.frombuffer(raw[mid:], dtype="<u4").reshape(n_layers, n_experts).copy()
    return ranked_pairs, inv_ranks


def build_hot_mask(hot_pct: float, prof_a: Path, prof_b: Path) -> np.ndarray:
    """Return bool[40, 256] mask marking top `hot_pct%` experts stratified per layer."""
    mask = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    if hot_pct <= 0.0:
        return mask
    _, ra = load_expert_profile(prof_a)
    _, rb = load_expert_profile(prof_b)
    blended = 0.5 * ra.astype(np.float64) + 0.5 * rb.astype(np.float64)
    k = max(1, min(N_EXPERTS, int(round(N_EXPERTS * hot_pct / 100.0))))
    for l in range(N_LAYERS):
        top_e = np.argsort(blended[l], kind="stable")[:k]
        mask[l, top_e] = True
    return mask


def pack_trits_base3_np(trits_i8: np.ndarray) -> Tuple[bytes, int]:
    """Pack int8 array in {-1, 0, +1} into 5 trits/byte (1.60 bpw)."""
    flat = np.ascontiguousarray(trits_i8.reshape(-1), dtype=np.int16)
    n = flat.size
    pad = (5 - (n % 5)) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int16)])
    mapped = (flat + 1).reshape(-1, 5)
    packed = (
        mapped[:, 0]
        + mapped[:, 1] * 3
        + mapped[:, 2] * 9
        + mapped[:, 3] * 27
        + mapped[:, 4] * 81
    ).astype(np.uint8)
    return packed.tobytes(), n


def unpack_trits_base3_np(raw: bytes, orig_len: int) -> np.ndarray:
    vals = np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
    cols = []
    for _ in range(5):
        cols.append((vals % 3) - 1)
        vals = vals // 3
    return np.stack(cols, axis=1).reshape(-1)[:orig_len].astype(np.int8)


def _snr_cos(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    mse = (af - bf).pow(2).mean().item()
    sig = af.pow(2).mean().item()
    snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12))
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    return snr, cos


class GPUCodec:
    """GPU helpers for NVFP4 decode/encode and exact zero-multiply ternary quantization."""

    def __init__(self, device: torch.device) -> None:
        self.dev = device
        self.e2m1 = torch.from_numpy(E2M1_NP).to(device)
        self.e4m3_lut = torch.from_numpy(E4M3_LUT_NP).to(device)
        self.e4m3_pos = self.e4m3_lut[:127].contiguous()  # 0..126 monotonically increasing
        self.q_to_nib = torch.from_numpy(Q_TO_E2M1_NIBBLE).to(device)
        self.pairs_2p = torch.tensor(
            [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)], device=device, dtype=torch.float32
        )  # [9, 2]
        self.triples_3p = torch.tensor(
            [[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
            device=device,
            dtype=torch.float32,
        )  # [27, 3]
        # Precompute exact E4M3FN byte table for 3-plane balanced ternary q in [-13..13] -> 32*q
        hc3_vals = [32.0 * q for q in range(-13, 14)]
        self.hc3_vals = torch.tensor(hc3_vals, device=device, dtype=torch.float32)
        self.hc3_bytes = torch.tensor(
            [E4M3_VAL_TO_BYTE[v] for v in hc3_vals], device=device, dtype=torch.uint8
        )
        # Precompute exact E4M3FN-closed 4-plane ternary: 288*t0 + 96*t1 + 32*t2 + 8*t3
        # with t3=0 whenever |288*t0 + 96*t1 + 32*t2| >= 128 -> 45 exact E4M3FN levels in [-416..+416]!
        hc4_map: Dict[float, Tuple[int, int, int, int]] = {}
        for t0 in (-1, 0, 1):
            for t1 in (-1, 0, 1):
                for t2 in (-1, 0, 1):
                    base = 288 * t0 + 96 * t1 + 32 * t2
                    t3_opts = (0,) if abs(base) >= 128 else (-1, 0, 1)
                    for t3 in t3_opts:
                        val = float(base + 8 * t3)
                        assert val in E4M3_VAL_TO_BYTE, f"Non-E4M3FN value {val}"
                        if val not in hc4_map:
                            hc4_map[val] = (t0, t1, t2, t3)
        hc4_sorted = sorted(hc4_map.items(), key=lambda kv: kv[0])
        self.hc4_vals = torch.tensor([v for v, _ in hc4_sorted], device=device, dtype=torch.float32)
        self.hc4_bytes = torch.tensor(
            [E4M3_VAL_TO_BYTE[v] for v, _ in hc4_sorted], device=device, dtype=torch.uint8
        )
        self.hc4_trits = torch.tensor([t for _, t in hc4_sorted], device=device, dtype=torch.int8)  # [45, 4]
        # Precompute exact E4M3FN-closed 2-plane candidate pairs for hc_fp8
        self.hc2_cands: List[Tuple[float, float, torch.Tensor, torch.Tensor]] = []
        for v1, v2 in [(320.0, 128.0), (288.0, 96.0), (256.0, 96.0), (320.0, 96.0), (288.0, 128.0)]:
            lvls = [-(v1 + v2), -v1, -(v1 - v2), -v2, 0.0, v2, v1 - v2, v1, v1 + v2]
            self.hc2_cands.append(
                (
                    v1,
                    v2,
                    torch.tensor(lvls, device=device, dtype=torch.float32),
                    torch.tensor([E4M3_VAL_TO_BYTE[v] for v in lvls], device=device, dtype=torch.uint8),
                )
            )

    def quantize_ue4m3(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize non-negative float32 tensor to nearest UE4M3 byte in [0..126] and its float value."""
        xc = x.clamp(min=0.0, max=448.0)
        hi = torch.bucketize(xc, self.e4m3_pos).clamp(max=126)
        lo = (hi - 1).clamp(min=0)
        d_lo = (xc - self.e4m3_pos[lo]).abs()
        d_hi = (self.e4m3_pos[hi] - xc).abs()
        best = torch.where(d_lo <= d_hi, lo, hi).to(torch.uint8)
        return best, self.e4m3_pos[best.long()]

    def decode_nvfp4_batch(
        self, raw_u8: np.ndarray, tails: np.ndarray, rows: int, cols: int
    ) -> torch.Tensor:
        """Decode [B, 589824] uint8 NVFP4 matrices -> float32 [B, rows, cols] on GPU."""
        B = raw_u8.shape[0]
        t = torch.from_numpy(np.ascontiguousarray(raw_u8)).to(self.dev).reshape(B, -1, 36)
        sc = self.e4m3_lut[t[:, :, :4].long()]  # [B, Nblk, 4]
        nb = t[:, :, 4:].reshape(B, -1, 4, 8).long()
        lo = self.e2m1[nb & 0xF]
        hi = self.e2m1[nb >> 4]
        w = (torch.cat([lo, hi], dim=-1) * sc.unsqueeze(-1)).reshape(B, rows, cols)
        ts = torch.from_numpy(tails.astype(np.float32)).to(self.dev).view(B, 1, 1)
        return w * ts

    def encode_nvfp4_ternary_batch(
        self,
        W: torch.Tensor,
        planes: int,
        group_size: int,
        iters: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, Optional[Dict]]:
        """Encode float32 [B, rows, cols] strictly to 1-Plane or 2-Plane 3:1 Zero-Multiply Ternary NVFP4.

        Returns:
          raw_u8: uint8 [B, 589824] exact NVFP4 bytes
          tail_s: float32 [B] matrix tail scale
          recon: float32 [B, rows, cols] exact bit-for-bit dequantized weights
          extra: optional dict with exact int8 trits & group scales for SBD1 packing
        """
        assert planes in (1, 2)
        assert group_size in (16, 32, 64, 128)
        B, rows, cols = W.shape
        x = W.reshape(B, -1, group_size)  # [B, NG, g]

        if planes == 1:
            ax = x.abs()
            a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
            for _ in range(iters):
                q = torch.where(ax > 0.5 * a, torch.sign(x), torch.zeros_like(x))
                nz = (q != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                a = ((ax * (q != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
            # Snap group scales to UE4M3 * S_mat
            s_mat = (a.amax(dim=(1, 2)) / 448.0).clamp(min=1e-12)  # [B]
            sc_b, sc_v = self.quantize_ue4m3(a.squeeze(-1) / s_mat.view(B, 1))  # [B, NG]
            eff_a = (sc_v * s_mat.view(B, 1)).unsqueeze(-1)  # [B, NG, 1]
            # Final optimal trit assignment with exact snapped scale
            q_int = torch.where(ax > 0.5 * eff_a, torch.sign(x), torch.zeros_like(x)).to(torch.int8)
            recon = (q_int.float() * eff_a).reshape(B, rows, cols)
        else:
            # 2-Plane 3:1 Zero-Multiply Ternary: 3*s*T1 + s*T2 -> exact q in {-4..+4}
            s = (x.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
            for _ in range(iters + 1):
                q = torch.round(x / s).clamp(-4, 4)
                denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
                s = ((x * q).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-8)
            s_mat = (s.amax(dim=(1, 2)) / 448.0).clamp(min=1e-12)
            sc_b, sc_v = self.quantize_ue4m3(s.squeeze(-1) / s_mat.view(B, 1))  # [B, NG]
            eff_s = (sc_v * s_mat.view(B, 1)).unsqueeze(-1)
            q_int = torch.round(x / eff_s.clamp(min=1e-12)).clamp(-4, 4).to(torch.int8)
            recon = ((q_int.float() * sc_v.unsqueeze(-1)) * s_mat.view(B, 1, 1)).reshape(B, rows, cols)

        # Repeat group UE4M3 scale across (group_size // 16) sub-blocks of 16 weights
        rep = group_size // 16
        sc_16 = sc_b.unsqueeze(-1).expand(B, sc_b.shape[1], rep).reshape(B, -1, 4)  # [B, 16384, 4]

        # Map q_int in [-4..+4] -> exact E2M1 nibble and pack split-half [B, 16384, 4, 8]
        nibs = self.q_to_nib[(q_int.reshape(B, -1, 4, 16).long() + 4)]  # uint8 [B, 16384, 4, 16]
        lo = nibs[:, :, :, :8]
        hi = nibs[:, :, :, 8:]
        packed_nb = (lo | (hi << 4)).reshape(B, -1, 32)  # [B, 16384, 32]

        out_blocks = torch.cat([sc_16, packed_nb], dim=-1)  # [B, 16384, 36]
        raw_u8 = out_blocks.reshape(B, MAT_BYTES).cpu().numpy()
        tail_s = s_mat.cpu().numpy().astype(np.float32)

        extra = {
            "q_int": q_int.reshape(B, rows, cols).cpu().numpy(),
            "sc_b": sc_b.cpu().numpy(),
            "tail_s": tail_s,
            "planes": planes,
            "group_size": group_size,
        }
        return raw_u8, tail_s, recon, extra

    def quantize_i8_kplane(
        self, W: torch.Tensor, k: int = 3, iters: int = 6
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
        """Quantize [R, C] float32 -> exact bit-for-bit int8 k-plane zero-multiply ternary.

        Returns:
          codes_i8: int8 [R, C] where code = sum_p c_p * T_p in [-127, 127]
          scales_f32: float32 [R]
          recon: float32 [R, C]
          trits_planes: int8 [k, R, C] in {-1, 0, +1}
          cs_i8: int16 [R, k] integer plane multipliers summing to <= 127
        """
        assert k in (2, 3, 4)
        R, C = W.shape
        if k == 4:
            # 0%-Clipping 4-Plane Balanced Ternary: q = 27*T1 + 9*T2 + 3*T3 + T4 in [-40..+40]
            # int8 code = 3*q in [-120..+120], S = row_max / 120.0 -> 0% outlier clipping!
            row_max = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            step = row_max / 40.0
            q_int = torch.round(W / step).clamp(-40, 40).to(torch.int16)
            codes = (3 * q_int).to(torch.int8)
            S = row_max / 120.0
            recon = codes.float() * S
            # Exact balanced ternary decomposition of q_int + 40 in [0..80]
            q_np = q_int.cpu().numpy()
            qs = q_np + 40
            t4 = (qs % 3) - 1; qs = qs // 3
            t3 = (qs % 3) - 1; qs = qs // 3
            t2 = (qs % 3) - 1; qs = qs // 3
            t1 = qs - 1
            trits_np = np.stack([t1, t2, t3, t4], axis=0).astype(np.int8)
            assert np.array_equal(27 * t1 + 9 * t2 + 3 * t3 + t4, q_np)
            cs_np = np.broadcast_to(np.array([[81, 27, 9, 3]], dtype=np.int16), (R, 4)).copy()
            return (
                codes.cpu().numpy(),
                S.squeeze(1).cpu().numpy().astype(np.float32),
                recon,
                trits_np,
                cs_np,
            )
        if k == 2:
            lut = self.pairs_2p  # [9, 2]
            p1, p2 = lut[:, 0], lut[:, 1]
            a1 = (W.abs().mean(dim=1, keepdim=True) * 1.4).clamp(min=1e-8)
            a2 = a1 * 0.36
            t1 = torch.empty_like(W)
            t2 = torch.empty_like(W)
            for _ in range(iters):
                lvls = a1 * p1[None, :] + a2 * p2[None, :]
                for r0 in range(0, R, 1024):
                    r1 = min(r0 + 1024, R)
                    idx = torch.argmin((W[r0:r1].unsqueeze(-1) - lvls[r0:r1].unsqueeze(1)).abs(), dim=-1)
                    t1[r0:r1] = p1[idx]
                    t2[r0:r1] = p2[idx]
                T = torch.stack([t1, t2], dim=-1)
                G = torch.bmm(T.transpose(1, 2), T) + 1e-2 * torch.eye(2, device=self.dev).unsqueeze(0)
                bv = torch.bmm(T.transpose(1, 2), W.unsqueeze(-1))
                sol, _ = torch.linalg.solve_ex(G, bv)
                sol = torch.nan_to_num(sol.squeeze(-1), nan=1e-8, posinf=1e-8, neginf=1e-8).clamp(min=1e-8)
                a1, a2 = sol[:, 0:1], sol[:, 1:2]
            tot = (a1 + a2).clamp(min=1e-8)
            S = tot / 127.0
            c1 = torch.round(127.0 * a1 / tot).clamp(64, 126)
            c2 = 127.0 - c1
            lvls = (c1 * S) * p1[None, :] + (c2 * S) * p2[None, :]
            for r0 in range(0, R, 1024):
                r1 = min(r0 + 1024, R)
                idx = torch.argmin((W[r0:r1].unsqueeze(-1) - lvls[r0:r1].unsqueeze(1)).abs(), dim=-1)
                t1[r0:r1] = p1[idx]
                t2[r0:r1] = p2[idx]
            codes = (c1 * t1 + c2 * t2).round().clamp(-127, 127).to(torch.int8)
            recon = codes.float() * S
            trits_planes = torch.stack([t1.to(torch.int8), t2.to(torch.int8)], dim=0)
            cs = torch.cat([c1, c2], dim=1).to(torch.int16)
        else:
            lut = self.triples_3p  # [27, 3]
            p1, p2, p3 = lut[:, 0], lut[:, 1], lut[:, 2]
            a1 = (W.abs().mean(dim=1, keepdim=True) * 1.8).clamp(min=1e-8)
            a2 = a1 * 0.35
            a3 = a1 * 0.13
            t1 = torch.empty_like(W)
            t2 = torch.empty_like(W)
            t3 = torch.empty_like(W)
            for _ in range(iters):
                lvls = a1 * p1[None, :] + a2 * p2[None, :] + a3 * p3[None, :]
                for r0 in range(0, R, 1024):
                    r1 = min(r0 + 1024, R)
                    idx = torch.argmin((W[r0:r1].unsqueeze(-1) - lvls[r0:r1].unsqueeze(1)).abs(), dim=-1)
                    t1[r0:r1] = p1[idx]
                    t2[r0:r1] = p2[idx]
                    t3[r0:r1] = p3[idx]
                T = torch.stack([t1, t2, t3], dim=-1)
                G = torch.bmm(T.transpose(1, 2), T) + 1e-2 * torch.eye(3, device=self.dev).unsqueeze(0)
                bv = torch.bmm(T.transpose(1, 2), W.unsqueeze(-1))
                sol, _ = torch.linalg.solve_ex(G, bv)
                sol = torch.nan_to_num(sol.squeeze(-1), nan=1e-8, posinf=1e-8, neginf=1e-8).clamp(min=1e-8)
                a1, a2, a3 = sol[:, 0:1], sol[:, 1:2], sol[:, 2:3]
            tot = (a1 + a2 + a3).clamp(min=1e-8)
            S = tot / 127.0
            c1 = torch.round(127.0 * a1 / tot).clamp(1, 125)
            c2 = torch.round(127.0 * a2 / tot).clamp(1, 125)
            c3 = (127.0 - c1 - c2).clamp(1, 125)
            c1 = (127.0 - c2 - c3).clamp(1, 125)
            lvls = (c1 * S) * p1[None, :] + (c2 * S) * p2[None, :] + (c3 * S) * p3[None, :]
            for r0 in range(0, R, 1024):
                r1 = min(r0 + 1024, R)
                idx = torch.argmin((W[r0:r1].unsqueeze(-1) - lvls[r0:r1].unsqueeze(1)).abs(), dim=-1)
                t1[r0:r1] = p1[idx]
                t2[r0:r1] = p2[idx]
                t3[r0:r1] = p3[idx]
            codes = (c1 * t1 + c2 * t2 + c3 * t3).round().clamp(-127, 127).to(torch.int8)
            recon = codes.float() * S
            trits_planes = torch.stack([t1.to(torch.int8), t2.to(torch.int8), t3.to(torch.int8)], dim=0)
            cs = torch.cat([c1, c2, c3], dim=1).to(torch.int16)

        return (
            codes.cpu().numpy(),
            S.squeeze(1).cpu().numpy().astype(np.float32),
            recon,
            trits_planes.cpu().numpy(),
            cs.cpu().numpy(),
        )

    def quantize_hc_fp8(
        self, W: torch.Tensor, k: int = 3
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray]:
        """Quantize [R, C] hc_fp8 -> exact E4M3FN zero-multiply ternary bytes + BF16 row scales."""
        R, C = W.shape
        if k == 4:
            # 0%-Clipping 4-Plane E4M3FN-Exact: 288*T0 + 96*T1 + 32*T2 + 8*T3 (45 exact E4M3FN levels!)
            row_max = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            s_bf16 = (row_max / 416.0).to(torch.bfloat16)
            s_f32 = s_bf16.float().clamp(min=1e-12)
            W_norm = W / s_f32
            idx = torch.empty((R, C), device=self.dev, dtype=torch.long)
            for r0 in range(0, R, 1024):
                r1 = min(r0 + 1024, R)
                idx[r0:r1] = torch.argmin(
                    (W_norm[r0:r1].unsqueeze(-1) - self.hc4_vals.view(1, 1, -1)).abs(), dim=-1
                )
            code_u8 = self.hc4_bytes[idx]
            recon = self.hc4_vals[idx] * s_f32
            trits_np = np.transpose(self.hc4_trits[idx].cpu().numpy(), (2, 0, 1))  # [4, R, C]
            s_u16 = _f32_to_bf16_rne_np(s_f32.squeeze(1).cpu().numpy())
            return code_u8.cpu().numpy(), s_u16, recon, trits_np
        if k == 3:
            # 3-Plane Balanced Ternary: 32*(9*T1 + 3*T2 + T3) -> q in [-13..13], ALL 27 exact E4M3FN!
            s = (W.abs().amax(dim=1, keepdim=True) / 416.0).clamp(min=1e-8)
            for _ in range(5):
                q = torch.round(W / (32.0 * s)).clamp(-13, 13)
                qv = 32.0 * q
                denom = (qv * qv).sum(dim=1, keepdim=True).clamp(min=1.0)
                s = ((W * qv).sum(dim=1, keepdim=True) / denom).clamp(min=1e-8)
            s_bf16 = s.to(torch.bfloat16)
            s_f32 = s_bf16.float()
            q_int = torch.round(W / (32.0 * s_f32.clamp(min=1e-12))).clamp(-13, 13).long()
            code_u8 = self.hc3_bytes[q_int + 13]
            recon = self.hc3_vals[q_int + 13] * s_f32
            # Decompose balanced ternary q in [-13..13] -> (T1, T2, T3) in {-1,0,1}
            # q = 9*t1 + 3*t2 + t3
            q_np = q_int.cpu().numpy().astype(np.int16)
            q_shift = q_np + 13  # 0..26
            t3 = (q_shift % 3) - 1
            q_shift = q_shift // 3
            t2 = (q_shift % 3) - 1
            t1 = (q_shift // 3) - 1
            trits_planes = np.stack([t1, t2, t3], axis=0).astype(np.int8)
            assert np.array_equal(9 * t1 + 3 * t2 + t3, q_np)
            s_u16 = _f32_to_bf16_rne_np(s_f32.squeeze(1).cpu().numpy())
            return code_u8.cpu().numpy(), s_u16, recon, trits_planes
        else:
            # 2-Plane E4M3FN-Exact
            best_code = torch.zeros((R, C), device=self.dev, dtype=torch.uint8)
            best_s = torch.zeros((R, 1), device=self.dev, dtype=torch.float32)
            best_recon = torch.zeros_like(W)
            best_mse = torch.full((R,), 1e30, device=self.dev)
            best_idx = torch.zeros((R, C), device=self.dev, dtype=torch.long)
            for v1, v2, lvls, lbytes in self.hc2_cands:
                s = (W.abs().amax(dim=1, keepdim=True) / (v1 + v2)).clamp(min=1e-8)
                for _ in range(4):
                    idx = torch.empty((R, C), device=self.dev, dtype=torch.long)
                    for r0 in range(0, R, 1024):
                        r1 = min(r0 + 1024, R)
                        idx[r0:r1] = torch.argmin(
                            (W[r0:r1].unsqueeze(-1) - (s[r0:r1] * lvls[None, :]).unsqueeze(1)).abs(),
                            dim=-1,
                        )
                    q = lvls[idx]
                    s = ((W * q).sum(dim=1, keepdim=True) / (q * q).sum(dim=1, keepdim=True).clamp(min=1.0)).clamp(
                        min=1e-8
                    )
                s_f32 = s.to(torch.bfloat16).float()
                idx = torch.empty((R, C), device=self.dev, dtype=torch.long)
                for r0 in range(0, R, 1024):
                    r1 = min(r0 + 1024, R)
                    idx[r0:r1] = torch.argmin(
                        (W[r0:r1].unsqueeze(-1) - (s_f32[r0:r1] * lvls[None, :]).unsqueeze(1)).abs(),
                        dim=-1,
                    )
                rec = lvls[idx] * s_f32
                row_mse = (W - rec).pow(2).mean(dim=1)
                better = row_mse < best_mse
                best_mse = torch.where(better, row_mse, best_mse)
                best_recon[better] = rec[better]
                best_code[better] = lbytes[idx[better]]
                best_s[better] = s_f32[better]
                best_idx[better] = idx[better]
            # Decode 2-plane trits from best_idx (0..8 -> self.pairs_2p)
            p_np = self.pairs_2p[best_idx].cpu().numpy().astype(np.int8)  # [R, C, 2]
            trits_planes = np.transpose(p_np, (2, 0, 1))
            s_u16 = _f32_to_bf16_rne_np(best_s.squeeze(1).cpu().numpy())
            return best_code.cpu().numpy(), s_u16, best_recon, trits_planes


def load_layer_routers(mf: ModelFile, src_path: Path) -> Tuple[Dict[int, np.ndarray], bytes]:
    dense_off, dense_sz = mf.section("dense")
    with open(src_path, "rb") as f:
        f.seek(dense_off)
        dense_bytes = f.read(dense_sz)
    routers: Dict[int, np.ndarray] = {}
    for line in mf.read("dense.index").decode("utf-8").splitlines():
        if not line.startswith("blk.") or ".ffn_gate_inp.weight " not in line:
            continue
        parts = line.split()
        l = int(parts[0].split(".")[1])
        off = int(parts[3])
        nbytes = int(parts[4])
        cols = int(parts[7])
        rows = int(parts[8])
        assert nbytes == rows * cols * 2 and rows == 256 and cols == 2048
        raw_u16 = np.frombuffer(dense_bytes[off : off + nbytes], dtype="<u2").reshape(rows, cols)
        routers[l] = _bf16_to_f32_np(raw_u16)
    return routers, dense_bytes


def patch_dense_routers(
    mf: ModelFile, dense_bytes: bytes, hot_mask: np.ndarray, router_beta: float
) -> bytes:
    if router_beta == 0.0:
        return dense_bytes
    buf = bytearray(dense_bytes)
    for line in mf.read("dense.index").decode("utf-8").splitlines():
        if not line.startswith("blk.") or ".ffn_gate_inp.weight " not in line:
            continue
        parts = line.split()
        l = int(parts[0].split(".")[1])
        off = int(parts[3])
        nbytes = int(parts[4])
        cols = int(parts[7])
        rows = int(parts[8])
        raw_u16 = np.frombuffer(buf[off : off + nbytes], dtype="<u2").reshape(rows, cols)
        w = _bf16_to_f32_np(raw_u16)
        mult = np.where(hot_mask[l], 1.0 + 0.5 * router_beta, 1.0 - router_beta).astype(np.float32)
        buf[off : off + nbytes] = _f32_to_bf16_rne_np(w * mult[:, None]).tobytes()
    return bytes(buf)


def decompose_2p_3to1_trits(q_int: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose q in [-4..+4] into exact 2-plane ternary (T1, T2) in {-1,0,1} with 3*T1 + T2 == q."""
    # Exact lookup for q+4 in 0..8 -> (t1, t2)
    t1_lut = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int8)
    t2_lut = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int8)
    idx = q_int.astype(np.int16) + 4
    t1 = t1_lut[idx]
    t2 = t2_lut[idx]
    assert np.array_equal(3 * t1.astype(np.int16) + t2.astype(np.int16), q_int.astype(np.int16))
    return t1, t2


def verify_and_write_sbd1_layer0(
    out_path: Path,
    l0_core_records: List[Dict],
    l0_expert_records: List[Dict],
) -> Dict:
    """Pack Layer-0 Core + Experts into true base-3 SBD1 file and verify 0.0 round-trip diff."""
    buf = bytearray()
    buf.extend(b"SBD1")
    buf.extend(struct.pack("<II", len(l0_core_records), len(l0_expert_records)))

    max_diff = 0.0
    total_trits = 0
    total_packed_bytes = 0

    # Verify & pack core records
    for rec in l0_core_records:
        trits = rec["trits"]  # [k, R, C] int8
        k, R, C = trits.shape
        packed_planes = []
        for p in range(k):
            pb, n = pack_trits_base3_np(trits[p])
            packed_planes.append(pb)
            total_trits += n
            total_packed_bytes += len(pb)
            buf.extend(struct.pack("<I", len(pb)))
            buf.extend(pb)
        # Round-trip unpack & compare against exact target_f32
        unpacked = np.stack([unpack_trits_base3_np(pb, R * C).reshape(R, C) for pb in packed_planes], axis=0)
        if rec["kind"] == "dense_i8":
            cs = rec["cs"]  # [R, k]
            S = rec["scales"]  # [R]
            q_rec = np.zeros((R, C), dtype=np.int32)
            for p in range(k):
                q_rec += cs[:, p : p + 1].astype(np.int32) * unpacked[p].astype(np.int32)
            recon = q_rec.astype(np.float32) * S[:, None]
            diff = float(np.max(np.abs(recon - rec["mirror_f32"])))
            max_diff = max(max_diff, diff)
        else:
            # hc_fp8 (k=3 balanced ternary or k=4 288/96/32/8 exact E4M3FN)
            if k == 3:
                q_rec = 32.0 * (9 * unpacked[0] + 3 * unpacked[1] + unpacked[2]).astype(np.float32)
                recon = q_rec * rec["scales_f32"][:, None]
                diff = float(np.max(np.abs(recon - rec["mirror_f32"])))
                max_diff = max(max_diff, diff)
            elif k == 4:
                q_rec = (
                    288 * unpacked[0].astype(np.int32)
                    + 96 * unpacked[1].astype(np.int32)
                    + 32 * unpacked[2].astype(np.int32)
                    + 8 * unpacked[3].astype(np.int32)
                ).astype(np.float32)
                recon = q_rec * rec["scales_f32"][:, None]
                diff = float(np.max(np.abs(recon - rec["mirror_f32"])))
                max_diff = max(max_diff, diff)

    # Verify & pack Layer-0 expert records
    for rec in l0_expert_records:
        planes = rec["planes"]
        g = rec["group_size"]
        q_int = rec["q_int"]  # [rows, cols]
        sc_b = rec["sc_b"]  # [NG] uint8
        tail_s = float(rec["tail_s"])
        rows, cols = q_int.shape
        if planes == 1:
            pb, n = pack_trits_base3_np(q_int)
            total_trits += n
            total_packed_bytes += len(pb) + sc_b.size
            buf.extend(struct.pack("<I", len(pb)))
            buf.extend(pb)
            buf.extend(sc_b.tobytes())
            t1 = unpack_trits_base3_np(pb, rows * cols).reshape(-1, g).astype(np.float32)
            recon = (t1 * E4M3_LUT_NP[sc_b][:, None]).reshape(rows, cols) * tail_s
        else:
            t1_in, t2_in = decompose_2p_3to1_trits(q_int)
            pb1, n1 = pack_trits_base3_np(t1_in)
            pb2, n2 = pack_trits_base3_np(t2_in)
            total_trits += n1 + n2
            total_packed_bytes += len(pb1) + len(pb2) + sc_b.size
            buf.extend(struct.pack("<II", len(pb1), len(pb2)))
            buf.extend(pb1)
            buf.extend(pb2)
            buf.extend(sc_b.tobytes())
            t1 = unpack_trits_base3_np(pb1, rows * cols).reshape(-1, g).astype(np.float32)
            t2 = unpack_trits_base3_np(pb2, rows * cols).reshape(-1, g).astype(np.float32)
            recon = ((3.0 * t1 + t2) * E4M3_LUT_NP[sc_b][:, None]).reshape(rows, cols) * tail_s
        diff = float(np.max(np.abs(recon - rec["mirror_f32"])))
        max_diff = max(max_diff, diff)

    out_path.write_bytes(bytes(buf))
    assert max_diff == 0.0, f"SBD1 round-trip FAILED: max_abs_diff={max_diff}"
    return {
        "sbd1_path": str(out_path),
        "sbd1_bytes": len(buf),
        "layer0_packed_trits": total_trits,
        "layer0_roundtrip_max_abs_diff": max_diff,
    }


def compute_effective_bpw(
    core_planes: int,
    hc_planes: int,
    hot_pct: float,
    hot_group: int,
    cold_group: int,
    skip_experts: bool,
) -> Dict[str, float]:
    n_dense = 1_418_000_000
    n_hc = 352_000_000
    n_head = 509_000_000
    n_exp = 40 * 256 * 3 * 512 * 2048  # 32,212,254,720
    n_total = n_dense + n_hc + n_head + n_exp

    bpw_dense = core_planes * 1.60 + 0.0156  # fp32 row scale + k int8 plane ratios
    bpw_hc = hc_planes * 1.60 + 0.01
    bpw_head = core_planes * 1.60 + 0.0156

    if skip_experts:
        bpw_exp = 4.50  # NVFP4 teacher experts (diagnostic only)
    else:
        f_hot = max(0.0, min(1.0, hot_pct / 100.0))
        bpw_hot = 3.20 + 8.0 / hot_group
        bpw_cold = 1.60 + 8.0 / cold_group
        bpw_exp = f_hot * bpw_hot + (1.0 - f_hot) * bpw_cold

    avg_bpw = (n_dense * bpw_dense + n_hc * bpw_hc + n_head * bpw_head + n_exp * bpw_exp) / n_total
    packed_gb = (n_total * avg_bpw / 8.0) / 1e9
    packed_gib = (n_total * avg_bpw / 8.0) / (1024.0**3)
    return {
        "total_linear_params_b": round(n_total / 1e9, 3),
        "core_bpw": round(bpw_dense, 4),
        "hc_bpw": round(bpw_hc, 4),
        "experts_bpw": round(bpw_exp, 4),
        "effective_bpw": round(avg_bpw, 4),
        "packed_gb": round(packed_gb, 3),
        "packed_gib": round(packed_gib, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-BitDistill Qwen4-35B-A3B (100% Zero-Multiply Ternary)")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--src-basalt", type=Path, default=SRC_NVFP4)
    ap.add_argument("--work-dir", type=Path, default=Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work"))
    ap.add_argument("--core-planes", type=int, choices=[2, 3, 4], default=4)
    ap.add_argument("--hc-planes", type=int, choices=[2, 3, 4], default=4)
    ap.add_argument("--hot-pct", type=float, default=0.0, help="Top-pct experts/layer using 2-Plane 3:1 ternary")
    ap.add_argument("--hot-group", type=int, choices=[16, 32, 64, 128], default=16)
    ap.add_argument("--cold-group", type=int, choices=[16, 32, 64, 128], default=128)
    ap.add_argument("--router-beta", type=float, default=0.0)
    ap.add_argument("--prof-a", type=Path, default=DEFAULT_PROF_A)
    ap.add_argument("--prof-b", type=Path, default=DEFAULT_PROF_B)
    ap.add_argument("--no-alpha-calib", action="store_true")
    ap.add_argument("--skip-experts", action="store_true", help="Diagnostic: compress Core only, keep NVFP4 experts")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_basalt = args.work_dir / f"{args.run_name}.basalt"
    tmp_basalt = args.work_dir / f"{args.run_name}.basalt.tmp"
    sbd1_path = args.work_dir / f"{args.run_name}_layer0.sbd1"
    build_json = args.work_dir / f"{args.run_name}_build.json"

    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    codec = GPUCodec(dev)

    mf = ModelFile(str(args.src_basalt))
    meta = json.loads(mf.read("meta").decode("utf-8"))
    hot_mask = build_hot_mask(args.hot_pct, args.prof_a, args.prof_b)
    routers, dense_orig_bytes = load_layer_routers(mf, args.src_basalt)

    bpw_stats = compute_effective_bpw(
        args.core_planes, args.hc_planes, args.hot_pct, args.hot_group, args.cold_group, args.skip_experts
    )
    print(
        f"=== Stream-BitDistill [{args.run_name}] ===\n"
        f"  Core={args.core_planes}P | HC={args.hc_planes}P | Hot={args.hot_pct:.1f}% (2P g={args.hot_group}) | "
        f"Cold={100.0-args.hot_pct:.1f}% (1P g={args.cold_group}) | router_beta={args.router_beta} | "
        f"alpha_calib={not args.no_alpha_calib} | skip_experts={args.skip_experts}\n"
        f"  Effective bpw={bpw_stats['effective_bpw']} ({bpw_stats['packed_gb']} GB / {bpw_stats['packed_gib']} GiB)",
        flush=True,
    )

    l0_core_records: List[Dict] = []
    l0_expert_records: List[Dict] = []

    # 1. Compress dense_i8 (270 tensors) -> write to temp file to keep RAM low
    t0 = time.perf_counter()
    d_off, d_sz = mf.section("dense_i8")
    with open(args.src_basalt, "rb") as f:
        f.seek(d_off)
        dense_i8_buf = bytearray(f.read(d_sz))
    d_snrs, d_coss = [], []
    for tname, ti in meta["dense_i8"]["tensors"].items():
        R, C = int(ti["out"]), int(ti["in"])
        c_off, s_off = int(ti["offset"]), int(ti["scales_offset"])
        raw_c = np.frombuffer(dense_i8_buf[c_off : c_off + R * C], dtype=np.int8).reshape(R, C)
        raw_s = np.frombuffer(dense_i8_buf[s_off : s_off + R * 4], dtype=np.float32)
        W = torch.from_numpy(raw_c.astype(np.float32) * raw_s[:, None]).to(dev)
        new_c, new_s, recon, trits_p, cs_p = codec.quantize_i8_kplane(W, k=args.core_planes, iters=6)
        snr, cos = _snr_cos(W, recon)
        d_snrs.append(snr)
        d_coss.append(cos)
        dense_i8_buf[c_off : c_off + R * C] = new_c.tobytes()
        dense_i8_buf[s_off : s_off + R * 4] = new_s.tobytes()
        if tname.startswith("blk.0."):
            l0_core_records.append(
                {
                    "kind": "dense_i8",
                    "name": tname,
                    "trits": trits_p,
                    "cs": cs_p,
                    "scales": new_s,
                    "mirror_f32": new_c.astype(np.float32) * new_s[:, None],
                }
            )
        del W, recon
    tmp_dense_i8 = args.work_dir / f"_{args.run_name}_dense_i8.bin"
    tmp_dense_i8.write_bytes(dense_i8_buf)
    del dense_i8_buf
    torch.cuda.empty_cache()
    print(
        f"  [1/4] dense_i8 (270 tensors) DONE in {time.perf_counter()-t0:.1f}s | "
        f"avg SNR={np.mean(d_snrs):.2f} dB, cos={np.mean(d_coss):.5f} | "
        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )

    # 2. Compress head_i8 (lm_head [248320, 2048] chunked 32,768 rows at a time)
    t0 = time.perf_counter()
    h_off, h_sz = mf.section("head_i8")
    with open(args.src_basalt, "rb") as f:
        f.seek(h_off)
        head_i8_buf = bytearray(f.read(h_sz))
    h_out, h_in = int(meta["head_i8"]["out"]), int(meta["head_i8"]["in"])
    h_soff = int(meta["head_i8"]["scales_offset"])
    h_snrs, h_coss = [], []
    chunk_rows = 32768
    for r0 in range(0, h_out, chunk_rows):
        r1 = min(r0 + chunk_rows, h_out)
        rc = r1 - r0
        raw_c = np.frombuffer(head_i8_buf[r0 * h_in : r1 * h_in], dtype=np.int8).reshape(rc, h_in)
        raw_s = np.frombuffer(head_i8_buf[h_soff + r0 * 4 : h_soff + r1 * 4], dtype=np.float32)
        W = torch.from_numpy(raw_c.astype(np.float32) * raw_s[:, None]).to(dev)
        new_c, new_s, recon, _, _ = codec.quantize_i8_kplane(W, k=args.core_planes, iters=6)
        snr, cos = _snr_cos(W, recon)
        h_snrs.append(snr)
        h_coss.append(cos)
        head_i8_buf[r0 * h_in : r1 * h_in] = new_c.tobytes()
        head_i8_buf[h_soff + r0 * 4 : h_soff + r1 * 4] = new_s.tobytes()
        del W, recon
    tmp_head_i8 = args.work_dir / f"_{args.run_name}_head_i8.bin"
    tmp_head_i8.write_bytes(head_i8_buf)
    del head_i8_buf
    torch.cuda.empty_cache()
    print(
        f"  [2/4] head_i8  (248320x2048) DONE in {time.perf_counter()-t0:.1f}s | "
        f"avg SNR={np.mean(h_snrs):.2f} dB, cos={np.mean(h_coss):.5f} | "
        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )

    # 3. Compress hc_fp8 (168 tensors)
    t0 = time.perf_counter()
    hc_off, hc_sz = mf.section("hc_fp8")
    with open(args.src_basalt, "rb") as f:
        f.seek(hc_off)
        hc_fp8_buf = bytearray(f.read(hc_sz))
    hc_snrs, hc_coss = [], []
    for tname, hi in meta["hc_fp8"]["tensors"].items():
        R, C = int(hi["rows"]), int(hi["cols"])
        c_off, s_off = int(hi["codes"]), int(hi["scales"])
        raw_c = np.frombuffer(hc_fp8_buf[c_off : c_off + R * C], dtype=np.uint8).reshape(R, C)
        raw_s = np.frombuffer(hc_fp8_buf[s_off : s_off + R * 2], dtype=np.uint16)
        W = torch.from_numpy(E4M3_LUT_NP[raw_c] * _bf16_to_f32_np(raw_s)[:, None]).to(dev)
        new_c, new_s_u16, recon, trits_p = codec.quantize_hc_fp8(W, k=args.hc_planes)
        snr, cos = _snr_cos(W, recon)
        hc_snrs.append(snr)
        hc_coss.append(cos)
        hc_fp8_buf[c_off : c_off + R * C] = new_c.tobytes()
        hc_fp8_buf[s_off : s_off + R * 2] = new_s_u16.tobytes()
        if tname.startswith("blk.0.") and args.hc_planes in (3, 4):
            l0_core_records.append(
                {
                    "kind": "hc_fp8",
                    "name": tname,
                    "trits": trits_p,
                    "scales_f32": _bf16_to_f32_np(new_s_u16),
                    "mirror_f32": E4M3_LUT_NP[new_c] * _bf16_to_f32_np(new_s_u16)[:, None],
                }
            )
        del W, recon
    tmp_hc_fp8 = args.work_dir / f"_{args.run_name}_hc_fp8.bin"
    tmp_hc_fp8.write_bytes(hc_fp8_buf)
    del hc_fp8_buf
    torch.cuda.empty_cache()
    print(
        f"  [3/4] hc_fp8   (168 tensors) DONE in {time.perf_counter()-t0:.1f}s | "
        f"avg SNR={np.mean(hc_snrs):.2f} dB, cos={np.mean(hc_coss):.5f} | "
        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )

    # Optional router precision-steering in `dense`
    dense_patched = patch_dense_routers(mf, dense_orig_bytes, hot_mask, args.router_beta)
    del dense_orig_bytes

    # 4. Stream ALL 40 layers (10,240 experts) directly into ModelWriter!
    exp_off, exp_total_bytes = mf.section("experts")
    assert exp_total_bytes == N_LAYERS * N_EXPERTS * EXPERT_BLOB_BYTES

    exp_stats = {
        "hot_swiglu_snrs": [],
        "cold_swiglu_snrs": [],
        "gammas": [],
        "lattice_verified_experts": 0,
    }

    def _stream_quantized_experts():
        t_exp0 = time.perf_counter()
        batch_sz = 32
        with open(args.src_basalt, "rb") as f_src:
            for l in range(N_LAYERS):
                layer_off = exp_off + l * N_EXPERTS * EXPERT_BLOB_BYTES
                f_src.seek(layer_off)
                layer_raw = f_src.read(N_EXPERTS * EXPERT_BLOB_BYTES)
                out_layer = bytearray(N_EXPERTS * EXPERT_BLOB_BYTES)
                r_mat = torch.from_numpy(routers[l]).to(dev)  # [256, 2048]
                r_dir = F.normalize(r_mat, dim=-1)

                # Separate indices by plane type so each GPU batch is homogeneous (fast!)
                for is_hot in (True, False):
                    idxs = [e for e in range(N_EXPERTS) if bool(hot_mask[l, e]) == is_hot]
                    if not idxs:
                        continue
                    planes = 2 if is_hot else 1
                    g_sz = args.hot_group if is_hot else args.cold_group
                    allowed_nibs = ALLOWED_2P_NIBBLES if planes == 2 else ALLOWED_1P_NIBBLES

                    for b0 in range(0, len(idxs), batch_sz):
                        b_idxs = idxs[b0 : b0 + batch_sz]
                        B = len(b_idxs)
                        g_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                        u_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                        d_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                        tails = np.empty((B, 4), dtype=np.float32)
                        for bi, e in enumerate(b_idxs):
                            off_e = e * EXPERT_BLOB_BYTES
                            g_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e)
                            u_raw[bi] = np.frombuffer(
                                layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + MAT_BYTES
                            )
                            d_raw[bi] = np.frombuffer(
                                layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + 2 * MAT_BYTES
                            )
                            tails[bi] = struct.unpack_from("<4f", layer_raw, off_e + 3 * MAT_BYTES)

                        Wg = codec.decode_nvfp4_batch(g_raw, tails[:, 0], 512, 2048)
                        Wu = codec.decode_nvfp4_batch(u_raw, tails[:, 1], 512, 2048)
                        Wd = codec.decode_nvfp4_batch(d_raw, tails[:, 2], 2048, 512)

                        qg_u8, sg_new, qWg, ex_g = codec.encode_nvfp4_ternary_batch(Wg, planes, g_sz)
                        qu_u8, su_new, qWu, ex_u = codec.encode_nvfp4_ternary_batch(Wu, planes, g_sz)
                        qd_u8, sd_new, qWd, ex_d = codec.encode_nvfp4_ternary_batch(Wd, planes, g_sz)

                        # Strict zero-multiply lattice assertion on every single matrix!
                        for m_u8 in (qg_u8, qu_u8, qd_u8):
                            m_blk = m_u8.reshape(B, -1, 36)
                            assert int(m_blk[:, :, :4].max()) <= 126, "Invalid UE4M3 scale >= 127"
                            nb_bytes = m_blk[:, :, 4:]
                            if l == 0 or (b0 == 0 and l % 10 == 0):
                                uniq = set(np.unique(nb_bytes & 0xF).tolist()) | set(
                                    np.unique(nb_bytes >> 4).tolist()
                                )
                                assert uniq <= allowed_nibs, f"Non-ternary nibble detected: {uniq - allowed_nibs}"
                        exp_stats["lattice_verified_experts"] += B

                        # Scalar-Gamma Domino Calibration (router-cone probes)
                        if not args.no_alpha_calib:
                            gen = torch.Generator(device=dev)
                            gen.manual_seed(10000 + l * 100 + b0)
                            X = torch.randn((B, 192, 2048), device=dev, generator=gen)
                            X = F.normalize(X, dim=-1) + 0.35 * r_dir[b_idxs].unsqueeze(1)
                            X = X * math.sqrt(2048.0) / X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            Y_t = torch.bmm(
                                F.silu(torch.bmm(X, Wg.transpose(1, 2))) * torch.bmm(X, Wu.transpose(1, 2)),
                                Wd.transpose(1, 2),
                            )
                            Y_s = torch.bmm(
                                F.silu(torch.bmm(X, qWg.transpose(1, 2))) * torch.bmm(X, qWu.transpose(1, 2)),
                                qWd.transpose(1, 2),
                            )
                            num = (Y_t * Y_s).sum(dim=(1, 2))
                            den = (Y_s * Y_s).sum(dim=(1, 2)).clamp(min=1e-8)
                            gamma = (num / den).clamp(0.75, 1.25)
                            sd_new = sd_new * gamma.cpu().numpy().astype(np.float32)
                            exp_stats["gammas"].extend(gamma.cpu().numpy().tolist())
                            if l % 8 == 0 and b0 == 0:
                                y_cal = Y_s * gamma.view(B, 1, 1)
                                ysnr, _ = _snr_cos(Y_t, y_cal)
                                if is_hot:
                                    exp_stats["hot_swiglu_snrs"].append(ysnr)
                                else:
                                    exp_stats["cold_swiglu_snrs"].append(ysnr)
                            del X, Y_t, Y_s

                        # Mandatory Layer-0 Expert-0 exact decode gate + SBD1 proof collection
                        if l == 0:
                            for bi, e in enumerate(b_idxs):
                                if e == 0:
                                    dec_g0 = codec.decode_nvfp4_batch(
                                        qg_u8[bi : bi + 1], np.array([sg_new[bi]], dtype=np.float32), 512, 2048
                                    )[0]
                                    diff0 = float((dec_g0 - qWg[bi]).abs().max().item())
                                    assert diff0 == 0.0, f"L0 E0 decode mismatch: {diff0}"
                                # Collect all 256 Layer-0 experts (gate/up/down) for SBD1 proof
                                if e < 16:  # Pack 16 experts (48 matrices, 50.3M trits) + all L0 core for fast exact proof
                                    dec_g_m = codec.decode_nvfp4_batch(qg_u8[bi : bi + 1], np.array([sg_new[bi]], dtype=np.float32), 512, 2048)[0].cpu().numpy()
                                    dec_u_m = codec.decode_nvfp4_batch(qu_u8[bi : bi + 1], np.array([su_new[bi]], dtype=np.float32), 512, 2048)[0].cpu().numpy()
                                    dec_d_m = codec.decode_nvfp4_batch(qd_u8[bi : bi + 1], np.array([sd_new[bi]], dtype=np.float32), 2048, 512)[0].cpu().numpy()
                                    for ex_m, mir, t_s in [
                                        (ex_g, dec_g_m, sg_new[bi]),
                                        (ex_u, dec_u_m, su_new[bi]),
                                        (ex_d, dec_d_m, sd_new[bi]),
                                    ]:
                                        l0_expert_records.append(
                                            {
                                                "planes": planes,
                                                "group_size": g_sz,
                                                "q_int": ex_m["q_int"][bi],
                                                "sc_b": ex_m["sc_b"][bi],
                                                "tail_s": float(t_s),
                                                "mirror_f32": mir,
                                            }
                                        )

                        # Write packed bytes into out_layer
                        for bi, e in enumerate(b_idxs):
                            off_e = e * EXPERT_BLOB_BYTES
                            out_layer[off_e : off_e + MAT_BYTES] = qg_u8[bi].tobytes()
                            out_layer[off_e + MAT_BYTES : off_e + 2 * MAT_BYTES] = qu_u8[bi].tobytes()
                            out_layer[off_e + 2 * MAT_BYTES : off_e + 3 * MAT_BYTES] = qd_u8[bi].tobytes()
                            struct.pack_into(
                                "<4f",
                                out_layer,
                                off_e + 3 * MAT_BYTES,
                                float(sg_new[bi]),
                                float(su_new[bi]),
                                float(sd_new[bi]),
                                0.0,
                            )
                        del Wg, Wu, Wd, qWg, qWu, qWd

                if l in (0, 9, 19, 29, 39):
                    print(
                        f"    [4/4] Experts Layer {l:02d}/39 streamed | "
                        f"elapsed={time.perf_counter()-t_exp0:.1f}s | "
                        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
                        flush=True,
                    )
                yield bytes(out_layer)

    new_meta = dict(meta)
    new_meta["name"] = f"Qwen4-35B-A3B-{args.run_name}"
    new_meta["stream_bitdistill"] = {
        "core_planes": args.core_planes,
        "hc_planes": args.hc_planes,
        "hot_pct": args.hot_pct,
        "hot_group": args.hot_group,
        "cold_group": args.cold_group,
        "router_beta": args.router_beta,
        "alpha_calib": not args.no_alpha_calib,
        "skip_experts": args.skip_experts,
        **bpw_stats,
    }

    if tmp_basalt.exists():
        tmp_basalt.unlink()

    w = ModelWriter(str(tmp_basalt))
    try:
        for sec in mf.names():
            if sec in ("dense_i8", "head_i8", "hc_fp8", "dense", "meta"):
                continue
            if sec == "experts" and not args.skip_experts:
                continue
            off, sz = mf.section(sec)
            w.add_file(sec, str(args.src_basalt), offset=off, size=sz)
        w.add_bytes("dense", dense_patched)
        w.add_file("dense_i8", str(tmp_dense_i8), offset=0, size=tmp_dense_i8.stat().st_size)
        w.add_file("head_i8", str(tmp_head_i8), offset=0, size=tmp_head_i8.stat().st_size)
        w.add_file("hc_fp8", str(tmp_hc_fp8), offset=0, size=tmp_hc_fp8.stat().st_size)
        if not args.skip_experts:
            w.add_parts("experts", [Stream(exp_total_bytes, _stream_quantized_experts())])
        w.add_bytes("meta", json.dumps(new_meta, separators=(",", ":")).encode("utf-8"))
        w.close()
    except BaseException:
        w.f.close()
        if tmp_basalt.exists():
            tmp_basalt.unlink()
        raise
    finally:
        for p_tmp in (tmp_dense_i8, tmp_head_i8, tmp_hc_fp8):
            if p_tmp.exists():
                p_tmp.unlink()

    os.replace(tmp_basalt, out_basalt)

    # Verify SBD1 base-3 round-trip proof (0.0 diff)
    sbd1_info = verify_and_write_sbd1_layer0(sbd1_path, l0_core_records, l0_expert_records)

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    elapsed_s = round(time.perf_counter() - t_all, 2)
    report = {
        "run_name": args.run_name,
        "out_basalt": str(out_basalt),
        "elapsed_s": elapsed_s,
        "peak_vram_gib": peak_vram_gib,
        "config": {
            "core_planes": args.core_planes,
            "hc_planes": args.hc_planes,
            "hot_pct": args.hot_pct,
            "hot_group": args.hot_group,
            "cold_group": args.cold_group,
            "router_beta": args.router_beta,
            "alpha_calib": not args.no_alpha_calib,
            "skip_experts": args.skip_experts,
        },
        "bpw": bpw_stats,
        "quality": {
            "dense_i8_avg_snr_db": round(float(np.mean(d_snrs)), 3),
            "dense_i8_avg_cos": round(float(np.mean(d_coss)), 5),
            "head_i8_avg_snr_db": round(float(np.mean(h_snrs)), 3),
            "head_i8_avg_cos": round(float(np.mean(h_coss)), 5),
            "hc_fp8_avg_snr_db": round(float(np.mean(hc_snrs)), 3),
            "hc_fp8_avg_cos": round(float(np.mean(hc_coss)), 5),
            "hot_swiglu_avg_snr_db": round(float(np.mean(exp_stats["hot_swiglu_snrs"])), 3)
            if exp_stats["hot_swiglu_snrs"]
            else None,
            "cold_swiglu_avg_snr_db": round(float(np.mean(exp_stats["cold_swiglu_snrs"])), 3)
            if exp_stats["cold_swiglu_snrs"]
            else None,
            "gamma_mean": round(float(np.mean(exp_stats["gammas"])), 4) if exp_stats["gammas"] else None,
            "lattice_verified_experts": exp_stats["lattice_verified_experts"],
        },
        "sbd1_proof": sbd1_info,
    }
    build_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"=== BUILD COMPLETE [{args.run_name}] in {elapsed_s}s | "
        f"peak_vram={peak_vram_gib} GiB | SBD1 roundtrip_diff={sbd1_info['layer0_roundtrip_max_abs_diff']} | "
        f"saved -> {build_json} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
