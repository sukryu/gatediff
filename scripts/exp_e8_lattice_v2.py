"""Experiment B (Stage 1): Exact 8D E8 Lattice Vector Quantization vs 1-Plane / 2-Bit Scalar / 2-Plane 3:1.

Part B1 — Qwen/Qwen3.5-2B Layers [0, 11, 22] (strictly disjoint UNSEEN val 581 tokens):
  All methods use H_128 + Exact Blockwise Hessian GPTQ (8D Block-LDLQ for E8, 1D GPTQ for scalar)
  + Proximal Ridge Domino W_down:
    * M2_1P_Ternary  (1.6625 bpw, 1D {-1,0,+1})
    * E8_1.5bpw      (1.6250 bpw, E8 ||z||^2 <= 4,  2,401 <= 2^12 codewords + g=128 FP16 scale)
    * Scalar_2bit_LM (2.1250 bpw, 1D 4-level Gaussian Lloyd-Max + g=128 FP16 scale)
    * E8_2.0bpw      (2.1250 bpw, E8 ||z||^2 <= 10, 56,881 <= 2^16 codewords + g=128 FP16 scale)
    * E8_2.5bpw      (2.6250 bpw, E8 ||z||^2 <= 20, 794,161 <= 2^20 codewords + g=128 FP16 scale)
    * Ref_2P_3to1    (3.2625 bpw, 2-Plane 3:1 Zero-Multiply)

Part B2 — Real Qwen4-35B-A3B Layers [0, 20, 39] (16 sampled experts x 128 router-cone probes):
  PTQ + H_128 comparison of Plain_1P, H128_1P, H128_E8_1.5bpw, H128_Scalar_2bit,
  H128_E8_2.0bpw, H128_E8_2.5bpw, and H128_Ref_2P.
"""

from __future__ import annotations

import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

SCRIPTS_DIR = Path("/home/jinhyeok/mvp-lab/pr-guard/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from exp_h1_swiglu_wall import (  # noqa: E402
    GROUP_SIZE,
    HELD_OUT_PPL_TEXTS,
    MODEL_ID,
    TARGET_LAYERS,
    VAL_EXTRA_DOCS,
    apply_hadamard,
    build_train_docs,
    compute_proximal_domino_wd,
    dequant_1plane,
    hadamard_matrix,
    quant_1plane_ptq,
    quant_gptq_ternary,
    snr_cos,
)
from stream_bitdistill_qwen4 import (  # noqa: E402
    EXPERT_BLOB_BYTES,
    GPUCodec,
    MAT_BYTES,
    N_EXPERTS,
    SRC_NVFP4,
    ModelFile,
    load_layer_routers,
)

OUT_JSON = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/e8_lattice_results.json")
LM_2BIT_LEVELS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)


@torch.no_grad()
def _d8_nearest(v: torch.Tensor) -> torch.Tensor:
    """Exact nearest lattice point in D_8 = {z in Z^8 : sum(z) even}."""
    z = torch.round(v)
    diff = v - z
    odd = (z.sum(dim=-1).to(torch.int64) & 1) != 0
    if odd.any():
        idx = diff.abs().argmax(dim=-1, keepdim=True)
        chosen = diff.gather(-1, idx)
        step = torch.where(chosen >= 0.0, torch.ones_like(chosen), -torch.ones_like(chosen))
        delta = step * odd.unsqueeze(-1).to(v.dtype)
        z = z.scatter_add(-1, idx, delta)
    return z


@torch.no_grad()
def _e8_nearest_unbounded(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest lattice point in E_8 = D_8 U (D_8 + 1/2)."""
    z0 = _d8_nearest(x)
    z1 = _d8_nearest(x - 0.5) + 0.5
    e0 = (x - z0).pow(2).sum(dim=-1, keepdim=True)
    e1 = (x - z1).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(e0 <= e1, z0, z1)


@torch.no_grad()
def e8_nearest_bounded(x: torch.Tensor, max_r2: float) -> torch.Tensor:
    """Exact E_8 quantization strictly bounded to shell ||z||^2 <= max_r2."""
    z = _e8_nearest_unbounded(x)
    r2 = (z * z).sum(dim=-1)
    over = r2 > (max_r2 + 1e-4)
    if over.any():
        flat_x = x.reshape(-1, 8)
        flat_z = z.reshape(-1, 8)
        idx = over.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        xs = flat_x[idx]
        zs = flat_z[idx]
        for _ in range(8):
            r2s = (zs * zs).sum(dim=-1)
            still = r2s > (max_r2 + 1e-4)
            if not still.any():
                break
            sub_idx = still.nonzero(as_tuple=False).squeeze(-1)
            scale = torch.sqrt(max_r2 / r2s[sub_idx].clamp(min=1e-6)).unsqueeze(-1) * 0.95
            xs_new = xs[sub_idx] * scale
            xs[sub_idx] = xs_new
            zs[sub_idx] = _e8_nearest_unbounded(xs_new)
        # Safety fallback (should never trigger for max_r2 >= 4)
        r2s = (zs * zs).sum(dim=-1)
        bad = r2s > (max_r2 + 1e-4)
        if bad.any():
            zs[bad] = 0.0
        flat_z[idx] = zs
        z = flat_z.reshape(x.shape)
    return z


@torch.no_grad()
def verify_e8_lattice(z: torch.Tensor, max_r2: float) -> None:
    """Strictly assert every 8D vector in z lies in E_8 and satisfies ||z||^2 <= max_r2."""
    zf = z.reshape(-1, 8).float()
    r2_max = (zf * zf).sum(dim=-1).max().item()
    assert r2_max <= max_r2 + 1e-3, f"E8 norm bound violated: {r2_max} > {max_r2}"
    is_int = (zf - torch.round(zf)).abs().max(dim=-1).values < 1e-4
    is_half = ((zf - 0.5) - torch.round(zf - 0.5)).abs().max(dim=-1).values < 1e-4
    assert bool((is_int | is_half).all().item()), "Non-E8 coordinate detected!"
    # For both D_8 and D_8 + 1/2, sum(z) is even => sum(2*z) % 4 == 0
    sum_2z = torch.round(2.0 * zf).to(torch.int64).sum(dim=-1)
    assert bool(((sum_2z & 3) == 0).all().item()), "E8 parity condition violated!"


@torch.no_grad()
def fit_e8_group_scale(W_blk: torch.Tensor, max_r2: float, target_mean_r2: float) -> torch.Tensor:
    """Optimize FP16 per-row scale a for W_blk [out_f, g] (g multiple of 8) on E8 bounded by max_r2."""
    out_f, g = W_blk.shape
    w8 = W_blk.float().reshape(out_f, g // 8, 8)
    rms = w8.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-8)
    base_a = rms * math.sqrt(8.0 / target_mean_r2)

    best_mse = torch.full((out_f,), float("inf"), device=W_blk.device, dtype=torch.float32)
    best_a = base_a.squeeze(-1).squeeze(-1)

    for mult in (0.65, 0.85, 1.0, 1.25, 1.55):
        a = (base_a * mult).clamp(min=1e-8)
        z = e8_nearest_bounded(w8 / a, max_r2)
        num = (w8 * z).sum(dim=(1, 2), keepdim=True)
        den = (z * z).sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        a = (num / den).clamp(min=1e-8)
        mse = (w8 - z * a).pow(2).mean(dim=(1, 2))
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_a = torch.where(better, a.squeeze(-1).squeeze(-1), best_a)

    # 3 alternating refinement steps from best_a
    a = best_a.view(out_f, 1, 1)
    for _ in range(3):
        z = e8_nearest_bounded(w8 / a, max_r2)
        num = (w8 * z).sum(dim=(1, 2), keepdim=True)
        den = (z * z).sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        a = (num / den).clamp(min=1e-8)

    return a.squeeze(-1).squeeze(-1).to(torch.float16)


@torch.no_grad()
def quant_e8_ptq(W: torch.Tensor, max_r2: float, target_mean_r2: float, g: int = 128) -> torch.Tensor:
    out_f, in_f = W.shape
    Q = torch.empty((out_f, in_f), dtype=torch.float32, device=W.device)
    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = W[:, b0:b1].float()
        a_f16 = fit_e8_group_scale(W_blk, max_r2, target_mean_r2)
        a_f32 = a_f16.float().view(out_f, 1, 1).clamp(min=1e-8)
        w8 = W_blk.reshape(out_f, g // 8, 8)
        z = e8_nearest_bounded(w8 / a_f32, max_r2)
        if b0 == 0:
            verify_e8_lattice(z, max_r2)
        Q[:, b0:b1] = (z * a_f32).reshape(out_f, g)
    return Q


@torch.no_grad()
def quant_scalar_2bit_ptq(W: torch.Tensor, g: int = 128) -> torch.Tensor:
    """1D 4-level Gaussian Lloyd-Max 2-bit scalar PTQ (2.125 bpw with g=128 FP16 scale)."""
    out_f, in_f = W.shape
    lvls = torch.tensor(LM_2BIT_LEVELS, dtype=torch.float32, device=W.device)
    x = W.float().reshape(out_f, in_f // g, g)
    a = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    for _ in range(4):
        idx = (x.unsqueeze(-1) - (a.unsqueeze(-1) * lvls)).abs().argmin(dim=-1)
        q = lvls[idx]
        a = ((x * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
    a_f16 = a.squeeze(-1).to(torch.float16).float().unsqueeze(-1).clamp(min=1e-8)
    idx = (x.unsqueeze(-1) - (a_f16.unsqueeze(-1) * lvls)).abs().argmin(dim=-1)
    return (lvls[idx] * a_f16).reshape(out_f, in_f)


@torch.no_grad()
def _build_hinv(X: torch.Tensor, in_f: int, dev: torch.device, damp_ratio: float = 0.01) -> torch.Tensor:
    H = torch.zeros((in_f, in_f), dtype=torch.float32, device=dev)
    N = X.shape[0]
    for i0 in range(0, N, 2048):
        xb = X[i0 : i0 + 2048].to(dev, dtype=torch.float32)
        H.addmm_(xb.T, xb)
    H /= max(1, N)
    damp = damp_ratio * H.diagonal().mean().clamp(min=1e-6)
    H.diagonal().add_(damp)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True)


@torch.no_grad()
def quant_gptq_e8(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    max_r2: float,
    target_mean_r2: float,
    g: int = 128,
) -> torch.Tensor:
    """Exact 8-column Blockwise Hessian GPTQ (LDLQ) with Conway-Sloane E_8 lattice."""
    out_f, in_f = W.shape
    Wc = W.float().clone()
    Q_out = torch.empty((out_f, in_f), dtype=torch.float32, device=W.device)

    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        a_f16 = fit_e8_group_scale(W_blk, max_r2, target_mean_r2)
        a_f32 = a_f16.float().unsqueeze(-1).clamp(min=1e-8)  # [out_f, 1]

        Err = torch.zeros_like(W_blk)
        for j in range(0, g, 8):
            w_sub = W_blk[:, j : j + 8]
            z_sub = e8_nearest_bounded(w_sub / a_f32, max_r2)
            if b0 == 0 and j == 0:
                verify_e8_lattice(z_sub, max_r2)
            q_sub = z_sub * a_f32
            Q_out[:, b0 + j : b0 + j + 8] = q_sub
            # Exact 8x8 block Cholesky solve: E_sub @ U_bb = (w_sub - q_sub) => U_bb^T @ E_sub^T = (w_sub - q_sub)^T
            U_bb = Hinv_blk[j : j + 8, j : j + 8]
            E_sub = torch.linalg.solve_triangular(U_bb.T, (w_sub - q_sub).T, upper=False).T
            Err[:, j : j + 8] = E_sub
            if j + 8 < g:
                W_blk[:, j + 8 :] -= E_sub @ Hinv_blk[j : j + 8, j + 8 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q_out


@torch.no_grad()
def quant_gptq_scalar_2bit(W: torch.Tensor, Hinv: torch.Tensor, g: int = 128) -> torch.Tensor:
    """Exact 1D 4-level Lloyd-Max 2-bit scalar GPTQ (2.125 bpw control)."""
    out_f, in_f = W.shape
    lvls = torch.tensor(LM_2BIT_LEVELS, dtype=torch.float32, device=W.device)
    Wc = W.float().clone()
    Q_out = torch.empty((out_f, in_f), dtype=torch.float32, device=W.device)

    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        a = W_blk.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        for _ in range(4):
            idx = (W_blk.unsqueeze(-1) - (a.unsqueeze(-1) * lvls)).abs().argmin(dim=-1)
            q = lvls[idx]
            a = ((W_blk * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
        a_f32 = a.squeeze(-1).to(torch.float16).float().unsqueeze(-1).clamp(min=1e-8)

        Err = torch.zeros_like(W_blk)
        for i in range(g):
            w_col = W_blk[:, i : i + 1]
            idx = (w_col - (a_f32 * lvls)).abs().argmin(dim=-1, keepdim=True)
            q_col = lvls[idx] * a_f32
            Q_out[:, b0 + i : b0 + i + 1] = q_col
            err_col = (w_col - q_col) / Hinv_blk[i, i].clamp(min=1e-6)
            Err[:, i : i + 1] = err_col
            if i + 1 < g:
                W_blk[:, i + 1 :] -= err_col @ Hinv_blk[i : i + 1, i + 1 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q_out


@torch.no_grad()
def eval_swiglu(
    X_val_r: torch.Tensor,
    Y_val: torch.Tensor,
    Wg_r: torch.Tensor,
    Wu_r: torch.Tensor,
    Wd_r: torch.Tensor,
    H_had: torch.Tensor,
) -> Tuple[float, float]:
    hs = F.silu(F.linear(X_val_r, Wg_r)) * F.linear(X_val_r, Wu_r)
    hs_r = apply_hadamard(hs, H_had)
    y_est = F.linear(hs_r, Wd_r)
    return snr_cos(Y_val, y_est)


@torch.no_grad()
def run_part_b1_2b(dev: torch.device) -> Dict:
    t0 = time.perf_counter()
    print("\n================ PART B1: E8 Lattice on Qwen/Qwen3.5-2B (Layers 0, 11, 22) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model.eval()

    train_docs = build_train_docs()
    val_docs = list(HELD_OUT_PPL_TEXTS) + list(VAL_EXTRA_DOCS)

    captured_x: Dict[int, List[torch.Tensor]] = {l: [] for l in TARGET_LAYERS}
    captured_y: Dict[int, List[torch.Tensor]] = {l: [] for l in TARGET_LAYERS}
    hooks = []

    def make_hook(l_idx: int):
        def _hook(_mod, inp, out):
            captured_x[l_idx].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to("cpu", dtype=torch.float16))
            captured_y[l_idx].append(out.detach().reshape(-1, out.shape[-1]).to("cpu", dtype=torch.float16))
        return _hook

    for l in TARGET_LAYERS:
        hooks.append(model.model.layers[l].mlp.register_forward_hook(make_hook(l)))

    for doc in train_docs:
        ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
        if ids.shape[1] >= 4:
            model(ids, use_cache=False)

    tr_x = {l: torch.cat(captured_x[l], dim=0) for l in TARGET_LAYERS}
    tr_y = {l: torch.cat(captured_y[l], dim=0) for l in TARGET_LAYERS}
    for l in TARGET_LAYERS:
        captured_x[l].clear()
        captured_y[l].clear()

    for doc in val_docs:
        ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
        if ids.shape[1] >= 4:
            model(ids, use_cache=False)

    va_x = {l: torch.cat(captured_x[l], dim=0) for l in TARGET_LAYERS}
    va_y = {l: torch.cat(captured_y[l], dim=0) for l in TARGET_LAYERS}

    for h in hooks:
        h.remove()

    weights: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in TARGET_LAYERS:
        mlp = model.model.layers[l].mlp
        weights[l] = (
            mlp.gate_proj.weight.detach().to("cpu", dtype=torch.float32),
            mlp.up_proj.weight.detach().to("cpu", dtype=torch.float32),
            mlp.down_proj.weight.detach().to("cpu", dtype=torch.float32),
        )

    n_tr = tr_x[TARGET_LAYERS[0]].shape[0]
    n_va = va_x[TARGET_LAYERS[0]].shape[0]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    print(f"  Harvested {n_tr:,} train tokens & {n_va:,} UNSEEN val tokens in {time.perf_counter()-t0:.1f}s", flush=True)

    H_had = hadamard_matrix(GROUP_SIZE, dev)
    methods = [
        ("M2_1P_Ternary", 1.6625),
        ("E8_1.5bpw", 1.6250),
        ("Scalar_2bit_LM", 2.1250),
        ("E8_2.0bpw", 2.1250),
        ("E8_2.5bpw", 2.6250),
        ("Ref_2P_3to1", 3.2625),
    ]
    per_layer: Dict[str, Dict] = {}

    for l in TARGET_LAYERS:
        tl0 = time.perf_counter()
        Wg = weights[l][0].to(dev)
        Wu = weights[l][1].to(dev)
        Wd = weights[l][2].to(dev)

        X_tr_r_cpu = torch.empty_like(tr_x[l])
        for i0 in range(0, n_tr, 2048):
            xb = tr_x[l][i0 : i0 + 2048].to(dev, dtype=torch.float32)
            X_tr_r_cpu[i0 : i0 + 2048] = apply_hadamard(xb, H_had).to("cpu", dtype=torch.float16)
        Y_tr_cpu = tr_y[l]
        X_val_r = apply_hadamard(va_x[l].to(dev, dtype=torch.float32), H_had)
        Y_val = va_y[l].to(dev, dtype=torch.float32)

        Wg_r = apply_hadamard(Wg, H_had)
        Wu_r = apply_hadamard(Wu, H_had)
        Hinv_x = _build_hinv(X_tr_r_cpu, Wg.shape[1], dev)

        res_l: Dict[str, Dict[str, float]] = {}

        def run_domino_wd_and_eval(
            name: str, bpw: float, qWg: torch.Tensor, qWu: torch.Tensor, quant_wd_fn
        ) -> None:
            Wd_dom, gram_h = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg, qWu, H_had, lam_ratio=0.05)
            # Exact rotated hidden covariance H_h_rot = H_had^T gram_h H_had (0 extra token passes!)
            ng = Wd.shape[1] // GROUP_SIZE
            G4 = gram_h.reshape(ng, GROUP_SIZE, ng, GROUP_SIZE)
            G4 = torch.einsum("ab,ibjc->iajc", H_had.T, G4)
            G4 = torch.einsum("iajc,cd->iajd", G4, H_had)
            H_h_rot = G4.reshape(Wd.shape[1], Wd.shape[1])
            del gram_h, G4
            damp = 0.01 * H_h_rot.diagonal().mean().clamp(min=1e-6)
            H_h_rot.diagonal().add_(damp)
            Lh = torch.linalg.cholesky(H_h_rot)
            Hinv_h = torch.linalg.cholesky(torch.cholesky_inverse(Lh), upper=True)
            del H_h_rot, Lh

            Wd_dom_r = apply_hadamard(Wd_dom, H_had)
            qWd = quant_wd_fn(Wd_dom_r, Hinv_h)
            del Hinv_h, Wd_dom, Wd_dom_r
            snr, cos = eval_swiglu(X_val_r, Y_val, qWg, qWu, qWd, H_had)
            res_l[name] = {"bpw": bpw, "snr_db": snr, "cos": cos}

        # 1. M2_1P_Ternary (1.6625 bpw)
        tg, ag = quant_gptq_ternary(Wg_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
        tu, au = quant_gptq_ternary(Wu_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
        qWg = dequant_1plane(tg, ag, GROUP_SIZE)
        qWu = dequant_1plane(tu, au, GROUP_SIZE)
        Hs_cpu = torch.empty((n_tr, Wd.shape[1]), dtype=torch.float16)
        for i0 in range(0, n_tr, 1024):
            xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            Hs_cpu[i0 : i0 + 1024] = apply_hadamard(F.silu(F.linear(xb, qWg)) * F.linear(xb, qWu), H_had).to("cpu", dtype=torch.float16)
        Wd_dom1, _ = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg, qWu, H_had, lam_ratio=0.05)
        td, ad = quant_gptq_ternary(apply_hadamard(Wd_dom1, H_had), Hs_cpu, g=GROUP_SIZE, planes=1)
        qWd = dequant_1plane(td, ad, GROUP_SIZE)
        snr, cos = eval_swiglu(X_val_r, Y_val, qWg, qWu, qWd, H_had)
        res_l["M2_1P_Ternary"] = {"bpw": 1.6625, "snr_db": snr, "cos": cos}
        del qWg, qWu, qWd, Wd_dom1

        # 2. E8_1.5bpw (max_r2=4, 2,401 <= 2^12 -> 1.625 bpw)
        qWg = quant_gptq_e8(Wg_r, Hinv_x, max_r2=4.0, target_mean_r2=2.5, g=GROUP_SIZE)
        qWu = quant_gptq_e8(Wu_r, Hinv_x, max_r2=4.0, target_mean_r2=2.5, g=GROUP_SIZE)
        run_domino_wd_and_eval(
            "E8_1.5bpw", 1.6250, qWg, qWu, lambda Wd_r, Hh: quant_gptq_e8(Wd_r, Hh, 4.0, 2.5, GROUP_SIZE)
        )
        del qWg, qWu

        # 3. Scalar_2bit_LM (1D 4-level Lloyd-Max -> 2.125 bpw control)
        qWg = quant_gptq_scalar_2bit(Wg_r, Hinv_x, g=GROUP_SIZE)
        qWu = quant_gptq_scalar_2bit(Wu_r, Hinv_x, g=GROUP_SIZE)
        run_domino_wd_and_eval(
            "Scalar_2bit_LM", 2.1250, qWg, qWu, lambda Wd_r, Hh: quant_gptq_scalar_2bit(Wd_r, Hh, GROUP_SIZE)
        )
        del qWg, qWu

        # 4. E8_2.0bpw (max_r2=10, 56,881 <= 2^16 -> 2.125 bpw)
        qWg = quant_gptq_e8(Wg_r, Hinv_x, max_r2=10.0, target_mean_r2=5.5, g=GROUP_SIZE)
        qWu = quant_gptq_e8(Wu_r, Hinv_x, max_r2=10.0, target_mean_r2=5.5, g=GROUP_SIZE)
        run_domino_wd_and_eval(
            "E8_2.0bpw", 2.1250, qWg, qWu, lambda Wd_r, Hh: quant_gptq_e8(Wd_r, Hh, 10.0, 5.5, GROUP_SIZE)
        )
        del qWg, qWu

        # 5. E8_2.5bpw (max_r2=20, 794,161 <= 2^20 -> 2.625 bpw)
        qWg = quant_gptq_e8(Wg_r, Hinv_x, max_r2=20.0, target_mean_r2=10.5, g=GROUP_SIZE)
        qWu = quant_gptq_e8(Wu_r, Hinv_x, max_r2=20.0, target_mean_r2=10.5, g=GROUP_SIZE)
        run_domino_wd_and_eval(
            "E8_2.5bpw", 2.6250, qWg, qWu, lambda Wd_r, Hh: quant_gptq_e8(Wd_r, Hh, 20.0, 10.5, GROUP_SIZE)
        )
        del qWg, qWu

        # 6. Ref_2P_3to1 (3.2625 bpw)
        tg2, ag2 = quant_gptq_ternary(Wg_r, X_tr_r_cpu, g=GROUP_SIZE, planes=2)
        tu2, au2 = quant_gptq_ternary(Wu_r, X_tr_r_cpu, g=GROUP_SIZE, planes=2)
        qWg2 = dequant_1plane(tg2, ag2, GROUP_SIZE)
        qWu2 = dequant_1plane(tu2, au2, GROUP_SIZE)
        for i0 in range(0, n_tr, 1024):
            xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            Hs_cpu[i0 : i0 + 1024] = apply_hadamard(F.silu(F.linear(xb, qWg2)) * F.linear(xb, qWu2), H_had).to("cpu", dtype=torch.float16)
        Wd_dom2, _ = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg2, qWu2, H_had, lam_ratio=0.05)
        td2, ad2 = quant_gptq_ternary(apply_hadamard(Wd_dom2, H_had), Hs_cpu, g=GROUP_SIZE, planes=2)
        qWd2 = dequant_1plane(td2, ad2, GROUP_SIZE)
        snr, cos = eval_swiglu(X_val_r, Y_val, qWg2, qWu2, qWd2, H_had)
        res_l["Ref_2P_3to1"] = {"bpw": 3.2625, "snr_db": snr, "cos": cos}

        per_layer[str(l)] = res_l
        print(
            f"  L{l:02d} ({time.perf_counter()-tl0:.1f}s) | "
            f"1P={res_l['M2_1P_Ternary']['snr_db']:.2f}dB | "
            f"E8_1.5={res_l['E8_1.5bpw']['snr_db']:.2f}dB | "
            f"Sc2b={res_l['Scalar_2bit_LM']['snr_db']:.2f}dB | "
            f"E8_2.0={res_l['E8_2.0bpw']['snr_db']:.2f}dB | "
            f"E8_2.5={res_l['E8_2.5bpw']['snr_db']:.2f}dB | "
            f"Ref2P={res_l['Ref_2P_3to1']['snr_db']:.2f}dB",
            flush=True,
        )

        del Wg, Wu, Wd, Wg_r, Wu_r, Hinv_x, qWg2, qWu2, qWd2, Wd_dom2, X_tr_r_cpu, Hs_cpu, X_val_r, Y_val
        torch.cuda.empty_cache()

    summary: Dict[str, Dict[str, float]] = {}
    for m_name, bpw in methods:
        snrs = [per_layer[str(l)][m_name]["snr_db"] for l in TARGET_LAYERS]
        coss = [per_layer[str(l)][m_name]["cos"] for l in TARGET_LAYERS]
        summary[m_name] = {
            "bpw": bpw,
            "avg_snr_db": round(float(np.mean(snrs)), 3),
            "avg_cos": round(float(np.mean(coss)), 5),
        }

    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    elapsed = time.perf_counter() - t0
    print(f"  Part B1 DONE in {elapsed:.1f}s | peak VRAM={peak_gib:.2f} GiB", flush=True)
    return {
        "model": MODEL_ID,
        "layers": TARGET_LAYERS,
        "train_tokens": n_tr,
        "val_tokens": n_va,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "per_layer": per_layer,
        "summary": summary,
    }


@torch.no_grad()
def quant_2plane_ptq(W: torch.Tensor, g: int = 128, iters: int = 4) -> torch.Tensor:
    out_f, in_f = W.shape
    x = W.float().reshape(out_f, in_f // g, g)
    a = (x.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
    for _ in range(iters):
        q = torch.round(x / a).clamp(-4, 4)
        a = ((x * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-8)
    a_f16 = a.squeeze(-1).to(torch.float16).float().unsqueeze(-1)
    q = torch.round(x / a_f16.clamp(min=1e-8)).clamp(-4, 4)
    return (q * a_f16).reshape(out_f, in_f)


@torch.no_grad()
def run_part_b2_qwen4(dev: torch.device) -> Dict:
    t0 = time.perf_counter()
    print("\n================ PART B2: E8 Lattice on Real Qwen4-35B-A3B (Layers 0, 20, 39) ================", flush=True)
    torch.cuda.reset_peak_memory_stats(dev)
    codec = GPUCodec(dev)
    mf = ModelFile(str(SRC_NVFP4))
    routers, _ = load_layer_routers(mf, SRC_NVFP4)
    exp_off, _ = mf.section("experts")
    H_had = hadamard_matrix(GROUP_SIZE, dev)

    target_layers = [0, 20, 39]
    sample_experts = list(range(0, N_EXPERTS, 16))
    torch.manual_seed(42)

    methods = [
        ("Plain_1P", 1.6625),
        ("H128_1P", 1.6625),
        ("H128_E8_1.5bpw", 1.6250),
        ("H128_Scalar_2bit", 2.1250),
        ("H128_E8_2.0bpw", 2.1250),
        ("H128_E8_2.5bpw", 2.6250),
        ("H128_Ref_2P", 3.2625),
    ]
    per_layer: Dict[str, Dict] = {}

    with open(SRC_NVFP4, "rb") as f_src:
        for l in target_layers:
            tl0 = time.perf_counter()
            layer_off = exp_off + l * N_EXPERTS * EXPERT_BLOB_BYTES
            f_src.seek(layer_off)
            layer_raw = f_src.read(N_EXPERTS * EXPERT_BLOB_BYTES)
            r_mat = torch.from_numpy(routers[l]).to(dev, dtype=torch.float32)
            r_dir = F.normalize(r_mat, dim=-1)

            m_w: Dict[str, List[float]] = {m: [] for m, _ in methods}
            m_y: Dict[str, List[float]] = {m: [] for m, _ in methods}
            m_c: Dict[str, List[float]] = {m: [] for m, _ in methods}

            for e in sample_experts:
                off_e = e * EXPERT_BLOB_BYTES
                g_raw = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e)[None, :]
                u_raw = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + MAT_BYTES)[None, :]
                d_raw = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + 2 * MAT_BYTES)[None, :]
                tails = np.array([struct.unpack_from("<4f", layer_raw, off_e + 3 * MAT_BYTES)], dtype=np.float32)

                Wg = codec.decode_nvfp4_batch(g_raw, tails[:, 0], 512, 2048)[0]
                Wu = codec.decode_nvfp4_batch(u_raw, tails[:, 1], 512, 2048)[0]
                Wd = codec.decode_nvfp4_batch(d_raw, tails[:, 2], 2048, 512)[0]

                noise = F.normalize(torch.randn((128, 2048), device=dev), dim=-1)
                X = F.normalize(0.7 * r_dir[e : e + 1] + 0.3 * noise, dim=-1) * math.sqrt(2048.0)
                Y_ref = F.linear(F.silu(F.linear(X, Wg)) * F.linear(X, Wu), Wd)

                def eval_pair(m_name: str, qWg: torch.Tensor, qWu: torch.Tensor, qWd: torch.Tensor):
                    ws = (snr_cos(Wg, qWg)[0] + snr_cos(Wu, qWu)[0] + snr_cos(Wd, qWd)[0]) / 3.0
                    Y_est = F.linear(F.silu(F.linear(X, qWg)) * F.linear(X, qWu), qWd)
                    ys, yc = snr_cos(Y_ref, Y_est)
                    m_w[m_name].append(ws)
                    m_y[m_name].append(ys)
                    m_c[m_name].append(yc)

                def apply_had_q(qfn):
                    return (
                        apply_hadamard(qfn(apply_hadamard(Wg, H_had)), H_had.T),
                        apply_hadamard(qfn(apply_hadamard(Wu, H_had)), H_had.T),
                        apply_hadamard(qfn(apply_hadamard(Wd, H_had)), H_had.T),
                    )

                # Plain 1P
                eval_pair(
                    "Plain_1P",
                    dequant_1plane(*quant_1plane_ptq(Wg, GROUP_SIZE), GROUP_SIZE),
                    dequant_1plane(*quant_1plane_ptq(Wu, GROUP_SIZE), GROUP_SIZE),
                    dequant_1plane(*quant_1plane_ptq(Wd, GROUP_SIZE), GROUP_SIZE),
                )
                eval_pair("H128_1P", *apply_had_q(lambda W: dequant_1plane(*quant_1plane_ptq(W, GROUP_SIZE), GROUP_SIZE)))
                eval_pair("H128_E8_1.5bpw", *apply_had_q(lambda W: quant_e8_ptq(W, 4.0, 2.5, GROUP_SIZE)))
                eval_pair("H128_Scalar_2bit", *apply_had_q(lambda W: quant_scalar_2bit_ptq(W, GROUP_SIZE)))
                eval_pair("H128_E8_2.0bpw", *apply_had_q(lambda W: quant_e8_ptq(W, 10.0, 5.5, GROUP_SIZE)))
                eval_pair("H128_E8_2.5bpw", *apply_had_q(lambda W: quant_e8_ptq(W, 20.0, 10.5, GROUP_SIZE)))
                eval_pair("H128_Ref_2P", *apply_had_q(lambda W: quant_2plane_ptq(W, GROUP_SIZE)))

            lm = {}
            for m_name, bpw in methods:
                lm[m_name] = {
                    "bpw": bpw,
                    "weight_snr_db": round(float(np.mean(m_w[m_name])), 3),
                    "swiglu_snr_db": round(float(np.mean(m_y[m_name])), 3),
                    "swiglu_cos": round(float(np.mean(m_c[m_name])), 5),
                }
            per_layer[str(l)] = lm
            print(
                f"  L{l:02d} ({time.perf_counter()-tl0:.1f}s) | "
                f"H128_1P={lm['H128_1P']['swiglu_snr_db']:.2f}dB | "
                f"E8_1.5={lm['H128_E8_1.5bpw']['swiglu_snr_db']:.2f}dB | "
                f"Sc2b={lm['H128_Scalar_2bit']['swiglu_snr_db']:.2f}dB | "
                f"E8_2.0={lm['H128_E8_2.0bpw']['swiglu_snr_db']:.2f}dB | "
                f"E8_2.5={lm['H128_E8_2.5bpw']['swiglu_snr_db']:.2f}dB | "
                f"Ref2P={lm['H128_Ref_2P']['swiglu_snr_db']:.2f}dB",
                flush=True,
            )

    summary = {}
    for m_name, bpw in methods:
        summary[m_name] = {
            "bpw": bpw,
            "avg_weight_snr_db": round(float(np.mean([per_layer[str(l)][m_name]["weight_snr_db"] for l in target_layers])), 3),
            "avg_swiglu_snr_db": round(float(np.mean([per_layer[str(l)][m_name]["swiglu_snr_db"] for l in target_layers])), 3),
            "avg_swiglu_cos": round(float(np.mean([per_layer[str(l)][m_name]["swiglu_cos"] for l in target_layers])), 5),
        }

    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    elapsed = time.perf_counter() - t0
    print(f"  Part B2 DONE in {elapsed:.1f}s | peak VRAM={peak_gib:.2f} GiB", flush=True)
    return {
        "model": str(SRC_NVFP4),
        "layers": target_layers,
        "sampled_experts": len(sample_experts),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "per_layer": per_layer,
        "summary": summary,
    }


def main() -> None:
    t_all = time.perf_counter()
    dev = torch.device("cuda")
    b1 = run_part_b1_2b(dev)
    gc.collect()
    torch.cuda.empty_cache()
    b2 = run_part_b2_qwen4(dev)

    out = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "part_b1_qwen35_2b": b1,
        "part_b2_qwen4_35b": b2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {out['total_elapsed_s']:.1f}s -> saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
