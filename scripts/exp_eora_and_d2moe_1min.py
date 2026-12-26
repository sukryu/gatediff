"""1-Minute Verification Benchmark: Part 1 (EoRA + Tequila) & Part 2 (D2-MoE / Sub-MoE).

Part 1 — EoRA (NVIDIA Eigenspace Low-Rank Residual Absorber) + Tequila Deadzone Row-Mean
  - Model: Qwen/Qwen3.5-2B, layers [0, 11, 22] (local_files_only=True)
  - Calibration: ~22K real train tokens; Evaluation: strictly disjoint UNSEEN X_val (~581 tokens)
  - Base: M2_domino (1-Plane g=128 + H_128 + 22K GPTQ + Proximal Ridge Domino W_down, 1.6625 bpw)
  - Tests:
      * M2_domino (1.6625 bpw)
      * + Tequila Deadzone Row-Mean Shift (~1.667 bpw)
      * + EoRA INT8 rank r in {32, 64, 128} (1.829 / 1.996 / 2.329 bpw)
      * + EoRA INT4 rank r=128 (1.996 bpw)
      * Ref_2P (2-Plane 3:1 + H_128 + GPTQ, 3.2625 bpw, 100% 0-Mul)

Part 2 — D2-MoE & Sub-MoE (Shared Base + 1-Plane 1.58-bit Delta)
  - Model: Real Qwen4-35B-A3B-NVFP4.basalt (read-only), layers [0, 20, 39], all 256 experts/layer
  - Measures:
      * Pairwise cosine similarity across 256 experts
      * Variance explained by K=1 mean, K=8 cosine K-means, Sub-MoE SVD-8 / SVD-16 / SVD-32
      * Weight SNR & SwiGLU Output SNR (16 sampled experts, 128 router-cone probes each)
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

OUT_JSON = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/eora_d2moe_1min.json")


def quant_sym_per_row(W: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)  # 127 for INT8, 7 for INT4
    scale = W.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    return torch.round(W / scale).clamp(-qmax, qmax) * scale


@torch.no_grad()
def compute_eigenspace_factors(H_mat: torch.Tensor, min_ratio: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (L, L_inv) such that L @ L.T == H_clamped and L_inv @ L == I."""
    eigvals, Q = torch.linalg.eigh(H_mat.float())
    floor = min_ratio * eigvals.clamp(min=0.0).mean().clamp(min=1e-8)
    ev = eigvals.clamp(min=floor)
    sq = ev.sqrt()
    L = Q * sq.unsqueeze(0)          # [D, D]
    L_inv = (1.0 / sq).unsqueeze(1) * Q.T  # [D, D]
    return L, L_inv


@torch.no_grad()
def fit_eora(
    delta_W: torch.Tensor,
    L: torch.Tensor,
    L_inv: torch.Tensor,
    rank: int,
    bits: int = 8,
) -> torch.Tensor:
    """Closed-form NVIDIA EoRA: min_{B,A} ||(delta_W - B A) L||_F^2 with per-row INT{bits} quantization."""
    M = delta_W.float() @ L
    q = min(rank + 16, min(M.shape[0], M.shape[1]))
    U, S, V = torch.svd_lowrank(M, q=q, niter=4)
    sq = S[:rank].clamp(min=0.0).sqrt()
    B = U[:, :rank] * sq.unsqueeze(0)             # [out, r]
    A = (sq.unsqueeze(1) * V[:, :rank].T) @ L_inv # [r, in]
    if bits > 0:
        B = quant_sym_per_row(B, bits)
        A = quant_sym_per_row(A, bits)
    return B @ A


@torch.no_grad()
def tequila_deadzone_shift(W_rot: torch.Tensor, t_i8: torch.Tensor, qW: torch.Tensor) -> torch.Tensor:
    """Tequila-style per-row deadzone reactivation: add mean residual on t==0 entries (+~0.004 bpw)."""
    dz = (t_i8 == 0)
    dz_cnt = dz.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    c_row = ((W_rot.float() - qW.float()) * dz.float()).sum(dim=1, keepdim=True) / dz_cnt
    c_row_f16 = c_row.to(torch.float16).float()
    return qW.float() + c_row_f16 * dz.float()


@torch.no_grad()
def eval_swiglu(X_val_r: torch.Tensor, Y_val: torch.Tensor, Wg_r: torch.Tensor, Wu_r: torch.Tensor, Wd_r: torch.Tensor, H_had: torch.Tensor) -> Tuple[float, float]:
    hs = F.silu(F.linear(X_val_r, Wg_r)) * F.linear(X_val_r, Wu_r)
    hs_r = apply_hadamard(hs, H_had)
    y_est = F.linear(hs_r, Wd_r)
    return snr_cos(Y_val, y_est)


@torch.no_grad()
def run_part1_eora(dev: torch.device) -> Dict:
    t0 = time.perf_counter()
    print("\n================ PART 1: EoRA + Tequila on Qwen/Qwen3.5-2B ================", flush=True)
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
        ("M2_domino_1P", 1.6625),
        ("Tequila_DZ_1P", 1.6667),
        ("EoRA_r32_i8", 1.8292),
        ("EoRA_r64_i8", 1.9958),
        ("EoRA_r128_i4", 1.9958),
        ("EoRA_r128_i8", 2.3292),
        ("Ref_2P_3to1", 3.2625),
    ]
    per_layer: Dict[str, Dict] = {}

    for l in TARGET_LAYERS:
        tl0 = time.perf_counter()
        Wg = weights[l][0].to(dev)
        Wu = weights[l][1].to(dev)
        Wd = weights[l][2].to(dev)

        # Rotate train & val X on CPU/GPU
        X_tr_r_cpu = torch.empty_like(tr_x[l])
        for i0 in range(0, n_tr, 2048):
            xb = tr_x[l][i0 : i0 + 2048].to(dev, dtype=torch.float32)
            X_tr_r_cpu[i0 : i0 + 2048] = apply_hadamard(xb, H_had).to("cpu", dtype=torch.float16)
        Y_tr_cpu = tr_y[l]
        X_val_r = apply_hadamard(va_x[l].to(dev, dtype=torch.float32), H_had)
        Y_val = va_y[l].to(dev, dtype=torch.float32)

        Wg_r = apply_hadamard(Wg, H_had)
        Wu_r = apply_hadamard(Wu, H_had)

        # 1. M2_domino (1P + H_128 + 22K GPTQ + Proximal Domino)
        tg, ag = quant_gptq_ternary(Wg_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
        tu, au = quant_gptq_ternary(Wu_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
        assert int(tg.min()) >= -1 and int(tg.max()) <= 1
        assert int(tu.min()) >= -1 and int(tu.max()) <= 1
        qWg = dequant_1plane(tg, ag, GROUP_SIZE)
        qWu = dequant_1plane(tu, au, GROUP_SIZE)

        Wd_dom, _ = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg, qWu, H_had, lam_ratio=0.05)
        Wd_dom_r = apply_hadamard(Wd_dom, H_had)
        Hs_tr_r_cpu = torch.empty((n_tr, Wd.shape[1]), dtype=torch.float16)
        for i0 in range(0, n_tr, 1024):
            xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            hs = F.silu(F.linear(xb, qWg)) * F.linear(xb, qWu)
            Hs_tr_r_cpu[i0 : i0 + 1024] = apply_hadamard(hs, H_had).to("cpu", dtype=torch.float16)
        td, ad = quant_gptq_ternary(Wd_dom_r, Hs_tr_r_cpu, g=GROUP_SIZE, planes=1)
        assert int(td.min()) >= -1 and int(td.max()) <= 1
        qWd = dequant_1plane(td, ad, GROUP_SIZE)

        res_l: Dict[str, Dict[str, float]] = {}
        snr, cos = eval_swiglu(X_val_r, Y_val, qWg, qWu, qWd, H_had)
        res_l["M2_domino_1P"] = {"bpw": 1.6625, "snr_db": snr, "cos": cos}

        # 2. Tequila Deadzone Row-Mean Shift
        Wg_teq = tequila_deadzone_shift(Wg_r, tg, qWg)
        Wu_teq = tequila_deadzone_shift(Wu_r, tu, qWu)
        Wd_teq = tequila_deadzone_shift(Wd_dom_r, td, qWd)
        snr, cos = eval_swiglu(X_val_r, Y_val, Wg_teq, Wu_teq, Wd_teq, H_had)
        res_l["Tequila_DZ_1P"] = {"bpw": 1.6667, "snr_db": snr, "cos": cos}
        del Wg_teq, Wu_teq, Wd_teq

        # 3. EoRA Eigenspace for input X_tr_r ([2048, 2048])
        H_x = torch.zeros((Wg.shape[1], Wg.shape[1]), dtype=torch.float32, device=dev)
        for i0 in range(0, n_tr, 2048):
            xb = X_tr_r_cpu[i0 : i0 + 2048].to(dev, dtype=torch.float32)
            H_x.addmm_(xb.T, xb)
        H_x /= max(1, n_tr)
        Lx, Lx_inv = compute_eigenspace_factors(H_x)
        del H_x

        dWg = Wg_r - qWg
        dWu = Wu_r - qWu

        for name, rank, bits, bpw in [
            ("EoRA_r32_i8", 32, 8, 1.8292),
            ("EoRA_r64_i8", 64, 8, 1.9958),
            ("EoRA_r128_i4", 128, 4, 1.9958),
            ("EoRA_r128_i8", 128, 8, 2.3292),
        ]:
            Wg_e = qWg + fit_eora(dWg, Lx, Lx_inv, rank, bits)
            Wu_e = qWu + fit_eora(dWu, Lx, Lx_inv, rank, bits)
            # Recompute student-drifted Domino Wd* & hidden covariance H_h_rot after EoRA on gate/up
            Wd_e_star, gram_h = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, Wg_e, Wu_e, H_had, lam_ratio=0.05)
            # Rotate gram_h in blockwise H_128: H_h_rot = H_had^T gram_h H_had (exact, 0 extra token passes!)
            ng = Wd.shape[1] // GROUP_SIZE
            G4 = gram_h.reshape(ng, GROUP_SIZE, ng, GROUP_SIZE)
            # Left multiply each block-row by H_had.T, right multiply each block-col by H_had
            G4 = torch.einsum("ab,ibjc->iajc", H_had.T, G4)
            G4 = torch.einsum("iajc,cd->iajd", G4, H_had)
            H_h_rot = G4.reshape(Wd.shape[1], Wd.shape[1])
            del gram_h, G4
            Lh, Lh_inv = compute_eigenspace_factors(H_h_rot)
            del H_h_rot

            dWd = apply_hadamard(Wd_e_star, H_had) - qWd
            Wd_e = qWd + fit_eora(dWd, Lh, Lh_inv, rank, bits)
            del Lh, Lh_inv, Wd_e_star, dWd

            snr, cos = eval_swiglu(X_val_r, Y_val, Wg_e, Wu_e, Wd_e, H_had)
            res_l[name] = {"bpw": bpw, "snr_db": snr, "cos": cos}
            del Wg_e, Wu_e, Wd_e

        del Lx, Lx_inv, dWg, dWu

        # 4. Ref_2P (2-Plane 3:1 + H_128 + 22K GPTQ, 3.2625 bpw)
        tg2, ag2 = quant_gptq_ternary(Wg_r, X_tr_r_cpu, g=GROUP_SIZE, planes=2)
        tu2, au2 = quant_gptq_ternary(Wu_r, X_tr_r_cpu, g=GROUP_SIZE, planes=2)
        qWg2 = dequant_1plane(tg2, ag2, GROUP_SIZE)
        qWu2 = dequant_1plane(tu2, au2, GROUP_SIZE)
        Wd_dom2, _ = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg2, qWu2, H_had, lam_ratio=0.05)
        Wd_dom2_r = apply_hadamard(Wd_dom2, H_had)
        for i0 in range(0, n_tr, 1024):
            xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            hs = F.silu(F.linear(xb, qWg2)) * F.linear(xb, qWu2)
            Hs_tr_r_cpu[i0 : i0 + 1024] = apply_hadamard(hs, H_had).to("cpu", dtype=torch.float16)
        td2, ad2 = quant_gptq_ternary(Wd_dom2_r, Hs_tr_r_cpu, g=GROUP_SIZE, planes=2)
        qWd2 = dequant_1plane(td2, ad2, GROUP_SIZE)
        snr, cos = eval_swiglu(X_val_r, Y_val, qWg2, qWu2, qWd2, H_had)
        res_l["Ref_2P_3to1"] = {"bpw": 3.2625, "snr_db": snr, "cos": cos}

        per_layer[str(l)] = res_l
        print(
            f"  L{l:02d} ({time.perf_counter()-tl0:.1f}s) | "
            f"M2_1P={res_l['M2_domino_1P']['snr_db']:.2f}dB | "
            f"Teq={res_l['Tequila_DZ_1P']['snr_db']:.2f}dB | "
            f"EoRA32={res_l['EoRA_r32_i8']['snr_db']:.2f}dB | "
            f"EoRA64={res_l['EoRA_r64_i8']['snr_db']:.2f}dB | "
            f"EoRA128i4={res_l['EoRA_r128_i4']['snr_db']:.2f}dB | "
            f"EoRA128i8={res_l['EoRA_r128_i8']['snr_db']:.2f}dB | "
            f"Ref2P={res_l['Ref_2P_3to1']['snr_db']:.2f}dB",
            flush=True,
        )

        del Wg, Wu, Wd, Wg_r, Wu_r, qWg, qWu, qWd, qWg2, qWu2, qWd2, X_tr_r_cpu, Hs_tr_r_cpu, X_val_r, Y_val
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
    print(f"  Part 1 DONE in {elapsed:.1f}s | peak VRAM={peak_gib:.2f} GiB", flush=True)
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
def gram_cross_expert_stats(W_fp16: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    """Given W_fp16 [256, R, C], compute exact [256, 256] Gram G = W W^T in fp32 chunks.
    Returns (G, similarity_and_svd_stats, top_evecs [256, 32])."""
    E = W_fp16.shape[0]
    W_flat = W_fp16.reshape(E, -1)
    D = W_flat.shape[1]
    dev = W_fp16.device
    G = torch.zeros((E, E), dtype=torch.float32, device=dev)
    for c0 in range(0, D, 65536):
        blk = W_flat[:, c0 : c0 + 65536].float()
        G.addmm_(blk, blk.T)

    norms = G.diagonal().clamp(min=1e-12).sqrt()
    cos_mat = G / (norms[:, None] * norms[None, :])
    mask = ~torch.eye(E, dtype=torch.bool, device=dev)
    off = cos_mat[mask]

    evals, evecs = torch.linalg.eigh(G)
    evals = evals.clamp(min=0.0)
    tot = evals.sum().clamp(min=1e-12)
    # eigh returns ascending order
    top32_vecs = evecs[:, -32:].flip(1)  # [256, 32] descending
    top_ev = evals.flip(0)

    stats = {
        "cos_mean": round(off.mean().item(), 5),
        "cos_abs_mean": round(off.abs().mean().item(), 5),
        "cos_p90": round(torch.quantile(off, 0.90).item(), 5),
        "cos_p95": round(torch.quantile(off, 0.95).item(), 5),
        "cos_max": round(off.max().item(), 5),
        "svd_r1_var": round((top_ev[:1].sum() / tot).item(), 5),
        "svd_r8_var": round((top_ev[:8].sum() / tot).item(), 5),
        "svd_r16_var": round((top_ev[:16].sum() / tot).item(), 5),
        "svd_r32_var": round((top_ev[:32].sum() / tot).item(), 5),
    }
    return G, stats, top32_vecs


@torch.no_grad()
def cosine_kmeans_experts(W_fp16: torch.Tensor, k: int = 8, iters: int = 12) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Cluster 256 experts into K bases using cosine K-means; returns (bases_fp16 [K, R, C], assign [256], var_explained)."""
    E, R, C = W_fp16.shape
    D = R * C
    W_flat = W_fp16.reshape(E, D)
    dev = W_fp16.device
    # Deterministic evenly spaced initial seeds
    init_idx = torch.linspace(0, E - 1, k, device=dev).long()
    centers = W_flat[init_idx].float().clone()  # [K, D]
    assign = torch.zeros(E, dtype=torch.long, device=dev)

    for _ in range(iters):
        c_norm = F.normalize(centers, dim=-1)
        # Compute similarity [E, K] in chunks
        sims = torch.zeros((E, k), dtype=torch.float32, device=dev)
        for c0 in range(0, D, 65536):
            sims.addmm_(W_flat[:, c0 : c0 + 65536].float(), c_norm[:, c0 : c0 + 65536].T)
        assign = sims.argmax(dim=1)
        for j in range(k):
            m = (assign == j)
            if m.any():
                centers[j] = W_flat[m].float().mean(dim=0)

    # Compute exact variance explained
    tot_e = 0.0
    res_e = 0.0
    for e in range(E):
        w = W_flat[e].float()
        tot_e += w.pow(2).sum().item()
        res_e += (w - centers[assign[e]]).pow(2).sum().item()
    var_exp = 1.0 - res_e / max(tot_e, 1e-12)
    return centers.reshape(k, R, C).to(torch.float16), assign, round(var_exp, 5)


@torch.no_grad()
def run_part2_d2moe(dev: torch.device) -> Dict:
    t0 = time.perf_counter()
    print("\n================ PART 2: D2-MoE & Sub-MoE on Real Qwen4-35B-A3B ================", flush=True)
    torch.cuda.reset_peak_memory_stats(dev)
    codec = GPUCodec(dev)
    mf = ModelFile(str(SRC_NVFP4))
    routers, _ = load_layer_routers(mf, SRC_NVFP4)
    exp_off, _ = mf.section("experts")
    H_had = hadamard_matrix(GROUP_SIZE, dev)

    target_layers = [0, 20, 39]
    sample_experts = list(range(0, N_EXPERTS, 16))  # 16 sampled experts per layer
    torch.manual_seed(42)

    methods = [
        ("Plain_1P_g128", 1.6625),
        ("H128_1P_g128", 1.6625),
        ("D2MoE_K1_H128_1P", 1.6938),
        ("D2MoE_K8_H128_1P", 1.9125),
        ("SubMoE_r8_H128_1P", 1.9125),
        ("SubMoE_r32_H128_1P", 2.6625),
        ("Ref_2P_H128", 3.2625),
    ]
    per_layer: Dict[str, Dict] = {}

    with open(SRC_NVFP4, "rb") as f_src:
        for l in target_layers:
            tl0 = time.perf_counter()
            layer_off = exp_off + l * N_EXPERTS * EXPERT_BLOB_BYTES
            f_src.seek(layer_off)
            layer_raw = f_src.read(N_EXPERTS * EXPERT_BLOB_BYTES)

            # Decode all 256 experts into GPU fp16 (~1.5 GiB total)
            Wg_all = torch.empty((N_EXPERTS, 512, 2048), dtype=torch.float16, device=dev)
            Wu_all = torch.empty((N_EXPERTS, 512, 2048), dtype=torch.float16, device=dev)
            Wd_all = torch.empty((N_EXPERTS, 2048, 512), dtype=torch.float16, device=dev)

            bs = 32
            for b0 in range(0, N_EXPERTS, bs):
                b1 = min(N_EXPERTS, b0 + bs)
                B = b1 - b0
                g_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                u_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                d_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                tails = np.empty((B, 4), dtype=np.float32)
                for bi, e in enumerate(range(b0, b1)):
                    off_e = e * EXPERT_BLOB_BYTES
                    g_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e)
                    u_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + MAT_BYTES)
                    d_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + 2 * MAT_BYTES)
                    tails[bi] = struct.unpack_from("<4f", layer_raw, off_e + 3 * MAT_BYTES)
                Wg_all[b0:b1] = codec.decode_nvfp4_batch(g_raw, tails[:, 0], 512, 2048).to(torch.float16)
                Wu_all[b0:b1] = codec.decode_nvfp4_batch(u_raw, tails[:, 1], 512, 2048).to(torch.float16)
                Wd_all[b0:b1] = codec.decode_nvfp4_batch(d_raw, tails[:, 2], 2048, 512).to(torch.float16)

            # 1. Cross-expert similarity & SVD variance explained on Wg, Wu, Wd
            _, wg_stats, U32_g = gram_cross_expert_stats(Wg_all)
            _, wu_stats, U32_u = gram_cross_expert_stats(Wu_all)
            _, wd_stats, U32_d = gram_cross_expert_stats(Wd_all)

            # 2. K=1 Mean Base
            Wg_mean = Wg_all.float().mean(dim=0)
            Wu_mean = Wu_all.float().mean(dim=0)
            Wd_mean = Wd_all.float().mean(dim=0)
            k1_var_g = round(1.0 - (Wg_all.float() - Wg_mean).pow(2).sum().item() / Wg_all.float().pow(2).sum().clamp(min=1e-12).item(), 5)

            # 3. K=8 Cosine K-Means bases
            Wg_k8, asg_g, k8_var_g = cosine_kmeans_experts(Wg_all, k=8, iters=12)
            Wu_k8, asg_u, k8_var_u = cosine_kmeans_experts(Wu_all, k=8, iters=12)
            Wd_k8, asg_d, k8_var_d = cosine_kmeans_experts(Wd_all, k=8, iters=12)

            # 4. Precompute Sub-MoE rank-32 shared basis projections V_32 = U32^T W_flat ([32, 1M])
            # For sampled experts e, rank-r reconstruction is U32[e, :r] @ V32[:r]
            def compute_v32(W_fp16: torch.Tensor, U32: torch.Tensor) -> torch.Tensor:
                E, R, C = W_fp16.shape
                D = R * C
                Wf = W_fp16.reshape(E, D)
                V32 = torch.empty((32, D), dtype=torch.float32, device=dev)
                Ut = U32.T  # [32, 256]
                for c0 in range(0, D, 65536):
                    V32[:, c0 : c0 + 65536] = Ut @ Wf[:, c0 : c0 + 65536].float()
                return V32

            V32_g = compute_v32(Wg_all, U32_g)
            V32_u = compute_v32(Wu_all, U32_u)
            V32_d = compute_v32(Wd_all, U32_d)

            # 5. Evaluate Weight SNR & SwiGLU Output SNR on 16 sampled experts with router-cone probes
            r_mat = torch.from_numpy(routers[l]).to(dev, dtype=torch.float32)  # [256, 2048]
            r_dir = F.normalize(r_mat, dim=-1)

            m_w_snrs: Dict[str, List[float]] = {m: [] for m, _ in methods}
            m_y_snrs: Dict[str, List[float]] = {m: [] for m, _ in methods}
            m_y_coss: Dict[str, List[float]] = {m: [] for m, _ in methods}

            def q1p_had(W_mat: torch.Tensor) -> torch.Tensor:
                Wr = apply_hadamard(W_mat, H_had)
                t, a = quant_1plane_ptq(Wr, g=GROUP_SIZE, iters=4)
                return apply_hadamard(dequant_1plane(t, a, GROUP_SIZE), H_had.T)

            for e in sample_experts:
                Wg = Wg_all[e].float()
                Wu = Wu_all[e].float()
                Wd = Wd_all[e].float()

                # Router-cone probes [128, 2048]
                noise = F.normalize(torch.randn((128, 2048), device=dev), dim=-1)
                X = F.normalize(0.7 * r_dir[e : e + 1] + 0.3 * noise, dim=-1) * math.sqrt(2048.0)
                Y_ref = F.linear(F.silu(F.linear(X, Wg)) * F.linear(X, Wu), Wd)

                def eval_pair(m_name: str, qWg_e: torch.Tensor, qWu_e: torch.Tensor, qWd_e: torch.Tensor):
                    ws1, _ = snr_cos(Wg, qWg_e)
                    ws2, _ = snr_cos(Wu, qWu_e)
                    ws3, _ = snr_cos(Wd, qWd_e)
                    Y_est = F.linear(F.silu(F.linear(X, qWg_e)) * F.linear(X, qWu_e), qWd_e)
                    ys, yc = snr_cos(Y_ref, Y_est)
                    m_w_snrs[m_name].append((ws1 + ws2 + ws3) / 3.0)
                    m_y_snrs[m_name].append(ys)
                    m_y_coss[m_name].append(yc)

                # Plain 1P g=128
                tg, ag = quant_1plane_ptq(Wg, g=GROUP_SIZE, iters=4)
                tu, au = quant_1plane_ptq(Wu, g=GROUP_SIZE, iters=4)
                td, ad = quant_1plane_ptq(Wd, g=GROUP_SIZE, iters=4)
                eval_pair("Plain_1P_g128", dequant_1plane(tg, ag, GROUP_SIZE), dequant_1plane(tu, au, GROUP_SIZE), dequant_1plane(td, ad, GROUP_SIZE))

                # H128 + 1P g=128
                eval_pair("H128_1P_g128", q1p_had(Wg), q1p_had(Wu), q1p_had(Wd))

                # D2-MoE K=1 Mean + 1P Delta + H_128 (base quantized to simulated INT8/FP8)
                bg1 = quant_sym_per_row(Wg_mean, 8)
                bu1 = quant_sym_per_row(Wu_mean, 8)
                bd1 = quant_sym_per_row(Wd_mean, 8)
                eval_pair("D2MoE_K1_H128_1P", bg1 + q1p_had(Wg - bg1), bu1 + q1p_had(Wu - bu1), bd1 + q1p_had(Wd - bd1))

                # D2-MoE K=8 Cluster + 1P Delta + H_128
                bg8 = quant_sym_per_row(Wg_k8[asg_g[e]].float(), 8)
                bu8 = quant_sym_per_row(Wu_k8[asg_u[e]].float(), 8)
                bd8 = quant_sym_per_row(Wd_k8[asg_d[e]].float(), 8)
                eval_pair("D2MoE_K8_H128_1P", bg8 + q1p_had(Wg - bg8), bu8 + q1p_had(Wu - bu8), bd8 + q1p_had(Wd - bd8))

                # Sub-MoE SVD-8 + 1P Delta + H_128
                sg8 = quant_sym_per_row((U32_g[e, :8] @ V32_g[:8]).reshape(512, 2048), 8)
                su8 = quant_sym_per_row((U32_u[e, :8] @ V32_u[:8]).reshape(512, 2048), 8)
                sd8 = quant_sym_per_row((U32_d[e, :8] @ V32_d[:8]).reshape(2048, 512), 8)
                eval_pair("SubMoE_r8_H128_1P", sg8 + q1p_had(Wg - sg8), su8 + q1p_had(Wu - su8), sd8 + q1p_had(Wd - sd8))

                # Sub-MoE SVD-32 + 1P Delta + H_128
                sg32 = quant_sym_per_row((U32_g[e, :32] @ V32_g[:32]).reshape(512, 2048), 8)
                su32 = quant_sym_per_row((U32_u[e, :32] @ V32_u[:32]).reshape(512, 2048), 8)
                sd32 = quant_sym_per_row((U32_d[e, :32] @ V32_d[:32]).reshape(2048, 512), 8)
                eval_pair("SubMoE_r32_H128_1P", sg32 + q1p_had(Wg - sg32), su32 + q1p_had(Wu - su32), sd32 + q1p_had(Wd - sd32))

                # Ref 2P + H_128
                eval_pair(
                    "Ref_2P_H128",
                    apply_hadamard(quant_2plane_ptq(apply_hadamard(Wg, H_had), GROUP_SIZE), H_had.T),
                    apply_hadamard(quant_2plane_ptq(apply_hadamard(Wu, H_had), GROUP_SIZE), H_had.T),
                    apply_hadamard(quant_2plane_ptq(apply_hadamard(Wd, H_had), GROUP_SIZE), H_had.T),
                )

            layer_methods = {}
            for m_name, bpw in methods:
                layer_methods[m_name] = {
                    "bpw": bpw,
                    "weight_snr_db": round(float(np.mean(m_w_snrs[m_name])), 3),
                    "swiglu_snr_db": round(float(np.mean(m_y_snrs[m_name])), 3),
                    "swiglu_cos": round(float(np.mean(m_y_coss[m_name])), 5),
                }

            per_layer[str(l)] = {
                "wg_similarity": wg_stats,
                "wu_similarity": wu_stats,
                "wd_similarity": wd_stats,
                "k1_var_explained_wg": k1_var_g,
                "k8_var_explained": {"wg": k8_var_g, "wu": k8_var_u, "wd": k8_var_d},
                "methods": layer_methods,
            }
            print(
                f"  L{l:02d} ({time.perf_counter()-tl0:.1f}s) | "
                f"Wg cos(mean={wg_stats['cos_mean']:.4f}, p95={wg_stats['cos_p95']:.4f}) | "
                f"VarExp(K1={k1_var_g*100:.2f}%, K8={k8_var_g*100:.2f}%, SVD8={wg_stats['svd_r8_var']*100:.2f}%, SVD32={wg_stats['svd_r32_var']*100:.2f}%) | "
                f"SwiGLU SNR: Plain1P={layer_methods['Plain_1P_g128']['swiglu_snr_db']:.2f}dB, "
                f"H128_1P={layer_methods['H128_1P_g128']['swiglu_snr_db']:.2f}dB, "
                f"K1={layer_methods['D2MoE_K1_H128_1P']['swiglu_snr_db']:.2f}dB, "
                f"K8={layer_methods['D2MoE_K8_H128_1P']['swiglu_snr_db']:.2f}dB, "
                f"SVD8={layer_methods['SubMoE_r8_H128_1P']['swiglu_snr_db']:.2f}dB, "
                f"SVD32={layer_methods['SubMoE_r32_H128_1P']['swiglu_snr_db']:.2f}dB, "
                f"Ref2P={layer_methods['Ref_2P_H128']['swiglu_snr_db']:.2f}dB",
                flush=True,
            )

            del Wg_all, Wu_all, Wd_all, Wg_mean, Wu_mean, Wd_mean, Wg_k8, Wu_k8, Wd_k8, V32_g, V32_u, V32_d
            torch.cuda.empty_cache()

    summary: Dict[str, Dict[str, float]] = {}
    for m_name, bpw in methods:
        summary[m_name] = {
            "bpw": bpw,
            "avg_weight_snr_db": round(float(np.mean([per_layer[str(l)]["methods"][m_name]["weight_snr_db"] for l in target_layers])), 3),
            "avg_swiglu_snr_db": round(float(np.mean([per_layer[str(l)]["methods"][m_name]["swiglu_snr_db"] for l in target_layers])), 3),
            "avg_swiglu_cos": round(float(np.mean([per_layer[str(l)]["methods"][m_name]["swiglu_cos"] for l in target_layers])), 5),
        }

    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    elapsed = time.perf_counter() - t0
    print(f"  Part 2 DONE in {elapsed:.1f}s | peak VRAM={peak_gib:.2f} GiB", flush=True)
    return {
        "model": str(SRC_NVFP4),
        "layers": target_layers,
        "experts_per_layer": N_EXPERTS,
        "sampled_experts_for_swiglu": len(sample_experts),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "per_layer": per_layer,
        "summary": summary,
    }


def main() -> None:
    t_all = time.perf_counter()
    dev = torch.device("cuda")
    p1 = run_part1_eora(dev)
    gc.collect()
    torch.cuda.empty_cache()
    p2 = run_part2_d2moe(dev)

    out = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "part1_eora_tequila": p1,
        "part2_d2moe_submoe": p2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {out['total_elapsed_s']:.1f}s -> saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
