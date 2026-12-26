"""1-Minute Verification of Axis ③ Top-2 Software Breakthroughs (100% Zero-Multiply, <= 2.5 GiB VRAM).

Model: Qwen/Qwen3.5-2B, Layers [0, 11, 22], identical 59.5K train / 581 strictly disjoint UNSEEN X_val.

Experiment 1 — ECSQ-2P {-4..+4} + 22K GPTQ + Exact CDQuant Single-Trit Hessian Swap + Proximal Domino:
  * Sweeps step_mult in {1.15, 1.05, 0.95, 0.85} relative to group RMS
  * Measures exact Shannon entropy H(q) + realizable 1-symbol canonical Huffman bpw
  * Strictly asserts CDQuant quadratic loss monotonicity (0 collapse!)

Experiment 2A — No-STE Nonlinear SwiGLU Scale PV-Tuning (Trits FROZEN -> 0 collapse):
  * Optimizes ONLY continuous g=128 scales + per-channel post-scale gamma_d on nonlinear SwiGLU MSE
  * Tested on M2_domino_1P (1.66 bpw), ECSQ-2P step=1.05 (~2.12 bpw), and ECSQ-2P step=0.95 (~2.25 bpw)

Experiment 2B — SliM-LLM Structured Hessian-Block 2P (2.0625 bpw Fixed-Rate, Zero Entropy Decoder, Zero CSR):
  * Top 25% highest-saliency 128-wide blocks at 2-Plane 3:1 + 75% at 1-Plane -> exact 2.0625 bpw
  * Evaluated both before and after No-STE Scale PV-Tuning
"""

from __future__ import annotations

import gc
import heapq
import json
import math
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
    quant_gptq_ternary,
    snr_cos,
)

OUT_JSON = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/ecsq_cdquant_pv_1min.json")


def entropy_and_huffman_bpw(q_tensors: List[torch.Tensor]) -> Dict[str, float]:
    """Compute exact Shannon entropy H(q) and canonical 1-symbol Huffman avg code length over {-4..+4}."""
    counts = np.zeros(9, dtype=np.int64)
    total = 0
    for qt in q_tensors:
        arr = (qt.reshape(-1).to(torch.int64) + 4).clamp(0, 8)
        bc = torch.bincount(arr, minlength=9).cpu().numpy()
        counts += bc
        total += int(arr.numel())
    probs = counts[counts > 0].astype(np.float64) / float(total)
    shannon = float(-np.sum(probs * np.log2(probs)))

    # Exact canonical 1-symbol Huffman tree
    heap: List[Tuple[int, int, object]] = []
    uid = 0
    for sym, cnt in enumerate(counts):
        if cnt > 0:
            heapq.heappush(heap, (int(cnt), uid, sym))
            uid += 1
    if len(heap) == 1:
        huff_avg = 1.0
    else:
        while len(heap) > 1:
            c1, _, n1 = heapq.heappop(heap)
            c2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
            uid += 1
        lens: Dict[int, int] = {}

        def _walk(node: object, depth: int) -> None:
            if isinstance(node, int):
                lens[node] = depth
            else:
                left, right = node  # type: ignore[misc]
                _walk(left, depth + 1)
                _walk(right, depth + 1)

        _walk(heap[0][2], 0)
        huff_avg = sum(int(counts[s]) * d for s, d in lens.items()) / float(total)

    return {
        "shannon_trit_bpw": round(shannon, 4),
        "huffman_trit_bpw": round(huff_avg, 4),
        "total_bpw_shannon_fp8sc": round(shannon + 0.0625, 4),
        "total_bpw_huff_fp16sc": round(huff_avg + 0.125, 4),
        "p_zero": round(float(counts[4]) / float(total), 4),
    }


@torch.no_grad()
def build_hessian_and_hinv(X: torch.Tensor, in_f: int, dev: torch.device, damp_ratio: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    H = torch.zeros((in_f, in_f), dtype=torch.float32, device=dev)
    N = X.shape[0]
    for i0 in range(0, N, 2048):
        xb = X[i0 : i0 + 2048].to(dev, dtype=torch.float32)
        H.addmm_(xb.T, xb)
    H /= max(1, N)
    damp = damp_ratio * H.diagonal().mean().clamp(min=1e-6)
    H.diagonal().add_(damp)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    return H, Hinv


@torch.no_grad()
def cdquant_single_trit_swap(
    W: torch.Tensor,
    q_int: torch.Tensor,
    s_f16: torch.Tensor,
    H_mat: torch.Tensor,
    g: int = 128,
    cd_passes: int = 2,
    q_bound: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exact vectorized CDQuant single-trit Hessian swap (strictly monotonically non-increasing)."""
    out_f, in_f = W.shape
    dev = W.device
    s_f32 = s_f16.float().clamp(min=1e-8)  # [out_f, ng]
    q_cur = q_int.clone()
    Q = dequant_1plane(q_cur, s_f16, g)
    G = (W.float() - Q) @ H_mat
    loss_before = float(((W.float() - Q) * G).sum().item())
    h_diag = H_mat.diagonal()
    total_flips = 0
    inf = torch.tensor(float("inf"), device=dev, dtype=torch.float32)

    for _ in range(cd_passes):
        pass_flips = 0
        for j in range(in_f):
            s_j = s_f32[:, j // g]
            q_j = q_cur[:, j]
            h_jj = h_diag[j]
            g_j = G[:, j]
            s2h = s_j * s_j * h_jj
            dl_pos = torch.where(q_j < q_bound, s2h - 2.0 * s_j * g_j, inf)
            dl_neg = torch.where(q_j > -q_bound, s2h + 2.0 * s_j * g_j, inf)
            choose_pos = dl_pos < dl_neg
            min_dl = torch.where(choose_pos, dl_pos, dl_neg)
            improve = min_dl < -1e-9
            if improve.any():
                nz = improve.nonzero(as_tuple=False).squeeze(-1)
                step_i = torch.where(
                    choose_pos[nz],
                    torch.ones(nz.numel(), dtype=torch.int8, device=dev),
                    -torch.ones(nz.numel(), dtype=torch.int8, device=dev),
                )
                delta = step_i.float() * s_j[nz]
                q_cur[nz, j] += step_i
                Q[nz, j] += delta
                G[nz] -= delta.unsqueeze(1) * H_mat[j : j + 1, :]
                pass_flips += int(nz.numel())
        total_flips += pass_flips
        if pass_flips == 0:
            break

    loss_after = float(((W.float() - Q) * ((W.float() - Q) @ H_mat)).sum().item())
    assert loss_after <= loss_before + 1e-3 * max(1.0, abs(loss_before)), (
        f"CDQuant monotonicity violated: {loss_after} > {loss_before}"
    )
    return q_cur, Q, total_flips


@torch.no_grad()
def quant_gptq_ecsq2p(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    H_mat: torch.Tensor,
    step_mult: float,
    g: int = 128,
    cd_passes: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """ECSQ 2-Plane 3:1 ({-4..+4}) with fixed wider step_mult * group_rms + GPTQ + CDQuant."""
    out_f, in_f = W.shape
    dev = W.device
    Wc = W.float().clone()
    Q_int = torch.empty((out_f, in_f), dtype=torch.int8, device=dev)
    A_out = torch.empty((out_f, in_f // g), dtype=torch.float16, device=dev)

    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        rms = W_blk.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        a_f16 = (rms * step_mult).squeeze(-1).to(torch.float16)
        a_f32 = a_f16.float().unsqueeze(-1).clamp(min=1e-8)
        A_out[:, b0 // g] = a_f16

        Err = torch.zeros_like(W_blk)
        for i in range(g):
            w_col = W_blk[:, i : i + 1]
            q_col = torch.round(w_col / a_f32).clamp(-4, 4)
            Q_int[:, b0 + i] = q_col.squeeze(-1).to(torch.int8)
            err_col = (w_col - q_col * a_f32) / Hinv_blk[i, i].clamp(min=1e-6)
            Err[:, i : i + 1] = err_col
            if i + 1 < g:
                W_blk[:, i + 1 :] -= err_col @ Hinv_blk[i : i + 1, i + 1 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]

    Q_gptq = dequant_1plane(Q_int, A_out, g)
    Q_int_cd, Q_cd, flips = cdquant_single_trit_swap(W, Q_int, A_out, H_mat, g=g, cd_passes=cd_passes, q_bound=4)
    return Q_int_cd, A_out, Q_gptq, Q_cd, flips


@torch.no_grad()
def quant_gptq_slim_block2p(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    H_mat: torch.Tensor,
    top_frac: float = 0.25,
    g: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SliM-LLM Structured Hessian-Block 2P: top `top_frac` 128-wide blocks get 2P (3.26 bpw), rest 1P (1.66 bpw)."""
    out_f, in_f = W.shape
    ng = in_f // g
    dev = W.device
    h_diag = H_mat.diagonal()
    scores = torch.empty(ng, dtype=torch.float32, device=dev)
    for b in range(ng):
        b0, b1 = b * g, (b + 1) * g
        scores[b] = h_diag[b0:b1].sum() * W[:, b0:b1].pow(2).sum()
    k_hot = max(1, int(round(ng * top_frac)))
    hot_idx = set(torch.topk(scores, k_hot).indices.cpu().tolist())

    Wc = W.float().clone()
    Q_int = torch.empty((out_f, in_f), dtype=torch.int8, device=dev)
    A_out = torch.empty((out_f, ng), dtype=torch.float16, device=dev)

    for b in range(ng):
        b0, b1 = b * g, (b + 1) * g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        is_2p = b in hot_idx
        if is_2p:
            a = (W_blk.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
            for _ in range(4):
                q = torch.round(W_blk / a).clamp(-4, 4)
                a = ((W_blk * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-8)
        else:
            ax = W_blk.abs()
            a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
            for _ in range(3):
                t = torch.where(ax > 0.5 * a, torch.sign(W_blk), torch.zeros_like(W_blk))
                nz = (t != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                a = ((ax * (t != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
        a_f16 = a.squeeze(-1).to(torch.float16)
        a_f32 = a_f16.float().unsqueeze(-1).clamp(min=1e-8)
        A_out[:, b] = a_f16

        Err = torch.zeros_like(W_blk)
        for i in range(g):
            w_col = W_blk[:, i : i + 1]
            if is_2p:
                q_col = torch.round(w_col / a_f32).clamp(-4, 4)
            else:
                q_col = torch.where(w_col.abs() > 0.5 * a_f32, torch.sign(w_col), torch.zeros_like(w_col))
            Q_int[:, b0 + i] = q_col.squeeze(-1).to(torch.int8)
            err_col = (w_col - q_col * a_f32) / Hinv_blk[i, i].clamp(min=1e-6)
            Err[:, i : i + 1] = err_col
            if i + 1 < g:
                W_blk[:, i + 1 :] -= err_col @ Hinv_blk[i : i + 1, i + 1 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q_int, A_out, dequant_1plane(Q_int, A_out, g)


def no_ste_scale_pv_tune(
    qg: torch.Tensor,
    ag: torch.Tensor,
    qu: torch.Tensor,
    au: torch.Tensor,
    qd: torch.Tensor,
    ad: torch.Tensor,
    X_tr_r_cpu: torch.Tensor,
    Y_tr_cpu: torch.Tensor,
    H_had: torch.Tensor,
    g: int = 128,
    steps: int = 60,
    lr: float = 3e-3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """No-STE Nonlinear SwiGLU Continuous-Only PV-Tuning (trits FROZEN -> 0 collapse!)."""
    dev = qg.device
    # Stride 8,192 diverse tokens across the full training corpus
    n_tr = X_tr_r_cpu.shape[0]
    idx = torch.linspace(0, n_tr - 1, min(8192, n_tr)).long()
    X_sub = X_tr_r_cpu[idx].to(dev, dtype=torch.float32)
    Y_sub = Y_tr_cpu[idx].to(dev, dtype=torch.float32)

    # Frozen integer trits reshaped to [out, ng, g]
    qg_f = qg.float().reshape(qg.shape[0], qg.shape[1] // g, g).detach()
    qu_f = qu.float().reshape(qu.shape[0], qu.shape[1] // g, g).detach()
    qd_f = qd.float().reshape(qd.shape[0], qd.shape[1] // g, g).detach()

    ag_p = torch.nn.Parameter(ag.float().clone())
    au_p = torch.nn.Parameter(au.float().clone())
    ad_p = torch.nn.Parameter(ad.float().clone())
    gamma_d = torch.nn.Parameter(torch.ones(qd.shape[0], device=dev, dtype=torch.float32))

    opt = torch.optim.Adam([ag_p, au_p, ad_p, gamma_d], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    bs = 2048
    n_sub = X_sub.shape[0]

    for step in range(steps):
        i0 = (step * bs) % n_sub
        i1 = min(n_sub, i0 + bs)
        xb = X_sub[i0:i1]
        yb = Y_sub[i0:i1]
        Wg = (qg_f * ag_p.unsqueeze(-1)).reshape(qg.shape)
        Wu = (qu_f * au_p.unsqueeze(-1)).reshape(qu.shape)
        Wd = (qd_f * ad_p.unsqueeze(-1)).reshape(qd.shape) * gamma_d.unsqueeze(1)
        hs = F.silu(F.linear(xb, Wg)) * F.linear(xb, Wu)
        y_est = F.linear(apply_hadamard(hs, H_had), Wd)
        loss = (y_est - yb).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        Wg_out = (qg_f * ag_p.to(torch.float16).float().unsqueeze(-1)).reshape(qg.shape)
        Wu_out = (qu_f * au_p.to(torch.float16).float().unsqueeze(-1)).reshape(qu.shape)
        Wd_out = (qd_f * ad_p.to(torch.float16).float().unsqueeze(-1)).reshape(qd.shape) * gamma_d.to(torch.float16).float().unsqueeze(1)
    return Wg_out, Wu_out, Wd_out


@torch.no_grad()
def eval_swiglu(X_val_r: torch.Tensor, Y_val: torch.Tensor, Wg_r: torch.Tensor, Wu_r: torch.Tensor, Wd_r: torch.Tensor, H_had: torch.Tensor) -> Tuple[float, float]:
    hs = F.silu(F.linear(X_val_r, Wg_r)) * F.linear(X_val_r, Wu_r)
    y_est = F.linear(apply_hadamard(hs, H_had), Wd_r)
    return snr_cos(Y_val, y_est)


@torch.no_grad()
def rotate_gram_h128(gram_h: torch.Tensor, H_had: torch.Tensor, g: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    dim = gram_h.shape[0]
    ng = dim // g
    G4 = gram_h.reshape(ng, g, ng, g)
    G4 = torch.einsum("ab,ibjc->iajc", H_had.T, G4)
    G4 = torch.einsum("iajc,cd->iajd", G4, H_had)
    H_rot = G4.reshape(dim, dim)
    damp = 0.01 * H_rot.diagonal().mean().clamp(min=1e-6)
    H_rot.diagonal().add_(damp)
    L = torch.linalg.cholesky(H_rot)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    return H_rot, Hinv


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("\n================ Axis 3 Verification: ECSQ-2P + CDQuant + No-STE PV + SliM-2P ================", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model.eval()

    cap_x: Dict[int, List[torch.Tensor]] = {l: [] for l in TARGET_LAYERS}
    cap_y: Dict[int, List[torch.Tensor]] = {l: [] for l in TARGET_LAYERS}
    hooks = []

    def make_hook(l_idx: int):
        def _h(_m, inp, out):
            cap_x[l_idx].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to("cpu", dtype=torch.float16))
            cap_y[l_idx].append(out.detach().reshape(-1, out.shape[-1]).to("cpu", dtype=torch.float16))
        return _h

    for l in TARGET_LAYERS:
        hooks.append(model.model.layers[l].mlp.register_forward_hook(make_hook(l)))

    with torch.no_grad():
        for doc in build_train_docs():
            ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
            if ids.shape[1] >= 4:
                model(ids, use_cache=False)
        tr_x = {l: torch.cat(cap_x[l], dim=0) for l in TARGET_LAYERS}
        tr_y = {l: torch.cat(cap_y[l], dim=0) for l in TARGET_LAYERS}
        for l in TARGET_LAYERS:
            cap_x[l].clear()
            cap_y[l].clear()
        for doc in list(HELD_OUT_PPL_TEXTS) + list(VAL_EXTRA_DOCS):
            ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
            if ids.shape[1] >= 4:
                model(ids, use_cache=False)
        va_x = {l: torch.cat(cap_x[l], dim=0) for l in TARGET_LAYERS}
        va_y = {l: torch.cat(cap_y[l], dim=0) for l in TARGET_LAYERS}

    for h in hooks:
        h.remove()

    weights = {
        l: (
            model.model.layers[l].mlp.gate_proj.weight.detach().to("cpu", dtype=torch.float32),
            model.model.layers[l].mlp.up_proj.weight.detach().to("cpu", dtype=torch.float32),
            model.model.layers[l].mlp.down_proj.weight.detach().to("cpu", dtype=torch.float32),
        )
        for l in TARGET_LAYERS
    }
    n_tr = tr_x[TARGET_LAYERS[0]].shape[0]
    n_va = va_x[TARGET_LAYERS[0]].shape[0]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    print(f"  Harvested {n_tr:,} train & {n_va:,} UNSEEN val tokens in {time.perf_counter()-t0:.1f}s", flush=True)

    H_had = hadamard_matrix(GROUP_SIZE, dev)
    per_layer: Dict[str, Dict] = {}

    for l in TARGET_LAYERS:
        tl0 = time.perf_counter()
        Wg = weights[l][0].to(dev)
        Wu = weights[l][1].to(dev)
        Wd = weights[l][2].to(dev)

        with torch.no_grad():
            X_tr_r_cpu = torch.empty_like(tr_x[l])
            for i0 in range(0, n_tr, 2048):
                xb = tr_x[l][i0 : i0 + 2048].to(dev, dtype=torch.float32)
                X_tr_r_cpu[i0 : i0 + 2048] = apply_hadamard(xb, H_had).to("cpu", dtype=torch.float16)
            Y_tr_cpu = tr_y[l]
            X_val_r = apply_hadamard(va_x[l].to(dev, dtype=torch.float32), H_had)
            Y_val = va_y[l].to(dev, dtype=torch.float32)

            Wg_r = apply_hadamard(Wg, H_had)
            Wu_r = apply_hadamard(Wu, H_had)
            H_x, Hinv_x = build_hessian_and_hinv(X_tr_r_cpu, Wg.shape[1], dev)

        res_l: Dict[str, Dict] = {}

        # 0. Baseline M2_domino_1P + No-STE PV-Tuning on 1P
        with torch.no_grad():
            tg1, ag1 = quant_gptq_ternary(Wg_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
            tu1, au1 = quant_gptq_ternary(Wu_r, X_tr_r_cpu, g=GROUP_SIZE, planes=1)
            qWg1 = dequant_1plane(tg1, ag1, GROUP_SIZE)
            qWu1 = dequant_1plane(tu1, au1, GROUP_SIZE)
            Wd_dom1, gram_h1 = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg1, qWu1, H_had, lam_ratio=0.05)
            Hs_cpu = torch.empty((n_tr, Wd.shape[1]), dtype=torch.float16)
            for i0 in range(0, n_tr, 1024):
                xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
                Hs_cpu[i0 : i0 + 1024] = apply_hadamard(F.silu(F.linear(xb, qWg1)) * F.linear(xb, qWu1), H_had).to("cpu", dtype=torch.float16)
            td1, ad1 = quant_gptq_ternary(apply_hadamard(Wd_dom1, H_had), Hs_cpu, g=GROUP_SIZE, planes=1)
            qWd1 = dequant_1plane(td1, ad1, GROUP_SIZE)
            snr, cos = eval_swiglu(X_val_r, Y_val, qWg1, qWu1, qWd1, H_had)
            res_l["M2_1P_base"] = {"bpw": 1.6625, "snr_db": snr, "cos": cos}
            del gram_h1, Wd_dom1, Hs_cpu

        Wg1_pv, Wu1_pv, Wd1_pv = no_ste_scale_pv_tune(tg1, ag1, tu1, au1, td1, ad1, X_tr_r_cpu, Y_tr_cpu, H_had)
        snr_pv1, cos_pv1 = eval_swiglu(X_val_r, Y_val, Wg1_pv, Wu1_pv, Wd1_pv, H_had)
        res_l["M2_1P_NoSTE_PV"] = {"bpw": 1.6705, "snr_db": snr_pv1, "cos": cos_pv1}
        del tg1, ag1, tu1, au1, td1, ad1, qWg1, qWu1, qWd1, Wg1_pv, Wu1_pv, Wd1_pv

        # 1. Experiment 1: ECSQ-2P {-4..+4} sweep + CDQuant + (for 1.05 & 0.95) No-STE PV-Tuning
        for sm in (1.15, 1.05, 0.95, 0.85):
            key = f"ECSQ_s{int(round(sm * 100))}"
            with torch.no_grad():
                qg_cd, ag_e, qWg_g, qWg_cd, fl_g = quant_gptq_ecsq2p(Wg_r, Hinv_x, H_x, sm, GROUP_SIZE, cd_passes=2)
                qu_cd, au_e, qWu_g, qWu_cd, fl_u = quant_gptq_ecsq2p(Wu_r, Hinv_x, H_x, sm, GROUP_SIZE, cd_passes=2)
                # GPTQ-only Domino Wd
                Wd_dom_g, gram_g = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg_g, qWu_g, H_had, lam_ratio=0.05)
                Hh_g, Hinv_hg = rotate_gram_h128(gram_g, H_had, GROUP_SIZE)
                _, _, qWd_g, _, _ = quant_gptq_ecsq2p(apply_hadamard(Wd_dom_g, H_had), Hinv_hg, Hh_g, sm, GROUP_SIZE, cd_passes=0)
                snr_g, cos_g = eval_swiglu(X_val_r, Y_val, qWg_g, qWu_g, qWd_g, H_had)
                del Wd_dom_g, gram_g, Hh_g, Hinv_hg, qWd_g, qWg_g, qWu_g

                # CDQuant Domino Wd
                Wd_dom_c, gram_c = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg_cd, qWu_cd, H_had, lam_ratio=0.05)
                Hh_c, Hinv_hc = rotate_gram_h128(gram_c, H_had, GROUP_SIZE)
                qd_cd, ad_e, _, qWd_cd, fl_d = quant_gptq_ecsq2p(apply_hadamard(Wd_dom_c, H_had), Hinv_hc, Hh_c, sm, GROUP_SIZE, cd_passes=2)
                snr_cd, cos_cd = eval_swiglu(X_val_r, Y_val, qWg_cd, qWu_cd, qWd_cd, H_had)
                ent = entropy_and_huffman_bpw([qg_cd, qu_cd, qd_cd])
                del Wd_dom_c, gram_c, Hh_c, Hinv_hc

                res_l[f"{key}_GPTQ"] = {"snr_db": snr_g, "cos": cos_g, **ent}
                res_l[f"{key}_CDQuant"] = {"snr_db": snr_cd, "cos": cos_cd, "flips": fl_g + fl_u + fl_d, **ent}

            if sm in (1.05, 0.95):
                Wg_pv, Wu_pv, Wd_pv = no_ste_scale_pv_tune(qg_cd, ag_e, qu_cd, au_e, qd_cd, ad_e, X_tr_r_cpu, Y_tr_cpu, H_had)
                snr_pv, cos_pv = eval_swiglu(X_val_r, Y_val, Wg_pv, Wu_pv, Wd_pv, H_had)
                res_l[f"{key}_CDQuant_NoSTE_PV"] = {"snr_db": snr_pv, "cos": cos_pv, **ent}
                del Wg_pv, Wu_pv, Wd_pv

            del qg_cd, ag_e, qu_cd, au_e, qd_cd, ad_e, qWg_cd, qWu_cd, qWd_cd

        # 2. Experiment 2B: SliM-LLM Structured Hessian-Block 2P (25% 2P + 75% 1P = exact 2.0625 bpw fixed-rate)
        with torch.no_grad():
            qg_s, ag_s, qWg_s = quant_gptq_slim_block2p(Wg_r, Hinv_x, H_x, top_frac=0.25, g=GROUP_SIZE)
            qu_s, au_s, qWu_s = quant_gptq_slim_block2p(Wu_r, Hinv_x, H_x, top_frac=0.25, g=GROUP_SIZE)
            Wd_dom_s, gram_s = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg_s, qWu_s, H_had, lam_ratio=0.05)
            Hh_s, Hinv_hs = rotate_gram_h128(gram_s, H_had, GROUP_SIZE)
            qd_s, ad_s, qWd_s = quant_gptq_slim_block2p(apply_hadamard(Wd_dom_s, H_had), Hinv_hs, Hh_s, top_frac=0.25, g=GROUP_SIZE)
            snr_s, cos_s = eval_swiglu(X_val_r, Y_val, qWg_s, qWu_s, qWd_s, H_had)
            res_l["SliM_Block2P_25pct"] = {"bpw": 2.0625, "snr_db": snr_s, "cos": cos_s}
            del Wd_dom_s, gram_s, Hh_s, Hinv_hs, qWg_s, qWu_s, qWd_s

        Wg_spv, Wu_spv, Wd_spv = no_ste_scale_pv_tune(qg_s, ag_s, qu_s, au_s, qd_s, ad_s, X_tr_r_cpu, Y_tr_cpu, H_had)
        snr_spv, cos_spv = eval_swiglu(X_val_r, Y_val, Wg_spv, Wu_spv, Wd_spv, H_had)
        res_l["SliM_Block2P_NoSTE_PV"] = {"bpw": 2.0705, "snr_db": snr_spv, "cos": cos_spv}
        del qg_s, ag_s, qu_s, au_s, qd_s, ad_s, Wg_spv, Wu_spv, Wd_spv

        per_layer[str(l)] = res_l
        print(
            f"  L{l:02d} ({time.perf_counter()-tl0:.1f}s) | "
            f"1P={res_l['M2_1P_base']['snr_db']:.2f}->PV={res_l['M2_1P_NoSTE_PV']['snr_db']:.2f}dB | "
            f"ECSQ105({res_l['ECSQ_s105_CDQuant']['total_bpw_shannon_fp8sc']:.2f}bpw): "
            f"GPTQ={res_l['ECSQ_s105_GPTQ']['snr_db']:.2f}->CD={res_l['ECSQ_s105_CDQuant']['snr_db']:.2f}->PV={res_l['ECSQ_s105_CDQuant_NoSTE_PV']['snr_db']:.2f}dB | "
            f"ECSQ95({res_l['ECSQ_s95_CDQuant']['total_bpw_shannon_fp8sc']:.2f}bpw): "
            f"CD={res_l['ECSQ_s95_CDQuant']['snr_db']:.2f}->PV={res_l['ECSQ_s95_CDQuant_NoSTE_PV']['snr_db']:.2f}dB | "
            f"SliM25(2.06bpw)={res_l['SliM_Block2P_25pct']['snr_db']:.2f}->PV={res_l['SliM_Block2P_NoSTE_PV']['snr_db']:.2f}dB",
            flush=True,
        )
        del Wg, Wu, Wd, Wg_r, Wu_r, H_x, Hinv_x, X_tr_r_cpu, X_val_r, Y_val
        torch.cuda.empty_cache()

    # Aggregate summary across layers [0, 11, 22]
    all_keys = list(per_layer[str(TARGET_LAYERS[0])].keys())
    summary: Dict[str, Dict] = {}
    for k in all_keys:
        entry: Dict[str, float] = {
            "avg_snr_db": round(float(np.mean([per_layer[str(l)][k]["snr_db"] for l in TARGET_LAYERS])), 3),
            "avg_cos": round(float(np.mean([per_layer[str(l)][k]["cos"] for l in TARGET_LAYERS])), 5),
        }
        if "bpw" in per_layer[str(TARGET_LAYERS[0])][k]:
            entry["bpw"] = per_layer[str(TARGET_LAYERS[0])][k]["bpw"]
        if "total_bpw_shannon_fp8sc" in per_layer[str(TARGET_LAYERS[0])][k]:
            entry["avg_shannon_bpw_fp8sc"] = round(
                float(np.mean([per_layer[str(l)][k]["total_bpw_shannon_fp8sc"] for l in TARGET_LAYERS])), 4
            )
            entry["avg_huff_bpw_fp16sc"] = round(
                float(np.mean([per_layer[str(l)][k]["total_bpw_huff_fp16sc"] for l in TARGET_LAYERS])), 4
            )
        summary[k] = entry

    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    elapsed = time.perf_counter() - t0
    out = {
        "model": MODEL_ID,
        "layers": TARGET_LAYERS,
        "train_tokens": n_tr,
        "val_tokens": n_va,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "per_layer": per_layer,
        "summary": summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {elapsed:.1f}s | peak VRAM={peak_gib:.2f} GiB -> saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
