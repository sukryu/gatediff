"""Export a real Qwen/Qwen3.5-2B Layer-11 CV2F0001 binary fixture for standalone Rust cart-engine verification.

Exports:
  1. Layer-11 SwiGLU MLP (gate_proj [6144,2048], up_proj [6144,2048], down_proj [2048,6144])
     quantized with Stream-BitDistill v2 (H_128 + 22K GPTQ + Proximal Domino) 2-Plane 3:1 g=128.
  2. Layer-11 Core projection (first attention/SSM linear layer with in_features==2048)
     quantized with 0%-Clipping 4-Plane Balanced Ternary Core.
  3. 16 strictly disjoint UNSEEN validation activation vectors X_val + exact BF16 reference outputs.
"""

from __future__ import annotations

import gc
import struct
import sys
import time
from pathlib import Path
from typing import List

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
    VAL_EXTRA_DOCS,
    apply_hadamard,
    build_train_docs,
    compute_proximal_domino_wd,
    dequant_1plane,
    hadamard_matrix,
    quant_gptq_ternary,
)

OUT_BIN = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen35_l11_v2_fixture.bin")
LAYER_IDX = 11
N_VAL_TOKENS = 16


def decompose_2p_trits(q_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t1_lut = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int8)
    t2_lut = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int8)
    idx = q_i8.astype(np.int16) + 4
    return t1_lut[idx], t2_lut[idx]


def quantize_4p_balanced(W_f32: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    rmax = np.maximum(np.max(np.abs(W_f32), axis=1, keepdims=True), 1e-8).astype(np.float32)
    step = (rmax / 40.0).astype(np.float32)
    q = np.clip(np.rint(W_f32 / step), -40, 40).astype(np.int16)
    u = q + 40
    t4 = ((u % 3) - 1).astype(np.int8); u //= 3
    t3 = ((u % 3) - 1).astype(np.int8); u //= 3
    t2 = ((u % 3) - 1).astype(np.int8); u //= 3
    t1 = (u - 1).astype(np.int8)
    assert np.array_equal(27 * t1 + 9 * t2 + 3 * t3 + t4, q)
    return [t1, t2, t3, t4], step.squeeze(1)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model.eval()

    layer = model.model.layers[LAYER_IDX]
    cap_x: List[torch.Tensor] = []
    cap_y: List[torch.Tensor] = []

    def _hook(_mod, inp, out):
        cap_x.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to("cpu", dtype=torch.float16))
        cap_y.append(out.detach().reshape(-1, out.shape[-1]).to("cpu", dtype=torch.float16))

    h = layer.mlp.register_forward_hook(_hook)
    for doc in build_train_docs():
        ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
        if ids.shape[1] >= 4:
            model(ids, use_cache=False)
    tr_x = torch.cat(cap_x, dim=0)
    tr_y = torch.cat(cap_y, dim=0)
    cap_x.clear()
    cap_y.clear()

    for doc in list(HELD_OUT_PPL_TEXTS) + list(VAL_EXTRA_DOCS):
        ids = tok(doc, return_tensors="pt", truncation=True, max_length=768).input_ids.to(dev)
        if ids.shape[1] >= 4:
            model(ids, use_cache=False)
    va_x = torch.cat(cap_x, dim=0)
    va_y = torch.cat(cap_y, dim=0)
    h.remove()

    Wg = layer.mlp.gate_proj.weight.detach().to("cpu", dtype=torch.float32)
    Wu = layer.mlp.up_proj.weight.detach().to("cpu", dtype=torch.float32)
    Wd = layer.mlp.down_proj.weight.detach().to("cpu", dtype=torch.float32)

    # Pick first core projection on layer 11 with in_features == Wg.shape[1]
    core_w = None
    core_name = ""
    for name, mod in layer.named_modules():
        if isinstance(mod, torch.nn.Linear) and "mlp" not in name:
            if mod.in_features == Wg.shape[1] and mod.out_features >= 512:
                core_w = mod.weight.detach().to("cpu", dtype=torch.float32)
                core_name = name
                break
    assert core_w is not None, "No core linear layer found on Layer 11"

    del model
    gc.collect()
    torch.cuda.empty_cache()

    d = Wg.shape[1]
    ff = Wg.shape[0]
    core_out = core_w.shape[0]
    H_had = hadamard_matrix(GROUP_SIZE, dev)

    # Rotate train X
    n_tr = tr_x.shape[0]
    X_tr_r = torch.empty_like(tr_x)
    for i0 in range(0, n_tr, 2048):
        xb = tr_x[i0 : i0 + 2048].to(dev, dtype=torch.float32)
        X_tr_r[i0 : i0 + 2048] = apply_hadamard(xb, H_had).to("cpu", dtype=torch.float16)

    Wg_r = apply_hadamard(Wg.to(dev), H_had)
    Wu_r = apply_hadamard(Wu.to(dev), H_had)
    qg, ag = quant_gptq_ternary(Wg_r, X_tr_r, g=GROUP_SIZE, planes=2)
    qu, au = quant_gptq_ternary(Wu_r, X_tr_r, g=GROUP_SIZE, planes=2)
    qWg = dequant_1plane(qg, ag, GROUP_SIZE)
    qWu = dequant_1plane(qu, au, GROUP_SIZE)

    Wd_dom, _ = compute_proximal_domino_wd(Wd.to(dev), X_tr_r, tr_y, qWg, qWu, H_had, lam_ratio=0.05)
    Hs_cpu = torch.empty((n_tr, ff), dtype=torch.float16)
    for i0 in range(0, n_tr, 1024):
        xb = X_tr_r[i0 : i0 + 1024].to(dev, dtype=torch.float32)
        Hs_cpu[i0 : i0 + 1024] = apply_hadamard(F.silu(F.linear(xb, qWg)) * F.linear(xb, qWu), H_had).to(
            "cpu", dtype=torch.float16
        )
    qd, ad = quant_gptq_ternary(apply_hadamard(Wd_dom, H_had), Hs_cpu, g=GROUP_SIZE, planes=2)

    # Select 16 evenly spaced UNSEEN validation tokens
    idxs = torch.linspace(0, va_x.shape[0] - 1, N_VAL_TOKENS).long()
    x_sel = va_x[idxs].float()
    y_mlp_sel = va_y[idxs].float()
    y_core_sel = F.linear(x_sel, core_w).float()

    # Quantize Core 4-Plane Balanced
    c_trits, c_steps = quantize_4p_balanced(core_w.numpy())

    # Pack binary CV2F0001 fixture
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as f:
        f.write(b"CV2F0001")
        f.write(struct.pack("<5I", d, ff, GROUP_SIZE, core_out, N_VAL_TOKENS))
        for q_t, a_t in [(qg, ag), (qu, au), (qd, ad)]:
            t1, t2 = decompose_2p_trits(q_t.cpu().numpy())
            f.write(np.ascontiguousarray(t1, dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(t2, dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(a_t.float().cpu().numpy(), dtype="<f4").tobytes())
        for tp in c_trits:
            f.write(np.ascontiguousarray(tp, dtype=np.int8).tobytes())
        f.write(np.ascontiguousarray(c_steps, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(x_sel.numpy(), dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y_mlp_sel.numpy(), dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y_core_sel.numpy(), dtype="<f4").tobytes())

    print(
        f"Exported real Qwen3.5-2B L{LAYER_IDX} ({core_name} [{core_out}x{d}] + SwiGLU [{ff}x{d}]) "
        f"-> {OUT_BIN} ({OUT_BIN.stat().st_size / 1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
