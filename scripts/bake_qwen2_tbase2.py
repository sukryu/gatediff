"""Bake Qwen/Qwen2.5-1.5B-Instruct into a standalone TBASE02 (.tbase2) file for pure-Rust cart-engine.

- 1-Block O(1)-VRAM Cross-Layer Domino Stream-BitDistill v2 (<= 1.8 GiB peak GPU VRAM)
- Core (q_proj, k_proj, v_proj, o_proj): 0%-Clipping 4-Plane Balanced Ternary (SBD1 base-3 packed)
- SwiGLU MLPs (gate_proj, up_proj, down_proj): Online H_128 + 22K GPTQ + Proximal Domino 2-Plane 3:1 g=128
- Tied embed_tokens / lm_head: per-row Q8_0
- Also exports BF16 Teacher next-token reference logits for standalone Rust parity verification.
"""

from __future__ import annotations

import gc
import glob
import json
import os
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

from exp_h2_stream_bitdistill_v2 import (  # noqa: E402
    GROUP_SIZE,
    FrozenZeroMulCoreLinear,
    HadamardFrozenTernaryLinear,
    apply_hadamard,
    build_calib_sequences,
    capture_layer_kwargs,
    dequant_mat,
    hadamard_matrix,
    quant_gptq_ternary,
    _move_obj,
)
from stream_bitdistill_qwen4 import pack_trits_base3_np  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_TBASE2 = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen25-1.5b-sbdv2.tbase2")
OUT_REF_LOGITS = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen25_ref_logits.bin")
PARITY_PROMPT = (
    "<|im_start|>user\n"
    "Write a Python function def binary_search_left(nums, target) without bisect."
    "<|im_end|>\n<|im_start|>assistant\n"
)


def decompose_2p_trits(q_i8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t1_lut = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int8)
    t2_lut = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int8)
    idx = q_i8.astype(np.int16) + 4
    return t1_lut[idx], t2_lut[idx]


def quantize_4p_balanced(W_f32: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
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


class BlobWriter:
    def __init__(self) -> None:
        self.buf = bytearray()

    def _pad64(self) -> None:
        rem = len(self.buf) % 64
        if rem:
            self.buf.extend(b"\x00" * (64 - rem))

    def write_bytes(self, data: bytes) -> Dict[str, int]:
        self._pad64()
        off = len(self.buf)
        self.buf.extend(data)
        return {"offset": off, "length": len(data)}

    def write_f32(self, arr: np.ndarray) -> Dict[str, int]:
        return self.write_bytes(np.ascontiguousarray(arr, dtype="<f4").tobytes())


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"))
    assert snaps, "Qwen/Qwen2.5-1.5B-Instruct snapshot not found in HF cache"
    snap_dir = Path(snaps[0])
    cfg_raw = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    tok_bytes = (snap_dir / "tokenizer.json").read_bytes()

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
    model.eval()

    # 1. Capture exact BF16 Teacher next-token logits on PARITY_PROMPT
    model.to(dev)
    p_ids = tok(PARITY_PROMPT, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    ref_logits = model(p_ids, use_cache=False).logits[0, -1].float().cpu().numpy()
    OUT_REF_LOGITS.parent.mkdir(parents=True, exist_ok=True)
    OUT_REF_LOGITS.write_bytes(np.ascontiguousarray(ref_logits, dtype="<f4").tobytes())
    top1_id = int(np.argmax(ref_logits))
    print(f"  Saved BF16 reference logits -> {OUT_REF_LOGITS} (top1={top1_id} {tok.decode([top1_id])!r})", flush=True)

    # 2. Prepare 1-Block O(1)-VRAM Domino Streaming
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    calib_ids = build_calib_sequences(tok, target_tokens=16384, seq_len=256)
    batch_sz = 8
    N_seq = calib_ids.shape[0]
    kw_cpu = next(iter(capture_layer_kwargs(model, calib_ids[:batch_sz]).values()))

    X_teacher = model.model.embed_tokens(calib_ids).to(torch.bfloat16).cpu()
    X_student = X_teacher.clone()

    bw = BlobWriter()
    tok_blob = bw.write_bytes(tok_bytes)

    # Tied embed_tokens / lm_head -> per-row Q8_0
    emb_w = model.model.embed_tokens.weight.detach().float().cpu().numpy()  # [V, D]
    emb_amax = np.maximum(np.max(np.abs(emb_w), axis=1, keepdims=True), 1e-6).astype(np.float32)
    emb_scales = (emb_amax.squeeze(1) / 127.0).astype(np.float32)
    emb_q8 = np.clip(np.rint(emb_w * (127.0 / emb_amax)), -127, 127).astype(np.int8)
    emb_scales_blob = bw.write_f32(emb_scales)
    emb_data_blob = bw.write_bytes(np.ascontiguousarray(emb_q8).tobytes())
    final_norm_blob = bw.write_f32(model.model.norm.weight.detach().float().cpu().numpy())

    H_128 = hadamard_matrix(GROUP_SIZE, dev)
    num_layers = len(model.model.layers)
    layer_metas: List[Dict] = []
    core_params = 0
    mlp_params = 0

    for l in range(num_layers):
        layer = model.model.layers[l].to(dev)
        # Teacher block outputs
        Y_t_chunks = []
        for s0 in range(0, N_seq, batch_sz):
            s1 = min(s0 + batch_sz, N_seq)
            xb = X_teacher[s0:s1].to(dev)
            kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(next(iter(capture_layer_kwargs(model, calib_ids[s0:s1]).values())), dev)
            out = layer(xb, **kw_b)
            yb = out[0] if isinstance(out, tuple) else out
            Y_t_chunks.append(yb.detach().to(torch.bfloat16).cpu())
        Y_teacher = torch.cat(Y_t_chunks, dim=0)

        # Quantize Core (q, k, v, o) -> 4P Balanced Ternary
        attn = layer.self_attn
        core_blobs: Dict[str, Dict] = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(attn, pname)
            w_np = lin.weight.detach().float().cpu().numpy()
            core_params += w_np.size
            planes, steps = quantize_4p_balanced(w_np)
            p_blobs = [bw.write_bytes(pack_trits_base3_np(tp)[0]) for tp in planes]
            s_blob = bw.write_f32(steps)
            core_blobs[pname] = {
                "out_dim": int(w_np.shape[0]),
                "in_dim": int(w_np.shape[1]),
                "planes_sbd1": p_blobs,
                "row_step_scales": s_blob,
            }
            setattr(attn, pname, FrozenZeroMulCoreLinear(lin).to(dev))

        # Harvest student MLP inputs & Domino residual targets
        X_mlp_chunks, Y_mlp_tgt_chunks = [], []
        mlp_io: Dict[str, torch.Tensor] = {}

        def _hook(_m, inp, out):
            mlp_io["in"] = inp[0].detach()
            mlp_io["out"] = out.detach()

        h_mlp = layer.mlp.register_forward_hook(_hook)
        for s0 in range(0, N_seq, batch_sz):
            s1 = min(s0 + batch_sz, N_seq)
            xb = X_student[s0:s1].to(dev)
            yt = Y_teacher[s0:s1].to(dev)
            kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(next(iter(capture_layer_kwargs(model, calib_ids[s0:s1]).values())), dev)
            out = layer(xb, **kw_b)
            ys_cur = out[0] if isinstance(out, tuple) else out
            y_tgt = yt - (ys_cur - mlp_io["out"])
            X_mlp_chunks.append(mlp_io["in"].reshape(-1, mlp_io["in"].shape[-1]).to(torch.float16).cpu())
            Y_mlp_tgt_chunks.append(y_tgt.reshape(-1, y_tgt.shape[-1]).to(torch.float16).cpu())
        h_mlp.remove()
        X_mlp_cpu = torch.cat(X_mlp_chunks, dim=0)
        Y_mlp_tgt_cpu = torch.cat(Y_mlp_tgt_chunks, dim=0)

        # Quantize MLP (gate, up, down) -> Online H_128 + GPTQ + Proximal Domino 2-Plane 3:1 g=128
        Wg = layer.mlp.gate_proj.weight.data.float()
        Wu = layer.mlp.up_proj.weight.data.float()
        Wd = layer.mlp.down_proj.weight.data.float()
        mlp_params += Wg.numel() + Wu.numel() + Wd.numel()

        N_tok = X_mlp_cpu.shape[0]
        X_mlp_r_cpu = torch.cat(
            [apply_hadamard(X_mlp_cpu[i0 : i0 + 2048].to(dev, dtype=torch.float32), H_128).to(torch.float16).cpu() for i0 in range(0, N_tok, 2048)],
            dim=0,
        )
        fg = quant_gptq_ternary(apply_hadamard(Wg, H_128), X_mlp_r_cpu, GROUP_SIZE, planes=2)
        fu = quant_gptq_ternary(apply_hadamard(Wu, H_128), X_mlp_r_cpu, GROUP_SIZE, planes=2)
        qWg = dequant_mat(*fg, GROUP_SIZE)
        qWu = dequant_mat(*fu, GROUP_SIZE)

        mid_f, out_f = Wd.shape[1], Wd.shape[0]
        gram = torch.zeros((mid_f, mid_f), dtype=torch.float32, device=dev)
        rhs = torch.zeros((mid_f, out_f), dtype=torch.float32, device=dev)
        Hs_r_chunks = []
        for i0 in range(0, N_tok, 1024):
            xb = X_mlp_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            yb = Y_mlp_tgt_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
            hs = F.silu(F.linear(xb, qWg)) * F.linear(xb, qWu)
            gram.addmm_(hs.T, hs)
            rhs.addmm_(hs.T, yb)
            Hs_r_chunks.append(apply_hadamard(hs, H_128).to(torch.float16).cpu())
        gram /= max(1, N_tok)
        rhs /= max(1, N_tok)
        lam = 0.05 * gram.diagonal().mean().clamp(min=1e-6)
        gram.diagonal().add_(lam)
        Wd_star = torch.linalg.solve(gram, rhs + lam * Wd.T).T
        Hs_r_cpu = torch.cat(Hs_r_chunks, dim=0)
        fd = quant_gptq_ternary(apply_hadamard(Wd_star, H_128), Hs_r_cpu, GROUP_SIZE, planes=2)

        mlp_blobs: Dict[str, Dict] = {}
        for mname, (qt, at) in [("gate_proj", fg), ("up_proj", fu), ("down_proj", fd)]:
            t1, t2 = decompose_2p_trits(qt.cpu().numpy())
            mlp_blobs[mname] = {
                "out_dim": int(qt.shape[0]),
                "in_dim": int(qt.shape[1]),
                "group_size": GROUP_SIZE,
                "plane1_sbd1": bw.write_bytes(pack_trits_base3_np(t1)[0]),
                "plane2_sbd1": bw.write_bytes(pack_trits_base3_np(t2)[0]),
                "group_scales": bw.write_f32(at.float().cpu().numpy()),
            }

        layer.mlp.gate_proj = HadamardFrozenTernaryLinear(*fg, H_128, planes=2, group_size=GROUP_SIZE).to(dev)
        layer.mlp.up_proj = HadamardFrozenTernaryLinear(*fu, H_128, planes=2, group_size=GROUP_SIZE).to(dev)
        layer.mlp.down_proj = HadamardFrozenTernaryLinear(*fd, H_128, planes=2, group_size=GROUP_SIZE).to(dev)

        # Advance X_student
        X_s_next = []
        for s0 in range(0, N_seq, batch_sz):
            s1 = min(s0 + batch_sz, N_seq)
            xb = X_student[s0:s1].to(dev)
            kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(next(iter(capture_layer_kwargs(model, calib_ids[s0:s1]).values())), dev)
            out = layer(xb, **kw_b)
            ys = out[0] if isinstance(out, tuple) else out
            X_s_next.append(ys.detach().to(torch.bfloat16).cpu())
        X_student = torch.cat(X_s_next, dim=0)
        X_teacher = Y_teacher

        lcos = F.cosine_similarity(X_student.reshape(1, -1).float(), X_teacher.reshape(1, -1).float()).item()
        if l in (0, num_layers // 2, num_layers - 1):
            print(
                f"  [Bake TBASE02] Layer {l:02d}/{num_layers-1} | Domino cos={lcos:.5f} | "
                f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
                flush=True,
            )

        layer_metas.append(
            {
                "input_layernorm": bw.write_f32(layer.input_layernorm.weight.detach().float().cpu().numpy()),
                "post_attention_layernorm": bw.write_f32(layer.post_attention_layernorm.weight.detach().float().cpu().numpy()),
                "q_bias": bw.write_f32(attn.q_proj.bias.detach().float().cpu().numpy()) if attn.q_proj.bias is not None else None,
                "k_bias": bw.write_f32(attn.k_proj.bias.detach().float().cpu().numpy()) if attn.k_proj.bias is not None else None,
                "v_bias": bw.write_f32(attn.v_proj.bias.detach().float().cpu().numpy()) if attn.v_proj.bias is not None else None,
                **core_blobs,
                **mlp_blobs,
            }
        )

        layer.cpu()
        del Wg, Wu, Wd, qWg, qWu, Wd_star, gram, rhs, X_mlp_cpu, Y_mlp_tgt_cpu, X_mlp_r_cpu, Hs_r_cpu
        torch.cuda.empty_cache()

    bpw_core = 4 * 1.60 + 0.0156
    bpw_mlp = 2 * 1.60 + 16.0 / GROUP_SIZE
    eff_bpw = (core_params * bpw_core + mlp_params * bpw_mlp) / max(1, core_params + mlp_params)

    manifest = {
        "schema": "tbase02-sbdv2-v1",
        "model_id": MODEL_ID,
        "hidden_size": int(cfg_raw["hidden_size"]),
        "intermediate_size": int(cfg_raw["intermediate_size"]),
        "num_hidden_layers": int(cfg_raw["num_hidden_layers"]),
        "num_attention_heads": int(cfg_raw["num_attention_heads"]),
        "num_key_value_heads": int(cfg_raw["num_key_value_heads"]),
        "head_dim": int(cfg_raw["hidden_size"] // cfg_raw["num_attention_heads"]),
        "vocab_size": int(cfg_raw["vocab_size"]),
        "rms_norm_eps": float(cfg_raw["rms_norm_eps"]),
        "rope_theta": float(cfg_raw["rope_theta"]),
        "group_size": GROUP_SIZE,
        "apply_h128": True,
        "effective_bpw": round(eff_bpw, 4),
        "tokenizer_json": tok_blob,
        "embed_q8_scales": emb_scales_blob,
        "embed_q8_data": emb_data_blob,
        "final_norm": final_norm_blob,
        "layers": layer_metas,
    }
    m_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    pad_hdr = ((16 + len(m_bytes) + 63) // 64) * 64 - (16 + len(m_bytes))

    with OUT_TBASE2.open("wb") as f:
        f.write(b"TBASE02\0")
        f.write(struct.pack("<Q", len(m_bytes)))
        f.write(m_bytes)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        f.write(bw.buf)

    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    print(
        f"=== BAKED {OUT_TBASE2} ({OUT_TBASE2.stat().st_size / 1e6:.1f} MB, eff_bpw={eff_bpw:.4f}) "
        f"in {time.perf_counter()-t0:.1f}s | peak VRAM={peak_gib:.2f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
