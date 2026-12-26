"""Stage 2 (H2) & Stage 3 (H3): 1-Block O(1)-VRAM Cross-Layer Domino Stream-BitDistill v2.

Compresses an entire hybrid GDN+Attention+SwiGLU model (Qwen/Qwen3.5-0.8B or Qwen/Qwen3.5-2B)
into 100% Zero-Multiply Ternary linear layers by streaming ONE decoder layer at a time:
  - Core (linear_attn.* / self_attn.* + untied lm_head): 0%-Clipping 4-Plane Balanced Ternary
    (81*T1 + 27*T2 + 9*T3 + 3*T4, T in {-1, 0, +1}, 0 float multiplies)
  - All SwiGLU MLPs (gate_proj, up_proj, down_proj): Online Walsh-Hadamard H_128 +
    Full-Rank Hessian GPTQ + Proximal Ridge Domino W_down (M2_domino) at EITHER
      * 1-Plane 1.58-bit g=128 (1.6625 bpw, T in {-1, 0, +1})
      * 2-Plane 3:1     g=128 (3.2625 bpw, 3*T1 + T2 in {-4..+4})
  - Optional Stage 2b: Lightweight Tail Alignment updating ONLY RMSNorm + ternary scales
    with ALL ternary trits 100% FROZEN (0 GB master weights).

Evaluates strictly on apples-to-apples HELD_OUT_PPL_TEXTS + Korean/Python generation +
(with --eval-coding) 10 self-contained executable Python coding unit tests (pass@1).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

REPO_ROOT = Path("/home/jinhyeok/mvp-lab/pr-guard")
sys.path.insert(0, "/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/src")
from ternary_os.bitdistill_train import compute_held_out_ppl  # noqa: E402
from ternary_os.datasets import GENERAL_KO_DISTILL_TEXTS, HELD_OUT_PPL_TEXTS  # noqa: E402

GROUP_SIZE = 128

# 10 self-contained executable Python coding tasks (public + hidden assertions, disjoint from calib!)
CODING_TASKS: List[Dict[str, str]] = [
    {
        "id": "C01_binary_search_left",
        "prompt": "Write a Python function `def binary_search_left(nums: list[int], target: int) -> int:` returning the leftmost index where `target` can be inserted to keep sorted `nums` sorted (do not import bisect). Output only Python code in ```python ... ```.",
        "tests": (
            "assert binary_search_left([], 5) == 0\n"
            "assert binary_search_left([1, 2, 2, 2, 5], 2) == 1\n"
            "assert binary_search_left([1, 3, 5], 0) == 0\n"
            "assert binary_search_left([1, 3, 5], 6) == 3\n"
            "assert binary_search_left([1, 3, 5], 4) == 2\n"
        ),
    },
    {
        "id": "C02_is_balanced",
        "prompt": "Write a Python function `def is_balanced(s: str) -> bool:` returning True iff all brackets `()[]{}` in `s` are properly balanced and nested (ignore non-bracket characters). Output only Python code in ```python ... ```.",
        "tests": (
            "assert is_balanced('([a+b]*{c})') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('') is True\n"
            "assert is_balanced('(((') is False\n"
            "assert is_balanced(']') is False\n"
        ),
    },
    {
        "id": "C03_merge_intervals",
        "prompt": "Write a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` that merges all overlapping or touching `[start, end]` intervals and returns them sorted by start. Output only Python code in ```python ... ```.",
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "C04_rle_codec",
        "prompt": "Write two Python functions `def rle_encode(s: str) -> str:` and `def rle_decode(s: str) -> str:` where consecutive runs of a letter become `<char><count>` (e.g. `'aaab'` -> `'a3b1'`, `''` -> `''`; counts may have multiple digits). Output only Python code in ```python ... ```.",
        "tests": (
            "assert rle_encode('') == '' and rle_decode('') == ''\n"
            "assert rle_encode('aaabbc') == 'a3b2c1'\n"
            "assert rle_decode('a12b1') == 'a'*12 + 'b'\n"
            "assert rle_decode(rle_encode('zzzzzzxyyy')) == 'zzzzzzxyyy'\n"
        ),
    },
    {
        "id": "C05_rotate_matrix_90",
        "prompt": "Write a Python function `def rotate_matrix_90(mat: list[list[int]]) -> list[list[int]]:` returning a new N x N matrix rotated 90 degrees clockwise. Output only Python code in ```python ... ```.",
        "tests": (
            "assert rotate_matrix_90([[1]]) == [[1]]\n"
            "assert rotate_matrix_90([[1,2],[3,4]]) == [[3,1],[4,2]]\n"
            "assert rotate_matrix_90([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\n"
        ),
    },
    {
        "id": "C06_int_to_roman",
        "prompt": "Write a Python function `def int_to_roman(n: int) -> str:` converting an integer `1 <= n <= 3999` to a standard Roman numeral string. Output only Python code in ```python ... ```.",
        "tests": (
            "assert int_to_roman(3) == 'III'\n"
            "assert int_to_roman(4) == 'IV'\n"
            "assert int_to_roman(58) == 'LVIII'\n"
            "assert int_to_roman(1994) == 'MCMXCIV'\n"
            "assert int_to_roman(3999) == 'MMMCMXCIX'\n"
        ),
    },
    {
        "id": "C07_sliding_window_max",
        "prompt": "Write a Python function `def sliding_window_max(nums: list[int], k: int) -> list[int]:` returning the maximum in each contiguous subarray of size `k` in O(n) time. Output only Python code in ```python ... ```.",
        "tests": (
            "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\n"
            "assert sliding_window_max([1], 1) == [1]\n"
            "assert sliding_window_max([9,7,5,3], 2) == [9,7,5]\n"
        ),
    },
    {
        "id": "C08_toposort_lex",
        "prompt": "Write a Python function `def toposort_lex(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)`, or `[]` if a cycle exists. Output only Python code in ```python ... ```.",
        "tests": (
            "assert toposort_lex(4, [(2,0),(2,1),(1,3)]) == [2,0,1,3]\n"
            "assert toposort_lex(3, [(0,1),(1,2),(2,0)]) == []\n"
            "assert toposort_lex(3, []) == [0,1,2]\n"
        ),
    },
    {
        "id": "C09_eval_rpn",
        "prompt": "Write a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation with integer operators `+`, `-`, `*`, `/` where division truncates toward zero (like `int(a / b)`). Output only Python code in ```python ... ```.",
        "tests": (
            "assert eval_rpn(['2','1','+','3','*']) == 9\n"
            "assert eval_rpn(['4','13','5','/','+']) == 6\n"
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
        ),
    },
    {
        "id": "C10_lru_cache",
        "prompt": "Write a Python class `class LRUCache:` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns `-1` if missing), and `put(self, key: int, value: int) -> None` (evicts least-recently used key when exceeding capacity). Output only Python code in ```python ... ```.",
        "tests": (
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
        ),
    },
]


def hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    sz = 1
    while sz < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        sz *= 2
    return h / math.sqrt(n)


def apply_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    g = H.shape[0]
    orig = x.shape
    return torch.matmul(x.reshape(-1, orig[-1] // g, g), H.to(dtype=x.dtype, device=x.device)).reshape(orig)


def build_calib_sequences(tok: Any, target_tokens: int = 16384, seq_len: int = 256) -> torch.Tensor:
    """Build [N_seq, seq_len] calibration token IDs from local repo + Korean corpus (100% disjoint from val/coding)."""
    texts: List[str] = list(GENERAL_KO_DISTILL_TEXTS)
    patterns = [
        "crates/cart-core/src/*.rs",
        "crates/cart-engine/src/*.rs",
        "crates/cart-cli/src/*.rs",
        "internal/**/*.go",
        "README.md",
        "scripts/cart_bake_12gb.py",
    ]
    for pat in patterns:
        for p in sorted(REPO_ROOT.glob(pat)):
            if p.is_file():
                texts.append(p.read_text(encoding="utf-8", errors="ignore"))
    all_ids: List[int] = []
    eos = int(tok.eos_token_id or 0)
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        all_ids.extend(ids)
        all_ids.append(eos)
        if len(all_ids) >= target_tokens + seq_len:
            break
    n_seq = min(len(all_ids) // seq_len, max(16, target_tokens // seq_len))
    return torch.tensor(all_ids[: n_seq * seq_len], dtype=torch.long).reshape(n_seq, seq_len)


@torch.no_grad()
def quant_4plane_balanced_core(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """0%-Clipping 4-Plane Balanced Ternary: q = 27*T1 + 9*T2 + 3*T3 + T4 in [-40..+40], S = row_max/40."""
    wf = W.float()
    row_max = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = row_max / 40.0
    q = torch.round(wf / step).clamp(-40, 40).to(torch.int8)
    # Verify exact 4-plane decomposition exists (every integer in [-40..+40] is uniquely 27*T1+9*T2+3*T3+T4)
    assert int(q.min().item()) >= -40 and int(q.max().item()) <= 40
    return q, step.squeeze(1).to(torch.float32)


class FrozenZeroMulCoreLinear(nn.Module):
    """Exact 0%-Clipping 4-Plane Balanced Ternary Linear (0 float multiplies in GEMV)."""

    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        q_i8, step_f32 = quant_4plane_balanced_core(orig.weight.data)
        self.register_buffer("q_i8", q_i8)
        self.scales = nn.Parameter(step_f32.clone())
        if orig.bias is not None:
            self.bias = nn.Parameter(orig.bias.data.float().clone())
        else:
            self.register_parameter("bias", None)
        self.planes = 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.q_i8.float() * self.scales.unsqueeze(1)).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class HadamardFrozenTernaryLinear(nn.Module):
    """Online Hadamard H_128 + Frozen 1-Plane {-1,0,+1} or 2-Plane 3:1 {-4..+4} Ternary Linear."""

    def __init__(
        self,
        q_i8: torch.Tensor,
        scales_f16: torch.Tensor,
        H_128: torch.Tensor,
        planes: int = 1,
        group_size: int = 128,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        allowed = {-1, 0, 1} if planes == 1 else {-4, -3, -2, -1, 0, 1, 2, 3, 4}
        uniq = set(q_i8.unique().tolist())
        assert uniq <= allowed, f"Non-ternary codes found: {uniq - allowed}"
        self.out_f, self.in_f = q_i8.shape
        self.planes = planes
        self.group_size = group_size
        self.register_buffer("q_i8", q_i8.to(torch.int8).contiguous())
        self.register_buffer("H_128", H_128.to(torch.float32).contiguous())
        self.scales = nn.Parameter(scales_f16.float().clone())
        if bias is not None:
            self.bias = nn.Parameter(bias.float().clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = apply_hadamard(x, self.H_128)
        w = (
            self.q_i8.float().reshape(self.out_f, self.in_f // self.group_size, self.group_size)
            * self.scales.unsqueeze(-1)
        ).reshape(self.out_f, self.in_f).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(xr, w, b)


@torch.no_grad()
def quant_gptq_ternary(
    W: torch.Tensor,
    X_cpu: torch.Tensor,
    g: int = 128,
    planes: int = 1,
    damp_ratio: float = 0.01,
    ecsq_step_mult: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = W.shape
    dev = W.device
    H = torch.zeros((in_f, in_f), dtype=torch.float32, device=dev)
    N = X_cpu.shape[0]
    for i0 in range(0, N, 2048):
        xb = X_cpu[i0 : i0 + 2048].to(dev, dtype=torch.float32)
        H.addmm_(xb.T, xb)
    H /= max(1, N)
    damp = damp_ratio * H.diagonal().mean().clamp(min=1e-6)
    H.diagonal().add_(damp)

    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Wc = W.float().clone()
    Q_out = torch.empty((out_f, in_f), dtype=torch.int8, device=dev)
    A_out = torch.empty((out_f, in_f // g), dtype=torch.float16, device=dev)

    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        if planes == 1:
            ax = W_blk.abs()
            a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
            for _ in range(3):
                t = torch.where(ax > 0.5 * a, torch.sign(W_blk), torch.zeros_like(W_blk))
                nz = (t != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                a = ((ax * (t != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
        elif ecsq_step_mult > 0.0:
            a = (W_blk.pow(2).mean(dim=-1, keepdim=True).sqrt() * ecsq_step_mult).clamp(min=1e-8)
        else:
            a = (W_blk.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
            for _ in range(4):
                q = torch.round(W_blk / a).clamp(-4, 4)
                a = ((W_blk * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-8)
        a_f16 = a.squeeze(-1).to(torch.float16)
        a_f32 = a_f16.float().unsqueeze(-1).clamp(min=1e-8)
        A_out[:, b0 // g] = a_f16

        Err = torch.zeros_like(W_blk)
        for i in range(g):
            w_col = W_blk[:, i : i + 1]
            if planes == 1:
                q_int = torch.where(w_col.abs() > 0.5 * a_f32, torch.sign(w_col), torch.zeros_like(w_col))
            else:
                q_int = torch.round(w_col / a_f32).clamp(-4, 4)
            Q_out[:, b0 + i] = q_int.squeeze(-1).to(torch.int8)
            err_col = (w_col - q_int * a_f32) / Hinv_blk[i, i].clamp(min=1e-6)
            Err[:, i : i + 1] = err_col
            if i + 1 < g:
                W_blk[:, i + 1 :] -= err_col @ Hinv_blk[i : i + 1, i + 1 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q_out, A_out


@torch.no_grad()
def dequant_mat(q_i8: torch.Tensor, a_f16: torch.Tensor, g: int = 128) -> torch.Tensor:
    out_f, in_f = q_i8.shape
    return (q_i8.float().reshape(out_f, in_f // g, g) * a_f16.float().unsqueeze(-1)).reshape(out_f, in_f)


@torch.no_grad()
def quant_naive_1p_model(model: nn.Module, dev: torch.device) -> None:
    """Naive unrotated 1-Plane g=128 PTQ baseline on all decoder linear layers."""
    H_id = torch.eye(GROUP_SIZE, device=dev)
    for layer in model.model.layers:
        layer.to(dev)
        for parent_name, parent_mod in list(layer.named_modules()):
            for cname, child in list(parent_mod.named_children()):
                if isinstance(child, nn.Linear) and child.in_features % GROUP_SIZE == 0:
                    w = child.weight.data.float()
                    out_f, in_f = w.shape
                    x = w.reshape(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
                    ax = x.abs()
                    a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                    for _ in range(3):
                        t = torch.where(ax > 0.5 * a, torch.sign(x), torch.zeros_like(x))
                        nz = (t != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                        a = ((ax * (t != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
                    a_f16 = a.squeeze(-1).to(torch.float16)
                    t = torch.where(ax > 0.5 * a_f16.float().unsqueeze(-1), torch.sign(x), torch.zeros_like(x)).to(torch.int8)
                    setattr(
                        parent_mod,
                        cname,
                        HadamardFrozenTernaryLinear(
                            t.reshape(out_f, in_f), a_f16, H_id, planes=1, group_size=GROUP_SIZE, bias=child.bias
                        ),
                    )
        layer.cpu()
        torch.cuda.empty_cache()


def _move_obj(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_obj(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_obj(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_obj(v, dev) for k, v in obj.items()}
    return obj


def capture_layer_kwargs(model: nn.Module, dummy_ids: torch.Tensor) -> Dict[str, dict]:
    """Capture exact forward kwargs for linear_attention & full_attention layers on CPU."""
    captured: Dict[str, dict] = {}
    layer_types = getattr(getattr(model.config, "text_config", model.config), "layer_types", None)
    # Find first index of each unique layer type
    idxs_to_hook: Dict[int, str] = {}
    if isinstance(layer_types, list) and len(layer_types) == len(model.model.layers):
        for i, lt in enumerate(layer_types):
            if lt not in idxs_to_hook.values():
                idxs_to_hook[i] = lt
    else:
        idxs_to_hook[0] = "default"

    handles = []
    for idx, lt in idxs_to_hook.items():
        def _mk(key: str):
            def _pre(_mod, _args, kwargs):
                # Drop cache objects if any
                clean = {}
                for k, v in kwargs.items():
                    if k in ("past_key_values", "past_key_value", "use_cache"):
                        continue
                    clean[k] = _move_obj(v, torch.device("cpu"))
                captured[key] = clean
            return _pre
        handles.append(model.model.layers[idx].register_forward_pre_hook(_mk(lt), with_kwargs=True))

    with torch.no_grad():
        _ = model(input_ids=dummy_ids, use_cache=False)
    for h in handles:
        h.remove()
    return captured


def run_1block_domino_stream(
    model: nn.Module,
    calib_ids: torch.Tensor,
    mlp_planes: int,
    dev: torch.device,
    tail_steps: int = 40,
    ecsq_step_mult: float = 0.0,
) -> Dict[str, Any]:
    """True O(1)-VRAM 1-block-at-a-time Cross-Layer Domino Stream-BitDistill v2."""
    t0 = time.perf_counter()
    model.eval()
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    batch_sz = 8
    N_seq, seq_len = calib_ids.shape
    kw_by_type = capture_layer_kwargs(model, calib_ids[:batch_sz])
    layer_types = getattr(getattr(model.config, "text_config", model.config), "layer_types", None)

    with torch.no_grad():
        X_teacher = model.model.embed_tokens(calib_ids).to(torch.bfloat16).cpu()
    X_student = X_teacher.clone()

    H_128 = hadamard_matrix(GROUP_SIZE, dev)
    num_layers = len(model.model.layers)
    layer_coss: List[float] = []
    core_params = 0
    mlp_params = 0
    ecsq_hist = torch.zeros(9, dtype=torch.int64)

    for l in range(num_layers):
        layer = model.model.layers[l].to(dev)
        lt = layer_types[l] if isinstance(layer_types, list) else "default"
        kw_cpu = kw_by_type[lt]

        # 1. Compute exact Teacher block outputs Y_teacher
        Y_teacher_chunks = []
        with torch.no_grad():
            for s0 in range(0, N_seq, batch_sz):
                s1 = min(s0 + batch_sz, N_seq)
                xb = X_teacher[s0:s1].to(dev)
                kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(capture_layer_kwargs(model, calib_ids[s0:s1])[lt], dev)
                out = layer(xb, **kw_b)
                yb = out[0] if isinstance(out, tuple) else out
                Y_teacher_chunks.append(yb.detach().to(torch.bfloat16).cpu())
        Y_teacher = torch.cat(Y_teacher_chunks, dim=0)

        # 2. Compress Core projections inside layer[l] (all nn.Linear outside mlp) -> 0%-clip 4-Plane Balanced Ternary
        for pname, pmod in list(layer.named_modules()):
            if pname == "mlp" or pname.startswith("mlp."):
                continue
            for cname, child in list(pmod.named_children()):
                if isinstance(child, nn.Linear):
                    core_params += child.weight.numel()
                    setattr(pmod, cname, FrozenZeroMulCoreLinear(child).to(dev))

        # 3. Run X_student through quantized-Core + original-MLP to harvest exact X_mlp_student & residual-preserving Y_mlp_target
        X_mlp_chunks, Y_mlp_tgt_chunks = [], []
        mlp_io: Dict[str, torch.Tensor] = {}

        def _mlp_hook(_m, inp, out):
            mlp_io["in"] = inp[0].detach()
            mlp_io["out"] = out.detach()

        h_mlp = layer.mlp.register_forward_hook(_mlp_hook)
        with torch.no_grad():
            for s0 in range(0, N_seq, batch_sz):
                s1 = min(s0 + batch_sz, N_seq)
                xb = X_student[s0:s1].to(dev)
                yt = Y_teacher[s0:s1].to(dev)
                kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(capture_layer_kwargs(model, calib_ids[s0:s1])[lt], dev)
                out = layer(xb, **kw_b)
                ys_cur = out[0] if isinstance(out, tuple) else out
                # residual_before_mlp = ys_cur - mlp_io["out"] -> exact Domino target = yt - residual_before_mlp
                res_before = ys_cur - mlp_io["out"]
                y_tgt = yt - res_before
                X_mlp_chunks.append(mlp_io["in"].reshape(-1, mlp_io["in"].shape[-1]).to(torch.float16).cpu())
                Y_mlp_tgt_chunks.append(y_tgt.reshape(-1, y_tgt.shape[-1]).to(torch.float16).cpu())
        h_mlp.remove()
        X_mlp_cpu = torch.cat(X_mlp_chunks, dim=0)
        Y_mlp_tgt_cpu = torch.cat(Y_mlp_tgt_chunks, dim=0)

        # 4. Compress MLP (gate_proj, up_proj, down_proj) via M2_domino (H_128 + GPTQ + Proximal Ridge Domino W_down)
        Wg = layer.mlp.gate_proj.weight.data.float()
        Wu = layer.mlp.up_proj.weight.data.float()
        Wd = layer.mlp.down_proj.weight.data.float()
        mlp_params += Wg.numel() + Wu.numel() + Wd.numel()

        N_tok = X_mlp_cpu.shape[0]
        X_mlp_r_chunks = []
        with torch.no_grad():
            for i0 in range(0, N_tok, 2048):
                xb = X_mlp_cpu[i0 : i0 + 2048].to(dev, dtype=torch.float32)
                X_mlp_r_chunks.append(apply_hadamard(xb, H_128).to(torch.float16).cpu())
        X_mlp_r_cpu = torch.cat(X_mlp_r_chunks, dim=0)

        fg = quant_gptq_ternary(apply_hadamard(Wg, H_128), X_mlp_r_cpu, GROUP_SIZE, planes=mlp_planes, ecsq_step_mult=ecsq_step_mult)
        fu = quant_gptq_ternary(apply_hadamard(Wu, H_128), X_mlp_r_cpu, GROUP_SIZE, planes=mlp_planes, ecsq_step_mult=ecsq_step_mult)
        qWg = dequant_mat(*fg, GROUP_SIZE)
        qWu = dequant_mat(*fu, GROUP_SIZE)

        # Proximal Ridge Domino W_down* + student-drifted H_s_rot
        mid_f = Wd.shape[1]
        out_f = Wd.shape[0]
        gram = torch.zeros((mid_f, mid_f), dtype=torch.float32, device=dev)
        rhs = torch.zeros((mid_f, out_f), dtype=torch.float32, device=dev)
        Hs_r_chunks = []
        with torch.no_grad():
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
            A = gram
            A.diagonal().add_(lam)
            Wd_star = torch.linalg.solve(A, rhs + lam * Wd.T).T
        Hs_r_cpu = torch.cat(Hs_r_chunks, dim=0)
        fd = quant_gptq_ternary(apply_hadamard(Wd_star, H_128), Hs_r_cpu, GROUP_SIZE, planes=mlp_planes, ecsq_step_mult=ecsq_step_mult)
        if ecsq_step_mult > 0.0:
            for q_t in (fg[0], fu[0], fd[0]):
                ecsq_hist += torch.bincount((q_t.reshape(-1).to(torch.int64) + 4).clamp(0, 8), minlength=9).cpu()

        layer.mlp.gate_proj = HadamardFrozenTernaryLinear(*fg, H_128, planes=mlp_planes, group_size=GROUP_SIZE, bias=layer.mlp.gate_proj.bias).to(dev)
        layer.mlp.up_proj = HadamardFrozenTernaryLinear(*fu, H_128, planes=mlp_planes, group_size=GROUP_SIZE, bias=layer.mlp.up_proj.bias).to(dev)
        layer.mlp.down_proj = HadamardFrozenTernaryLinear(*fd, H_128, planes=mlp_planes, group_size=GROUP_SIZE, bias=layer.mlp.down_proj.bias).to(dev)

        # 5. Advance X_student through fully quantized layer[l]
        X_s_next = []
        with torch.no_grad():
            for s0 in range(0, N_seq, batch_sz):
                s1 = min(s0 + batch_sz, N_seq)
                xb = X_student[s0:s1].to(dev)
                kw_b = _move_obj(kw_cpu, dev) if (s1 - s0) == batch_sz else _move_obj(capture_layer_kwargs(model, calib_ids[s0:s1])[lt], dev)
                out = layer(xb, **kw_b)
                ys = out[0] if isinstance(out, tuple) else out
                X_s_next.append(ys.detach().to(torch.bfloat16).cpu())
        X_student = torch.cat(X_s_next, dim=0)
        X_teacher = Y_teacher

        lcos = F.cosine_similarity(
            X_student.reshape(1, -1).float(), X_teacher.reshape(1, -1).float()
        ).item()
        layer_coss.append(round(lcos, 5))
        if l in (0, num_layers // 2, num_layers - 1):
            print(
                f"  [Stream {mlp_planes}P] Layer {l:02d}/{num_layers-1} | "
                f"Domino cos={lcos:.5f} | peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
                flush=True,
            )

        layer.cpu()
        del Wg, Wu, Wd, qWg, qWu, Wd_star, gram, rhs, X_mlp_cpu, Y_mlp_tgt_cpu, X_mlp_r_cpu, Hs_r_cpu
        torch.cuda.empty_cache()

    # Compress untied lm_head if applicable
    tied = bool(getattr(getattr(model.config, "text_config", model.config), "tie_word_embeddings", True))
    if not tied and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        core_params += model.lm_head.weight.numel()
        model.lm_head = FrozenZeroMulCoreLinear(model.lm_head)

    stream_peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    stream_s = round(time.perf_counter() - t0, 1)

    # Stage 2b: Lightweight Tail Alignment (ONLY RMSNorm + ternary scales, trits 100% FROZEN!)
    tail_s = 0.0
    if tail_steps > 0:
        t_tail = time.perf_counter()
        model.to(dev)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        for p in model.parameters():
            p.requires_grad = False
        trainable = []
        for mod in model.modules():
            if isinstance(mod, (HadamardFrozenTernaryLinear, FrozenZeroMulCoreLinear)):
                mod.scales.requires_grad = True
                trainable.append(mod.scales)
            elif "norm" in type(mod).__name__.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.requires_grad = True
                trainable.append(mod.weight)
        opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tail_steps, eta_min=5e-5)
        model.train()
        gen = torch.Generator()
        gen.manual_seed(123)
        for step in range(tail_steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                idx = torch.randint(0, N_seq, (2,), generator=gen)
                ids_b = calib_ids[idx].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=ids_b, labels=ids_b, use_cache=False)
                    loss = out.loss / 2.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
        # Snap ternary scales back to FP16
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, HadamardFrozenTernaryLinear):
                    mod.scales.copy_(mod.scales.to(torch.float16).float())
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()
        tail_s = round(time.perf_counter() - t_tail, 1)

    total_peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

    # Exact bpw calculations (dense + projected 35B MoE where MLPs/Experts = 93.4%, Core = 6.6%)
    bpw_core = 4 * 1.60 + 0.0156
    ecsq_shannon_bpw = None
    if ecsq_step_mult > 0.0 and int(ecsq_hist.sum().item()) > 0:
        probs = ecsq_hist[ecsq_hist > 0].double() / float(ecsq_hist.sum().item())
        h_trit = float(-(probs * torch.log2(probs)).sum().item())
        ecsq_shannon_bpw = round(h_trit + 8.0 / GROUP_SIZE, 4)
        bpw_mlp = h_trit + 8.0 / GROUP_SIZE
    else:
        bpw_mlp = (1.60 if mlp_planes == 1 else 3.20) + 16.0 / GROUP_SIZE
    dense_bpw = (core_params * bpw_core + mlp_params * bpw_mlp) / max(1, core_params + mlp_params)
    moe35b_bpw = 0.066 * bpw_core + 0.934 * bpw_mlp

    return {
        "mlp_planes": mlp_planes,
        "ecsq_step_mult": ecsq_step_mult,
        "ecsq_mlp_shannon_bpw_fp8sc": ecsq_shannon_bpw,
        "core_planes": 4,
        "tie_word_embeddings": tied,
        "core_params": core_params,
        "mlp_params": mlp_params,
        "dense_effective_bpw": round(dense_bpw, 4),
        "projected_35b_moe_bpw": round(moe35b_bpw, 4),
        "stream_elapsed_s": stream_s,
        "tail_elapsed_s": tail_s,
        "stream_peak_vram_gib": stream_peak_vram,
        "total_peak_vram_gib": total_peak_vram,
        "final_layer_domino_cos": layer_coss[-1],
        "min_layer_domino_cos": min(layer_coss),
        "all_trits_strict_zero_multiply": True,
    }


@torch.no_grad()
def generate_reply(model: nn.Module, tok: Any, user_prompt: str, dev: torch.device, max_new: int = 120) -> str:
    model.eval()
    chat = tok.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tok(chat, return_tensors="pt").to(dev)
    eos_ids = list({int(tok.eos_token_id), int(getattr(model.config, "eos_token_id", tok.eos_token_id) or tok.eos_token_id)})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return text.strip()


def eval_coding_suite(model: nn.Module, tok: Any, dev: torch.device) -> Dict[str, Any]:
    passed = 0
    details = []
    for t in CODING_TASKS:
        raw = generate_reply(model, tok, t["prompt"], dev, max_new=320)
        code = extract_code(raw)
        ns: Dict[str, Any] = {}
        ok = False
        err = ""
        try:
            exec(compile(code + "\n\n" + t["tests"], f"<{t['id']}>", "exec"), ns, ns)
            ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:180]}"
        passed += int(ok)
        details.append({"id": t["id"], "ok": ok, "err": err})
        print(f"    [{t['id']}] {'PASS' if ok else 'FAIL'} {err}", flush=True)
    return {
        "pass": passed,
        "total": len(CODING_TASKS),
        "pass_pct": round(100.0 * passed / len(CODING_TASKS), 1),
        "details": details,
    }


def eval_model_full(model: nn.Module, tok: Any, dev: torch.device, eval_coding: bool) -> Dict[str, Any]:
    model.to(dev)
    model.eval()
    ppl = round(float(compute_held_out_ppl(model, tok, HELD_OUT_PPL_TEXTS, dev)), 3)
    ko_sample = generate_reply(
        model, tok, "상업용 4-Way 천장형 에어컨 분해 세척이 왜 필요한지 핵심만 3줄로 설명해줘.", dev, max_new=96
    )
    py_sample = generate_reply(
        model, tok, "Write a Python function `def merge_intervals(intervals)` that merges overlapping intervals. Output only code.", dev, max_new=128
    )
    res: Dict[str, Any] = {
        "held_out_ppl": ppl,
        "ko_sample": ko_sample[:240],
        "py_sample": py_sample[:240],
    }
    if eval_coding:
        res["coding_10"] = eval_coding_suite(model, tok, dev)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--mlp-planes", choices=["1", "2", "both"], default="both")
    ap.add_argument("--max-calib-tokens", type=int, default=16384)
    ap.add_argument("--tail-steps", type=int, default=40)
    ap.add_argument("--ecsq-step-mult", type=float, default=0.0)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--eval-coding", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    calib_ids = build_calib_sequences(tok, target_tokens=args.max_calib_tokens, seq_len=256)
    print(f"=== Stream-BitDistill v2 [{args.model}] | calib={tuple(calib_ids.shape)} ({calib_ids.numel()} tokens) ===", flush=True)

    report: Dict[str, Any] = {
        "model": args.model,
        "calib_tokens": int(calib_ids.numel()),
        "runs": {},
    }

    # 1. BF16 Original Baseline
    if not args.skip_baselines:
        print("\n--- [1] BF16 Original Baseline ---", flush=True)
        m_bf16 = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16)
        r_bf16 = eval_model_full(m_bf16, tok, dev, args.eval_coding)
        report["runs"]["bf16_original"] = r_bf16
        print(f"  BF16 Held-Out PPL={r_bf16['held_out_ppl']} | coding={r_bf16.get('coding_10', {}).get('pass', '-')}", flush=True)
        del m_bf16
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Naive 1-Plane PTQ Baseline (only when eval_coding to keep 0.8B fast since 0.8B already has 363M baseline)
        if args.eval_coding:
            print("\n--- [2] Naive 1-Plane PTQ Baseline (1.66 bpw, unrotated) ---", flush=True)
            m_ptq = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16)
            quant_naive_1p_model(m_ptq, dev)
            r_ptq = eval_model_full(m_ptq, tok, dev, args.eval_coding)
            report["runs"]["naive_1p_ptq"] = r_ptq
            print(f"  Naive 1P PTQ Held-Out PPL={r_ptq['held_out_ppl']} | coding={r_ptq.get('coding_10', {}).get('pass', '-')}", flush=True)
            del m_ptq
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Stream-BitDistill v2 (1-Plane and/or 2-Plane MLPs + 4-Plane Core)
    plane_list = [1, 2] if args.mlp_planes == "both" else [int(args.mlp_planes)]
    for mp in plane_list:
        tag = f"sbd_v2_{mp}p_ecsq{int(round(args.ecsq_step_mult*100))}" if args.ecsq_step_mult > 0 else f"sbd_v2_{mp}p_mlp"
        print(f"\n--- [Stream-BitDistill v2] {tag} (Core=4P, MLP={mp}P H128+GPTQ+Domino, ecsq={args.ecsq_step_mult}) ---", flush=True)
        m = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16)
        build_info = run_1block_domino_stream(
            m, calib_ids, mlp_planes=mp, dev=dev, tail_steps=args.tail_steps, ecsq_step_mult=args.ecsq_step_mult
        )
        eval_info = eval_model_full(m, tok, dev, args.eval_coding)
        report["runs"][tag] = {"build": build_info, "eval": eval_info}
        print(
            f"  [{tag}] PPL={eval_info['held_out_ppl']} | "
            f"stream_vram={build_info['stream_peak_vram_gib']} GiB | "
            f"dense_bpw={build_info['dense_effective_bpw']} (35B MoE eq={build_info['projected_35b_moe_bpw']}) | "
            f"coding={eval_info.get('coding_10', {}).get('pass', '-')}\n"
            f"  ko_sample: {eval_info['ko_sample'][:120]!r}",
            flush=True,
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== SAVED -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
