# Cart-Engine v2 Full-Model Standalone E2E & ECSQ-2P Empirical Report

**Date:** 2026-12-27  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB GDDR7, `sm_120`) + Intel Core Ultra 9 275HX

---

## 1. Standalone Pure-Rust `cart-engine` (`TBASE02`) Full 28-Layer `Qwen/Qwen2.5-1.5B-Instruct` E2E

Implemented in `crates/cart-engine/src/qwen2_v2.rs` (`CLI: cart-engine prompt-v2`) with **zero PyTorch, zero Basalt, zero C++, zero `nvcc`, and zero cuBLAS** — dynamically loading `libcuda.so.1` and executing embedded PTX 7.5 (`sm_75+`) zero-multiply `4-Plane Balanced Core` + `2-Plane 3:1 + Online H_128` kernels end-to-end.

- **Baking (`scripts/bake_qwen2_tbase2.py`):** 28-layer 1-block O(1)-VRAM Cross-Layer Domino streaming in **`92.0s`** at **`2.49 GiB` peak GPU VRAM** → `863.9 MB` `.tbase2` (`SBD1` base-3 packed, `3.6886 bpw` dense effective).
- **CPU AVX2 ↔ GPU PTX Unit Parity (`qwen2_v2_tiny_cpu_gpu_parity`):** PASS (`> 45 dB`, `cos > 0.9999`).
- **Real End-to-End RTX 5070 Ti Results (`dist/cart_engine_qwen25_e2e.json`):**
  - **BF16 Teacher Next-Token Logit Parity:** **`top1_match = true`** (`id=1249 'To' == 'To'`, `logits_cos = 0.8556`).
  - **Executable Python Coding (`def binary_search_left`):** **`126.8 tok/s`** — **5/5 hidden Python unit tests PASS** on code generated 100% by pure-Rust `cart-engine`!
  - **Korean Generation:** **`115.1 tok/s`** — fluent Korean response.
  - **Arithmetic (`17 * 23 + 19`):** **`110.5 tok/s`** (direct non-CoT 1.5B answer `437`, reported transparently).

---

## 2. Axis ③ Sub-2.5 bpw Software Verification (`ECSQ-2P`, `CDQuant`, `No-STE PV`, `SliM-Block2P`)

### Layer-Level Sweep (`scripts/exp_ecsq_cdquant_pv_1min.py`, `Qwen/Qwen3.5-2B` Layers `[0, 11, 22]`, UNSEEN Val 581 Tokens, `1.43 GiB` VRAM)

| Method (`H_128 + 63K GPTQ + Proximal Domino`, 100% 0-Mul) | `bpw` *(Shannon / Huffman)* | Avg SwiGLU SNR | Avg Cos | Verdict |
| --- | :---: | ---: | ---: | --- |
| `M2_1P_base` (1-Plane baseline) | `1.663` | `7.905 dB` | `0.9100` | Baseline |
| `SliM_Block2P_25pct` (Top 25% Hessian blocks at 2P) | `2.063` | `8.889 dB` | `0.9286` | Falsified vs E8 (`10.56 dB`) |
| `ECSQ_s115` (`{-4..+4}`, `step=1.15σ`) | `1.994` / `2.163` | `9.892 dB` | `0.9472` | `+1.99 dB` vs 1P |
| **`ECSQ_s105` (`{-4..+4}`, `step=1.05σ`)** | **`2.111`** / `2.285` | **`10.708 dB`** | **`0.9559`** | **Beats 8D `E8_2.0` (`10.56 dB`) + 100% 0-Mul** |
| **`ECSQ_s95` (`{-4..+4}`, `step=0.95σ`)** | **`2.243`** / `2.397` | **`11.606 dB`** | **`0.9639`** | `+3.70 dB` vs 1P |
| **`ECSQ_s85` (`{-4..+4}`, `step=0.85σ`)** | **`2.392`** / `2.505` | **`12.601 dB`** | **`0.9711`** | `+4.70 dB` vs 1P (L22 = `15.00 dB`) |
| `CDQuant` (2-pass single-trit swap on ECSQ) | `+0.000` | `-0.01 dB` vs GPTQ | — | Monotonic on train; GPTQ already converged |
| `No-STE Scale PV-Tuning` (60 Adam steps, frozen trits) | `+0.008` | `-0.10 ~ -0.33 dB` | — | Zero collapse, slight L22 val overfit |

### Full 24-Layer `Qwen/Qwen3.5-2B` End-to-End Check (`ECSQ-2P s=0.85`, `--tail-steps 0`, `1.486 GiB` Peak VRAM)

| Model (`Qwen/Qwen3.5-2B`, 24 Layers) | MLP `bpw` *(35B MoE eq)* | Held-Out PPL | Python Coding (10 Tasks) | Korean Fluency |
| --- | :---: | ---: | :---: | --- |
| `BF16 Original` | `16.0` | `46.023` | `4/10` | Fluent |
| `Naive 1-Plane PTQ` | `1.66` | `4,941,370.4` | `0/10` | Collapsed |
| `SBD v2 (1P + 4P Core)` | `1.66` *(2.03)* | `86.755` | `0/10` | Partial |
| **`SBD v2 ECSQ-2P (s=0.85 + 4P Core)`** | **`2.39`** *(2.66)* | **`59.845` (`1.30×`)** | `0/10` *(6/10 valid syntax)* | **Fluent** |
| **`SBD v2 (Full 2P 3:1 + 4P Core)`** | **`3.26`** *(3.53)* | **`51.299` (`1.11×`)** | **`3/10` (`75%` BF16)** | **Fluent** |
