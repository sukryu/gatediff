# Cart-Engine v2 Zero-Multiply Kernels & Qwen4-35B-A3B 34-Task Empirical Report

**Date:** 2026-12-27  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB GDDR7, `sm_120`) + Intel Core Ultra 9 275HX  
**Scope:** Standalone pure-Rust + Embedded PTX 7.5 (`sm_75+`) / AVX2 Multi-Plane Zero-Multiply + Online `H_128` kernel suite, real `Qwen4-35B-A3B` (34.491B linear weights) 34-task D1–D5 Arena verification, and empirical falsification/validation of sub-2.5 bpw compression paradigms.

---

## 1. Standalone `cart-engine` v2 Multi-Plane + Online `H_128` Kernel Suite

Implemented in `crates/cart-engine/src/multiplane.rs` (CLI subcommands `cart-engine bench-v2` and `cart-engine verify-fixture` in `crates/cart-engine/src/main.rs`) with zero compile-time CUDA SDK / `nvcc` / C++ dependencies:

- **Static Zero-Multiply Audit (`16/16` workspace tests PASS, `0` clippy warnings):**
  - `gemv_2plane_3to1_g128_0mul`, `gemv_2plane_3to1_g32_0mul`, and `gemv_4plane_core_0mul` PTX inner loops verified to contain **zero** `mul.`, `mad.`, or `fma.` instructions (`@%p_pos add.s32` / `@%p_neg sub.s32` + shift-add `((d << 1) + d)` and 3-step Horner shift-add).
  - `SBD1` Base-3 (`3.20 bpw`) pack/unpack round-trip verified bit-exact (`max_abs_diff == 0.0`).
  - `fwht_128_f32_kernel` (5-stage warp `shfl.sync.bfly.b32` + 2-stage shared memory) verified `< 1e-5` vs CPU `fwht_128_inplace`.

### Real `Qwen/Qwen3.5-2B` Layer-11 Standalone Rust Parity (Zero PyTorch / Zero Basalt, 16 UNSEEN Val Tokens)

| Layer-11 Projection (`Qwen/Qwen3.5-2B`) | CPU AVX2 (`0-Mul`) | RTX 5070 Ti PTX 7.5 (`0-Mul`) | CPU ↔ GPU Cosine |
| --- | :---: | :---: | :---: |
| **SwiGLU MLP (`6144×2048`, `2-Plane 3:1 + Online H_128`)** | `14.672 dB` (`cos 0.98295`) | `14.672 dB` (`cos 0.98295`) | **`1.00000`** |
| **Core `self_attn.q_proj` (`4096×2048`, `4-Plane Balanced`)** | `32.446 dB` (`cos 0.99972`) | `32.446 dB` (`cos 0.99972`) | **`1.00000`** |

### RTX 5070 Ti PTX 7.5 Micro-Benchmarks (`cart-engine bench-v2`, 200 Timed Iterations)

| Kernel (`Zero-SDK` Pure PTX 7.5) | Matrix Shape | Latency | Effective Bandwidth |
| --- | :---: | ---: | ---: |
| `fwht_128_quant_i8` (Fused Online `H_128` + `g=128` INT8) | `d=2048` / `6144` | `14.43 us` / `14.86 us` | — |
| `gemv_2plane_3to1_g32_0mul` (`Qwen4-35B` Expert Gate / Down) | `512×2048` / `2048×512` | `10.51 us` / `11.59 us` | `62.4` / `56.5 GB/s` |
| `gemv_2plane_3to1_g128_0mul` (`Qwen3.5-2B` MLP Gate / Down) | `6144×2048` / `2048×6144` | `32.31 us` / `34.52 us` | `206.9` / `193.6 GB/s` |
| `gemv_4plane_core_0mul` (`Qwen4-35B` `attn_qkv`) | `8192×2048` | **`36.53 us`** | **`460.1 GB/s`** |

---

## 2. Real `Qwen4-35B-A3B` (34.491B Params) 100% Zero-Multiply Ternary Arena

Evaluated end-to-end on real `basalt serve` (read-only binary, no runtime `H_128` kernel) via `scripts/stream_bitdistill_qwen4.py` + `scripts/eval_stream_bitdistill.py` (`reasoning_budget_tokens=1024` for D3, `2048` for D5, `SBD1 roundtrip_diff = 0.0`).

### Pareto Scaling on D3 Practical Python Coding (8 Executable Tasks)

| Run (`Qwen4-35B-A3B`, 34.491B Linear Weights) | `bpw` | Packed Size | Bake Peak VRAM | D3 Pass | Speed | Energy |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| Control: Untouched `NVFP4` Teacher (float mul) | `4.50` | `~19.4 GB` | — | `6/8 (75.0%)` | `138.7 tok/s` | `15,782 J` |
| Control: Prior `STQ-1.58bpw` PTQ (FP8/INT8 Core) | `1.58` | — | — | `2/8 (25.0%)` | `202.9 tok/s` | `14,556 J` |
| Gate 0: `4P Core` + `NVFP4` Experts | `4.63` | `19.95 GB` | `1.25 GiB` | `4/8 (50.0%)` | `135.7 tok/s` | `15,753 J` |
| Run C: `4P Core` + `30% Hot 2P / 70% Cold 1P (g=16)` | `2.83` | `12.22 GB` | `1.62 GiB` | `1/8 (12.5%)` | `114.5 tok/s` | `17,129 J` |
| **Run E: `4P Core` + `50% Hot 2P / 50% Cold 1P (g=32)`** | **`2.90`** | **`12.50 GB` (`11.64 GiB`)** | **`1.61 GiB`** | **`4/8 (50.0%)`** | **`159.3 tok/s`** | **`13,559 J`** |
| **Run D: `4P Core` + `100% 2P (g=32)` (100% 0-Mul)** | **`3.65`** | **`15.72 GB` (`14.64 GiB`)** | **`1.48 GiB`** | **`6/8 (75.0%)`** | **`157.1 tok/s`** | **`14,320 J`** |

### Full 34-Task D1–D5 Arena: Run D (`3.65 bpw`, 100% Zero-Multiply) vs `NVFP4` Teacher

| Domain | `NVFP4` Teacher (`4.50 bpw`) | **Run D (`3.65 bpw`, 100% 0-Mul)** | Run D Speed |
| --- | :---: | :---: | ---: |
| D1 JSON Extraction | `8/8 (100%)` | **`8/8 (100%)`** | `152.9 tok/s` |
| D2 Long-Context Compliance | `6/6 (100%)` | **`6/6 (100%)`** | `66.1 tok/s` |
| D3 Practical Python Coding | `6/8 (75.0%)` | `3/8 (37.5%)` *(standalone D3 pass: `6/8`)* | `120.9 tok/s` |
| D4 Korean Constrained Writing | `6/6 (100%)` | **`6/6 (100%)`** | `144.0 tok/s` |
| D5 Competition Math & Logic | `6/6 (100%)` | **`6/6 (100%)`** | `196.0 tok/s` |
| **Non-Coding Total (`D1+D2+D4+D5`)** | `26/26 (100%)` | **`26/26 (100.0%)`** | Faster across all 4 |
| **Grand Total (34 Tasks)** | **`32/34 (94.1%)`** | **`29/34 (85.3%)` (`90.6%` retention)** | `246.9s` / `24,682 J` |

---

## 3. Empirical Falsification & Validation of Sub-2.5 bpw Compression Paradigms

1. **Falsified (`scripts/exp_eora_and_d2moe_1min.py`):**
   - **Tequila Deadzone Row-Mean (`1.667 bpw`)**: `7.923 dB` vs `M2_domino_1P` `7.924 dB` (`-0.001 dB`).
   - **EoRA Low-Rank Residual (`r=32/64/128`, `1.83–2.33 bpw`)**: `8.014 -> 8.291 dB` (`+0.09 ~ +0.37 dB` only — `H_128 + GPTQ` error is isotropic full-rank white noise; theoretical rank-128 cap on `2048` dim is `+0.28 dB`).
   - **D²-MoE / Sub-MoE on Real `Qwen4-35B-A3B` (Layers `[0, 20, 39]`, 256 experts/layer)**: Pairwise expert cosine similarity is **`0.0008–0.0036`** (`p95 = 0.0028–0.0086`, near-orthogonal). `K=1` mean explains `0.47–0.75%` variance; `K=8` explains `3.22–3.58%` (`+0.44 dB` SwiGLU SNR).
2. **Validated (`scripts/exp_e8_lattice_v2.py` — Exact Conway-Sloane 8D `E8` + 8D Block-GPTQ):**
   - `Qwen/Qwen3.5-2B` (UNSEEN val): `1P (1.66 bpw)` `7.92 dB` → `Scalar 2-bit (2.13 bpw)` `9.98 dB` → **`E8_2.0bpw (2.13 bpw)` `10.56 dB`** (`+0.58 dB` 8D shaping gain, `+2.64 dB` vs 1P) → **`E8_2.5bpw (2.63 bpw)` `13.19 dB`** (`+5.27 dB` vs 1P, `cos 0.974`).
   - Real `Qwen4-35B-A3B` (`H_128` PTQ): `H128_1P` `4.79 dB` → `Scalar 2-bit` `7.20 dB` → **`E8_2.0bpw` `7.92 dB`** → **`E8_2.5bpw` `10.63 dB`** (vs `Ref_2P` `13.16 dB`).
