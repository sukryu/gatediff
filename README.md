# GateDiff // Laplace Registry

[![Laplace Registry](https://gatediff.laplace-labs.com/api/badge/paradigmxyz/reth.svg)](https://gatediff.laplace-labs.com)

**Code-Level Release & Upstream Patch-Parity Registry for Rust/Go L1s, Rollups & Bridges — paired with a Zero-Egress Local Differential Verification Gate.**

> **Release Status (`v0.2.0` — Zero-Multiply `TBASE02` Local Server + Offline `GateDiff` + GPU VRAM Amnesia)**: `v0.2.0` upgrades our standalone Pure-Rust zero-multiply engine (`cart-engine`, 0 PyTorch / 0 C++ / 0 CUDA SDK) with **`serve-v2`** — an OpenAI-compatible HTTP/1.1 daemon (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/cart/mount`, `POST /v1/cart/evict`) running full 28-layer `Qwen2.5-1.5B-Instruct` (`4-Plane Core + 2-Plane 3:1 + Online H_128`, `863.9 MB / 3.69 bpw`) at **`117.1 tok/s`** on RTX 5070 Ti with per-request hardware-verified GDDR7 VRAM wipe (**`118,205,516 B` wiped, `gpu_residual_or=0`**) — and wires **`gatediff --local-engine`** for 100% offline Stage-2 witness verification (**`110.0 tok/s`**, `0 B` cloud egress). For `35B`-class scaling, our **`Stream-BitDistill`** 100% zero-multiply `Qwen4-35B-A3B` (`34.491B` params) achieves **`29/34 (85.3%)`** on the 34-task D1–D5 Arena (`15.72 GB / 3.65 bpw`, `1.48 GiB` bake VRAM, `157.1 tok/s`) — see [`docs/CART_ENGINE_V2_AND_QWEN4_34TASK_RESULTS.md`](docs/CART_ENGINE_V2_AND_QWEN4_34TASK_RESULTS.md) and [`docs/CART_ENGINE_V2_E2E_AND_ECSQ_RESULTS.md`](docs/CART_ENGINE_V2_E2E_AND_ECSQ_RESULTS.md).

- **Live 26-Protocol Registry**: https://gatediff.laplace-labs.com
- **Q4 2026 Research Teardown (`go.mod replace` & Downstream Fork Blindspot)**: https://gatediff.laplace-labs.com/report
- **Raw Registry JSON API**: https://gatediff.laplace-labs.com/api/registry
- **Dynamic README SVG Badge**: `https://gatediff.laplace-labs.com/api/badge/{owner}/{repo}.svg`

---

## Why GateDiff / Laplace Registry Exists

Governance dashboards (like L2BEAT) track on-chain multisigs and upgrade timelocks. They cannot see **code-level divergence** across customized downstream forks (`go.mod replace =>` shadow forks, custom `op-geth` / `op-reth` rebase branches, or manually cherry-picked security backports).

1. **Standard SCA (`Dependabot`, `govulncheck`, `cargo audit`) goes blind on shadow forks**: Once a chain redirects `cosmos-sdk`, `ibc-go`, or `go-ethereum` via `replace`, version strings no longer verify whether a security fix or sibling-path variant is actually present.
2. **Cloud AI PR reviewers violate embargoed security**: L1 foundations and rollup teams cannot upload unpublished security patches or private hardfork branches to third-party cloud LLM APIs.
3. **Zero-Noise Merge Gate**: GateDiff enforces a hard cap of **max 3 verified merge-blockers per PR**, **0 style nits**, and stays completely silent on clean PRs.

---

## 16 Deterministic Merge-Blocker Rules (`<5ms`, `$0` API Key, Zero Code Egress)

### Protocol & Systems Differential Invariants (`Rust` & `Go`)
- `L1-SL-CACHE-ROOT`: State prune/reorg mutating block/trie map without invalidating `cached_derived_root`
- `L1-AV-FASTPATH-BYPASS`: Bridge relayer/allowlist early-return unlocking/minting before `verify_quorum` & `claimed_nonces`
- `L1-SL-GO-TX-ROLLBACK`: Go state keeper writing persistent store before fallible external/IBC call without `CacheContext()` or `defer Rollback()`
- `L1-AR-FEE-TRUNCATION`: Integer divide-before-multiply (`(amount / 10000) * bps`) rounding-to-zero drift

### Core Backend & Security Merge-Blockers (`Go`, `Rust`, `TS/JS`, `Python`)
`SEC-SQLI`, `SEC-CMD`, `SEC-SECRET`, `SEC-AUTH-TIMING`, `SEC-PATH-SSRF`, `SEC-XSS-EVAL`, `SEC-TLS-INSECURE`, `BUG-ERR-SWALLOW`, `BUG-RESOURCE-LEAK`, `BUG-MUTEX-LOCK`, `BUG-RUST-UNWRAP`, `BUG-FAILOPEN-AUTH` (explicitly immune to classic regex FPs like `description` or `container.key`).

---

## `v0.2.0` 3-Command 100% Offline Local AI Quickstart (`0 B` Cloud Egress)

Run a standalone Pure-Rust zero-multiply OpenAI-compatible local LLM server (`cart-engine serve-v2`) and pair it with `gatediff --local-engine` — with hardware-verified GPU VRAM wipe (`gpu_residual_or=0`) after every sensitive diff:

```bash
# 1) Download prebuilt v0.2.0 Linux x86_64 binaries (0 CUDA SDK / 0 Python runtime needed)
curl -fsSL https://github.com/Laplace-Labs-inc/gatediff/releases/download/v0.2.0/cart-engine-linux-x86_64 -o cart-engine && chmod +x cart-engine
curl -fsSL https://github.com/Laplace-Labs-inc/gatediff/releases/download/v0.2.0/gatediff-linux-x86_64 -o gatediff && chmod +x gatediff

# 2) Bake Qwen/Qwen2.5-1.5B-Instruct into a 863.9 MB zero-multiply .tbase2 locally (~92s, 2.49 GiB peak VRAM) and launch serve-v2
python scripts/bake_qwen2_tbase2.py --model Qwen/Qwen2.5-1.5B-Instruct --out ./qwen25-1.5b-sbdv2.tbase2
./cart-engine serve-v2 --model ./qwen25-1.5b-sbdv2.tbase2 --listen 127.0.0.1:8097 --max-seq 2048

# 3) Run 100% offline Stage-1 + Stage-2 PR verification (0 B external egress, hardware-verified GPU VRAM wipe)
git diff origin/main...HEAD | ./gatediff --local-engine http://127.0.0.1:8097 --format markdown
```

### Live `v0.2.0` Empirical Benchmarks (RTX 5070 Ti 12 GB + Ultra 9 275HX)
- **Standalone Pure-Rust `TBASE02` `serve-v2` (`Qwen/Qwen2.5-1.5B-Instruct`, `863.9 MB`, `3.6886 bpw`)**:
  - OpenAI `POST /v1/chat/completions` (`wipe_after: true`): **`117.1 tok/s`** (`prefill 208.94 ms`, `decode 341.63 ms`, `41 tok`), **`118,205,516 B`** KV-cache + scratch GDDR7 VRAM wiped & verified via L1-bypassing `ld.global.cg.u32` (`gpu_residual_or=0`).
  - Zero-restart Ed25519 `.cart` mount (`POST /v1/cart/mount`, `mlock_protected=true`): **`16.76 ms`**; full CPU+GPU eviction (`POST /v1/cart/evict`): **`1.315 ms`** (`residual_trit_sum=0`, `residual_byte_or=0`, `gpu_residual_or=0`, `base_sha256_intact=true`).
  - Offline `gatediff --local-engine` E2E on SQLi diff: **`verdict=BLOCK_MERGE`**, **`llm_used=true`**, **`stage2_llm_witness`**, **`110.0 tok/s`**, **`118,205,516 B` GPU VRAM wiped (`gpu_residual_or=0`)**, **`2,415 ms`** total wall time.
  - Standalone Python coding parity (`prompt-v2`): BF16 `top1_match=true`, **`126.8 tok/s`**, **`5/5`** hidden unit tests PASS — full details in [`docs/CART_ENGINE_V2_E2E_AND_ECSQ_RESULTS.md`](docs/CART_ENGINE_V2_E2E_AND_ECSQ_RESULTS.md).
- **`Qwen4-35B-A3B` (`34.491B` Params) 100% Zero-Multiply 34-Task Arena** ([`docs/CART_ENGINE_V2_AND_QWEN4_34TASK_RESULTS.md`](docs/CART_ENGINE_V2_AND_QWEN4_34TASK_RESULTS.md)):
  - `Run D` (`4P Core + 100% 2P g=32`, `15.72 GB / 3.65 bpw`, `1.48 GiB` bake VRAM): **`29/34 (85.3% = 90.6% retention)`**, **100% lossless `26/26`** across D1 Extract (`8/8`), D2 Context (`6/6`), D4 Korean (`6/6`), D5 Math/Logic (`6/6`), and **`6/8 (75.0%, 157.1 tok/s)`** on D3 Python coding (matching Teacher `NVFP4` `6/8 @ 138.7 tok/s`).
  - `Run E` (`4P Core + 50% Hot 2P / 50% Cold 1P`, `11.64 GiB / 2.90 bpw`): **`4/8 (50.0%, 159.3 tok/s)`** on D3 coding (2× prior `STQ-1.58bpw` `2/8`).

---

## Add to GitHub Actions in 30 Seconds (`$0` Forever for Open Source)

```yaml
name: GateDiff Protocol Security Gate
on: [pull_request]
permissions:
  contents: read
  pull-requests: write
jobs:
  gatediff:
    runs-on: ubuntu-latest
    steps:
      - uses: Laplace-Labs-inc/gatediff@v0.1.0
        with:
          github-token: ${{ secrets.GITHUB_TOKEN }}
          fail-on-blocker: "false"
```

## Open-Source Pure-Rust `cart-engine` (1.58-bit Zero-Multiply CPU AVX2 & Zero-SDK CUDA PTX), `cart` CLI & Cloudflare Pingora Gateway

Everything — the from-scratch **100% Pure-Rust 1.58-bit Zero-Multiply LLM Engine** (`crates/cart-engine`: AVX2 `vpshufb`+`vpsignb` CPU + native zero-`nvcc` dynamic `libcuda.so.1` embedded PTX 7.5 GPU, 0 Python, 0 PyTorch, 0 C++), the **Zero-Egress CLI** (`crates/cart-cli`), and the **Cloudflare `Pingora 0.9.1` `.cart` Streaming Gateway** (`crates/cart-pingora-server`) — is MIT open-source Rust:

```bash
# 1) Install `v0.1.0` prebuilt Linux binary (2 seconds, 0 toolchain required) OR build from source via Cargo
curl -fsSL https://github.com/Laplace-Labs-inc/gatediff/releases/download/v0.1.0/cart-linux-x86_64-musl -o cart && chmod +x cart
# (With NVIDIA GPU zero-SDK CUDA PTX 7.5 acceleration: download `cart-linux-x86_64-cuda`, or compile via Cargo:)
# cargo install --git https://github.com/Laplace-Labs-inc/gatediff --tag v0.1.0 cart-cli cart-engine

# 2) Initialize downloadable MIT 1.58-bit BitNet b1.58 2B4T base (TBASE01, 0 GPU required)
./cart init --tier nano

# 3) Run direct 1.58-bit zero-multiply generation (`--device auto|cuda|cpu`) or live signed .cart diff verification (0 B source egress)
./cart prompt "What is the capital of France? Answer in one word."
./cart verify --pack laplace/op-stack-diff-audit.cart --preset op-reth-prune

# 4) Run zero-restart .cart hot-swap daemon OR bake your own .cart locally on a single 12 GB GPU (0 B cloud egress)
cart-engine serve --listen 127.0.0.1:8097 --device auto
./cart bake --mode hadamard --docs ./SPEC.md --privkey-file ./my.key --out ./custom.cart
./cart bake --mode bitdistill --docs ./SPEC.md --privkey-file ./my.key --out ./custom_bd.cart
```

### Empirical `cart-engine` & 12 GB Local `BitDistill` V3 (`v3.0.0`) Benchmarks (RTX 5070 Ti 12 GB + Ultra 9 275HX)
- **Zero-Multiply Parity & Speedup**: Embedded PTX 7.5 (`bitlinear_gemv_0mul`, `0` integer multiply instructions in the trit loop, `0` `nvcc` / CUDA SDK) matches CPU AVX2 across all 30 layers of `microsoft/bitnet-b1.58-2B-4T` (`cos_sim = 0.999838`, exact token `60704 "Paris"`), accelerating decode **`11.3 → 122.4 tok/s` (`10.8×`)** and prefill **`4,599 → 245 ms` (`18.8×`)**.
- **12 GB Local 2-Phase NVMe `BitDistill` V3 (`dist/seed_base_v3.cart`)**: Trained `84` Matryoshka (`r=4/8/16`, `8,650,752` trits, `46.08%` zero-sparsity) layers directly for `BitNet b1.58 2B4T` at **`3.01 GiB` peak VRAM** (`1.546 MB` Ed25519-signed `.cart` including the V2 `81,940 B` 25% MoE `routing_prof` + `Protocol DSL v4.2`).
- **24-Case Unseen Holdout Benchmark (`12 Unseen EXPLOIT + 12 Unseen Hard-Negative SAFE`, Pure-Rust CUDA PTX)**:
  - **Base `BitNet b1.58 2B4T` (Unmounted)**: `11/24 (45.8%)` (`TP 9/12`, `SAFE 2/12`, `p_exploit` separation `-0.0014`, `118.4 tok/s`).
  - **Mounted V3 `.cart` (`24.21 ms` zero-restart GPU hot-swap)**: **`21/24 (87.5%)`** (**`+41.7%p`**, `TP 11/12 = 91.7%`, `SAFE 10/12 = 83.3%`, `p_exploit` separation **`+0.6772`**, **`108.2 tok/s`** with all 84 layers fused live on GPU).
  - **CPU + GPU Hardware Cryptographic Amnesia**: **`1.21 ms`** (`RAM residual_trit_sum=0`, **`8,650,752 B` GPU VRAM zeroed & verified via L1-bypassing `ld.global.cg.u32` `gpu_residual_or=0`**).
- **Honest `v0.1.0` MVP Scope & Next-Gen `Stream-BitDistill` (`Qwen4-35B-A3B`) Scaling Proof**:
  - `v0.1.0` Nano Tier (`BitNet b1.58 2B4T`, `2B` params / `4K` ctx) is an honest **working MVP** proving the zero-SDK Rust PTX engine, `.cart` hot-swap, and local `BitDistill` loop — not a replacement for 35B+ reasoning models on long cross-file diffs.
  - To scale 100% zero-multiply ternary to `35B–671B` on consumer 12 GB GPUs, [`scripts/stream_bitdistill_qwen4.py`](scripts/stream_bitdistill_qwen4.py) streams all `34.491 B` linear weights of `Qwen4-35B-A3B` in **`~3 min` at `1.59–1.62 GiB` peak GPU VRAM** (`SBD1` base-3 round-trip diff `0.0`). Our **0%-Clipping 4-Plane Balanced Ternary Core** (`dense_i8 25.28 dB`, `head_i8 30.66 dB`, `hc_fp8 23.40 dB`) achieves **`4/8 (50.0%)`** on `D3` Python coding (2× prior `STQ-1.58bpw` PTQ `2/8`, vs `6/8` untouched `NVFP4` Teacher). Full `Qwen4-35B` study: [`docs/STREAM_BITDISTILL_QWEN4_RESULTS.md`](docs/STREAM_BITDISTILL_QWEN4_RESULTS.md).
  - **Next-Gen `Stream-BitDistill v2` (`Online H_128 + Full-Rank GPTQ + Cross-Layer Proximal Ridge Domino`, 0 backprop)**: Verified in [`docs/STREAM_BITDISTILL_V2_HYPOTHESIS_RESULTS.md`](docs/STREAM_BITDISTILL_V2_HYPOTHESIS_RESULTS.md) on hybrid Gated DeltaNet + Attention + SwiGLU models (`Qwen3.5-0.8B` at **`0.524 GiB`** VRAM, `Qwen3.5-2B` at **`1.486 GiB`** VRAM): `1-Plane 1.66 bpw` MLPs jump **`+4.34 dB`** (`3.51 → 7.85 dB`) and cut `2B` PPL by **`57,000×`** (`4.94M → 86.76`), while **100% Zero-Multiply `2-Plane 3:1` (`3.26 bpw` MLPs + 4P Core)** hits **`14.77 dB` (`cos 0.9822`)**, **`1.11×` BF16 PPL (`51.30 vs 46.02`)**, fluent Korean, and **`75%` of BF16 executable Python coding (`3/10 vs 4/10`)** with zero backpropagation!

### Live Pingora `.cart` & `TBASE01` Endpoints
- `GET https://gatediff.laplace-labs.com/v1/models/catalog` — Downloadable `TBASE01` Tier Nano (`BitNet b1.58 2B4T`, MIT) & Tier Pro (`Strata`/`Basalt` compat) catalog
- `GET https://gatediff.laplace-labs.com/v1/cartridges/health` — Pingora gateway health & telemetry
- `GET https://gatediff.laplace-labs.com/v1/cartridges/public-key` — Official Laplace Registry RFC 8032 `Ed25519` public key
- `GET https://gatediff.laplace-labs.com/v1/cartridges/catalog` — Signed `.cart` pack catalog & SHA-256 digests
- `POST https://gatediff.laplace-labs.com/v1/cartridges/stream` — Zero-Egress metadata firewall (`<= 512 B`, rejects source code with `400`) + `64 KiB` chunked `.cart` stream

## Local Go CLI (Zero External Egress)

```bash
git clone https://github.com/Laplace-Labs-inc/gatediff.git && cd gatediff && go build -o gatediff ./cmd/gatediff

# Scan any local release diff (0 bytes leave your machine)
git diff origin/main...HEAD | ./gatediff --format markdown --exit-on-blocker

# Scan any public GitHub PR
./gatediff --pr-url https://github.com/Laplace-Labs-inc/gatediff/pull/1 --format markdown
```

---

## Zero-Egress `.cart` Local Verification Architecture (Founding Partner Tier)

For private forks and pre-disclosure upgrade branches, our local runtime pairs Rust/Go deterministic `Protocol Invariant DSL` (`CONFIRMED_BY_DSL`, `3/3 = 100%` on fork patch variants) with an **Ed25519-signed `1.99 MB` V2 domain cartridge (`.cart`)** streamed via Cloudflare `Pingora` onto your own 12 GB GPU / CI runner — acting as an air-gapped false-positive eliminator & fork patch-parity gate:
- **0 bytes** of private source code leave your runner (`~115 B` archetype header only; hard `<= 512 B` server firewall).
- **`6.50 GB` VRAM (`25%` specialist MoE) beats `19.1 GB` (`100%`) Full `Qwen4-35B-A3B`** on 26 unseen multi-slice holdout packets: **`76.9%` vs `73.1%`** overall accuracy, **`16/16 (100.0%)`** fail-closed benign FP suppression, **`26/26 (100.0%)`** `file:line` citation grounding, **`93.9%`** VRAM hit-rate (`36.5%` / `23.4/64` security-exclusive expert circuit), and **`1.76×–2.56×`** higher speed.
- **Cryptographic memory wipe (`< 1 ms` Rust `zeroize` / `3.82 ms` GPU)** + `0-bit` base model SHA-256 verification on exit.

Request Founding Protocol Partner onboarding (`$500–$1,500/mo` flat, zero per-PR token bills) at https://gatediff.laplace-labs.com/#pilot.

## License

MIT — see [LICENSE](LICENSE).
