# Breaking the 100 tok/s Memory Wall: Running Qwen4-35B-A3B on an 8 GB Laptop GPU

**Date:** 2026-12-09  
**Target Hardware:** Intel Core i7-12700H (6P+8E, 20 threads, AVX2+FMA+AVX-VNNI) · 16 GB DDR5 · NVIDIA GeForce RTX 3070 Ti Laptop GPU (8,192 MiB GDDR6, Ampere `sm_86`) · SK hynix BC711 1TB NVMe SSD (PCIe 3.0 ×4)  
**Target Model:** `Qwen4-35B-A3B` (35.9B MoE trunk + MTP head, 41 MoE layers × 256 routed experts, Top-8 + 1 shared expert, 20.5B external PLE/Engram N-gram table)  
**Inference Engine:** `JakeATX/llamAmpere v0.8.1.2` (CUDA 12, `AIF25_V3` 2.56 bpw routed experts, 4-bit `SJ-KVaRN` KV cache)

---

## Executive Summary

Starting from a strict constraint—**reach ≥ 100 tokens/s on `Qwen4-35B-A3B` using only an 8 GB laptop GPU and 16 GB RAM**—we systematically measured every hardware bandwidth tier, verified the physical Roofline wall in hand-written x86-64 AVX2 assembly, and engineered a **zero-requantization binary GGUF expert-slicing pipeline** (`K=256 → 112 / 104 / 96 / 64`) calibrated on English + Code + Numbers traces.

Across the same single laptop, we moved from a **projected `1.86 tok/s` NVMe Roofline** and **`33.37 tok/s` DDR5 Roofline** to **`113.08 tok/s` measured multi-prompt decode** (`126.4 tok/s` peak on `K104-v2`, `136.29 tok/s` peak on `K64`), while discovering two high-impact ML systems insights:

1. **Calibration distribution dominates pruning quality**: On a held-out 40-item automated benchmark (numbers, word problems, age puzzles, and live-executed Python unit tests; re-verified after fixing a multi-block parser bug in `grade_eval.py`), swapping just **~11 experts per layer** via a targeted numbers calibration slice lifted `K112` accuracy from **`13/40` (`32.5%`, with 15–20 empty loop replies) → `36/40` (`90.0%`, zero empty replies)**, approaching the unpruned 12.93 GB model (**`40/40`**).
2. **MTP speculative decoding inverts across the VRAM boundary**: When routed experts spill to system RAM, MTP ON is **slower** than MTP OFF (`61.26 → 51.48 tok/s`) because verifying multiple draft tokens triggers the union of experts and thrashes the VRAM cache. Once the pruned model fits **100% inside 8 GB VRAM**, MTP flips into a **+34% turbocharger** (`80.07 → 107.50 tok/s` at full Top-8; `87.71 → 113.08 tok/s` at Top-6), with **`depth = 2`** beating deeper trees (`3, 4, 5`) across every configuration.

### Master Champion & Tier Benchmark Table (Same 8 GB RTX 3070 Ti Laptop)

| Tier | Configuration | Type | 40-Item Eval | 20-Prompt Decode | Phase 3/4 Decode | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Storage Wall** | Hand-written NASM AVX2 + NVMe `FILE_FLAG_NO_BUFFERING` | Projected | — | — | `1.86 tok/s` | `3.53 GB/s ÷ 1.9 GB` (99.3% I/O wait) |
| **2. DRAM Wall** | Hand-written NASM AVX2 + 20-thread DDR5 | Projected | — | — | `33.37 tok/s` | `63.40 GB/s ÷ 1.9 GB` (82.5% DDR5 peak) |
| **3. Unpruned Cold** | `llamAmpere v0.8.1.2` unpruned (12.93 GB) + cold LRU | Measured | `40 / 40` | — | `42.35 tok/s` | Cold-start ramp (`29.3 → 51.8`) |
| **4. Unpruned Seeded** | `llamAmpere v0.8.1.2` unpruned + `moe_seed.mcs` | Measured | **`40 / 40`** | `52.08 tok/s` | `62.19 tok/s` | Lossless reference; eliminates cold-start |
| **5. `K112-v2` (MTP OFF)** | `K112-v2` (6.93 GB, 100% GPU, Top-8, MTP OFF) | Measured | `36 / 40` | `78.78 tok/s` | `87.97 tok/s` | High-IQ MTP-OFF runner-up |
| **6. CHAMPION (`K108-v2`)** | **`K108-v2` (6.76 GB, `v0.8.1.2`, 100% GPU, Full Top-8, MTP `d=2`)** | **Measured** | **`37 / 40` (`92.5%`)** | `115.81 tok/s`* | **`108.18 tok/s`** | **Statistically tied with `K112-v2` (`p≈1.0`); 100% GPU resident w/ MTP (`7,271 MiB`)** |
| **7. Turbo (`K108-v2` Top-6)** | **`K108-v2` (`v0.8.1.2`, 100% GPU, Top-6, MTP `d=2`, `ctx 4096`)** | Measured | *Untested* | — | **`111.51 tok/s`** | Top-6 quality untested; `ctx 4096` only +4% over `ctx 8192` |

*\*Note: The 20-prompt daily decode column uses a different prompt set than the 6-prompt Phase 3/4 matrix and should not be compared directly across columns.*

### Preliminary Teacher-Forced PPL, Same-Top-1% & Top-20 KLD (`v0.8.1.2`, ~144 Unseen Tokens/Domain — Small Sample!)

> [!WARNING]
> Each domain below is measured on a single ~144-token passage (too small to rank `K108-v2` vs `K112-v2`, e.g., `1.692` vs `1.698` is within noise). However, the **~10× KLD gap between English prose (`0.29–0.36`) and Python (`0.026–0.031`)** is a real warning sign that English narrative/conversational prose was under-represented in `v2` calibration and needs a dedicated `v3` prose slice + 5–10K token multi-genre eval.

| Model | 40-Item Eval | Python PPL | Python Top-1% | Python KLD | English PPL | English Top-1% | English KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned 2.9bpw** | `40 / 40` | `1.698` | `100.0%` | `0.0000` | `7.532` | `100.0%` | `0.0000` |
| `K112-v2` (MTP OFF) | `36 / 40` | `1.718` | `94.4%` | `0.0308` | `7.481` | `70.8%` | `0.2902` |
| **`K108-v2`** (Top-8, MTP `d=2`) | **`37 / 40`** | `1.692` | `93.8%` | `0.0258` | `8.028` | `72.9%` | `0.3606` |

---

## 1. First-Principles Roofline Physics

Autoregressive LLM decoding at batch size 1 is governed by memory bandwidth:

$$\text{Decode Speed (tok/s)} \approx \frac{\text{Effective Memory Bandwidth (GB/s)}}{\text{Active Weight Bytes Read per Pass (GB)}} \times \text{Tokens Accepted per Pass}$$

For `Qwen4-35B-A3B` (~3.5B active parameters per token):
- At 4-bit (~0.55 B/param): **~1.9 GB** of weights must be read per forward pass.
- At `AIF25_V3` (~2.56 bpw routed experts): **~1.1–1.2 GB** per pass.
- On this laptop, the three memory tiers differ by two orders of magnitude:
  - **NVMe SSD (PCIe 3.0 ×4)**: `~3.5 GB/s`
  - **16 GB DDR5 Dual-Channel**: `~63 GB/s` sustained
  - **RTX 3070 Ti 8 GB GDDR6**: `~380 GB/s` effective (**6× DDR5, 108× NVMe**)

```mermaid
flowchart LR
    A["NVMe Direct-IO<br/>3.53 GB/s -> 1.86 tok/s"] --> B["DDR5 20-Thread ASM<br/>63.40 GB/s -> 33.37 tok/s"]
    B --> C["8GB GPU + RAM Spill<br/>Unpruned -> 62.19 tok/s"]
    C --> D["100% 8GB VRAM (K104-v2)<br/>MTP OFF -> 80.07 tok/s"]
    D --> E["100% 8GB VRAM + MTP d=2<br/>107.50 - 113.08 tok/s"]
```

---

## 2. Phase 0: Pure x86-64 AVX2 Assembly Roofline Verification

Before touching GPU tooling, we built a minimal 3-file benchmark ([q4_gemv.asm](./01-asm-roofline/q4_gemv.asm), [bench.c](./01-asm-roofline/bench.c), [build.ps1](./01-asm-roofline/build.ps1)) using **NASM 3.02** + **LLVM-MinGW Clang 23.1.6** with zero external libraries. The 120-line Win64-ABI AVX2+FMA kernel matched scalar C to `max_abs_err = 1.31e-6` across all 204,800 rows.

| Tier | Kernel / Config | Threads | ms / pass | Bandwidth | Compute | Projected `tok/s` (1.9 GB/tok) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Cache-hot** (2.6 MB) | Scalar C | 1 | 1.506 | 1.74 GB/s | 5.57 GFLOP/s | 0.92 |
| **1. Cache-hot** (2.6 MB) | Pure ASM AVX2 | 6P | 0.050 | 52.75 GB/s | 168.80 GFLOP/s | 27.76 |
| **2. DRAM** (524 MB) | Scalar C | 1 | 317.646 | 1.65 GB/s | 5.28 GFLOP/s | 0.87 |
| **2. DRAM** (524 MB) | Pure ASM AVX2 | 1 | 53.260 | 9.84 GB/s | 31.50 GFLOP/s | 5.18 |
| **2. DRAM** (524 MB) | Pure ASM AVX2 | 6P | 11.274 | 46.50 GB/s | 148.81 GFLOP/s | 24.48 |
| **2. DRAM** (524 MB) | Pure ASM AVX2 | 20 (All) | 8.270 | **63.40 GB/s** | 202.87 GFLOP/s | **33.37** |
| **3. NVMe** (524 MB) | Raw Direct-IO Read | 1 | 147.398 | **3.56 GB/s** | — | 1.87 |
| **3. NVMe** (524 MB) | Direct-IO + ASM GEMV | 1 | 148.407 | **3.53 GB/s** | 11.30 GFLOP/s | **1.86** |

**Key takeaway:** Compute is effectively free on NVMe (only 1.0 ms of compute hidden behind 147.4 ms of disk read), and 20-thread pure assembly already saturates 82.5% of DDR5 theoretical bandwidth at **33.37 tok/s**. No CPU assembly optimization can reach 100 tok/s—the active weights *must* live inside the 8 GB GDDR6 GPU.

---

## 3. Phase 1: `llamAmpere v0.8.1.2` Unpruned GPU Baseline

Using `Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf` (12.93 GB) + `qwen4_ple_iq4_nl.gguf` (11.52 GB NVMe-streamed N-gram table) on `llamAmpere v0.8.1.2` (`ctx 32768`, 523-token English+Python `TTLCache` prompt, 256 generated tokens):

| Config | Top-K | MTP | Prefill (`tok/s`) | Median Decode (`tok/s`) | Warm Rep 3 (`tok/s`) | MTP Accept | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k0_mtp0` | 8 | OFF | 174.8 | 61.26 | 62.35 | — | 7,158 |
| `k0_mtp1` | 8 | ON | 201.2 | **51.48** | 53.74 | 66.7% | 6,692 |
| `k6_mtp0` | 6 | OFF | 57.9 | 68.29 | 73.64 | — | 6,917 |
| `k4_mtp0` | 4 | OFF | 205.7 | **80.52** | **82.38** | — | 6,668 |
| `k4_mtp1` | 4 | ON | 220.7 | **68.02** | 68.59 | 68.5% | 7,088 |

**Critical discovery:** Despite a healthy **66.7–68.5% MTP acceptance rate**, MTP ON was consistently **15–20% slower** than MTP OFF. Two mechanisms caused this:
1. Enabling MTP shrunk the VRAM expert cache from `3,663 MiB → 2,939 MiB` (`−724 MiB`).
2. Verifying multiple draft tokens simultaneously activates the **union** of their routed experts, triggering more host RAM fetches across PCIe.

---

## 4. Phase 2: Direct Binary GGUF Expert Slicing & Calibration

Inspecting `Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf` revealed that **no 70 GB BF16 download or re-quantization is needed**:
- **41 MoE layers** (40 trunk layers `blk.0..39` + 1 MTP layer `blk.40`), 256 routed experts per layer.
- Each expert in `AIF25_V3` is stored as a **clean contiguous byte block** (`984 KiB/layer`, `39.4 MiB` across all 41 layers); routers (`ffn_gate_inp`) are `F32 [2048 × 256]` with no bias tensor.
- Using `llamAmpere`'s built-in `LLAMA_MOE_CACHE_TRACE`, we traced ~58,000 English + Python + C++ tokens (`trace_corpus.bin` 41.4 MB, `trace_gen.bin` 48.2 MB).
- Because `blk.40` (MTP) ran outside the traced cache, we fitted the typical late-layer hidden direction from layers 32–39 and projected it onto `blk.40`'s `F32` router (`estimate_mtp_layer.py`, verified at **81.2% leave-one-out accuracy** at `K=128` vs 49% random).

### Phase Transition at the 8 GB VRAM Boundary (`ctx 8192`)

| Build | File Size | Resident on 8 GB GPU? | Prefill (`tok/s`) | Top-8 MTP OFF | Top-8 MTP ON | Fastest Config |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K128` (v1) | 7.60 GB | **NO** (missed 800 MiB display margin) | 269.1 | 78.22 | 56.42 (slower) | 85.50 (Top-4 OFF) |
| `K96` (v1) | 6.26 GB | **YES** | **1,792.8** (`6.7×`!) | 89.52 | **99.80** (rep3: 100.21) | **106.18** (Top-4 ON) |
| `K64` (v1) | 4.93 GB | **YES** (+ fused power-of-2 routing) | **2,032.3** | 92.91 | **108.97** | **136.29** peak (Top-6 ON, 80.4% accept) |

Once `K96` and `K64` crossed into 100% GPU residency, **prefill jumped ~7–8×** (`269 → 2,088 tok/s`) and **MTP flipped from a penalty into a major speedup**.

---

## 5. Phase 3: Solving Quality (`13/40 → 36/40`) & Finding the `K104-v2` / `K108-v2` Optimum

### 5.1 Diagnosing the `"24 → 4"` Bug
In Phase 2, both `K128` and `K96` misread `"24"` as `"4"` in an age puzzle. Profiling a dedicated 40-prompt **numbers trace** (`trace_gen_num.bin`, 31.7 MB) exposed the exact root cause:
- Under `v1` (code-heavy) calibration at `K112`, held-out numbers coverage collapsed to **`46.3%` in `L0`** and **`42.6%` in `L14`** (the single lowest layer in the entire model).
- Adding a **0.5-weighted numbers slice (`v2`)** swapped an average of just **11 experts per layer** (`L0`: 17, `L14`: 21), jumping held-out numbers coverage by **+14 points** (`L14`: `45.9% → 73.5%`, **+27.6%**) for only `-0.6%` on general generation.

### 5.2 Held-Out 40-Item Automated Evaluation (Greedy, Top-8, MTP OFF — Corrected Grader)

| Model | Total | Notes |
| :--- | :---: | :--- |
| **Unpruned (12.93 GB)** | **`40 / 40`** | 100% after fixing multi-code-block extraction in `grade_eval.py` |
| `K96` (v1) | `13 / 40` | 15–20 empty replies from digit-drop loops (`36 → C=6`); Python held 10/12 |
| `K112` (v1) | `13 / 40` | 15–20 empty replies from digit-drop loops; Python held 10/12 |
| **`K112-v2` (6.93 GB)** | **`36 / 40`** | **Zero empty replies**; spells all Python function names correctly |
| **`K104-v2` (6.60 GB)** | **`31 / 40`** | **Zero empty replies**; minor token-copy typos (`second_llargest`) |

### 5.3 MTP Draft Depth Sweep on `K104-v2` (100% GPU Resident, 6 Diverse Prompts)

`K112-v2` fit 100% on GPU with MTP OFF (`87.97 tok/s`, peak `91.5`), but missed the hard **800 MiB Windows display VRAM floor** (`common_fit_vram_floor(true)`) by just **`104 MiB`** with MTP ON (`6,487 MiB` needed vs `7,183 MiB` free; `-fitt 250` cannot go below the 800 MiB floor). Slicing **`K104-v2`** saved `315 MiB` and achieved **100% GPU residency across all 26 MTP configurations**:

| Top-K | MTP | Depth | PIPESTOP | Avg Decode (`tok/s`) | Peak Prompt (`tok/s`) | Accept % | Resident |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **6** | **ON** | **2** | **0.80** | **`113.08`** | 123.4 | 61.8% | True |
| **6** | **ON** | **2** | **0.88** | **`111.11`** | **`126.4`** | 61.0% | True |
| **8** | **ON** | **2** | **0.95** | **`107.50`** | **`120.1`** | **65.0%** | True |
| 6 | ON | 3 | 0.95 | 106.44 | 115.8 | 59.1% | True |
| 6 | ON | 4 | 0.95 | 104.11 | 116.0 | 58.5% | True |
| 6 | ON | 5 | 0.95 | 103.33 | 116.5 | 59.4% | True |
| 6 | OFF | — | — | 87.71 | 88.2 | — | True |
| 8 | OFF | — | — | 80.07 | 80.6 | — | True |

**Key finding on MoE Speculative Decoding:** **`depth = 2` beat `depth = 3, 4, 5` in every single pairing**, matching the measured drop in draft acceptance (`61.8%` at `d=2` down to `~52%` at `d=4–5` for Top-6, `PIPESTOP 0.80`).

### 5.4 Lossless `LLAMA_MOE_CACHE_SEED` Discovery (Unpruned Model)
Pre-warming `llamAmpere`'s VRAM expert cache at startup with 4,010 hot experts from `moe_seed.mcs` eliminated the cold-start ramp (`29.3 → 51.8`, avg `42.35 tok/s`) and immediately hit **`62.19 tok/s`** from prompt 1 (matching warm steady-state `61.26 tok/s`, with zero quality loss at `40/40`; MTP ON remained unchanged at `52.37 vs 52.84 tok/s`).

---

## 6. Phase 4 Findings & Phase 5 Next Steps (`v3` English Prose + Like-for-Like `v0.8.2.2`)

1. **`K108-v2` on `v0.8.1.2` is our current best resident build**:
   - **`37 / 40`** on the 40-item eval (statistically tied with `K112-v2`'s `36 / 40`, McNemar `p ≈ 1.0`), **100% GPU resident on `v0.8.1.2` at `ctx 8192` with Full Top-8 + MTP `depth=2` (`108.18 tok/s`, `66.7%` accept, `7,271 MiB` peak VRAM)**.
2. **`v0.8.2.2` needs a like-for-like retest**:
   - `v0.8.2.2` successfully kept `K112-v2` 100% resident with MTP ON (`853 MiB` left), but Phase 4 ran `v0.8.2.2` with `--fit on` (different draft KV quantization) vs `v0.8.1.2 --fit off`, and its `33/40` vs `36/40` eval difference is within noise (`p ≈ 0.4`, 5 items flipped). Retesting `v0.8.2.2` with identical `-ngl 99 --fit off` flags is required before calling it a regression.
3. **Phase 5 Priorities (To Truly Decide the Winner)**:
   - Add a **v3 English narrative/conversational prose calibration slice** (`K108-v3`, `K112-v3`) to close the 10× English prose KLD gap (`0.29–0.36`).
   - Upgrade evaluation to **5–10K held-out multi-genre tokens (KLD + Top-1%) + a verbatim-copy CER test + Top-8 vs Top-6 scoring**.
   - Test `K108` at **`ctx 16384`** for practical multi-turn thinking chats.
4. **One-Click Daily Launcher (Fixed)**:
   - [launch_best_rtx3070.ps1](./launch_best_rtx3070.ps1) now includes `--spec-draft-n-min-adaptive 1`, idle VRAM pre-flight check (`> 750 MiB` warning), `$SrvArgs` rename, and automatic `Env:LLAMA_Q4S_*` cleanup on exit.

---

## 7. Stage 0–2: Custom `sm_86` CUDA Build & Hybrid 2.25 bpw `AIF20` Frontier (`2026-12-10` – `2026-12-11`)

Building directly on `JakeATX/llamAmpere` commit `3cd81237` (v0.8.2.2, CUDA 12.9, `sm_86`-only), we developed and verified three clean patches in [`05-custom-cuda-aif20/patches/`](./05-custom-cuda-aif20/patches/):

1. **Stage 0 (`01_vram_floor.patch`)**: Removes the hardcoded 800 MiB display VRAM reserve floor (`-fitt 300`), enabling 100% GPU residency for `K108-v3` at **`ctx 16384`** (`108.17 tok/s`) and `K112-v3` at `ctx 8192` (`105.28 tok/s`).
2. **Stage 1 (`02_topk_moe_masked128.patch`)**: Fused CUDA Top-K MoE router kernel (`topk_moe_cuda_masked128`) for non-power-of-two pruned expert counts (`K=108/112/116/120`), delivering a verified **+7.3% decode speedup** on `K108-v3 c8192` (`101.77 → 109.18 tok/s`, same binary A/B), **+6.6%** on `c16384`, and **+4.8%** on `K112-v3`.
3. **Stage 2 (`03_aif20.patch`, 21 files, +611 lines)**: Brand-new **2.25 bpw** MoE expert format (`GGML_TYPE_AIF20 = 157`): `144 B / 512 weights` (`dp4a`-aligned 2-bit codes + `16 × 6-bit` sub-scales + `fp16 d` + 16 `__constant__` non-uniform 4-level codebooks expanded via `prmt.b32 → dp4a`). Passed CPU ref (`5.7e-9`), `test-backend-ops` (`17/17`), and `ptxas` (`44–56` regs, `0` spill, `0` smem).

### Hybrid Layer Sensitivity Sweep & Pareto Frontier (≤ `6.76 GB` Size Budget)

Sweeping 6 layers of `AIF20` at a time on `K112-v3` (baseline EN PPL `7.538`) showed middle layers (`blk.16–28`) are ~3× more quantization-tolerant than early (`blk.4–9`) or late (`blk.34–39`) layers:
- `blk.22–27`: `+0.148` · `blk.16–21`: `+0.166` · `blk.28–33`: `+0.226` · `blk.10–15`: `+0.436` · `blk.4–9`: `+0.516` · `blk.34–39`: `+0.529`.

| Model | AIF20 Layers | File Size | Stage 2 Decode (5-rd med) | 20-Prompt Greedy | 1.8K Prefill (TTFT) | EN PPL | Code PPL | 40-Item Eval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K108-v3` (`sm86`) | 0 | `6.76 GB` | `109.6–112.2 tok/s` | — | — | `8.039` | `1.390` | `34/40` |
| **`K112-AIF20h`** | **13 (`blk.16–28`)** | **`6.75 GB`** | **`110.41 tok/s`** | **`115.06 tok/s`** | **`1,300.6 tok/s` (`1.38 s`)** | **`7.907`** | **`1.422`** | `34/40` |
| **`K116-AIF20h`** | **24 (`blk.10–33`)** | **`6.75 GB`** | **`115.22 tok/s`** | **`120.28 tok/s`** | `1,025.0 tok/s` (`1.75 s`) | `8.416` | `1.453` | **`36/40`** |
| `K120-AIF20` | 36 (`blk.4–39`) | `6.73 GB` | `119.21 tok/s` | — | — | `9.240` | `1.493` | `32/40` |

**Boundary conclusion:** Under the `6.76 GB` size budget, 2.25 bpw 4-level scalar quantization (`AIF20`) forms a clean Pareto frontier—clearing `>115 tok/s` requires ≥24 AIF20 layers (`K116-AIF20h`), while holding `EN PPL < 8.08` caps AIF20 at ~13 middle layers (`K112-AIF20h`, `7.907`). Because `AIF20` falls back to dequant→cuBLAS F16 during prefill (no MMQ path), `K112-AIF20h` is also **+26.9% faster on 1.8K-token prefill** (`1,300.6` vs `1,025.0 tok/s`), making it the recommended daily driver.

### 7.2 Ablation: Pruned Hybrid (`K112/K116-AIF20h`) vs. Unpruned Ultra-Low-Bit (`Full256-IQ1_S`, 1.56 bpw)

To test whether keeping **all 256 routed experts** at extreme 1.56 bpw (`IQ1_S` with 64-chunk imatrix + `IQ3_XXS` dense layers, `19.81 GB` with inline `Q2_K` PLE) can beat expert pruning at the 8 GB VRAM budget, we benchmarked `Qwen4-35B-A3B-Full256-IQ1_S-8GB.gguf` on the exact same RTX 3070 Ti 8 GB laptop and `sm_86` server:

| Metric | `Full256-IQ1_S-8GB` (256e · 1.56 bpw) | **`K112-AIF20h`** (112e · 13L AIF20) | **`K116-AIF20h`** (116e · 24L AIF20) | `Unpruned 2.9bpw` (Lossless) |
| :--- | :---: | :---: | :---: | :---: |
| **8 GB VRAM Resident?** | **No** (6 GB host experts + 3.8 GB GPU cache) | **Yes (100% GPU)** | **Yes (100% GPU)** | No (RAM + GPU cache) |
| **3-Round Decode (temp=0.6)** | `78.83 tok/s` (`60.9%` accept) | **`106.69 tok/s`** (`110.4` cold) | **`105.18 tok/s`** (`115.2` cold) | `62.19 tok/s` |
| **20-Prompt Practical Decode** | `84.84 tok/s` (`89.58` @ `-ub 4096`) | **`115.06 tok/s`** | **`120.28 tok/s`** | `52.08 tok/s` |
| **1.8K Long Prefill** | `559.5 tok/s` (`-ub 512`) | **`1,300.6 tok/s`** | `1,025.0 tok/s` | — |
| **40-Item Held-Out Eval** | **`24 / 40` (`60.0%`)** | **`34 / 40` (`85.0%`)** | **`36 / 40` (`90.0%`)** | **`40 / 40` (`100%`)** |
| └─ Num / Word / Age / Python | `9/12` · `9/10` · **`1/6`** · **`5/12`** | `11/12` · `9/10` · `5/6` · `9/12` | `11/12` · `8/10` · `6/6` · **`11/12`** | `12/12` · `10/10` · `6/6` · `12/12` |

**Takeaway:** At an 8 GB VRAM ceiling, **allocating bits to fewer calibrated experts (`2.25–2.56 bpw`, `K=112–116`) decisively outperforms spreading 1.56 bpw across all 256 experts**: `K112/K116-AIF20h` deliver **+35–42% faster decode**, **+10–12 points higher accuracy** (`34–36/40` vs `24/40`, avoiding `IQ1_S`'s collapse on age reasoning `1/6` and Python syntax `5/12`), and true 100% GPU residency with zero 6 GB host-RAM expert arena.

### 7.3 Breakthrough: Pruning ISTA-DASLab `GSQ-RCO IQ2_S` (`GSQ-K112` & `GSQ-K120`, `2026-12-12`)

Applying our exact same zero-requantization binary slicer (`prune_gguf.py` + `expert_stats_v3_k120.json`, keeping the `-00001-of-00002` suffix) to [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`IQ2_S`, per-tensor sensitivity mixed precision) **cleared BOTH Stage 2 gates (`> 115 tok/s` AND `EN PPL < 8.08`)** while setting a new 8 GB quality record:

| Model | File Size (`1.02 GB` BF16 emb on host) | Peak VRAM (8K) | Stage 2 Decode (5-rd med) | Prefill | EN PPL | EN KLD | Code PPL | Copy | 40-Item Eval | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `GSQ-IQ2S-K108` | `7.25 GB` | `7,231 MiB` | **`120.17 tok/s`** | `532.7` | `8.618` | `1.073` | — | — | `34/40` | Fastest speed |
| **`GSQ-IQ2S-K112`** | **`7.41 GB`** | **`7,379 MiB`** | **`118.56 tok/s`** | **`516.7`** | **`8.041`** | `0.995` | — | **`12/12`** | **`37/40`** | **ONLY model passing BOTH gates** |
| `GSQ-IQ2S-K116` | `7.58 GB` | `7,563 MiB` | `113.39 tok/s` | `489.1` | `7.756` | `0.961` | `1.375` | **`12/12`** | `34/40` | Balanced |
| **`GSQ-IQ2S-K120`** | **`7.75 GB`** | **`7,676 MiB`** | **`111.29 tok/s`** | `487.7` | **`7.410`** | **`0.904`** | **`1.377`** | **`12/12`** | **`36/40`** | **Best quality on 8 GB VRAM** |

*Note: Paired `K108-v3` baseline rounds varied `100.3–111.7 tok/s` due to laptop thermals, and `K116/K120` beat their paired baseline in every round. Every +4 experts trades ~2–5 tok/s for ~0.3–0.6 better EN PPL. See full EN/JA reports: [`05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM.md`](./05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM.md) and [`TECHNICAL_REPORT_CUSTOM_ja.md`](./05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM_ja.md).*

### 7.4 Cross-Architecture Reference: 4B Dense Distill (`DeepSeek-V4-Pro-Qwen3.5-4B-Q8_0`, `2026-12-18`)

As an 8 GB VRAM dense-model reference, we benchmarked [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF) (`Q8_0`, `4.7 GB`, `-c 8192 -ngl 99 -fa on`) on the exact same laptop (`03-benchmarks/bench_ds4_4b.py`):

| Model | Peak VRAM | Decode (`tok/s`) | Prefill (`tok/s`) | 40-Item Total | Numbers | Word | Age | Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DS4-Qwen35-4B-Q8`** (4B dense) | **`6,046 MiB`** | `113.48` (peak `128.0`) | `265.0` | `29 / 40` | **`12/12`** | **`10/10`** | **`6/6`** | **`1/12`** |
| **`GSQ-IQ2S-K112`** (35B MoE) | `7,379 MiB` | **`118.56`** | **`516.7`** | **`37 / 40`** | `12/12` | `9/10` | `6/6` | **`10/12`** |
| **`GSQ-IQ2S-K120`** (35B MoE) | `7,676 MiB` | `111.29` | `487.7` | **`36 / 40`** | `12/12` | `9/10` | `6/6` | **`9/12`** |

**Takeaway:** The 4B Q8 distill achieves a **perfect `28/28` on math and reasoning** while using only `6.0 GB` VRAM, but **collapses on Python (`1/12`)** because 10/11 Python failures are `IndentationError` (missing leading spaces after `for`/`while`/`if`). For general coding + reasoning on 8 GB VRAM, pruned 35B MoE (`GSQ-K112` / `GSQ-K120`) remains decisively stronger and faster.

---

## 8. Workspace Files & Reproducibility

- **One-Click Multi-Mode Launcher:** [launch_best_rtx3070.ps1](./launch_best_rtx3070.ps1)
- **Recommended Models (`≤ 6.76 GB`):** `K112-AIF20h` (quality + prefill) · `K116-AIF20h` (speed) · `K108-v3` (stock `v0.8.2.2`)
- **Phase 0 (Pure ASM Roofline):** [q4_gemv.asm](./01-asm-roofline/q4_gemv.asm) · [bench.c](./01-asm-roofline/bench.c) · [results.txt](./01-asm-roofline/results.txt)
- **Phase 1–5 (Calibration, Pruning & Benchmarks):** [calibrate_en.ps1](./02-expert-pruning/calibrate_en.ps1) · [prune_gguf.py](./02-expert-pruning/prune_gguf.py) · [quality_report.txt](./03-benchmarks/results/quality_report.txt) · [eval_report.txt](./03-benchmarks/results/eval_report.txt) · [bench_aif20h_compare.py](./03-benchmarks/bench_aif20h_compare.py)
- **Stage 0–2 (Custom `sm_86` CUDA & AIF20):** [05-custom-cuda-aif20/README.md](./05-custom-cuda-aif20/README.md) · [stage2_report.txt](./05-custom-cuda-aif20/results/stage2_report.txt) · [K112_vs_K116_AIF20h_report.md](./05-custom-cuda-aif20/results/K112_vs_K116_AIF20h_report.md)
