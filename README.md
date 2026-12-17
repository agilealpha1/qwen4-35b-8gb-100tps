# Qwen4-35B-A3B at 111–120 tok/s on an 8 GB Laptop GPU

**Running `Qwen4-35B-A3B` at `118.6 tok/s` (`37/40` eval, `12/12` copy, `EN PPL 8.041`) or `111.3 tok/s` (`EN PPL 7.410`, `KLD 0.904`, `36/40` eval) on a single 8 GB RTX 3070 Ti Laptop GPU — via zero-requantization binary GGUF MoE expert slicing (`v3`) + custom `sm_86` CUDA patches (`01_vram_floor` + `02_topk_moe_masked128`) on ISTA-DASLab's `GSQ-RCO IQ2_S` GGUF.**

No 70 GB BF16 download required. Three tracks included:
1. **New Champions (`GSQ-IQ2S-K112` & `GSQ-IQ2S-K120` + `sm_86` custom build)**:
   - **`GSQ-IQ2S-K112` (Dual-Gate Speed + Quality Winner)**: **`118.56 tok/s`**, **EN PPL `8.041`**, **`37/40`** eval, **`12/12` verbatim copy** (`7,379 MiB` peak VRAM) — the **only** model to clear both `>115 tok/s` and `EN PPL < 8.08`.
   - **`GSQ-IQ2S-K120` (Best Quality on 8 GB VRAM)**: **`111.29 tok/s`**, **EN PPL `7.410`**, **EN KLD `0.9044`** (beats even `K112-v3`'s `7.588` which didn't fit VRAM!), **`36/40`** eval, **`12/12` copy** (`7,676 MiB` peak VRAM).
2. **Custom `sm_86` + Hybrid `AIF20` track (`K112-AIF20h` / `K116-AIF20h`)**: `110.4–115.2 tok/s`, `6.75 GB` trunk, `EN PPL 7.907–8.416`.
3. **Zero-compile track (`K108-v3` + stock `llamAmpere v0.8.2.2`)**: `108.55 tok/s`, `6.76 GB`, 100% GPU resident.

---

## Head-to-Head Comparison (Same 8 GB RTX 3070 Ti Laptop)

Measured on the exact same laptop (**RTX 3070 Ti Laptop 8 GB · i7-12700H · 16 GB DDR5 · SK hynix BC711 NVMe**):

| Metric | Unpruned `2.9bpw` (Lossless) | `K108-v3` (`sm86`) | `K112-AIF20h` (13L AIF20) | **`GSQ-IQ2S-K112`** (Dual-Gate) | **`GSQ-IQ2S-K120`** (Best Quality) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **File Size** | `12.93 GB` (RAM+VRAM) | `6.76 GB` (100% GPU) | `6.75 GB` (100% GPU) | **`7.41 GB`** (`1.02 GB` BF16 emb on host) | **`7.75 GB`** (`1.02 GB` BF16 emb on host) |
| **Peak VRAM (8K ctx)** | `7,158 MiB` (spill) | `7,226–7,331 MiB` | `7,350 MiB` | **`7,379 MiB`** (100% GPU experts) | **`7,676 MiB`** (100% GPU experts) |
| **Decode (Stage 2 5-rd med)** | `62.19 tok/s` | `109.6–112.2 tok/s` | `110.41 tok/s` | **`118.56 tok/s`** | **`111.29 tok/s`** |
| **Prefill (Stage 2)** | `174.8 tok/s` | `476.2 tok/s` | `374.9 tok/s` | **`516.7 tok/s`** | **`487.7 tok/s`** |
| **EN PPL / KLD (5.4K)** | `3.967` / `0.000` | `8.039` / `0.972` | `7.907` / `0.965` | **`8.041`** / `0.995` | **`7.410`** / **`0.904`** |
| **Code PPL (5.4K)** | `1.319` | `1.390` | `1.422` | `1.38` | **`1.377`** |
| **Verbatim Copy (12 blocks)** | `12 / 12` (`0.00% CER`) | `11 / 12` (`0.14% CER`) | `11 / 12` (`0.03% CER`) | **`12 / 12`** | **`12 / 12`** |
| **40-Item Held-Out Eval** | **`40 / 40`** | `34 / 40` | `34 / 40` | **`37 / 40`** | **`36 / 40`** |

> **Full GSQ-IQ2S Frontier (all 100% GPU expert resident, `12/12` copy on K112–K120)**: `K108` `120.2 t/s · PPL 8.618` | **`K112` `118.6 t/s · PPL 8.041 · 37/40`** | `K116` `113.4 t/s · PPL 7.756` | **`K120` `111.3 t/s · PPL 7.410 · 36/40`**. Each +4 experts trades ~2–5 tok/s for ~0.3–0.6 better EN PPL.  
> Full English & Japanese technical reports for Stage 0–2 + GSQ: [`05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM.md`](05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM.md) · [`TECHNICAL_REPORT_CUSTOM_ja.md`](05-custom-cuda-aif20/TECHNICAL_REPORT_CUSTOM_ja.md).

> **Why Prune Experts Instead of Quantizing All 256 Experts to 1.56 bpw (`IQ1_S`)?**  
> We built and tested **`Full256-IQ1_S-8GB`** (all 256 experts kept at `IQ1_S` + dense `IQ3_XXS`, `19.81 GB` with inline PLE) on the exact same laptop: it still spilled 6 GB of experts to host RAM (`3.8 GB` GPU cache), ran **35–42% slower** (`78.8 tok/s` 3-round med · `84.8 tok/s` 20-prompt greedy), and **collapsed to `24 / 40` (`60%`)** on held-out eval (`1/6` age puzzles, `5/12` Python). At an 8 GB VRAM budget, **pruning + 2.25–2.56 bpw hybrid quantization beats unpruned 1.56 bpw on every axis**.
>
> **4B Dense Distill Reference (`DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q8_0`)**: Tested on the same laptop (`6,046 MiB` peak VRAM, `113.5 tok/s` decode, `265.0 tok/s` prefill): scores a perfect **`28/28`** on numbers + word + age puzzles, but drops to **`1/12`** on Python (`10/11` failures are `IndentationError` missing leading spaces) for **`29/40`** total — confirming `GSQ-K112` (`37/40` @ `118.6 tok/s`) as the stronger all-around coding + reasoning daily driver.

*Hardware Roofline context (hand-written 120-line Win64 NASM AVX2 probe in `01-asm-roofline/`): NVMe Direct-IO = `3.53 GB/s` (`1.86 tok/s` proj.) · 20-thread DDR5 = `63.40 GB/s` (`33.37 tok/s` proj.).*

---

## Quick Start

1. **Download the base GGUF + external PLE N-gram table**:
   - [`Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf`](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) (`12.93 GB`)
   - [`qwen4_ple_iq4_nl.gguf`](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (`11.52 GB`)
2. **Choose your build**:
   - **Zero-compile (`K108-v3`)**: Download [`llamAmpere v0.8.2.2`](https://github.com/JakeATX/llamAmpere/releases) and slice `K108-v3` (~90 seconds, Python stdlib only):
     ```powershell
     python 02-expert-pruning\prune_gguf.py --k 108 --stats 02-expert-pruning\expert_stats_v3.json --name "Qwen4-35B-A3B-ATX-EN-Only-K{k}-v3.gguf"
     ```
   - **Custom `sm_86` + Hybrid `AIF20` (`K112-AIF20h` / `K116-AIF20h`)**: Follow [`05-custom-cuda-aif20/README.md`](05-custom-cuda-aif20/README.md) to apply patches `01/02/03` on `llamAmpere` (`3cd81237`) and quantize middle layers (`blk.16–28` for `K112-AIF20h`, `blk.10–33` for `K116-AIF20h`).
3. **Launch** (OpenAI-compatible API & Web UI at `http://127.0.0.1:8080`):
   ```powershell
   # Default: K112-AIF20h (110.4 tok/s, EN PPL 7.907, 1.8K prefill 1,300 tok/s)
   .\launch_best_rtx3070.ps1 -Mode k112

   # Speed-leaning: K116-AIF20h (115.2 tok/s, 36/40 eval)
   .\launch_best_rtx3070.ps1 -Mode k116

   # Zero-compile stock v0.8.2.2: K108-v3 (108.55 tok/s)
   .\launch_best_rtx3070.ps1 -Mode k108

   # Lossless 32K: Unpruned 2.9bpw + moe_seed.mcs (40/40, ~62 tok/s)
   .\launch_best_rtx3070.ps1 -Mode lossless
   ```

---

## Repository Structure

```text
qwen4-35b-8gb-100tps/
├── README.md
├── TECHNICAL_REPORT.md          # Full engineering writeup (Phase 0–5 + Stage 0–2 AIF20 frontier)
├── launch_best_rtx3070.ps1      # Multi-mode launcher: k112 / k116 / k108 / lossless
├── 01-asm-roofline/             # Pure Win64 NASM AVX2+FMA Q4_0 GEMV Roofline probe
├── 02-expert-pruning/           # Calibration, blk.40 estimator, binary GGUF slicer, expert_stats_v2/v3/v3_k120, moe_seed.mcs
├── 03-benchmarks/               # Phase 1–5 benchmark scripts, 5.4K KLD + copy harness, head-to-head K112/K116 bench, raw tables
├── 04-colab-recovery/           # Optional Colab Pro A100/H100 BF16 slicing + Router/QLoRA recovery
└── 05-custom-cuda-aif20/        # Custom sm_86 CUDA patches (01_vram_floor, 02_topk_moe_masked128, 03_aif20), build/sweep scripts & reports
```

---

## Credits & License

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- Ampere inference engine & 8 GB quantization: [JakeATX/llamAmpere](https://github.com/JakeATX/llamAmpere) (MIT)
- All scripts, CUDA patches, benchmarks, and assembly kernels in this repository are released under the **MIT License**.
