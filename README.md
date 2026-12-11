# Qwen4-35B-A3B at 110–120 tok/s on an 8 GB Laptop GPU

**Running `Qwen4-35B-A3B` at `108–120 tok/s` (Full Top-8, MTP `d=2`, `ctx 8192`) on a single 8 GB RTX 3070 Ti Laptop GPU — via zero-requantization binary GGUF MoE expert slicing (`v3`) and a custom `sm_86` CUDA patch series (`01_vram_floor` + `02_topk_moe_masked128` + `03_aif20` 2.25 bpw hybrid quantization).**

No 70 GB BF16 download required. Two tracks included:
1. **Zero-compile track (`K108-v3` + stock `llamAmpere v0.8.2.2`)**: `108.55 tok/s`, `6.76 GB`, 100% GPU resident.
2. **Custom `sm_86` CUDA + Hybrid `AIF20` track (`05-custom-cuda-aif20/`)**:
   - **`K112-AIF20h`** (quality-leaning, 13 middle layers AIF20): **`110.4 tok/s`** (`115.1 tok/s` practical greedy), **EN PPL `7.907`** (beats `K108-v3`'s `8.039`), **1.8K prefill `1,300.6 tok/s`**.
   - **`K116-AIF20h`** (speed-leaning, 24 middle layers AIF20): **`115.2 tok/s`** (`120.3 tok/s` practical greedy), **`36/40`** held-out eval (`11/12` Python).

---

## Head-to-Head Comparison (Same 8 GB RTX 3070 Ti Laptop)

Measured on the exact same laptop (**RTX 3070 Ti Laptop 8 GB · i7-12700H · 16 GB DDR5 · SK hynix BC711 NVMe**):

| Metric | Unpruned `2.9bpw` + `moe_seed.mcs` (Lossless) | `K108-v3` (`v0.8.2.2` / `sm86`) | **`K112-AIF20h`** (`sm86`, 13L AIF20) | **`K116-AIF20h`** (`sm86`, 24L AIF20) |
| :--- | :---: | :---: | :---: | :---: |
| **Trunk File Size** | `12.93 GB` (RAM + VRAM cache) | `6.76 GB` (100% GPU) | **`6.75 GB`** (100% GPU) | **`6.75 GB`** (100% GPU) |
| **Context Window** | `32,768` (`32K`) | `8,192` (`16K` on `sm86`) | `8,192` (`8K`) | `8,192` (`8K`) |
| **Decode (Stage 2 5-rd med)** | `62.19 tok/s` (`42.35` cold) | `109.6–112.2 tok/s` | **`110.41 tok/s`** | **`115.22 tok/s`** |
| **Decode (20-Prompt Greedy)** | `52.08 tok/s` | — | **`115.06 tok/s`** | **`120.28 tok/s`** |
| **1.8K Long Prefill (TTFT)** | — | — | **`1,300.6 tok/s`** (`1.38 s`) | `1,025.0 tok/s` (`1.75 s`) |
| **EN PPL / Top-1 / KLD** | `3.967` / `100%` / `0.000` | `8.039` / `60.1%` / `0.972` | **`7.907`** / **`59.7%`** / **`0.965`** | `8.416` / `58.9%` / `1.016` |
| **Code PPL / Top-1 / KLD** | `1.319` / `100%` / `0.000` | `1.390` / `94.3%` / `0.087` | **`1.422`** / `93.5%` / `0.109` | `1.453` / `93.2%` / `0.122` |
| **Verbatim Copy (12 blocks)** | `12 / 12` (`0.00% CER`) | `11 / 12` (`0.14% CER`) | **`11 / 12`** (`0.03% CER`) | **`11 / 12`** (`0.03% CER`) |
| **40-Item Held-Out Eval** | **`40 / 40`** | `34 / 40` | `34 / 40` (`9/12` py) | **`36 / 40`** (**`11/12` py**) |

> **Why Prune Experts Instead of Quantizing All 256 Experts to 1.56 bpw (`IQ1_S`)?**  
> We built and tested **`Full256-IQ1_S-8GB`** (all 256 experts kept at `IQ1_S` + dense `IQ3_XXS`, `19.81 GB` with inline PLE) on the exact same laptop: it still spilled 6 GB of experts to host RAM (`3.8 GB` GPU cache), ran **35–42% slower** (`78.8 tok/s` 3-round med · `84.8 tok/s` 20-prompt greedy), and **collapsed to `24 / 40` (`60%`)** on held-out eval (`1/6` age puzzles, `5/12` Python). At an 8 GB VRAM budget, **pruning + 2.25–2.56 bpw hybrid quantization beats unpruned 1.56 bpw on every axis**.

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
