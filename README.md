# Qwen4-35B-A3B at 108+ tok/s on an 8 GB Laptop GPU

**Running `Qwen4-35B-A3B` at `108.55 tok/s` (Full Top-8, MTP `d=2`, `ctx 8192`) on a single 8 GB RTX 3070 Ti Laptop GPU — via zero-requantization binary GGUF MoE expert slicing (`K108-v3`, `6.76 GB`) + `llamAmpere v0.8.2.2`.**

No 70 GB BF16 download. No re-quantization. No CUDA compilation.

---

## Head-to-Head: `K108-v3` (100% GPU) vs. `Unpruned 2.9bpw + moe_seed.mcs` (100% Lossless)

Measured on the exact same laptop (**RTX 3070 Ti Laptop 8 GB · i7-12700H · 16 GB DDR5 · SK hynix BC711 NVMe**):

| Metric | Unpruned `2.9bpw` + `moe_seed.mcs` (100% Lossless) | **`K108-v3` + `llamAmpere v0.8.2.2`** (Full Top-8, MTP `d=2`) |
| :--- | :---: | :---: |
| **Trunk File Size** | `12.93 GB` (experts in RAM + VRAM cache) | **`6.76 GB`** (**100% resident in 8 GB VRAM**) |
| **Context Window** | `32,768` (`32K`) | `8,192` (`8K`) |
| **Decode Speed** | `62.19 tok/s` (`42.35` cold without seed) | **`108.55 tok/s`** (**`1.75×` faster**) |
| **40-Item Held-Out Eval** | **`40 / 40`** (`12/12` num · `10/10` word · `6/6` age · `12/12` py) | **`34 / 40`** (**`12/12` num** · `8/10` word · **`6/6` age** · `8/12` py) |
| **Verbatim Copy (12 blocks)** | `12 / 12` (`0.00% CER`) | **`11 / 12`** (`0.14% CER`) |
| **Code Fidelity (5.4K eval)** | `PPL 1.319` · `Top-1 100%` | **`PPL 1.386`** · **`Top-1 94.2%`** · `KLD 0.0866` |
| **English Prose (5.4K eval)** | `PPL 3.967` · `Top-1 100%` | **`PPL 8.085`** · **`Top-1 60.1%`** · `KLD 0.9765` |

*Hardware Roofline context (hand-written 120-line Win64 NASM AVX2 probe in `01-asm-roofline/`): NVMe Direct-IO = `3.53 GB/s` (`1.86 tok/s` proj.) · 20-thread DDR5 = `63.40 GB/s` (`33.37 tok/s` proj.).*

---

## Quick Start (2 Modes Only)

1. **Download `llamAmpere v0.8.2.2`** (Windows CUDA 12 release) from [JakeATX/llamAmpere](https://github.com/JakeATX/llamAmpere/releases).
2. **Download the unpruned 8 GB base GGUF + external PLE N-gram table**:
   - [`Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf`](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) (`12.93 GB`)
   - [`qwen4_ple_iq4_nl.gguf`](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (`11.52 GB`)
3. **Slice `K108-v3` (`6.76 GB`) directly from the base GGUF (~90 seconds, Python stdlib only)**:
   ```powershell
   python 02-expert-pruning\prune_gguf.py --k 108 --stats 02-expert-pruning\expert_stats_v3.json --name "Qwen4-35B-A3B-ATX-EN-Only-K{k}-v3.gguf"
   ```
4. **Launch either mode** (OpenAI-compatible API & Web UI at `http://127.0.0.1:8080`):
   ```powershell
   # Mode 1 (Default): K108-v3 + v0.8.2.2 (Full Top-8, MTP d=2, ctx 8192 -> 108.55 tok/s, 100% GPU)
   .\launch_best_rtx3070.ps1

   # Mode 2 (Lossless): Unpruned 2.9bpw + moe_seed.mcs (ctx 32768 -> 40/40, ~62 tok/s)
   .\launch_best_rtx3070.ps1 -Mode lossless
   ```

---

## Repository Structure

```text
qwen4-35b-8gb-100tps/
├── README.md
├── TECHNICAL_REPORT.md          # Full engineering writeup & Roofline analysis
├── launch_best_rtx3070.ps1      # Two-mode launcher: k108 (108.55 tok/s) vs lossless (40/40)
├── 01-asm-roofline/             # Pure Win64 NASM AVX2+FMA Q4_0 GEMV Roofline probe
├── 02-expert-pruning/           # Calibration, blk.40 estimator, binary GGUF slicer, expert_stats_v3.json, moe_seed.mcs
├── 03-benchmarks/               # Phase 1–5 benchmark scripts, 5.4K KLD + copy harness, raw summary tables
└── 04-colab-recovery/           # Optional Colab Pro A100/H100 BF16 slicing + Router/QLoRA recovery
```

---

## Credits & License

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- Ampere inference engine & 8 GB quantization: [JakeATX/llamAmpere](https://github.com/JakeATX/llamAmpere) (MIT)
- All scripts, benchmarks, and assembly kernels in this repository are released under the **MIT License**.
