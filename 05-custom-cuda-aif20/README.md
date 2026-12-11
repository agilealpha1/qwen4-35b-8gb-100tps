# 05 · Custom `sm_86` CUDA Build & Hybrid 2.25 bpw `AIF20` Quantization

Clean, reproducible patch series on top of [`JakeATX/llamAmpere`](https://github.com/JakeATX/llamAmpere) commit `3cd81237d9b6f762f9639137d80589cd244ad566` (v0.8.2.2), targeting NVIDIA Ampere (`sm_86`, RTX 3070 Ti Laptop 8 GB).

---

## Patch Series (`patches/`)

1. **`01_vram_floor.patch`** — Removes the hardcoded 800 MiB display VRAM reserve floor when `--fit off -fitt 300` is specified, allowing `K108-v3` (`ctx 16384`), `K112-v3`, `K112-AIF20h`, and `K116-AIF20h` (`ctx 8192`) to stay 100% GPU resident on 8 GB cards.
2. **`02_topk_moe_masked128.patch`** — Implements a fused CUDA Top-K MoE router kernel (`topk_moe_cuda_masked128`) for non-power-of-two pruned expert counts (`K = 108, 112, 116, 120`).
   - **Measured A/B gain (same `sm_86` binary)**: **+7.3% decode** on `K108-v3` `ctx 8192` (`101.77 → 109.18 tok/s`), **+6.6%** on `ctx 16384`, **+4.8%** on `K112-v3`.
3. **`03_aif20.patch` (21 files, +611 / -4 lines)** — Adds a brand-new 2.25 bpw MoE expert quantization format (`GGML_TYPE_AIF20 = 157`):
   - **Block layout**: `144 B / 512 weights` (`9 × 16 B`): 128 B `dp4a`-aligned 2-bit codes, `16 × 6-bit` sub-scales (32-weight sub-blocks), `fp16 d`, `1 B` codebook selector (`16` non-uniform int8 4-level codebooks in `__constant__` memory, expanded via `prmt.b32 → dp4a`), `1 B` pad.
   - **Verification**: CPU `vec_dot` vs float ref `5.7e-9`; `test-backend-ops` (`MUL_MAT_ID` 12/12, `MUL_MAT` 5/5) **PASS**; `ptxas` plain decode `mmvq` `44–56` registers, **0 spill, 0 stack, 0 smem**.
   - **Selective layer quantization**: `LLAMA_AIF20_LAYERS` env var + `AIF25_V3` slab-dequant source path in `llama-quantize` with `imatrix`.

---

## Hybrid Layer Sensitivity & Pareto Frontier (Same 6.76 GB Size Budget)

6-layer sensitivity sweep on `K112-v3` (EN PPL delta vs `7.538`):

| Layer Group | `blk.22–27` | `blk.16–21` | `blk.28–33` | `blk.10–15` | `blk.4–9` | `blk.34–39` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Δ EN PPL** | `+0.148` | `+0.166` | `+0.226` | `+0.436` | `+0.516` | `+0.529` |

Middle layers (`blk.16–28`) are **3× less sensitive** to 2.25 bpw quantization than early (`blk.4–9`) or late (`blk.34–39`) layers. Quantizing only the resilient middle layers yields two practical operating points under the `K108-v3` size budget (`6.76 GB`):

| Model | AIF20 Layers | File Size | Stage 2 Decode (5-rd med) | 20-Prompt Greedy Decode | 1.8K Prefill (TTFT) | EN PPL | Code PPL | 40-Item Eval | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `K108-v3` (`sm86`) | 0 | `6.76 GB` | `109.6–112.2 tok/s` | — | — | `8.039` | `1.390` | `34/40` | Baseline (all `AIF25_V3`) |
| **`K112-AIF20h`** | **13 (`blk.16–28`)** | **`6.75 GB`** | **`110.41 tok/s`** | **`115.06 tok/s`** | **`1,300.6 tok/s` (`1.38 s`)** | **`7.907`** | **`1.422`** | `34/40` | **Quality + long-prompt daily driver** |
| **`K116-AIF20h`** | **24 (`blk.10–33`)** | **`6.75 GB`** | **`115.22 tok/s`** | **`120.28 tok/s`** | `1,025.0 tok/s` (`1.75 s`) | `8.416` | `1.453` | **`36/40`** | **Max decode throughput** |
| `K120-AIF20` | 36 (`blk.4–39`) | `6.73 GB` | `119.21 tok/s` | — | — | `9.240` | `1.493` | `32/40` | Speed ceiling (PPL degrades) |

### Scientific Conclusion
At the `6.76 GB` size budget on an 8 GB GPU, **no single 4-level 2.25 bpw AIF20 configuration simultaneously clears both `> 115 tok/s` and `EN PPL < 8.08`**: clearing `115 tok/s` requires ≥ 24 AIF20 layers (`K116+`), while holding `EN PPL < 8.08` caps AIF20 at ~13 middle layers (`K112-AIF20h`, `7.907`).

---

## Reproducing the Build

```powershell
# 1. Clone llamAmpere @ 3cd81237, apply patches 01 + 02 + 03, build sm_86 binaries
.\scripts\setup_and_build.ps1

# 2. Quantize K112-v3 -> K112-AIF20h (13 middle layers) or K116-v3 -> K116-AIF20h (24 layers)
$env:LLAMA_AIF20_LAYERS = "16-28"
.\bin\sm86\llama-quantize.exe --allow-requantize --imatrix imatrix_k112_en.gguf `
    Qwen4-35B-A3B-ATX-EN-Only-K112-v3.gguf `
    Qwen4-35B-A3B-ATX-EN-Only-K112-AIF20h.gguf AIF20 14
```

See [`results/stage2_report.txt`](results/stage2_report.txt) and [`results/K112_vs_K116_AIF20h_report.md`](results/K112_vs_K116_AIF20h_report.md) for complete logs and item-by-item eval diffs.
