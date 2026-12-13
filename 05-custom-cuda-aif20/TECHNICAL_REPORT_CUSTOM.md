# llamAmpere sm_86 custom fork: technical report

Date: 2026-12-11

## Summary

Stages 0 and 1 passed. Stage 2 failed: it adds a new 2.25 bpw expert format, AIF20, and at the K108-v3 size budget no model met the speed gate and the quality gate together.

**Target system**

- GPU: RTX 3070 Ti Laptop (sm_86, 8,192 MiB, driver 621.24).
- Host: i7-12700H, 16 GB RAM, Windows 11.
- Base code: JakeATX/llamAmpere v0.8.2.2 (commit 3cd81237), plus three patches applied in order.
- Workload: the pruned English-only Qwen4-35B-A3B MoE model.

| Stage | Deliverable | Gate | Result |
| --- | --- | --- | --- |
| 0 | `01_vram_floor.patch`, sm_86 build, test harness | K108-v3 resident at ctx 8192 (≥108 tok/s) and ctx 16384 (>100 tok/s); K112-v3 resident at ctx 8192 (>105 tok/s) | PASS: 109.2 / 108.2 / 105.3 tok/s |
| 1 | `02_topk_moe_masked128.patch`: fused masked Top-K for 64 < n_experts < 128 | 0 spills; faster than the unfused path | PASS: +4.8% to +7.3% decode |
| 2 | `03_aif20.patch`: AIF20 type (2.25 bpw), quantizer, CPU and CUDA kernels | Model ≤ K108-v3 size, >115 tok/s, faster than K108-v3, EN PPL < 8.08 | FAIL: the best models reach either 115.2 tok/s or PPL 7.907, not both |

A third-party quant, ISTA-DASLab GSQ-RCO IQ2_S, pruned to 112 experts with our tools, meets both Stage 2 targets: 118.56 tok/s and EN PPL 8.041. Its file is larger than K108-v3, but the extra is a BF16 embedding held in host RAM, so it still fits in VRAM. Pruned to 120 experts, the same model reaches EN PPL 7.410 at 111.29 tok/s, the best quality of any model that fits the card. See "External comparison".

Every decode figure is a 5-round median. Each round runs 6 prompts × 256 tokens with an MTP draft depth of 2, on the same sm_86 binary.

## Environment and build

The fork lives in `05-custom-cuda-aif20/`. Upstream source is cloned into `src/`, the patches are in `patches/`, and the rebuilt executables are placed in `bin/sm86/`.

- Toolchain: CUDA 12.9 (V12.9.86), MSVC 19.44 and CMake, building for sm_86 only.
- Parallelism: every CUDA build uses `-j 4`. Higher job counts run out of the 16 GB RAM while compiling `mmvq.cu`, so `build_target.ps1` clamps jobs to at most 4.
- A full CUDA rebuild takes 80.7 minutes at `-j 4`.

| Patch | Files | Purpose |
| --- | --- | --- |
| `01_vram_floor.patch` | 1 (+15/−1) | An explicit `-fitt` replaces the 800 MiB Windows display floor (minimum 128 MiB) |
| `02_topk_moe_masked128.patch` | 3 (+102/−9) | Fused warp Top-K for pruned expert counts between 64 and 128 |
| `03_aif20.patch` | 21 (+611/−4) | AIF20 type, quantizer, CPU and CUDA kernels, layer-selective quantization, tests |

Applying 01 → 02 → 03 to a clean checkout of 3cd81237 reproduces the working tree byte for byte, ignoring line endings.

| Script | Role |
| --- | --- |
| `setup_and_build.ps1` | Applies the patch stack, configures, and builds server, quantize, bench, imatrix and perplexity (`-Tests` adds test-backend-ops and test-aif20) |
| `build_target.ps1` | Rebuilds named targets with the VS and CUDA environment loaded |
| `test_stage0.ps1` | Speed gates. 5 rounds per server load; reports median decode, prefill, MTP accept rate, peak VRAM and residency. Has `-AbTopk` and `-Stage2` modes |
| `test_stage2_quality.ps1` | Quality gate. Teacher-forced KLD, top-1 and PPL against the unpruned model, plus copy and eval tasks |
| `sweep_aif20_layers.ps1` | AIF20 sensitivity sweep, one layer group at a time |
| `run_k116_hybrid.ps1` | For K116: prune, imatrix, hybrid quantize, then both gates |
| `ptxas_check.ps1` | Registers, stack and spills for each kernel instantiation |

## Stage 0: VRAM floor and baseline build

Stage 0 passed every gate. K108-v3 stays fully resident at 8K and 16K context, and K112-v3 at 8K.

On Windows, upstream raises any fit target below 800 MiB back up to 800 MiB. That pushes layers of a 6.8 GB model off the 8 GB card.

- Patch 01 makes an explicit `-fitt` the floor instead, with a minimum of 128 MiB.
- Without `-fitt`, the stock 800 MiB base still applies.
- The server prints an `[sm86-custom]` banner, so the gate can confirm the patched binary is the one running.

| Gate | Model | Context | Resident | Decode (tok/s) | Prefill (tok/s) | Peak VRAM (MiB) | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | K108-v3 | 8192 | yes | 109.18 | 449.6 | 7226 | ≥108 |
| G2 | K108-v3 | 16384 | yes | 108.17 | 466.2 | 7279 | >100 |
| G3 | K112-v3 | 8192 | yes | 105.28 | 440.1 | 7375 | >105 |

Settings: `-ngl 99 --fit off -fitt 300`, Top-8 routing, MTP d=2, temperature 0.6, seed 42. Idle GPU memory before the runs was 563 MiB. G0 (banner present, no 800 MiB margin) also passed.

## Stage 1: fused masked Top-K for pruned expert counts

The fused masked Top-K kernel speeds up decode on the pruned models by 4.8% to 7.3%, with 0 spills.

Upstream fuses MoE routing (softmax, Top-K, weight gather) into one warp kernel only when the expert count is a power of two. Pruned models with 108 or 112 experts fell back to a separate softmax → argsort → get_rows chain.

How `topk_moe_cuda_masked128` works:

- One warp handles one token row and holds 4 logits per lane, in the register layout used for 128 experts.
- Lanes for experts at index n_valid or above are set to −∞.
  - They drop out of the softmax max and sum, because exp(−∞) = 0.
  - They can never win an argmax round or read a bias entry.
  - So the gating sums are bit-identical to the unfused path.
- It reuses upstream `topk_moe_row()` through a `masked` template flag. With `masked = false` the code compiles exactly as before.
- It runs when 64 < n_experts < 128 and the model has no expert groups.
- `GGML_CUDA_TOPK_MASKED=0` turns it off for A/B runs.

| Gate | Model, context | Fused (tok/s) | Unfused (tok/s) | Decode gain | Prefill fused / unfused |
| --- | --- | --- | --- | --- | --- |
| G1 | K108-v3, 8192 | 109.18 | 101.77 | +7.3% | 449.6 / 406.9 |
| G2 | K108-v3, 16384 | 108.17 | 101.44 | +6.6% | 466.2 / 426.0 |
| G3 | K112-v3, 8192 | 105.28 | 100.49 | +4.8% | 440.1 / 417.1 |

ptxas reports 0 spill stores and loads for every variant:

- `topk_moe_cuda_masked128`: 32 registers without bias and 35 with bias, 32 B stack frame.
- The stock 128-expert kernel, for comparison: 29 and 30 registers.

test-backend-ops gained cases for the masked path, and they pass on CUDA0.

## Stage 2 design: the AIF20 format

AIF20 stores 512 weights in a 144-byte block, which is 2.25 bits per weight. The AIF25_V3 source format uses 2.625. AIF20 applies only to routed expert tensors (`blk.N.ffn_{gate,up,down,gate_up}_exps`).

### Block layout (`block_aif20`, 144 B)

| Field | Bytes | Content |
| --- | --- | --- |
| `qs` | 128 | 2-bit codes in 32 little-endian u32 words |
| `scales` | 12 | 16 six-bit sub-scales, one per 32-weight sub-block |
| `d` | 2 | fp16 super-scale |
| `lut` | 1 | Codebook id, 0–15 |
| `pad` | 1 | Reserved |

**Code packing**

- Word k holds weights 16k to 16k+15.
- Bits [8b+2s+1 : 8b+2s] hold the code of weight 16k+4s+b.
- So `(word >> 2s) & 0x03030303` gives the codes of 4 consecutive weights in byte order. That is the same order as one int32 of a q8_1 activation block.

**Sub-scales**

- Sub-scale j keeps its low nibble in `scales[j/2]` and its high 2 bits in `scales[8 + j/4]`.
- A weight's value is d × sc_j × LUT[code].

### Codebooks

There are 16 fixed int8 codebooks with 4 levels each (`AIF20_LUT_INIT`):

- 0–7 are symmetric: {−127, −r, r, 127} with r ∈ {25, 32, 38, 43, 48, 53, 60, 67}.
- 8–11 are skewed positive, and 12–15 mirror them.

The spec called for one LUT per tensor. That is not possible here: ggml's `to_float` and `vec_dot` callbacks receive no tensor context. So each block names its codebook in what was the pad byte, at a cost of 1 byte per 512 weights.

### Quantizer (`quantize_aif20`)

For each block, the quantizer tries all 16 codebooks and keeps the one with the lowest weighted squared error. Within a codebook, for each sub-block:

1. Search a 12-point scale grid times amax/127.
2. Run 2 weighted least-squares refits.
3. Set d = fp16(max scale / 63).
4. Pick each 6-bit sub-scale from round(s/d) ± 1.

Importance weights come from the imatrix when one is given, and are uniform otherwise. An x²-based weighting was tried and did worse: relative RMSE 0.42, against 0.345 with uniform weights.

### Kernels

| Path | Implementation |
| --- | --- |
| CPU vec_dot | Scalar `ggml_vec_dot_aif20_q8_0` against Q8_0 activations |
| CUDA decode (mmvq) | One thread per 32-weight sub-block (VDR 2, QR 4, QI 32). The codebook sits in `__constant__` memory. Each group of 4 codes is expanded with one `__byte_perm` (prmt) and fed to `__dp4a` against q8_1 |
| CUDA prefill | `dequantize_block_aif20` to fp16, bf16 or fp32 (128 threads × 4 weights), then cuBLAS. MMQ reports AIF20 as unsupported, so this fallback is chosen automatically |

### Integration

- New ids: `GGML_TYPE_AIF20 = 157` (type count 158) and `LLAMA_FTYPE_MOSTLY_AIF20 = 60`. The type also has type traits, row validation (which checks `lut < 16`), and an `AIF20` option in llama-quantize.
- `llama_tensor_get_type` converts only matching expert tensors whose row length is a multiple of 512. Every other tensor is copied byte for byte.
- Layer selection:
  - `LLAMA_AIF20_FIRST` / `LLAMA_AIF20_LAST` give a range (default 4–39).
  - `LLAMA_AIF20_LAYERS="a,b,c-d"` gives an explicit list.
- llama-quantize can now read AIF25_V3 as a source. A slab-dequant path expands 16-row slabs with `ggml_aif25_v3_dequantize_slab` across worker threads.
- The fork's MoE cache, single-graph and prefill paths needed no change. They fall back to generic code for a type they do not know.

## Stage 2 verification: correctness, kernels, full-model gates

AIF20 is numerically correct and spill-free. The all-layer model, K120-AIF20, passed the speed gate at 119.2 tok/s but failed quality with EN PPL 9.240.

### Correctness

| Check | Result |
| --- | --- |
| `test-aif20` relative RMSE, uniform weights | 0.3453 (Q2_K 0.3133 and Q3_K 0.1628 on the same data) |
| `test-aif20` imatrix-weighted RMSE | 0.3465, falling to 0.3192 when the quantizer uses the imatrix |
| CPU vec_dot vs float reference | Max error 5.72e-9 |
| CUDA dp4a lane emulation vs reference | 0 mismatches |
| test-backend-ops CUDA0, MUL_MAT_ID (16 experts, 8 used, n ∈ {1,2,3,8,9,32}) | 12/12 OK |
| test-backend-ops CUDA0, MUL_MAT (256×1024, n ∈ {1,4,8,16,64}) | 5/5 OK |
| Quantize throughput | 1.2 M weights/s per thread |

### Register pressure (ptxas, sm_86)

All 38 AIF20 instantiations in `mmvq.cu` have 0 spill stores and 0 spill loads.

- Single-column decode kernels: 44, 45, 48 and 56 registers, inside the ≤64 gate.
- MoE decode kernel `mul_mat_vec_q_moe`: 56 registers and a 16 B stack.
- Indexed-rows variants: 37–48 registers.
- Fused and multi-column variants: 71–254 registers, the same range as IQ2_XXS. They run only at batch sizes above 1.
- `dequantize_block_aif20`: 19–21 registers.

The ncu roofline gate was not run, because Nsight Compute exits with 0xC0000409 on this machine.

### First full-model gate: K120-AIF20

How K120-AIF20 was built:

1. Pruned K120-v3 to 120 experts per layer.
2. Computed an imatrix on English calibration text.
3. Requantized all 108 expert tensors in blocks 4–39 to AIF20.

The result is 6,731,757,472 B, under K108-v3's 6,762,819,840 B.

| Model | Decode (tok/s) | Prefill (tok/s) | MTP accept | EN KLD | EN top-1 | EN PPL | Code PPL | Eval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K108-v3 (baseline) | 112.15 | 496.1 | 62.6% | 0.9723 | 60.1% | 8.039 | 1.390 | 36/40 |
| K120-AIF20 | 119.21 | 272 | 67.7% | 1.0999 | 56.5% | 9.240 | 1.493 | 32/40 |

The quality harness runs teacher-forced on held-out passages and compares against the unpruned 12.93 GB model, with MTP off and ctx 8192. AIF20 prefill is lower because prompt processing dequantizes to fp16 and calls cuBLAS instead of using MMQ.

## Hybrid layer allocation

A hybrid that puts AIF20 only on the least sensitive layers passes one gate at a time, never both:

- K112-AIF20h reaches EN PPL 7.907 at 110.4 tok/s.
- K116-AIF20h reaches 115.2 tok/s at PPL 8.416.

**Size budget.** Each extra expert per layer adds about 336 KB of router and other overhead. Each AIF20 layer saves 122,880 B per expert compared with AIF25_V3. To stay within K108-v3's 6,762,819,840 B:

| Model | AIF20 layers needed |
| --- | --- |
| K112 | at least 13 |
| K116 | at least 24 |
| K120 | at least 35 |

### Sensitivity sweep

To choose the layers, K112-v3 was requantized six times, each time with AIF20 on one 6-layer group only (`LLAMA_AIF20_LAYERS`). Each result was measured with the teacher-forced harness against the K112-v3 base (EN PPL 7.538).

| AIF20 layer group | dKLD | dPPL |
| --- | --- | --- |
| 4–9 | +0.0818 | +0.516 |
| 10–15 | +0.0584 | +0.436 |
| 16–21 | +0.0200 | **+0.166** |
| 22–27 | +0.0327 | **+0.148** |
| 28–33 | +0.0337 | **+0.226** |
| 34–39 | +0.0575 | +0.529 |

- The middle layers (16–33) tolerate AIF20 best. The edge groups (4–9 and 34–39) cost about three times as much perplexity.
- The single-group deltas roughly add up. Summing them predicted PPL 7.89 for the 13-layer hybrid, and it measured 7.907.

### Hybrid builds

| Model | AIF20 layers | Expert tensors converted | Size (B) | Speed gate | PPL gate |
| --- | --- | --- | --- | --- | --- |
| K112-AIF20h | 16–28 (13) | 39 | 6,750,499,584 | FAIL | PASS |
| K116-AIF20h | 10–33 (24) | 72 | 6,753,908,032 | PASS, by 0.2 tok/s | FAIL |

- K116 needed its own prune (7,096,006,016 B) and its own imatrix.
- Layers 10–15 were added to reach 24 because they were the next least sensitive group.
- The K116 speed pass is within round-to-round noise: its rounds ran from 112.45 to 116.46 tok/s.

### Speed vs quality at the K108-v3 size budget

| Model | AIF20 layers | Decode (tok/s) | EN PPL | >115 tok/s | PPL < 8.08 |
| --- | --- | --- | --- | --- | --- |
| K108-v3 (AIF25_V3 baseline) | 0 | 110.19 | 8.039 | — | — |
| K112-AIF20h | 13 | 110.41 | **7.907** | ✗ | ✓ |
| K116-AIF20h | 24 | **115.22** | 8.416 | ✓ | ✗ |
| K120-AIF20 | 36 | 119.21 | 9.240 | ✓ | ✗ |

K108-v3 measured between 109.6 and 112.2 tok/s across the three gate runs.

At a fixed size, speed rises with the expert count K, and a higher K needs more AIF20 layers to fit. Perplexity rises with every AIF20 layer. Plotted as speed against PPL, the tested points form a curve that runs above and to the left of the region where both gates pass, not through it.

## External comparison: ISTA-DASLab GSQ-RCO IQ2_S

A third-party quant, pruned to 112 experts with our tools, meets both Stage 2 speed and quality targets: 118.56 tok/s and EN PPL 8.041, fully resident in VRAM. It is the only model tested that passes both.

**Source.** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ2_S build.
- 2.75 bpw, built as non-uniform mixed precision (GSQ quantization plus RCO type allocation).
- Experts use IQ1_S to IQ3_S, chosen per tensor. Dense tensors use IQ4_XS to Q6_K.
- The file is 13,386,391,840 B. Its SHA-256 matched the Hub after a download that resumed many times.

**N-gram table.** The model expects its n-gram table as split file 2 of 2. Our local `qwen4_ple_iq4_nl.gguf` has the same tensor (`per_layer_token_embd.weight`, 128 × 160,003,584), at IQ4_NL instead of Q8_0. It loads through `--ple`, so the 21.8 GB table was not downloaded.

**Footprint.** Per-tensor sizes were computed from the published type allocation and the local tensor shapes. They match the model card to within 0.01 GB.

| Build | GPU part, 256 experts | GPU part + MTP, K108 | GPU part + MTP, K112 |
| --- | --- | --- | --- |
| IQ2_S | 11.87 GB | 6.53 GB | 6.69 GB |
| Q2_K_XL | 12.95 GB | 7.03 GB | 7.20 GB |
| IQ3_XXS | 14.02 GB | 7.51 GB | 7.70 GB |

**Unpruned with CPU expert offload.** The unpruned model loads with `--n-cpu-moe auto` but decodes at only 21.0 tok/s. About 5.25 GiB of experts stay in host memory, with only 0.76 GiB of RAM headroom, so they page from disk. This is not practical on 16 GB of RAM.

**Pruned.** `prune_gguf.py` copied the kept expert slabs byte for byte, with no requantization, using the same English expert statistics (`expert_stats_v3_k120.json`) as the v3 models.

| Model | File (B) | Decode (tok/s) | Prefill (tok/s) | MTP accept | Peak VRAM (MiB) | EN KLD | EN top-1 | EN PPL | Code PPL | Copy | Eval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K108-v3 (baseline) | 6,762,819,840 | 108.67–109.04 | 454.5–462.3 | 61–63% | 7213–7331 | 0.9723 | 60.1% | 8.039 | 1.390 | 11/12 | 34/40 |
| GSQ-IQ2S-K108 | 7,247,945,920 | 120.17 | 532.7 | 70.7% | 7231 | 1.0734 | 57.8% | 8.618 | 1.405 | 11/12 | 34/40 |
| GSQ-IQ2S-K112 | 7,413,850,880 | 118.56 | 516.7 | 68.8% | 7379 | 0.9945 | 58.8% | **8.041** | 1.395 | 12/12 | 37/40 |
| GSQ-IQ2S-K116 | 7,579,755,840 | 113.39 | 489.1 | 73.4% | 7563 | 0.9611 | 59.8% | 7.756 | 1.375 | 12/12 | 34/40 |
| GSQ-IQ2S-K120 | 7,745,660,832 | 111.29 | 487.7 | 70.8% | 7676 | **0.9044** | **60.7%** | **7.410** | 1.377 | 12/12 | 36/40 |

The baseline row shows the range across the paired runs; each GSQ model was measured back to back with its own K108-v3 baseline.

In the K116/K120 run, baseline rounds spread from 100.3 to 111.7 tok/s, probably from laptop thermal throttling. K116 and K120 still beat their paired baselines (109.29 and 106.62 tok/s) but miss 115 tok/s.

Choosing a build:

- **K112** is the only build that passes both gates. Pick it for speed.
- **K120** has the best quality of any model that fits the card. Its EN PPL of 7.410 is lower than K112-v3's 7.588, and K112-v3 does not fit the size budget. Pick it for quality, at about 111 tok/s.
- Each step of 4 experts costs roughly 2–5 tok/s and gains 0.3–0.6 EN PPL.

Notes:

- **File size.** The GSQ files are 0.49–0.65 GB larger than K108-v3, mostly because of the 1.02 GB BF16 token embedding. That embedding stays in host RAM, so VRAM use matches the K112-v3 class. The model passes the size gate if it is read as "fits in VRAM", but not if it is read as "file no larger than 6.76 GB".
- **Filename.** The pruned files keep `split.count = 2`, so they must keep the `-00001-of-00002` filename suffix. Without it, the loader treats the `--ple` file as backbone shard 2 and stops with `missing key split.no`.
- **Why it beats AIF20.** It runs faster than the AIF20 hybrids at better quality. Mixed per-tensor bit allocation (IQ1–IQ3 experts, plus extra bits on `ffn_down`) does better than one fixed 2.25 bpw format.

## Issues found and fixed

| Area | Symptom | Cause | Fix |
| --- | --- | --- | --- |
| Build | MSVC C2065: `AIF20_LUT_INIT` undeclared | `ggml-common.h` is included twice (declaration and implementation passes), and the macro existed only in the first | Guarded `#ifndef` definitions placed in both locations |
| Build | `build_target.ps1` bound a target name to `-Jobs` | Positional parameter binding | Made `-Targets` the first positional parameter |
| Tests | test-backend-ops exited with code 53 and no output | CUDA runtime DLLs not on `PATH` | Scripts now prepend the CUDA `bin` directory |
| imatrix | "missing Qwen4 N-gram table" | The model needs its per-layer-embedding (PLE) file | Pass `--ple qwen4_ple_iq4_nl.gguf` |
| Quantize | "aif25_v3 unsupported for integer quantization" | No dequantizer for the fork's AIF25_V3 source | Added the 16-row slab-dequant path to `llama-quant.cpp` |
| Quantizer quality | Relative RMSE 0.42 | x²-based importance weights | Uniform weights without an imatrix (0.345); imatrix weights when one is given |
| ptxas report | The AIF20 filter matched nothing | Mangled names spell the type as `ggml_type157` | Save raw output and filter on `ggml_type157E` |
| Scripts | The sweep stopped at the first quantize | PowerShell 5.1 turns native stderr into a terminating error under `ErrorActionPreference Stop` | Set `Continue` around native calls |
| Scripts | The sweep summary grew the log to 15.4 GB | The script was passed to `python -` as an argument instead of on stdin, so Python sat in an interactive REPL, looping on console errors | Write the summary to a `.py` file and run that; the log was trimmed |
| Scripts | The quality gate saw one config instead of two | `powershell -File` does not pass array arguments | Call the script in-process with `-Configs @(...)` |
| Download | The IQ2_S download from Hugging Face dropped many times | The server closes long TLS connections | Retry loop with `curl -C -` resume, then SHA-256 check against `X-Linked-ETag` |
| Model load | Pruned GSQ models stopped with `missing key split.no` | The models still declare `split.count = 2`, and their filenames had no split suffix | Keep the `-00001-of-00002` suffix so that the missing shard 2 is skipped and `--ple` supplies the table |

## Conclusions and next steps

Stage 2 fails because AIF20 lacks precision, not because of the kernels. At 2.25 bpw each converted layer costs 0.15–0.53 EN PPL. That is too much to convert the 24 or more layers the speed gate needs.

What carries forward:

- **Patches 01 and 02** are production-ready. They keep the model fully resident on 8 GB and add 5–7% decode speed.
- **Patch 03** is a working, spill-free 2.25 bpw format and toolchain: quantizer, CPU and CUDA decode, fp16 prefill, layer-selective conversion, and AIF25_V3 as a quantize source.
- **K112-AIF20h** can directly replace K108-v3. It has the same size and speed, with lower perplexity (7.907 against 8.039).
- **K116-AIF20h** decodes about 5% faster than K108-v3, at PPL 8.416.

- **GSQ-IQ2S-K112** (third-party GSQ-RCO quant, pruned with our tools) is the best model tested for speed. It runs at 118.56 tok/s with EN PPL 8.041 and 37/40 eval, fully resident in VRAM. Its 1.02 GB BF16 embedding sits in host RAM.
- **GSQ-IQ2S-K120** is the best model tested for quality: EN PPL 7.410 and EN KLD 0.904, at 111.29 tok/s and 7676 MiB peak VRAM.
- `run_gsq_k112.ps1 -K K108|K112|K116|K120` starts any of the GSQ builds with the gate settings.

Options for passing both gates with our own format:

1. **Raise AIF20 precision where it hurts.** Use 8-level (3-bit) codes for `ffn_down` only, or keep AIF20 on gate/up and AIF25_V3 on down. Then rerun the sweep per tensor type instead of per layer.
2. **Close the prefill gap with an AIF20 MMQ kernel.** Prefill is 305 tok/s against 497. This does not change the decode gate, but it removes the main regression.
3. **Change the gate instead of the format.** With, for example, ≥113 tok/s and PPL < 8.08, the remaining work would be finding one point between K112 and K116, such as K114 with about 18 layers.
4. **Profile with Nsight Compute once it runs on this machine.** The ncu roofline gate is still open.

## Result files

- `stage0_results.txt`, `stage1_results.txt`: Stage 0 and 1 gates and the Top-K A/B
- `stage2_results.txt`, `stage2_quality.txt`: Stage 2 speed and quality gates
- `stage2_sweep.txt`: per-layer-group sensitivity sweep
- `stage2_report.txt`: Stage 2 log and final verdict
- `logs\ptxas_stage1.txt`, `logs\ptxas_stage2_mmvq.txt`, `logs\ptxas_stage2_convert.txt`: register and spill reports
- `logs\gsq_K108_speed_results.txt` to `logs\gsq_K120_speed_results.txt`: speed gate results for the pruned GSQ models
- `run_gsq_k112.ps1`: launcher for the GSQ builds (`-K K108|K112|K116|K120`)
