#!/usr/bin/env python3
"""
bench_aif20h_compare.py - Direct head-to-head benchmark of K112-AIF20h vs K116-AIF20h
on the exact same sm86-custom llama-server build and GPU session.

Measures:
  Part A: 3-round x 6-prompt x 256-token decode throughput (MTP d=2, temp 0.6, seed 42)
          + long-context (~1500 tok) prefill & TTFT test + Peak VRAM + GPU residency
  Part B: 20-prompt practical suite (greedy, temp 0, seed 1, max_tokens 384)
          covering code, SQL, C++, systems, math, logic, writing, RAG extraction
"""
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
PRUNE_DIR = ROOT / "02-expert-pruning"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
CUSTOM_SERVER = ROOT / "bin" / "sm86" / "llama-server.exe"
PLE_FILE = MODELS_DIR / "qwen4_ple_iq4_nl.gguf"
PORT = 8095

MODELS = [
    ("K112-AIF20h", MODELS_DIR / "Qwen4-35B-A3B-ATX-EN-Only-K112-AIF20h.gguf"),
    ("K116-AIF20h", MODELS_DIR / "Qwen4-35B-A3B-ATX-EN-Only-K116-AIF20h.gguf"),
]

SPEED_PROMPTS = [
    "Explain how GPU warp scheduling hides global memory latency in CUDA kernels, with a concrete example of occupancy vs register pressure.",
    "Write a clean Python implementation of an LRU cache using a doubly linked list and hash map, supporting O(1) get and put.",
    "Compare B-trees and LSM-trees for write-heavy database workloads. Cover write amplification, read amplification, and compaction trade-offs.",
    "Explain how speculative decoding with a multi-token prediction head accelerates autoregressive LLM inference without changing the output distribution.",
    "Write a concise C++20 thread-safe bounded MPMC ring buffer outline and explain the memory ordering needed for head and tail atomics.",
    "Summarize the main engineering trade-offs between FP8, INT4, and 2-bit non-uniform quantization for Mixture-of-Experts weights on consumer GPUs.",
]

LONG_PREFILL_BASE = (
    "Modern large language model inference on consumer GPUs is fundamentally memory-bandwidth bound during "
    "single-stream autoregressive decoding. Every generated token requires streaming the active weights from "
    "GDDR6 into on-chip registers and shared memory. Mixture-of-Experts models reduce active parameters per token, "
    "while low-bit non-uniform quantization such as 2.25 bpw AIF20 shrinks weight footprints so more experts fit "
    "entirely in 8 GB VRAM without PCIe host stalls. "
)
LONG_PREFILL_PROMPT = (
    "Read the following repeated technical background and then answer in one short paragraph: "
    "What is the primary bottleneck of single-stream autoregressive decoding and how do MoE + low-bit quantization address it?\n\n"
    + (LONG_PREFILL_BASE * 18)
)

PRACTICAL_PROMPTS = [
    ("code_bug", "Find the subtle bug in this Python snippet and show the minimal fix:\n```python\ndef append_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```"),
    ("code_sql", "Write a concise SQL query to find the top 3 departments with the highest average salary among employees hired after 2023-01-01, excluding departments with fewer than 5 employees."),
    ("code_algo", "Write a clean Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` intervals in O(n log n) time. Keep it concise."),
    ("code_async", "Explain in 4 bullet points the difference between Python `asyncio`, `threading`, and `multiprocessing` for CPU-bound vs I/O-bound workloads."),
    ("code_cpp", "Why can returning a `std::string_view` pointing to a local `std::string` cause undefined behavior in C++? Give a 5-line broken example and the safe fix."),
    ("code_git", "What is the practical difference between `git rebase` and `git merge` on a shared feature branch, and when should you avoid rebasing?"),
    ("sys_gpu", "Explain why LLM token generation (decode) is usually memory-bandwidth bound while prompt processing (prefill) is compute bound. Keep it under 120 words."),
    ("sys_cache", "In a CPU cache hierarchy (L1/L2/L3/DRAM), why does iterating over a 2D array in row-major order outperform column-major order in C?"),
    ("sys_net", "Briefly explain what TCP head-of-line blocking is and how QUIC (HTTP/3) solves it."),
    ("math_prob", "A bag has 4 red balls and 6 blue balls. You draw 2 balls without replacement. What is the exact probability both are red? Show 2 short steps."),
    ("math_pct", "A server's latency drops from 80 ms to 25 ms. What is the percentage reduction in latency, and what is the speedup factor?"),
    ("math_num", "Compute 347 * 28 - 195 step by step and verify the last digit."),
    ("logic_1", "If all blips are zarks, and some zarks are not quons, does it necessarily follow that some blips are not quons? Answer yes or no and explain in 2 sentences."),
    ("logic_2", "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed', and EVERY label is wrong. You may pick one fruit from one box. Which box do you pick from, and how do you relabel all three?"),
    ("write_email", "Write a polite, concise 4-sentence email declining a vendor meeting while keeping the door open for Q3."),
    ("write_edit", "Rewrite this sentence to be half as long and much clearer: 'Due to the fact that the server experienced an unexpected spike in incoming traffic, it was unable to process requests in a timely manner.'"),
    ("rag_extract", "Extract the exact product name, unit price, quantity, and total from this line as JSON: 'Order #99412: 7x NVMe-Gen4-2TB-Drive @ $114.50 each (tax exempt).'"),
    ("design_api", "Design a clean REST endpoint and JSON response schema for paginated cursor-based search results. Keep it brief."),
    ("debug_race", "Why is `if key not in d: d[key] = compute()` unsafe across threads even with Python's GIL? Give a 3-sentence explanation."),
    ("explain_moe", "Explain Mixture-of-Experts (MoE) routing to a software engineer in 3 short sentences using a concrete analogy."),
]


def query_gpu_mem_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return -1


def query_gpu_temp() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return -1.0


def find_cuda_bin() -> str:
    dirs = sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*"), reverse=True)
    return os.path.join(dirs[0], "bin") if dirs else ""


def http_get(path: str, timeout: int = 5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def http_post(path: str, body: dict, timeout: int = 300) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def start_server(label: str, model_path: Path):
    env = os.environ.copy()
    cuda_bin = find_cuda_bin()
    if cuda_bin:
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
    env["LLAMA_Q4S_PIPESTOP"] = "0.95"
    env["LLAMA_Q4S_PIPESTOP_NMAX"] = "2"

    log_out = OUT_DIR / f"bench_{label}.out.log"
    log_err = OUT_DIR / f"bench_{label}.err.log"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(CUSTOM_SERVER),
        "-m", str(model_path),
        "--ple", str(PLE_FILE),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
        "-ctk", "sjkvarn4",
        "-ctv", "sjkvarn4",
        "-ngl", "99",
        "--fit", "off",
        "-fitt", "300",
        "--spec-draft-n-max", "2",
        "--spec-draft-n-min-adaptive", "1",
    ]

    fout = open(log_out, "w", encoding="utf-8")
    ferr = open(log_err, "w", encoding="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, env=env)

    while True:
        if proc.poll() is not None:
            fout.close()
            ferr.close()
            tail = log_err.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            raise RuntimeError(f"Server exited early for {label}: " + " | ".join(tail))
        try:
            st, _ = http_get("/health", timeout=3)
            if st == 200:
                break
        except Exception:
            pass
        if time.time() - t0 > 300:
            proc.terminate()
            raise TimeoutError(f"Server {label} did not become ready in 300s")
        time.sleep(0.5)

    load_s = time.time() - t0
    return proc, fout, ferr, log_out, log_err, load_s


def stop_server(proc, fout, ferr):
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    fout.close()
    ferr.close()
    time.sleep(2.0)


def bench_model(label: str, model_path: Path) -> dict:
    idle_vram = query_gpu_mem_mb()
    idle_temp = query_gpu_temp()
    print(f"\n=== [{label}] size={model_path.stat().st_size:,} B | idle_vram={idle_vram} MiB | temp={idle_temp} C ===", flush=True)

    proc, fout, ferr, log_out, log_err, load_s = start_server(label, model_path)
    peak_vram = query_gpu_mem_mb()
    print(f"  loaded in {load_s:.1f}s | vram_after_load={peak_vram} MiB", flush=True)

    try:
        # Warmup
        http_post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in 5 words."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "cache_prompt": False,
        })

        # Part A1: 3 rounds x 6 prompts x 256 tokens
        rounds_data = []
        for r_idx in range(1, 4):
            r_decode = []
            r_prefill = []
            r_accept = []
            r_draft_n = 0
            r_draft_acc = 0
            r_pred_n = 0
            r_pred_ms = 0.0
            r_prompt_n = 0
            r_prompt_ms = 0.0

            for p in SPEED_PROMPTS:
                res = http_post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 256,
                    "temperature": 0.6,
                    "seed": 42,
                    "cache_prompt": False,
                })
                t = res.get("timings", {})
                pn = t.get("predicted_n", 0)
                pms = t.get("predicted_ms", 0.0)
                prn = t.get("prompt_n", 0)
                prms = t.get("prompt_ms", 0.0)
                dn = t.get("draft_n", 0)
                da = t.get("draft_n_accepted", 0)

                r_pred_n += pn
                r_pred_ms += pms
                r_prompt_n += prn
                r_prompt_ms += prms
                r_draft_n += dn
                r_draft_acc += da
                if pms > 0:
                    r_decode.append(pn / (pms / 1000.0))
                if prms > 0:
                    r_prefill.append(prn / (prms / 1000.0))
                if dn > 0:
                    r_accept.append(100.0 * da / dn)
                peak_vram = max(peak_vram, query_gpu_mem_mb())

            agg_dec = r_pred_n / (r_pred_ms / 1000.0) if r_pred_ms > 0 else 0.0
            agg_pre = r_prompt_n / (r_prompt_ms / 1000.0) if r_prompt_ms > 0 else 0.0
            agg_acc = (100.0 * r_draft_acc / r_draft_n) if r_draft_n > 0 else 0.0
            rounds_data.append({
                "round": r_idx,
                "decode_tps": round(agg_dec, 2),
                "prefill_tps": round(agg_pre, 1),
                "accept_pct": round(agg_acc, 1),
                "pred_tokens": r_pred_n,
                "prompt_tokens": r_prompt_n,
            })
            print(f"  Round {r_idx}: decode={agg_dec:.2f} tok/s | prefill={agg_pre:.1f} tok/s | accept={agg_acc:.1f}% | vram={peak_vram} MiB", flush=True)

        # Part A2: Long-prompt prefill test (~1500 tokens, 2 runs)
        long_prefills = []
        for _ in range(2):
            t_req0 = time.time()
            res = http_post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": LONG_PREFILL_PROMPT}],
                "max_tokens": 64,
                "temperature": 0.0,
                "seed": 1,
                "cache_prompt": False,
            })
            t = res.get("timings", {})
            long_prefills.append({
                "prompt_n": t.get("prompt_n", 0),
                "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
                "prefill_tps": round(t.get("prompt_per_second", 0.0), 1),
                "decode_tps": round(t.get("predicted_per_second", 0.0), 2),
                "wall_ms": round((time.time() - t_req0) * 1000.0, 1),
            })
            peak_vram = max(peak_vram, query_gpu_mem_mb())
        print(f"  Long prefill ({long_prefills[-1]['prompt_n']} tok): {long_prefills[-1]['prefill_tps']} tok/s | TTFT={long_prefills[-1]['prompt_ms']} ms", flush=True)

        # Part B: 20-prompt practical suite (greedy)
        practical = []
        prac_pred_n = 0
        prac_pred_ms = 0.0
        for idx, (pid, prompt) in enumerate(PRACTICAL_PROMPTS, 1):
            res = http_post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 384,
                "temperature": 0.0,
                "seed": 1,
                "cache_prompt": False,
            })
            msg = res["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish = res["choices"][0].get("finish_reason", "")
            t = res.get("timings", {})
            pn = t.get("predicted_n", 0)
            pms = t.get("predicted_ms", 0.0)
            prac_pred_n += pn
            prac_pred_ms += pms
            tps = pn / (pms / 1000.0) if pms > 0 else 0.0
            practical.append({
                "id": pid,
                "prompt": prompt,
                "content": content,
                "reasoning": reasoning,
                "finish_reason": finish,
                "predicted_n": pn,
                "decode_tps": round(tps, 2),
                "draft_n": t.get("draft_n", 0),
                "draft_n_accepted": t.get("draft_n_accepted", 0),
            })
        prac_tps = prac_pred_n / (prac_pred_ms / 1000.0) if prac_pred_ms > 0 else 0.0
        print(f"  20-prompt practical suite: {prac_pred_n} tok @ {prac_tps:.2f} tok/s", flush=True)

    finally:
        stop_server(proc, fout, ferr)

    err_txt = log_err.read_text(encoding="utf-8", errors="replace")
    out_txt = log_out.read_text(encoding="utf-8", errors="replace")
    full_log = err_txt + "\n" + out_txt
    resident = ("CPU_Mapped" not in full_log) and ("offloaded 41/41" in full_log or "offloaded 40/40" in full_log or "offloaded" in full_log)
    # Double check MoE CPU offload markers
    cpu_moe_lines = [l for l in full_log.splitlines() if "CPU" in l and ("exps" in l or "moe" in l.lower())]
    topk_fused = "topk_moe_cuda_masked128 active" in full_log

    return {
        "label": label,
        "file_bytes": model_path.stat().st_size,
        "load_s": round(load_s, 2),
        "idle_vram_mb": idle_vram,
        "peak_vram_mb": peak_vram,
        "idle_temp_c": idle_temp,
        "topk_fused": topk_fused,
        "resident": resident and len(cpu_moe_lines) == 0,
        "cpu_moe_lines": cpu_moe_lines[:5],
        "speed_rounds": rounds_data,
        "median_decode_tps": round(statistics.median(r["decode_tps"] for r in rounds_data), 2),
        "median_prefill_tps": round(statistics.median(r["prefill_tps"] for r in rounds_data), 1),
        "median_accept_pct": round(statistics.median(r["accept_pct"] for r in rounds_data), 1),
        "long_prefill": long_prefills,
        "practical_agg_decode_tps": round(prac_tps, 2),
        "practical_total_tokens": prac_pred_n,
        "practical": practical,
    }


def main():
    t_all = time.time()
    results = {}
    for label, path in MODELS:
        if not path.exists():
            raise FileNotFoundError(f"Missing model: {path}")
        results[label] = bench_model(label, path)

    out_json = OUT_DIR / "bench_aif20h_compare.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write side-by-side practical responses markdown for inspection
    md_lines = ["# K112-AIF20h vs K116-AIF20h — 20-Prompt Side-by-Side Outputs\n"]
    p112 = {x["id"]: x for x in results["K112-AIF20h"]["practical"]}
    p116 = {x["id"]: x for x in results["K116-AIF20h"]["practical"]}
    for pid, prompt in PRACTICAL_PROMPTS:
        a, b = p112[pid], p116[pid]
        md_lines.append(f"## `{pid}`\n**Prompt:** {prompt}\n")
        md_lines.append(f"### K112-AIF20h ({a['predicted_n']} tok · {a['decode_tps']} tok/s · finish={a['finish_reason']})\n{a['content']}\n")
        md_lines.append(f"### K116-AIF20h ({b['predicted_n']} tok · {b['decode_tps']} tok/s · finish={b['finish_reason']})\n{b['content']}\n")
        md_lines.append("---\n")
    out_md = OUT_DIR / "bench_aif20h_20prompts.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nDONE in {(time.time() - t_all)/60:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
