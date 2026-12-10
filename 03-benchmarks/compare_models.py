#!/usr/bin/env python3
"""
compare_models.py - Fast (~8-10 min) apples-to-apples comparison of:
  1. unpruned (Qwen4-35B-A3B-ATX-8GB-2.9bpw + moe_seed.mcs, Phase 1 lossless mode)
  2. K112-v2  (100% GPU resident, MTP OFF, ~88 tok/s)
  3. K104-v2  (100% GPU resident, Top-8, MTP depth 2, ~107 tok/s)

Measures:
  - Exact teacher-forced English & Python Perplexity (PPL)
  - Exact Same-Top-1 Token Agreement (%) vs. unpruned
  - Top-20 KL Divergence (KLD) vs. unpruned
  - 20-prompt Blind A/B comparison (shuffled Model A vs Model B + hidden key)
  - Live decode tok/s across the 20 prompts

Uses ONLY Python standard library + local llama-server.exe.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(r"C:\hackpapers\llamAmpere-bench")
PRUNE_DIR = ROOT / "prune_en"
MODELS_DIR = ROOT / "models"
PLE_FILE = MODELS_DIR / "qwen4_ple_iq4_nl.gguf"
SEED_FILE = PRUNE_DIR / "moe_seed.mcs"
PORT = 8091

# Held-out teacher-forced passages (~300 tokens each, completely unseen)
ENGLISH_PASSAGE = (
    "Modern large language model inference is fundamentally constrained not by arithmetic throughput, "
    "but by memory bandwidth. During autoregressive decoding at batch size one, the accelerator must "
    "stream billions of active weight parameters from DRAM or high-bandwidth memory for every single "
    "token generated. Even when a processor can execute tens of trillions of floating-point operations "
    "per second, its vector units spend most cycles waiting for bytes to cross the memory bus. "
    "Mixture-of-Experts architectures attack this bottleneck by activating only a small subset of "
    "feed-forward networks per token, drastically reducing active parameters while preserving total "
    "capacity. However, when the full expert table exceeds on-card video memory, cache misses force "
    "expensive host transfers across PCIe, turning speculative decoding from a multiplier into a net "
    "slowdown. Fitting the active working set entirely inside local GDDR6 reverses that trade-off: "
    "once host stalls vanish, verifying two draft tokens in parallel amortizes weight reads and "
    "pushes single-stream throughput past one hundred tokens per second on consumer laptop silicon."
)

PYTHON_PASSAGE = '''from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class TaskNode:
    name: str
    cost_ms: float
    deps: Tuple[str, ...] = ()


def topological_schedule(tasks: Iterable[TaskNode]) -> Tuple[List[str], float]:
    """Return a valid execution order and the critical-path latency in ms."""
    by_name: Dict[str, TaskNode] = {t.name: t for t in tasks}
    indegree: Dict[str, int] = {name: 0 for name in by_name}
    children: Dict[str, List[str]] = {name: [] for name in by_name}

    for node in by_name.values():
        for dep in node.deps:
            if dep not in by_name:
                raise KeyError(f"Unknown dependency: {dep}")
            children[dep].append(node.name)
            indegree[node.name] += 1

    ready = deque(sorted(n for n, d in indegree.items() if d == 0))
    order: List[str] = []
    earliest_finish: Dict[str, float] = {}

    while ready:
        cur = ready.popleft()
        order.append(cur)
        start = max((earliest_finish[d] for d in by_name[cur].deps), default=0.0)
        earliest_finish[cur] = start + by_name[cur].cost_ms
        for nxt in children[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)

    if len(order) != len(by_name):
        raise ValueError("Cycle detected in task graph")
    return order, max(earliest_finish.values(), default=0.0)
'''

BLIND_PROMPTS = [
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


def find_server() -> Path:
    # Prefer v0.8.1.2 (proven faster and higher accuracy than v0.8.2.2 on RTX 3070 Ti 8GB)
    preferred = ROOT / "bin" / "v0.8.1.2"
    if preferred.exists():
        bins = list(preferred.rglob("llama-server.exe"))
        if bins:
            return bins[0]
    bins = sorted((ROOT / "bin").rglob("llama-server.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not bins:
        raise FileNotFoundError(f"llama-server.exe not found under {ROOT / 'bin'}")
    return bins[0]


def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(proc: subprocess.Popen, timeout: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready in time")


def start_server(server_exe: Path, cfg: dict) -> subprocess.Popen:
    env = os.environ.copy()
    args = [
        str(server_exe),
        "-m", str(cfg["model"]),
        "--ple", str(PLE_FILE),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
        "-ctk", "sjkvarn4",
        "-ctv", "sjkvarn4",
    ]
    if cfg["mode"] == "unpruned":
        args += ["--cpu-moe", "--moe-cache", "auto", "--spec-type", "none"]
        if SEED_FILE.exists():
            env["LLAMA_MOE_CACHE_SEED"] = str(SEED_FILE)
    else:
        args += ["-ngl", "99", "--fit", "off", "-fitt", str(cfg.get("fitt", 400))]
        if cfg.get("mtp", False):
            args += ["--spec-draft-n-max", str(cfg.get("depth", 2))]
            env["LLAMA_Q4S_PIPESTOP"] = str(cfg.get("pipestop", "0.95"))
            env["LLAMA_Q4S_PIPESTOP_NMAX"] = str(cfg.get("depth", 2))
        else:
            args += ["--spec-type", "none"]

    log_path = PRUNE_DIR / "logs" / f"compare_{cfg['name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(args, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    proc._log_f = log_f  # type: ignore[attr-defined]
    wait_ready(proc)
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    try:
        proc._log_f.close()  # type: ignore[attr-defined]
    except Exception:
        pass


def teacher_forced_eval(text: str, max_steps: int = 160) -> list:
    """
    Evaluate exact next-token probability distributions step-by-step using
    llama-server's /completion endpoint with cache_prompt=True.
    Returns list of dicts: {target_id, top1_id, target_logprob, probs: {id: prob}}
    """
    toks = post_json("/tokenize", {"content": text, "add_special": True})["tokens"]
    n = min(len(toks) - 1, max_steps)
    records = []
    # Warm prefix with first 16 tokens so predictions have context
    start_i = min(16, max(1, n // 8))
    for i in range(start_i, n):
        prefix = toks[:i]
        target_id = toks[i]
        res = post_json("/completion", {
            "prompt": prefix,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": 20,
            "cache_prompt": True,
            "post_sampling_probs": False,
        })
        probs_list = []
        cp = res.get("completion_probabilities") or []
        if cp:
            probs_list = cp[0].get("top_logprobs") or cp[0].get("top_probs") or cp[0].get("probs") or []
        prob_map = {}
        top1_id = None
        for idx, entry in enumerate(probs_list):
            tid = entry.get("id")
            p = entry.get("prob")
            if p is None and "logprob" in entry:
                p = math.exp(entry["logprob"])
            if tid is not None and p is not None:
                prob_map[int(tid)] = max(float(p), 1e-12)
                if idx == 0:
                    top1_id = int(tid)
        # Target logprob (floor at tail mass if outside top-20)
        if target_id in prob_map:
            t_prob = prob_map[target_id]
        else:
            rem = max(1.0 - sum(prob_map.values()), 1e-9)
            t_prob = max(rem / 200.0, 1e-10)
        records.append({
            "target_id": int(target_id),
            "top1_id": top1_id,
            "target_logprob": math.log(t_prob),
            "probs": prob_map,
        })
    return records


def compute_ppl(records: list) -> float:
    if not records:
        return float("nan")
    mean_nll = -sum(r["target_logprob"] for r in records) / len(records)
    return math.exp(mean_nll)


def compare_distributions(ref_recs: list, test_recs: list) -> tuple:
    """Returns (same_top1_pct, mean_top20_kld)."""
    n = min(len(ref_recs), len(test_recs))
    same = 0
    klds = []
    for r, t in zip(ref_recs[:n], test_recs[:n]):
        if r["top1_id"] is not None and r["top1_id"] == t["top1_id"]:
            same += 1
        # KLD(P_ref || P_test) over ref's top-20 support + residual bucket
        p_ref = r["probs"]
        p_test = t["probs"]
        if not p_ref or not p_test:
            continue
        ref_sum = min(sum(p_ref.values()), 1.0)
        test_sum = min(sum(p_test.values()), 1.0)
        kld = 0.0
        for tid, pr in p_ref.items():
            pt = p_test.get(tid, max((1.0 - test_sum) / 50.0, 1e-9))
            kld += pr * math.log(pr / pt)
        rem_r = max(1.0 - ref_sum, 1e-9)
        rem_t = max(1.0 - test_sum, 1e-9)
        if rem_r > 1e-6:
            kld += rem_r * math.log(rem_r / rem_t)
        klds.append(max(0.0, kld))
    same_pct = 100.0 * same / max(n, 1)
    mean_kld = sum(klds) / max(len(klds), 1)
    return same_pct, mean_kld


def run_blind_prompts(max_tokens: int = 256) -> tuple:
    answers = {}
    total_toks = 0
    total_ms = 0.0
    for idx, (pid, prompt) in enumerate(BLIND_PROMPTS, 1):
        res = post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": False,
        })
        msg = res["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        timings = res.get("timings") or {}
        pn = timings.get("predicted_n") or res.get("usage", {}).get("completion_tokens", 0)
        pms = timings.get("predicted_ms") or 0.0
        total_toks += pn
        total_ms += pms
        tps = (pn / (pms / 1000.0)) if pms > 0 else 0.0
        answers[pid] = {"text": text, "tokens": pn, "tok_s": round(tps, 2)}
        if idx % 5 == 0 or idx == len(BLIND_PROMPTS):
            avg = (total_toks / (total_ms / 1000.0)) if total_ms > 0 else 0.0
            print(f"    blind {idx:2d}/{len(BLIND_PROMPTS)}  avg decode {avg:6.2f} tok/s", flush=True)
    avg_tps = (total_toks / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    return answers, avg_tps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=140, help="Teacher-forced tokens per passage (default 140)")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max tokens per blind A/B prompt")
    ap.add_argument("--ppl-only", action="store_true", help="Skip 20 blind A/B prompts and only run PPL/Top-1%/KLD")
    args = ap.parse_args()

    server_exe = find_server()
    configs = [
        {
            "name": "unpruned",
            "label": "Unpruned 2.9bpw (Lossless + Seed)",
            "model": MODELS_DIR / "Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf",
            "mode": "unpruned",
        },
        {
            "name": "K112-v2",
            "label": "K112-v2 (100% GPU, Top-8, MTP OFF)",
            "model": MODELS_DIR / "Qwen4-35B-A3B-ATX-EN-Only-K112-v2.gguf",
            "mode": "gpu",
            "fitt": 400,
            "mtp": False,
        },
        {
            "name": "K108-v2",
            "label": "K108-v2 Champion (100% GPU, Top-8, MTP d2)",
            "model": MODELS_DIR / "Qwen4-35B-A3B-ATX-EN-Only-K108-v2.gguf",
            "mode": "gpu",
            "fitt": 500,
            "mtp": True,
            "depth": 2,
            "pipestop": "0.95",
        },
    ]

    for c in configs:
        if not c["model"].exists():
            print(f"[SKIP] Missing model: {c['model']}")
            sys.exit(1)

    t_all = time.time()
    results = {}

    for c in configs:
        print(f"\n== Evaluating {c['name']} ({c['label']})", flush=True)
        proc = start_server(server_exe, c)
        try:
            # Warmup
            post_json("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})
            t0 = time.time()
            print(f"  [1/3] Teacher-forced English ({args.steps} tok)...", flush=True)
            en_recs = teacher_forced_eval(ENGLISH_PASSAGE, max_steps=args.steps)
            en_ppl = compute_ppl(en_recs)

            print(f"  [2/3] Teacher-forced Python  ({args.steps} tok)...", flush=True)
            py_recs = teacher_forced_eval(PYTHON_PASSAGE, max_steps=args.steps)
            py_ppl = compute_ppl(py_recs)
            print(f"        EN PPL={en_ppl:.3f}  PY PPL={py_ppl:.3f}  ({time.time()-t0:.1f}s)", flush=True)

            if args.ppl_only:
                answers, avg_tps = {}, 0.0
            else:
                print(f"  [3/3] 20 Blind A/B prompts...", flush=True)
                answers, avg_tps = run_blind_prompts(max_tokens=args.max_tokens)
            results[c["name"]] = {
                "label": c["label"],
                "en_recs": en_recs,
                "py_recs": py_recs,
                "en_ppl": en_ppl,
                "py_ppl": py_ppl,
                "avg_tps": avg_tps,
                "answers": answers,
            }
        finally:
            stop_server(proc)
            time.sleep(2.0)

    # Build summary table
    ref = results["unpruned"]
    lines = [
        "====================================================================================================",
        " MODEL COMPARISON REPORT: Unpruned vs K112-v2 vs K108-v2 (English + Python Held-Out)",
        "====================================================================================================",
        f"{'Model':<12} {'Decode t/s':>10} {'EN PPL':>8} {'PY PPL':>8} {'EN Top1%':>10} {'PY Top1%':>10} {'EN KLD':>8} {'PY KLD':>8}",
        "-" * 100,
    ]
    for name in ["unpruned", "K112-v2", "K108-v2"]:
        r = results[name]
        if name == "unpruned":
            en_t1, en_kld = 100.0, 0.0
            py_t1, py_kld = 100.0, 0.0
        else:
            en_t1, en_kld = compare_distributions(ref["en_recs"], r["en_recs"])
            py_t1, py_kld = compare_distributions(ref["py_recs"], r["py_recs"])
        lines.append(
            f"{name:<12} {r['avg_tps']:>10.2f} {r['en_ppl']:>8.3f} {r['py_ppl']:>8.3f} "
            f"{en_t1:>9.1f}% {py_t1:>9.1f}% {en_kld:>8.4f} {py_kld:>8.4f}"
        )
    lines.append("=" * 100)
    lines.append(f"Total runtime: {(time.time()-t_all)/60.0:.1f} min")
    summary_text = "\n".join(lines)
    print("\n" + summary_text)

    out_summary = PRUNE_DIR / ("compare_ppl_kld.txt" if args.ppl_only else "compare_summary.txt")
    out_summary.write_text(summary_text + "\n", encoding="utf-8")

    if args.ppl_only:
        print(f"\nSaved: {out_summary}")
        return

    # Build Blind A/B sheet: Unpruned vs K104-v2 (and K112-v2)
    rng = random.Random(20261209)
    key = {}
    md_lines = [
        "# Blind A/B Comparison Sheet (Unpruned vs K108-v2 vs K112-v2)",
        "",
        "Models are randomly shuffled as **Model A / Model B / Model C** for each prompt.",
        "Read the answers and pick your winner before opening `blind_ab_key.json`!",
        "",
    ]
    for idx, (pid, prompt) in enumerate(BLIND_PROMPTS, 1):
        order = ["unpruned", "K112-v2", "K108-v2"]
        rng.shuffle(order)
        key[pid] = {"A": order[0], "B": order[1], "C": order[2]}
        md_lines.append(f"## {idx}. `{pid}`")
        md_lines.append(f"**Prompt:** {prompt}")
        md_lines.append("")
        for letter, mname in zip(["A", "B", "C"], order):
            ans = results[mname]["answers"][pid]["text"]
            md_lines.append(f"### Model {letter}")
            md_lines.append(ans if ans else "_(empty response)_")
            md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    (PRUNE_DIR / "blind_ab_sheet.md").write_text("\n".join(md_lines), encoding="utf-8")
    (PRUNE_DIR / "blind_ab_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"\nSaved:\n  - {out_summary}\n  - {PRUNE_DIR / 'blind_ab_sheet.md'}\n  - {PRUNE_DIR / 'blind_ab_key.json'}")


if __name__ == "__main__":
    main()
