#!/usr/bin/env python3
"""
bench_ds4_4b.py - Self-contained speed + 40-item eval for DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q8_0.gguf
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "outputs"
SERVER = ROOT / "bin" / "sm86" / "llama-server.exe"
MODEL = ROOT / "models" / "DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q8_0.gguf"
PORT = 8098

sys.path.insert(0, str(BENCH_DIR))
from bench_aif20h_compare import query_gpu_mem_mb, find_cuda_bin


def post(path: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    env = os.environ.copy()
    cuda_bin = find_cuda_bin()
    if cuda_bin:
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

    log_out = OUT_DIR / "bench_DS4-4B-Q8.out.log"
    log_err = OUT_DIR / "bench_DS4-4B-Q8.err.log"
    cmd = [
        str(SERVER),
        "-m", str(MODEL),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
        "-ngl", "99",
    ]
    fout = open(log_out, "w", encoding="utf-8")
    ferr = open(log_err, "w", encoding="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, env=env)

    try:
        while True:
            if proc.poll() is not None:
                fout.close(); ferr.close()
                tail = log_err.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                raise RuntimeError("Server exited early:\n" + "\n".join(tail))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)

        peak_vram = query_gpu_mem_mb()
        print(f"Loaded in {time.time()-t0:.1f}s | VRAM={peak_vram} MiB", flush=True)

        # 1. Speed test (3 prompts x 256 tok, temp=0.6)
        prompts = [
            "Write a Python function merge_intervals(intervals) in O(n log n) time and explain briefly.",
            "Explain why LLM decode is memory-bandwidth bound while prefill is compute bound.",
            "Compare B-trees and LSM-trees for write-heavy database workloads.",
        ]
        pn_tot = 0; pms_tot = 0.0; prn_tot = 0; prms_tot = 0.0
        for i, p in enumerate(prompts, 1):
            d = post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 256,
                "temperature": 0.6,
                "seed": 42,
                "cache_prompt": False,
            })
            t = d.get("timings", {})
            pn = t.get("predicted_n", 0); pms = t.get("predicted_ms", 0.0)
            prn = t.get("prompt_n", 0); prms = t.get("prompt_ms", 0.0)
            pn_tot += pn; pms_tot += pms; prn_tot += prn; prms_tot += prms
            peak_vram = max(peak_vram, query_gpu_mem_mb())
            print(f"  P{i}: decode={t.get('predicted_per_second', 0):.2f} tok/s | prefill={t.get('prompt_per_second', 0):.1f} tok/s | n={pn}", flush=True)
        print(f"  SPEED AGG: decode={pn_tot/(pms_tot/1000):.2f} tok/s | prefill={prn_tot/(prms_tot/1000):.1f} tok/s | peak_vram={peak_vram} MiB", flush=True)

        # 2. 40-item eval
        items = json.load(open(BENCH_DIR / "eval_en.json", encoding="utf-8"))["items"]
        out_jsonl = OUT_DIR / "eval_DS4-Qwen35-4B-Q8.jsonl"
        t_ev0 = time.time()
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for k, it in enumerate(items, 1):
                r = post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": it["prompt"]}],
                    "max_tokens": 2048,
                    "temperature": 0.0,
                    "seed": 1,
                    "cache_prompt": False,
                })
                msg = r["choices"][0]["message"]
                f.write(json.dumps({
                    "id": it["id"],
                    "kind": it["kind"],
                    "content": msg.get("content") or "",
                    "reasoning": msg.get("reasoning_content") or "",
                    "finish": r["choices"][0].get("finish_reason"),
                    "tokens": r.get("usage", {}).get("completion_tokens", 0),
                }) + "\n")
                if k % 10 == 0:
                    print(f"  40-item eval: {k}/40 ({time.time()-t_ev0:.0f}s)", flush=True)
        print(f"  40-item eval done in {time.time()-t_ev0:.0f}s", flush=True)
    finally:
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fout.close(); ferr.close()


if __name__ == "__main__":
    main()
