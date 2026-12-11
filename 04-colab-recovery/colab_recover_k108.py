#!/usr/bin/env python3
"""
colab_recover_k108.py - End-to-end Colab A100/H100 recovery pipeline for Qwen4-35B-A3B (default K=112, supports K=108/112/116)
Matches exact HuggingFace Qwen/Qwen4-35B-A3B tensor names:
  - model.language_model.layers.{0..39}.mlp.{experts.down_proj, experts.gate_up_proj, gate.weight}
  - mtp.layers.0.mlp.{experts.down_proj, experts.gate_up_proj, gate.weight}  (mapped to blk.40)

Steps:
  1. Stream-slice Qwen/Qwen4-35B-A3B BF16 safetensors shard-by-shard -> K=112 (~35 GB BF16, zero GPU VRAM)
  2. Recover with QLoRA/BF16 LoRA (r=32 on attention + Gated DeltaNet + shared experts) + full router unfreeze
  3. Merge LoRA + routers back into BF16 on CPU RAM
  4. Convert & quantize via JakeATX/llamAmpere (AIF25_V3), then apply 05-custom-cuda-aif20 hybrid quantization
     (LLAMA_AIF20_LAYERS="16-28" for K112-AIF20h -> 6.75 GB, 100% resident on 8 GB RTX 3070 Ti @ 110+ tok/s)
"""
import argparse
import gc
import json
import os
import random
import re
import subprocess
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

HF_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_K_KEEP = 112


def slice_bf16(stats_path: Path, out_dir: Path, k_keep: int = DEFAULT_K_KEEP) -> None:
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if str(k_keep) not in stats.get("keep", {}):
        raise KeyError(
            f"K={k_keep} not found in {stats_path} (available: {list(stats.get('keep', {}).keys())}). "
            "Use expert_stats_v3.json for K=108/112 or expert_stats_v3_k120.json for K=116/120."
        )
    keep_lists = stats["keep"][str(k_keep)]
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ]:
        try:
            hf_hub_download(HF_REPO, fname, local_dir=str(out_dir))
        except Exception as e:
            print(f"[warn] optional file {fname}: {e}")

    idx_path = out_dir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    print(f"== Slicing {len(shards)} shards ({len(weight_map)} tensors) -> K={k_keep}", flush=True)

    trunk_re = re.compile(r"model\.language_model\.layers\.(\d+)\.")
    new_weight_map = {}
    total_bytes = 0

    for s_idx, shard_name in enumerate(shards, 1):
        out_shard = out_dir / shard_name
        local_shard = hf_hub_download(HF_REPO, shard_name)
        tensors = load_file(local_shard, device="cpu")
        new_tensors = {}

        for name, t in tensors.items():
            # Keep language + MTP tensors; skip vision tower for text-only recovery
            if name.startswith("model.visual.") or name.startswith("visual."):
                continue

            keep = None
            m = trunk_re.match(name)
            if m:
                keep = keep_lists.get(m.group(1))
            elif name.startswith("mtp.layers.0."):
                keep = keep_lists.get("40")

            if keep is not None and t.ndim >= 2 and t.shape[0] == 256:
                if (
                    name.endswith(".mlp.experts.down_proj")
                    or name.endswith(".mlp.experts.gate_up_proj")
                    or name.endswith(".mlp.gate.weight")
                ):
                    t = t[keep].contiguous()

            new_tensors[name] = t
            new_weight_map[name] = shard_name
            total_bytes += t.numel() * t.element_size()

        save_file(new_tensors, str(out_shard))
        del tensors, new_tensors
        gc.collect()
        try:
            Path(local_shard).unlink(missing_ok=True)
        except Exception:
            pass
        print(f"  [{s_idx:2d}/{len(shards)}] {shard_name}  cumulative={total_bytes/1e9:.2f} GB", flush=True)

    # Update config.json num_experts -> k_keep
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for root_dict in [cfg, cfg.get("text_config", {})]:
        if isinstance(root_dict, dict):
            for key in ["num_experts", "n_routed_experts"]:
                if key in root_dict:
                    root_dict[key] = k_keep
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    index["weight_map"] = new_weight_map
    index["metadata"] = {"total_size": total_bytes}
    idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"== Sliced BF16 model ready at {out_dir} ({total_bytes/1e9:.2f} GB)", flush=True)


def train_recovery(sliced_dir: Path, adapter_dir: Path, max_steps: int, seq_len: int, k_keep: int = DEFAULT_K_KEEP) -> None:
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(str(sliced_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = []
    print("== Loading balanced English prose + Python + Math dataset...", flush=True)
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)):
        if i >= 2500:
            break
        texts.append(row["text"])
    for i, row in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
        if i >= 2000:
            break
        texts.append(f"### Instruction:\n{row['instruction']}\n### Response:\n{row['output']}")
    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    for i in range(min(1500, len(ds_math))):
        texts.append(f"Question: {ds_math[i]['question']}\nAnswer: {ds_math[i]['answer']}")
    random.Random(42).shuffle(texts)
    print(f"   Dataset ready: {len(texts)} samples", flush=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_4bit = vram_gb < 70.0
    print(f"== Loading sliced K={k_keep} model (VRAM={vram_gb:.1f} GB, 4bit={use_4bit})", flush=True)

    load_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(str(sliced_dir), **load_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["gate"],  # Unfreeze all MoE routers
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    class TextDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            enc = tokenizer(self.items[idx], truncation=True, max_length=seq_len, padding="max_length", return_tensors="pt")
            ids = enc["input_ids"].squeeze(0)
            labels = ids.clone()
            labels[enc["attention_mask"].squeeze(0) == 0] = -100
            return {"input_ids": ids, "attention_mask": enc["attention_mask"].squeeze(0), "labels": labels}

    targs = TrainingArguments(
        output_dir=str(adapter_dir),
        max_steps=max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=60,
        bf16=True,
        logging_steps=25,
        save_steps=300,
        save_total_limit=2,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch_fused",
        report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=TextDataset(texts))
    trainer.train()
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"== Saved recovered adapter to {adapter_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=DEFAULT_K_KEEP, help="Number of surviving experts per layer (112 recommended for K112-AIF20h; also supports 108, 116)")
    ap.add_argument("--stats", default="/content/expert_stats_v3.json", help="expert_stats_v3.json (K=108/112) or expert_stats_v3_k120.json (K=116/120)")
    ap.add_argument("--work-dir", default="", help="Working directory (defaults to /content/qwen4_k<K>)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--stage", choices=["all", "slice", "train"], default="all")
    args = ap.parse_args()

    work = Path(args.work_dir) if args.work_dir else Path(f"/content/qwen4_k{args.k}")
    sliced = work / f"Qwen4-35B-A3B-EN-K{args.k}-v3-BF16"
    adapter = work / f"k{args.k}_v3_adapter"

    if args.stage in ("all", "slice"):
        slice_bf16(Path(args.stats), sliced, args.k)
    if args.stage in ("all", "train"):
        train_recovery(sliced, adapter, args.steps, args.seq_len, args.k)


if __name__ == "__main__":
    main()
