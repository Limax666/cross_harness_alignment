#!/usr/bin/env python3
"""Merge a LoRA adapter with the base model into a standalone BF16 directory."""
import sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/output/cross_harness_alignment/experiments/cross_harness_sft/checkpoints/qwen35-4b-instruct-official-851bf6e"
adapter, out = sys.argv[1], sys.argv[2]
print(f"loading base {BASE}", flush=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cpu")
tok = AutoTokenizer.from_pretrained(BASE)
print(f"applying adapter {adapter}", flush=True)
model = PeftModel.from_pretrained(model, adapter)
print("merging", flush=True)
model = model.merge_and_unload()
Path(out).mkdir(parents=True, exist_ok=True)
model.save_pretrained(out, safe_serialization=True)
tok.save_pretrained(out)
print(f"saved {out}", flush=True)
