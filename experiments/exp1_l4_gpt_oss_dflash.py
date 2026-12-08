#!/usr/bin/env python3
"""Live 1x NVIDIA L4 (24GB) Benchmark for SpecMoE on `openai/gpt-oss-20b` + `z-lab/gpt-oss-20b-DFlash`.

Run on a 24GB NVIDIA L4 (or A100/H100) with `vllm>=0.35.0` and `specmoe` installed:
    SPECMOE_ENABLE=1 SPECMOE_MODE=budgeted SPECMOE_EXPERT_BUDGET=12 VLLM_PLUGINS=specmoe \\
        python3 experiments/exp1_l4_gpt_oss_dflash.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

PROMPTS = [
    "Write a clean, thread-safe Python O(1) LRU cache using a doubly linked list and RLock.",
    "Explain how CUDA Graphs, PagedAttention, and MoE expert budgeting interact in vLLM.",
    "Implement a lock-free ring buffer in C++20 with acquire/release memory ordering.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--draft-model", default="z-lab/gpt-oss-20b-DFlash")
    ap.add_argument("--num-spec-tokens", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="results/exp1_l4/gpt_oss_dflash.json")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    spec_cfg = (
        {
            "method": "dflash",
            "model": args.draft_model,
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if args.num_spec_tokens > 0
        else None
    )

    llm = LLM(
        model=args.model,
        speculative_config=spec_cfg,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    # Warmup CUDA Graphs
    _ = llm.generate([PROMPTS[0]], SamplingParams(temperature=0.0, max_tokens=16))

    t0 = time.perf_counter()
    outputs = llm.generate(PROMPTS, sp)
    dt = time.perf_counter() - t0
    total_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    tok_s = total_toks / max(1e-6, dt)

    result = {
        "model": args.model,
        "draft_model": args.draft_model if args.num_spec_tokens > 0 else None,
        "num_spec_tokens": args.num_spec_tokens,
        "specmoe_enable": os.environ.get("SPECMOE_ENABLE", "0"),
        "specmoe_mode": os.environ.get("SPECMOE_MODE", "lossless"),
        "specmoe_expert_budget": int(os.environ.get("SPECMOE_EXPERT_BUDGET", "16")),
        "total_tokens": total_toks,
        "elapsed_s": round(dt, 3),
        "tok_s": round(tok_s, 2),
        "sample_output": outputs[0].outputs[0].text[:300],
    }
    print(json.dumps(result, indent=2), flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
