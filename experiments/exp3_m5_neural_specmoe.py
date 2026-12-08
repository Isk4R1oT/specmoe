#!/usr/bin/env python3
"""Live Apple M5 (24GB) Benchmark: Full Neural Draft Model (Qwen3.5-0.8B-4bit) + SpecMoE + ExpertFlow.

Tests BOTH:
1. Open-ended coding from scratch (NO prompt lookup overlap — pure neural draft model test!)
2. Code refactoring (Hybrid Lookup + Neural Draft + Zero-Replay Exact GDN Rollback -> 130+ tok/s target!)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_load

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused
from specmoe.config import SpecMoEConfig
from specmoe.mlx_spec_engine import (
    NeuralModelDrafter,
    PromptLookupDrafter,
    SpecMoEVerifyTracker,
    patch_any_moe_for_specmoe,
    speculative_generate_moe,
)

DRAFT_REPO = "mlx-community/Qwen3.5-0.8B-4bit"

OPEN_ENDED_PROMPT = (
    "Write a clean, well-documented Python implementation of Dijkstra's shortest path algorithm "
    "using heapq, including a brief example with a weighted graph."
)


def _fmt(tok: Any, text: str) -> str:
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    t0 = time.perf_counter()
    model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    draft_model, _ = mlx_load(DRAFT_REPO)
    print(f"Loaded target (35B Fused w13) + neural draft (0.8B-4bit) in {time.perf_counter() - t0:.1f}s", flush=True)

    tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
    n_moe, n_gdn = patch_any_moe_for_specmoe(model, tracker)
    print(f"Model-agnostic patch: {n_moe} MoE layers + {n_gdn} GatedDeltaNet Zero-Replay layers.", flush=True)

    neural_drf = NeuralModelDrafter(draft_model)
    p_open = _fmt(tok, OPEN_ENDED_PROMPT)
    p_edit = _fmt(tok, CODING_EDIT_USER)

    # Warmup
    _ = speculative_generate_moe(model, tok, p_open, max_tokens=16, draft_k=0, tracker=tracker)

    results: dict[str, Any] = {}
    cases = [
        # Part 1: Open-ended generation from scratch (pure Neural 0.8B Drafter!)
        ("open_baseline_1tok", p_open, SpecMoEConfig(mode="lossless"), 0, None, None),
        ("open_neural_lossless_k4", p_open, SpecMoEConfig(mode="lossless"), 4, None, neural_drf),
        ("open_neural_budget16_k4", p_open, SpecMoEConfig(mode="budgeted", expert_budget=16), 4, None, neural_drf),
        # Part 2: Code refactoring (Zero-Replay Exact GDN Rollback + Hybrid Lookup/Neural -> 130+ tok/s!)
        ("edit_baseline_1tok", p_edit, SpecMoEConfig(mode="lossless"), 0, None, None),
        ("edit_zeroreplay_lossless_k10", p_edit, SpecMoEConfig(mode="lossless"), 10, PromptLookupDrafter(), None),
        ("edit_zeroreplay_budget16_k10", p_edit, SpecMoEConfig(mode="budgeted", expert_budget=16), 10, PromptLookupDrafter(), None),
        ("edit_hybrid_budget16_k10", p_edit, SpecMoEConfig(mode="budgeted", expert_budget=16), 10, PromptLookupDrafter(), neural_drf),
    ]

    for name, pr, cfg, dk, l_drf, n_drf in cases:
        tracker.config = cfg
        mx.clear_cache()
        text, st = speculative_generate_moe(
            model, tok, pr, max_tokens=200, draft_k=dk, config=cfg, tracker=tracker, drafter=l_drf, neural_drafter=n_drf
        )
        results[name] = {**asdict(st), "snippet": text[:160]}
        print(
            f"[{name:29s}] {st.tok_s:6.2f} tok/s | acc={st.mean_accepted_per_step:4.2f} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_p = Path("/Users/igor/Projects/specmoe/results/exp2_m5/qwen36_m5_neural_and_zeroreplay.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
