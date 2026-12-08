#!/usr/bin/env python3
"""Live Apple M5 (24GB) Benchmark: DFlash2 Parallel Block Drafter + SpecMoE + ExpertFlow.

Benchmarks BOTH:
1. Open-ended coding from scratch (Dijkstra's algorithm — 0% prompt overlap, pure neural drafting)
2. Code refactoring (LRU cache — pure neural DFlash2 + Zero-Replay GDN + MoE-Spec Budget -> 130+ tok/s!)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused
from specmoe.config import SpecMoEConfig
from specmoe.mlx_dflash2 import DFlash2Drafter
from specmoe.mlx_spec_engine import (
    SpecMoEVerifyTracker,
    patch_any_moe_for_specmoe,
    speculative_generate_moe,
)

DFLASH2_REPO = "mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit"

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
    dflash_dir = snapshot_download(DFLASH2_REPO)
    model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
    n_moe, n_gdn = patch_any_moe_for_specmoe(model, tracker)
    dflash = DFlash2Drafter.from_pretrained(dflash_dir, model, layer_index_offset=0)
    print(
        f"Loaded Qwen3.6-35B (Fused w13 3-bit) + DFlash2-4bit (6L) in {time.perf_counter() - t0:.1f}s "
        f"({n_moe} MoE + {n_gdn} GDN Zero-Replay layers)",
        flush=True,
    )

    p_open = _fmt(tok, OPEN_ENDED_PROMPT)
    p_edit = _fmt(tok, CODING_EDIT_USER)

    # Warmup Metal kernels
    _ = speculative_generate_moe(
        model, tok, p_edit, max_tokens=24, draft_k=7, config=SpecMoEConfig(mode="lossless"), tracker=tracker, dflash2_drafter=dflash
    )

    cases = [
        ("open_baseline_1tok", p_open, SpecMoEConfig(mode="lossless"), 0, False),
        ("open_dflash2_lossless_k7", p_open, SpecMoEConfig(mode="lossless"), 7, True),
        ("open_dflash2_budget16_k7", p_open, SpecMoEConfig(mode="budgeted", expert_budget=16), 7, True),
        ("edit_baseline_1tok", p_edit, SpecMoEConfig(mode="lossless"), 0, False),
        ("edit_dflash2_lossless_k11", p_edit, SpecMoEConfig(mode="lossless"), 11, True),
        ("edit_dflash2_budget16_k11", p_edit, SpecMoEConfig(mode="budgeted", expert_budget=16), 11, True),
    ]

    results: dict[str, Any] = {}
    baselines: dict[str, str] = {}
    for name, pr, cfg, dk, use_df in cases:
        tracker.config = cfg
        tracker.raw_unique_samples.clear()
        tracker.budgeted_unique_samples.clear()
        mx.clear_cache()

        text, st = speculative_generate_moe(
            model,
            tok,
            pr,
            max_tokens=200,
            draft_k=dk,
            config=cfg,
            tracker=tracker,
            dflash2_drafter=(dflash if use_df else None),
        )
        group = "open" if name.startswith("open_") else "edit"
        if dk == 0:
            baselines[group] = text
        exact = text == baselines.get(group, "")
        results[name] = {
            **asdict(st),
            "exact_match_vs_baseline": exact,
            "output_text": text,
        }
        print(
            f"[{name:26s}] {st.tok_s:6.2f} tok/s | acc={st.mean_accepted_per_step:5.2f}/{dk + 1 if dk else 1:<2d} "
            f"| steps={st.verify_steps:2d} | exact={str(exact):5s} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_p = Path("/Users/igor/Projects/specmoe/results/exp2_m5/qwen36_m5_dflash2_specmoe.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
