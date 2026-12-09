#!/usr/bin/env python3
"""Live Apple M5 (24GB) Benchmark: SpecMoE v2.0 (FR-Prompt 49K + Staircase Confidence Gate + Pre-w13 Skip).

Runs on top of `MixMoE 2.50 b/w` (`12.6 GiB`, zero swap) + `DFlash2-4bit` across BOTH:
1. Open-ended coding from scratch (Dijkstra — 0% prompt overlap)
2. Python LRU Cache refactoring
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download

sys.path.insert(0, "/Users/igor/Projects/mixmoe/src")

from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.mlx_mix_moe import calibrate_mlx_moe_online, load_mlx_moe_as_mixmoe  # noqa: E402

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused  # noqa: E402
from specmoe.config import SpecMoEConfig  # noqa: E402
from specmoe.fr_vocab_and_gate import StaircaseConfidenceGate  # noqa: E402
from specmoe.mlx_dflash2 import DFlash2Drafter  # noqa: E402
from specmoe.mlx_spec_engine import (  # noqa: E402
    SpecMoEVerifyTracker,
    patch_any_moe_for_specmoe,
    speculative_generate_moe,
)

DFLASH2_REPO = "mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit"
OPEN_PROMPT = (
    "Write a clean, well-documented Python implementation of Dijkstra's shortest path algorithm "
    "using heapq, including a brief example with a weighted graph."
)


def _fmt(tok: Any, text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    # Online calibration for MixMoE 2.50 b/w (fits comfortably in 12.6 GiB without swap)
    cal_m, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    cal_tracker = calibrate_mlx_moe_online(cal_m, tok, [OPEN_PROMPT, CODING_EDIT_USER], max_tokens_per_text=256)
    del cal_m
    mx.clear_cache()

    model, tok, mix_rep = load_mlx_moe_as_mixmoe(
        MODEL_DIR,
        MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        importance_provider=cal_tracker,
        dispatch_mode="metal",
    )
    tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
    patch_any_moe_for_specmoe(model, tracker)

    dflash_dir = snapshot_download(DFLASH2_REPO)
    df = DFlash2Drafter.from_pretrained(dflash_dir, model, fr_vocab_size=0)

    # 1. Direct DFlash2 block-proposal microbenchmark: Full 248K vs FR-Prompt 49K
    dummy_h = mx.zeros((1, 2, 8 * 2048), dtype=mx.bfloat16)
    df.set_fr_vocab_size(0)
    df.reset_cache()
    _ = df.propose(100, dummy_h, block_size=8)
    t0 = time.perf_counter()
    for _ in range(12):
        _ = df.propose(100, dummy_h, block_size=8)
    ms_full = round((time.perf_counter() - t0) / 12 * 1000.0, 2)

    df.set_fr_vocab_size(49152)
    df.reset_cache()
    _ = df.propose(100, dummy_h, block_size=8)
    t0 = time.perf_counter()
    for _ in range(12):
        _ = df.propose(100, dummy_h, block_size=8)
    ms_fr = round((time.perf_counter() - t0) / 12 * 1000.0, 2)
    print(f"[DFlash2 propose bs=8] Full 248K={ms_full:.2f}ms -> FR-Prompt 49K={ms_fr:.2f}ms ({ms_full/ms_fr:.2f}x faster!)", flush=True)

    p_open = _fmt(tok, OPEN_PROMPT)
    p_edit = _fmt(tok, CODING_EDIT_USER)

    # Warmup
    _ = speculative_generate_moe(
        model, tok, p_open, max_tokens=20, draft_k=7, config=SpecMoEConfig(mode="lossless"), tracker=tracker, dflash2_drafter=df
    )

    cases = [
        # Open-ended Dijkstra (0% prompt overlap)
        ("open_1tok_baseline", p_open, SpecMoEConfig(mode="lossless"), 0, False, 0, None),
        ("open_v02_full248k_k7_lossless", p_open, SpecMoEConfig(mode="lossless"), 7, True, 0, None),
        ("open_v20_fr49k_k7_lossless", p_open, SpecMoEConfig(mode="lossless"), 7, True, 49152, None),
        ("open_v20_fr49k_gate_k7_lossless", p_open, SpecMoEConfig(mode="lossless"), 7, True, 49152, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7))),
        ("open_v20_fr49k_k7_budget16", p_open, SpecMoEConfig(mode="budgeted", expert_budget=16), 7, True, 49152, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7))),
        # Python LRU Refactoring
        ("edit_1tok_baseline", p_edit, SpecMoEConfig(mode="lossless"), 0, False, 0, None),
        ("edit_v02_full248k_k11_lossless", p_edit, SpecMoEConfig(mode="lossless"), 11, True, 0, None),
        ("edit_v20_fr49k_gate_k11_lossless", p_edit, SpecMoEConfig(mode="lossless"), 11, True, 49152, StaircaseConfidenceGate(min_k=5, survival_threshold=0.18, buckets=(5, 8, 11))),
        ("edit_v20_fr49k_gate_k11_budget20", p_edit, SpecMoEConfig(mode="budgeted", expert_budget=20), 11, True, 49152, StaircaseConfidenceGate(min_k=5, survival_threshold=0.18, buckets=(5, 8, 11))),
    ]

    results: dict[str, Any] = {
        "dflash2_propose_bs8_ms": {"full_248k_ms": ms_full, "fr_49k_ms": ms_fr, "speedup": round(ms_full / max(1e-6, ms_fr), 2)},
        "mixmoe_avg_bits": mix_rep.effective_avg_bits,
        "runs": {},
    }
    baselines: dict[str, str] = {}
    for name, pr, cfg, dk, use_df, fr_sz, gate_obj in cases:
        tracker.config = cfg
        if use_df:
            df.set_fr_vocab_size(fr_sz)
        mx.clear_cache()
        txt, st = speculative_generate_moe(
            model,
            tok,
            pr,
            max_tokens=200,
            draft_k=dk,
            config=cfg,
            tracker=tracker,
            dflash2_drafter=(df if use_df else None),
            confidence_gate=gate_obj,
        )
        grp = "open" if name.startswith("open_") else "edit"
        if dk == 0:
            baselines[grp] = txt
        exact = txt == baselines.get(grp, "")
        results["runs"][name] = {**asdict(st), "exact_match": exact, "snippet": txt[:160]}
        print(
            f"[{name:33s}] {st.tok_s:6.2f} tok/s | acc={st.mean_accepted_per_step:5.2f} | steps={st.verify_steps:2d} "
            f"| exact={str(exact):5s} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_p = Path("/Users/igor/Projects/specmoe/results/exp2_m5/specmoe_v2_m5_ablation.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
