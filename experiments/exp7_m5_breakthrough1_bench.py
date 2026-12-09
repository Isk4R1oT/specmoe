#!/usr/bin/env python3
"""Live Apple M5 (24GB) Paired Benchmark: Breakthrough #1 (Inline Quad-Coalesced Metal MoE Kernel).

Compares `metal_per_slot` (v0.3.1) vs `metal` (v0.4.0 Inline Quad-Coalesced w13 + 4-row w2_reduce)
on the EXACT same in-memory `Qwen3.6-35B-A3B` (`MixMoE 2.50 b/w` + `DFlash2-4bit` + `FR-Prompt 49K`)
instance so hardware state, weights, and acceptance are 100% paired.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download

sys.path.insert(0, "/Users/igor/Projects/mixmoe/src")
sys.path.insert(0, "/Users/igor/Projects/specmoe")
sys.path.insert(0, "/Users/igor/Projects/specmoe/src")

from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.mlx_mix_moe import (  # noqa: E402
    MixSwitchGLU,
    _discover_moe_blocks,
    calibrate_mlx_moe_online,
    load_mlx_moe_as_mixmoe,
)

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


def _set_dispatch_mode(model: Any, mode: str) -> int:
    cnt = 0
    for _, mlp in _discover_moe_blocks(model):
        if isinstance(mlp.switch_mlp, MixSwitchGLU):
            mlp.switch_mlp.dispatch_mode = mode
            cnt += 1
    return cnt


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    # Calibrate router mass using lightweight 2-bit load (~10.7 GiB -> zero swap risk on 24GB Mac)
    cal_m, tok = load_qwen36_fused(MODEL_DIR, moe_bits=2, moe_gs=64)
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
    df = DFlash2Drafter.from_pretrained(dflash_dir, model, fr_vocab_size=49152)

    p_open = _fmt(tok, OPEN_PROMPT)
    p_edit = _fmt(tok, CODING_EDIT_USER)

    # Warmup both dispatch modes so all Metal shader variants are pre-compiled before timing
    for w_mode in ("metal_per_slot", "metal"):
        _set_dispatch_mode(model, w_mode)
        for dk in (7, 11, 15):
            _ = speculative_generate_moe(
                model, tok, p_open, max_tokens=20, draft_k=dk, config=tracker.config, tracker=tracker, dflash2_drafter=df
            )

    cases = [
        ("open_1tok_baseline", p_open, "metal", 0, False, None),
        ("open_k7_per_slot_v031", p_open, "metal_per_slot", 7, True, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7))),
        ("open_k7_coalesced_v040", p_open, "metal", 7, True, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7))),
        ("open_k11_per_slot_v031", p_open, "metal_per_slot", 11, True, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7, 11))),
        ("open_k11_coalesced_v040", p_open, "metal", 11, True, StaircaseConfidenceGate(min_k=4, survival_threshold=0.22, buckets=(4, 7, 11))),
        ("edit_1tok_baseline", p_edit, "metal", 0, False, None),
        ("edit_k11_per_slot_v031", p_edit, "metal_per_slot", 11, True, StaircaseConfidenceGate(min_k=5, survival_threshold=0.18, buckets=(5, 8, 11))),
        ("edit_k11_coalesced_v040", p_edit, "metal", 11, True, StaircaseConfidenceGate(min_k=5, survival_threshold=0.18, buckets=(5, 8, 11))),
        ("edit_k15_per_slot_v031", p_edit, "metal_per_slot", 15, True, StaircaseConfidenceGate(min_k=7, survival_threshold=0.18, buckets=(7, 11, 15))),
        ("edit_k15_coalesced_v040", p_edit, "metal", 15, True, StaircaseConfidenceGate(min_k=7, survival_threshold=0.18, buckets=(7, 11, 15))),
    ]

    results: dict[str, Any] = {
        "mixmoe_avg_bits": mix_rep.effective_avg_bits,
        "moe_weight_gib": mix_rep.moe_weight_gib,
        "runs": {},
    }
    baselines: dict[str, str] = {}

    for name, pr, d_mode, dk, use_df, gate_obj in cases:
        _set_dispatch_mode(model, d_mode)
        mx.clear_cache()
        txt, st = speculative_generate_moe(
            model,
            tok,
            pr,
            max_tokens=200,
            draft_k=dk,
            config=SpecMoEConfig(mode="lossless"),
            tracker=tracker,
            dflash2_drafter=(df if use_df else None),
            confidence_gate=gate_obj,
        )
        grp = "open" if name.startswith("open_") else "edit"
        if dk == 0:
            baselines[grp] = txt
        exact = txt == baselines.get(grp, "")
        results["runs"][name] = {
            **asdict(st),
            "dispatch_mode": d_mode,
            "draft_k": dk,
            "exact_match": exact,
            "snippet": txt[:160],
        }
        print(
            f"[{name:28s}] {st.tok_s:6.2f} tok/s | acc={st.mean_accepted_per_step:5.2f} | steps={st.verify_steps:2d} "
            f"| exact={str(exact):5s} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_p = Path("/Users/igor/Projects/specmoe/results/exp3_breakthroughs/breakthrough1_m5.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
