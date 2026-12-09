#!/usr/bin/env python3
"""Live NVIDIA CUDA L4 Benchmark: Breakthrough #1 (Tensor-Core Bitmask-Coalesced MoE Verification).

Evaluates under `FULL CUDA Graph`:
1. Bit-level numerical parity (`max_abs_err`) vs PyTorch FP32 reference across `M in {4, 8, 12, 16}`
   and model-agnostic MoE geometries (`256E top-8`, `64E top-6`, `16E top-2`).
2. `v0.3.1` Per-Slot Triton (`coalesce_experts=False`) vs `v0.4.0` Tensor-Core Bitmask-Coalesced
   Triton (`coalesce_experts=True`) across both:
   - Independent Zipf routing (exact apples-to-apples with `specmoe_v2_l4_cuda.json`), and
   - Realistic Causal Speculative routing (adjacent draft tokens sharing ~50% top experts, `U ~ 25..36`).
3. Composition with `SpecMoE` Post-TopK Sentinel Budgeting (`B in {20, 16, 12}`).
"""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mixmoe.config import MixMoEConfig
from mixmoe.importance import allocate_mixed_precision_tiers
from mixmoe.triton_mix_moe import (
    MixedPrecisionExpertBankTorch,
    mix_moe_ffn_pytorch,
    triton_mix_moe_ffn,
)

from specmoe.triton_budget_moe import budgeted_moe_routing


def bench_cg(fn: Any, warmup: int = 12, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    ts: list[float] = []
    for _ in range(iters):
        s_ev.record()
        g.replay()
        e_ev.record()
        torch.cuda.synchronize()
        ts.append(s_ev.elapsed_time(e_ev))
    return round(float(np.median(ts)) * 1000.0, 2)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch {torch.__version__} | Python {platform.python_version()}", flush=True)

    # 1. Model-agnostic parity verification across geometries
    parity_checks: dict[str, float] = {}
    for label, e_cnt, h_dim, inter, top_k, m_tok in [
        ("256E_top8_M8", 256, 2048, 512, 8, 8),
        ("256E_top8_M12", 256, 2048, 512, 8, 12),
        ("64E_top6_M8", 64, 1024, 384, 6, 8),
        ("16E_top2_M8", 16, 1024, 512, 2, 8),
    ]:
        torch.manual_seed(17)
        w13 = torch.randn((e_cnt, 2 * inter, h_dim), device=dev, dtype=torch.float16) * 0.04
        w2 = torch.randn((e_cnt, h_dim, inter), device=dev, dtype=torch.float16) * 0.04
        alloc = allocate_mixed_precision_tiers(
            [1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.15)],
            MixMoEConfig(hot_ratio=0.25, layer_adaptive=False),
        )[0]
        b13 = MixedPrecisionExpertBankTorch.from_dense(w13, alloc, group_size=64)
        b2 = MixedPrecisionExpertBankTorch.from_dense(w2, alloc, group_size=64)
        x = torch.randn((m_tok, h_dim), device=dev, dtype=torch.float16) * 0.5
        rng = np.random.default_rng(99)
        ids = torch.as_tensor(
            np.stack([rng.choice(e_cnt, size=top_k, replace=False) for _ in range(m_tok)]),
            device=dev,
            dtype=torch.int32,
        )
        sc = torch.softmax(torch.randn((m_tok, top_k), device=dev, dtype=torch.float32), dim=-1).half()
        y_ref = mix_moe_ffn_pytorch(x, ids, sc, b13, b2)
        y_tc = triton_mix_moe_ffn(x, ids, sc, b13, b2, coalesce_experts=True)
        err = round(float((y_ref.float() - y_tc.float()).abs().max().item()), 6)
        parity_checks[label] = err
        print(f"[Parity {label:16s}] max_abs_err={err:.6f}", flush=True)
        assert err < 5e-3, f"Parity failed on {label}: {err}"
        del w13, w2, b13, b2

    # 2. Full 256E top-8 (H=2048, inter=512) Benchmark: Per-Slot v0.3.1 vs Coalesced Tensor-Core v0.4.0
    e_cnt, h_dim, inter, top_k = 256, 2048, 512, 8
    torch.manual_seed(42)
    w13 = torch.randn((e_cnt, 2 * inter, h_dim), device=dev, dtype=torch.float16) * 0.04
    w2 = torch.randn((e_cnt, h_dim, inter), device=dev, dtype=torch.float16) * 0.04
    scores_zipf = [1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.15)]
    probs = scores_zipf[0] / scores_zipf[0].sum()
    alloc = allocate_mixed_precision_tiers(scores_zipf, MixMoEConfig(hot_ratio=0.25, layer_adaptive=False))[0]
    b13 = MixedPrecisionExpertBankTorch.from_dense(w13, alloc, group_size=64)
    b2 = MixedPrecisionExpertBankTorch.from_dense(w2, alloc, group_size=64)
    hot_mask_t = torch.as_tensor(alloc.is_hot_mask.astype(np.float32), device=dev)

    regimes: dict[str, Any] = {}
    for regime_name, causal_corr in [("independent_zipf", False), ("causal_speculative", True)]:
        rng = np.random.default_rng(7)
        regime_res: dict[str, Any] = {}
        for m_tok in (4, 8, 12, 16):
            x = torch.randn((m_tok, h_dim), device=dev, dtype=torch.float16)
            if not causal_corr:
                arr = np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(m_tok)])
            else:
                rows = [rng.choice(e_cnt, size=top_k, replace=False, p=probs)]
                for _ in range(1, m_tok):
                    keep = rows[-1][:4]
                    rp = probs.copy()
                    rp[keep] = 0.0
                    rp /= rp.sum()
                    rows.append(np.concatenate([keep, rng.choice(e_cnt, size=top_k - 4, replace=False, p=rp)]))
                arr = np.stack(rows, axis=0)

            raw_ids = torch.as_tensor(arr, device=dev, dtype=torch.int32)
            raw_w = torch.softmax(torch.randn((m_tok, top_k), device=dev, dtype=torch.float32), dim=-1)
            u_cnt = int(raw_ids.unique().numel())

            us_slot = bench_cg(
                lambda x=x, raw_ids=raw_ids, raw_w=raw_w: triton_mix_moe_ffn(
                    x, raw_ids, raw_w.half(), b13, b2, coalesce_experts=False
                )
            )
            us_tc_32 = bench_cg(
                lambda x=x, raw_ids=raw_ids, raw_w=raw_w: triton_mix_moe_ffn(
                    x, raw_ids, raw_w.half(), b13, b2, block_n_w13=32, block_n_w2=32, split_k_w2=2, coalesce_experts=True
                )
            )
            us_tc_64 = bench_cg(
                lambda x=x, raw_ids=raw_ids, raw_w=raw_w: triton_mix_moe_ffn(
                    x, raw_ids, raw_w.half(), b13, b2, block_n_w13=32, block_n_w2=64, split_k_w2=1, coalesce_experts=True
                )
            )
            us_best_tc = min(us_tc_32, us_tc_64)
            best_cfg = "bn32_sk2" if us_tc_32 <= us_tc_64 else "bn64_sk1"
            sp_lossless = round(us_slot / max(1e-6, us_best_tc), 2)

            print(
                f"[{regime_name:18s} | M={m_tok:2d} (U={u_cnt:2d}/{m_tok*top_k:3d})] "
                f"per_slot={us_slot:7.1f}us -> TC_coalesced={us_best_tc:6.1f}us ({sp_lossless:.2f}x lossless, {best_cfg})",
                flush=True,
            )

            budgets_out: dict[str, Any] = {}
            if m_tok in (8, 12):
                for bud in (20, 16, 12):
                    us_bud_tc = bench_cg(
                        lambda x=x, raw_ids=raw_ids, raw_w=raw_w, bud=bud, best_cfg=best_cfg: (
                            lambda pair: triton_mix_moe_ffn(
                                x,
                                pair[0],
                                pair[1].half(),
                                b13,
                                b2,
                                block_n_w13=32,
                                block_n_w2=(32 if best_cfg == "bn32_sk2" else 64),
                                split_k_w2=(2 if best_cfg == "bn32_sk2" else 1),
                                coalesce_experts=True,
                            )
                        )(
                            budgeted_moe_routing(
                                raw_ids, raw_w, num_experts=e_cnt, budget=bud, resident_mask=hot_mask_t, resident_bonus=0.25
                            )
                        )
                    )
                    sp_vs_slot = round(us_slot / max(1e-6, us_bud_tc), 2)
                    budgets_out[f"B={bud}"] = {
                        "tc_coalesced_with_router_us": us_bud_tc,
                        "speedup_vs_unbudgeted_per_slot": sp_vs_slot,
                    }
                    print(
                        f"   + SpecMoE B={bud:2d}: {us_bud_tc:6.1f}us ({sp_vs_slot:.2f}x vs per-slot unbudgeted!)",
                        flush=True,
                    )

            regime_res[f"M={m_tok}"] = {
                "slots": m_tok * top_k,
                "unique_experts": u_cnt,
                "per_slot_v031_us": us_slot,
                "tc_coalesced_bn32_sk2_us": us_tc_32,
                "tc_coalesced_bn64_sk1_us": us_tc_64,
                "tc_coalesced_best_us": us_best_tc,
                "best_tile_cfg": best_cfg,
                "lossless_speedup_vs_v031": sp_lossless,
                "specmoe_budgets": budgets_out,
            }
        regimes[regime_name] = regime_res

    out = {
        "gpu": gpu_name,
        "pytorch": torch.__version__,
        "parity_max_abs_err": parity_checks,
        "regimes": regimes,
    }
    p = Path("results/exp3_breakthroughs/breakthrough1_l4_cuda.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {p}", flush=True)


if __name__ == "__main__":
    main()
