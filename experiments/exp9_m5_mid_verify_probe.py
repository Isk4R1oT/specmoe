#!/usr/bin/env python3
"""Empirical Probe for Breakthrough #2: Mid-Verify Causal Suffix Pruning on Qwen3.6-35B-A3B.

Measures across intermediate target layers `L in {16, 20, 24, 28, 32, 35}` (out of 40):
1. Exact microsecond overhead of the 16-candidate Logit-Lens check (`inner.norm(h_L) @ lm_head[top16]^T`).
2. True Rejection Recall, False Truncation Rate, and Net Token-Layer Compute Saved (%) across
   margin thresholds `tau in {0.0, -1.0, -2.0, -3.0, -4.0}` on 40 open-ended generation steps
   (Dijkstra Python + distributed consensus systems analysis, `draft_k = 11`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, "/Users/igor/Projects/mixmoe/src")
sys.path.insert(0, "/Users/igor/Projects/specmoe")
sys.path.insert(0, "/Users/igor/Projects/specmoe/src")

from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.mlx_mix_moe import load_mlx_moe_as_mixmoe  # noqa: E402

from experiments.exp2_m5_qwen36_spec import MODEL_DIR  # noqa: E402
from specmoe.config import SpecMoEConfig  # noqa: E402
from specmoe.mlx_dflash2 import DFlash2Drafter, _HiddenCaptureWrapper  # noqa: E402
from specmoe.mlx_gdn_rollback import SpeculativeHybridCacheManager  # noqa: E402
from specmoe.mlx_spec_engine import (  # noqa: E402
    SpecMoEVerifyTracker,
    patch_any_moe_for_specmoe,
    replay_recorded_gdn_layer,
)

DFLASH2_REPO = "mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit"
PROMPTS = [
    (
        "Write a clean, well-documented Python implementation of Dijkstra's shortest path algorithm "
        "using heapq, including path reconstruction and a weighted graph example."
    ),
    (
        "Explain the subtle failure modes of Raft leader leases under asymmetric network partitions "
        "and clock drift, and compare them with Paxos quorum reads."
    ),
]
PROBE_LAYERS = [16, 20, 24, 28, 32, 35]


def propose_with_top16(df: DFlash2Drafter, last_token: int, target_hidden: mx.array, draft_k: int) -> tuple[list[int], mx.array]:
    """Return `(draft_toks [K], top16_global_cands [K, 16])` from DFlash2."""
    bs = draft_k + 1
    anchor = mx.array([last_token], dtype=mx.int32)
    masks = mx.full((1, draft_k), df.cfg.mask_token_id, dtype=mx.int32)
    toks = mx.concatenate([anchor[:, None], masks], axis=1)
    x = df.embed_tokens(toks)
    x_ctx = df.draft.hidden_norm(df.draft.fc(target_hidden))
    for layer, c in zip(df.draft.layers, df.cache, strict=True):
        x = layer(x, x_ctx, df.draft.rope, c)
    h_prop = df.draft.norm(x)[:, 1:, :]
    logits, vocab_map = df.sliced_head.project(h_prop)

    sel = df.draft.candidate_selector
    k_eff = min(sel.top_k, int(logits.shape[-1]))
    local_cands = mx.argpartition(logits, -k_eff, axis=-1)[..., -k_eff:]
    unary = mx.take_along_axis(logits, local_cands, axis=-1)
    cands = vocab_map[local_cands] if vocab_map is not None else local_cands  # [1, K, 16]

    h_proj = sel.hidden_projection(h_prop)
    pred = anchor.reshape(-1)
    path: list[mx.array] = []
    for pos in range(bs - 1):
        edges = mx.sum(
            sel.predecessor_codebook(pred)[:, None, :]
            * h_proj[:, pos, None, :]
            * sel.successor_codebook(cands[:, pos, :]),
            axis=-1,
        )
        scores = unary[:, pos, :] + edges
        best = mx.argmax(scores, axis=-1, keepdims=True)
        pred = mx.take_along_axis(cands[:, pos, :], best, axis=-1)[:, 0]
        path.append(pred)
    selected = mx.stack(path, axis=1)
    mx.eval(selected, cands)
    return [int(t) for t in selected[0].tolist()], cands[0]


def logit_lens_top16_diffs(inner_norm: Any, lm_head: Any, h_layer: mx.array, cands_k16: mx.array, draft_toks: list[int]) -> np.ndarray:
    """Compute `score(draft_i) - max_{other in top16} score(other)` for `i = 0..K-1`."""
    k_len = len(draft_toks)
    h_n = inner_norm(h_layer[:, :k_len, :])  # [1, K, H]
    flat_c = cands_k16.reshape(-1)
    if hasattr(lm_head, "scales") and hasattr(lm_head, "bits"):
        w_deq = mx.dequantize(
            lm_head.weight[flat_c],
            lm_head.scales[flat_c],
            lm_head.biases[flat_c] if getattr(lm_head, "biases", None) is not None else None,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
        )
    else:
        w_deq = lm_head.weight[flat_c]
    w_k16 = w_deq.reshape(k_len, int(cands_k16.shape[1]), -1)  # [K, 16, H]
    scores = mx.sum(h_n[0, :, None, :].astype(mx.float32) * w_k16.astype(mx.float32), axis=-1)  # [K, 16]
    mx.eval(scores)
    sc_np = np.array(scores)
    c_np = np.array(cands_k16)
    diffs = np.zeros((k_len,), dtype=np.float32)
    for i, dt in enumerate(draft_toks):
        mask_d = c_np[i] == dt
        d_sc = float(sc_np[i, mask_d][0]) if mask_d.any() else float(sc_np[i].min())
        oth_sc = float(sc_np[i, ~mask_d].max()) if (~mask_d).any() else d_sc
        diffs[i] = d_sc - oth_sc
    return diffs


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    model, tok, _ = load_mlx_moe_as_mixmoe(
        MODEL_DIR,
        MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        dispatch_mode="metal",
    )
    tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
    patch_any_moe_for_specmoe(model, tracker)
    df = DFlash2Drafter.from_pretrained(snapshot_download(DFLASH2_REPO), model, fr_vocab_size=49152)

    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = inner.layers
    lm_head = getattr(lm, "lm_head", None) or inner.embed_tokens.as_linear

    # Attach lightweight probe capture on PROBE_LAYERS (reusing existing wrapper if already wrapped by DFlash2)
    probe_store: dict[int, mx.array] = {}
    orig_wrapped: list[tuple[int, Any]] = []
    for li in PROBE_LAYERS:
        cur = layers[li]
        orig_wrapped.append((li, cur))
        w = _HiddenCaptureWrapper(cur, li, probe_store)
        w.enabled = True
        layers[li] = w

    # Microbenchmark exact GPU cost of 16-candidate Logit-Lens check (K=11 -> 176 rows)
    dummy_h = mx.random.normal((1, 12, 2048)).astype(mx.bfloat16)
    dummy_c = mx.arange(11 * 16, dtype=mx.int32).reshape(11, 16)
    mx.eval(dummy_h, dummy_c)

    def _fast_gpu_probe():
        h_n = inner.norm(dummy_h[:, :11, :])
        fc = dummy_c.reshape(-1)
        wd = mx.dequantize(lm_head.weight[fc], lm_head.scales[fc], lm_head.biases[fc], group_size=lm_head.group_size, bits=lm_head.bits)
        return mx.sum(h_n[0, :, None, :] * wd.reshape(11, 16, -1), axis=-1)

    for _ in range(10):
        mx.eval(_fast_gpu_probe())
    t0 = time.perf_counter()
    for _ in range(100):
        mx.eval(_fast_gpu_probe())
    probe_us = round((time.perf_counter() - t0) / 100 * 1e6, 2)
    print(f"[Logit-Lens Top-16 Probe Overhead (K=11)] {probe_us:.2f} us", flush=True)

    draft_k = 11
    records: list[dict[str, Any]] = []

    for p_text in PROMPTS:
        chat_p = tok.apply_chat_template(
            [{"role": "user", "content": p_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pids = tok.encode(chat_p)
        cache = make_prompt_cache(model)
        cache_mgr = SpeculativeHybridCacheManager(cache)
        df.reset_cache()
        df.update_context_tokens(pids)
        df.set_capture(True)

        prefill_h = []
        logits = None
        for pos in range(0, len(pids), 64):
            logits = model(mx.array([pids[pos : pos + 64]]), cache=cache)
            hc = df.pop_captured_hidden()
            probe_store.clear()
            mx.eval(logits, hc)
            prefill_h.append(hc)
        assert logits is not None
        pending_h = mx.concatenate(prefill_h, axis=1)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        df.update_context_tokens([next_tok])

        for _step in range(25):
            draft_toks, cands_k16 = propose_with_top16(df, next_tok, pending_h, draft_k=draft_k)
            verify_in = [next_tok] + draft_toks
            cache_mgr.snapshot()
            probe_store.clear()
            tracker.active_verify = True
            logits = model(mx.array([verify_in]), cache=cache)
            tracker.active_verify = False
            preds = mx.argmax(logits[0], axis=-1).tolist()

            n_match = 0
            for i in range(draft_k):
                if preds[i] == draft_toks[i]:
                    n_match += 1
                else:
                    break

            layer_diffs: dict[int, list[float]] = {}
            for li in PROBE_LAYERS:
                diffs = logit_lens_top16_diffs(inner.norm, lm_head, probe_store[li], cands_k16, draft_toks)
                layer_diffs[li] = [round(float(v), 3) for v in diffs]
            probe_store.clear()

            records.append({"n_match": n_match, "draft_k": draft_k, "layer_diffs": layer_diffs})

            accepted_seq = draft_toks[:n_match] + [int(preds[n_match])]
            df.update_context_tokens(accepted_seq)
            pending_h = df.pop_captured_hidden(n_keep=n_match + 1)
            cache_mgr.commit_or_rollback(
                n_accepted=n_match + 1,
                total_verified=draft_k + 1,
                gdn_replay_fn=lambda li, bs, na: replay_recorded_gdn_layer(tracker, li, bs, na),
            )
            tracker.gdn_records.clear()
            next_tok = accepted_seq[-1]

    # Analyze Recall, False Truncation Rate, and Net Token-Layers Saved across (Layer, tau)
    summary: dict[str, Any] = {"probe_overhead_us": probe_us, "num_verify_steps": len(records), "mean_true_n_match": round(float(np.mean([r["n_match"] for r in records])), 2), "layers": {}}
    total_layers = 40
    m_full = draft_k + 1

    for li in PROBE_LAYERS:
        rem_layers = total_layers - 1 - li
        tau_stats: dict[str, Any] = {}
        for tau in [0.0, -0.5, -1.0, -2.0, -3.0, -4.0]:
            false_truncs = 0
            true_catches = 0
            rej_steps = 0
            tok_layers_saved = 0
            tok_layers_total = len(records) * total_layers * m_full
            lost_accepted_toks = 0
            total_true_accepted = 0

            for r in records:
                nm = r["n_match"]
                total_true_accepted += nm + 1
                diffs = r["layer_diffs"][li]
                prune_at = None
                for i, d_val in enumerate(diffs):
                    if d_val < tau:
                        prune_at = i
                        break
                if nm < draft_k:
                    rej_steps += 1
                    if prune_at is not None and prune_at >= nm and prune_at < draft_k - 1:
                        true_catches += 1
                if prune_at is not None:
                    m_alive = prune_at + 1  # positions 0..prune_at kept
                    if prune_at < nm:
                        false_truncs += 1
                        lost_accepted_toks += nm - prune_at
                    tok_layers_saved += rem_layers * (m_full - m_alive)

            f_rate = round(100.0 * false_truncs / max(1, len(records)), 2)
            r_rate = round(100.0 * true_catches / max(1, rej_steps), 2)
            saved_pct = round(100.0 * tok_layers_saved / max(1, tok_layers_total), 2)
            acc_kept_pct = round(100.0 * (total_true_accepted - lost_accepted_toks) / max(1, total_true_accepted), 2)
            tau_stats[f"tau={tau}"] = {
                "false_trunc_pct": f_rate,
                "true_catch_pct": r_rate,
                "accepted_tokens_retained_pct": acc_kept_pct,
                "total_40L_token_layers_saved_pct": saved_pct,
            }
            print(
                f"[Layer {li:2d}/40 | tau={tau:4.1f}] catch={r_rate:5.1f}% | false_trunc={f_rate:4.1f}% "
                f"| acc_retained={acc_kept_pct:5.1f}% | 40L_compute_saved={saved_pct:5.1f}%",
                flush=True,
            )
        summary["layers"][f"L={li}"] = tau_stats

    out_p = Path("/Users/igor/Projects/specmoe/results/exp3_breakthroughs/breakthrough2_mid_verify_probe.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
