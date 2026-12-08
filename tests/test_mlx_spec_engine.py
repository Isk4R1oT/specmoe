"""Tests for SpecMoE-MLX expert budgeting and n-gram speculative drafter."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from specmoe.mlx_spec_engine import PromptLookupDrafter, apply_expert_budget_mlx


def test_apply_expert_budget_mlx_caps_unique_experts_and_renormalizes() -> None:
    mx.random.seed(7)
    m, k, num_e, budget = 8, 8, 256, 16
    logits = mx.random.normal((1, m, num_e))
    probs = mx.softmax(logits, axis=-1)
    inds = mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k]
    scores = mx.take_along_axis(probs, inds, axis=-1)
    scores = scores / mx.sum(scores, axis=-1, keepdims=True)
    mx.eval(inds, scores)

    raw_unique = len(set(np.asarray(inds).reshape(-1).tolist()))
    assert raw_unique > budget

    new_inds, new_scores = apply_expert_budget_mlx(inds, scores, num_experts=num_e, budget=budget)
    mx.eval(new_inds, new_scores)

    assert new_inds.shape == inds.shape
    assert new_scores.shape == scores.shape
    assert not bool(mx.any(mx.isnan(new_scores)).item())

    # Every index referenced by Metal gather_qmm must belong to the top-B set (plus at most fallback)
    new_inds_np = np.asarray(new_inds).reshape(-1)
    new_scores_np = np.asarray(new_scores)
    assert len(set(new_inds_np.tolist())) <= budget + m
    row_sums = new_scores_np.sum(axis=-1)
    assert np.allclose(row_sums, np.ones_like(row_sums), atol=1e-4)


def test_apply_expert_budget_mlx_m1_passthrough() -> None:
    inds = mx.array([[[1, 5, 9, 13]]], dtype=mx.uint32)
    scores = mx.array([[[0.4, 0.3, 0.2, 0.1]]], dtype=mx.float32)
    o_inds, o_scores = apply_expert_budget_mlx(inds, scores, num_experts=32, budget=2)
    mx.eval(o_inds, o_scores)
    assert np.array_equal(np.asarray(o_inds), np.asarray(inds))
    assert np.allclose(np.asarray(o_scores), np.asarray(scores))


def test_prompt_lookup_drafter_finds_suffix_continuation() -> None:
    drafter = PromptLookupDrafter(max_ngram=4, min_ngram=2)
    history = [10, 20, 30, 40, 50, 60, 70, 20, 30, 40]
    draft = drafter.propose(history, k=3)
    assert draft == [50, 60, 70]
