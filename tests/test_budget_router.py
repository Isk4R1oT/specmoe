"""Tests for EcoSpec overlap scoring, MoE-Spec top-B budgeting, and Cascade utility controller."""
from __future__ import annotations

import pytest
import torch

from specmoe.budget_router import apply_expert_budget_torch, score_draft_overlap
from specmoe.telemetry import CascadeUtilityController


def test_budget_enforces_unique_expert_cap_and_renormalizes() -> None:
    torch.manual_seed(42)
    m, k, num_e, budget = 8, 8, 256, 16
    logits = torch.randn((m, num_e))
    probs = torch.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=k, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    # Without budgeting, 8 random tokens touch ~50-60 unique experts
    assert topk_ids.unique().numel() > budget

    new_ids, new_w = apply_expert_budget_torch(topk_ids, topk_w, num_experts=num_e, budget=budget)
    assert new_ids.shape == topk_ids.shape
    assert new_w.shape == topk_w.shape
    assert not torch.isnan(new_w).any()

    # Active experts (weight > 0) must be <= budget (plus at most 1 fallback if a token had 0 overlap)
    active_ids = new_ids[new_w > 0]
    assert active_ids.unique().numel() <= budget + m
    # Every token's routing weights sum to 1.0
    assert torch.allclose(new_w.sum(dim=-1), torch.ones(m), atol=1e-5)


def test_budget_zero_mass_token_fallback_no_nan() -> None:
    # Token 0..3 all pick experts [0, 1] with high mass; Token 4 picks [200, 201] exclusively.
    # With budget=2, top-2 experts are {0, 1}, so token 4 has zero mass inside top-2.
    topk_ids = torch.tensor(
        [
            [0, 1],
            [0, 1],
            [0, 1],
            [0, 1],
            [200, 201],
        ],
        dtype=torch.int32,
    )
    topk_w = torch.tensor(
        [
            [0.6, 0.4],
            [0.6, 0.4],
            [0.6, 0.4],
            [0.6, 0.4],
            [0.7, 0.3],
        ],
        dtype=torch.float32,
    )
    new_ids, new_w = apply_expert_budget_torch(topk_ids, topk_w, num_experts=256, budget=2)
    assert not torch.isnan(new_w).any()
    assert torch.allclose(new_w.sum(dim=-1), torch.ones(5), atol=1e-5)
    # Token 4 must fall back to its highest-weight expert (200 -> weight 1.0, 201 -> 0.0)
    assert new_w[4, 0].item() == pytest.approx(1.0)
    assert new_w[4, 1].item() == pytest.approx(0.0)


def test_resident_mask_prioritizes_vram_hot_experts() -> None:
    # Experts 10 and 20 have identical routing mass (0.5 each), but expert 20 is VRAM-resident.
    topk_ids = torch.tensor([[10, 20], [10, 20]], dtype=torch.int32)
    topk_w = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    resident = torch.zeros(32, dtype=torch.float32)
    resident[20] = 1.0

    _, new_w = apply_expert_budget_torch(
        topk_ids, topk_w, num_experts=32, budget=1, resident_mask=resident, resident_bonus=0.25
    )
    assert torch.allclose(new_w[:, 0], torch.zeros(2))
    assert torch.allclose(new_w[:, 1], torch.ones(2))


def test_passthrough_edge_cases_m1_and_budget_bounds() -> None:
    ids = torch.tensor([[3, 7, 11]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32)
    # M == 1 -> exact pass-through
    o_ids, o_w = apply_expert_budget_torch(ids, w, num_experts=32, budget=2)
    assert torch.equal(o_ids, ids) and torch.equal(o_w, w)

    # B >= E or B <= 0 -> exact pass-through
    ids2 = torch.tensor([[3, 7], [4, 8]], dtype=torch.int32)
    w2 = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
    for b in (0, -4, 32, 64):
        o_ids2, o_w2 = apply_expert_budget_torch(ids2, w2, num_experts=32, budget=b)
        assert torch.equal(o_ids2, ids2) and torch.equal(o_w2, w2)


def test_negative_and_oob_topk_ids_safe() -> None:
    ids = torch.tensor([[-1, 5], [2, 999]], dtype=torch.int32)
    w = torch.tensor([[0.4, 0.6], [0.5, 0.5]], dtype=torch.float32)
    o_ids, o_w = apply_expert_budget_torch(ids, w, num_experts=16, budget=2)
    assert o_ids.shape == ids.shape
    assert not torch.isnan(o_w).any()


def test_ecospec_score_draft_overlap() -> None:
    # Base token already loaded experts {1, 2, 3}
    base_mask = torch.zeros(16, dtype=torch.bool)
    base_mask[[1, 2, 3]] = True
    # Candidate 0 uses {1, 2} -> 0 new experts; Candidate 1 uses {1, 9} -> 1 new; Candidate 2 uses {10, 11} -> 2 new
    draft_eids = torch.tensor([[1, 2], [1, 9], [10, 11]], dtype=torch.int32)
    marginal = score_draft_overlap(draft_eids, base_mask)
    assert marginal.tolist() == [0, 1, 2]


def test_cascade_utility_controller_adapts_k() -> None:
    ctrl = CascadeUtilityController(min_k=0, max_k=8, initial_k=4, ema_alpha=0.5, utility_threshold=1.05)
    # High union blowup (32 unique experts vs base 8 = 4x cost) with only 2 accepted -> utility = 0.5 -> shrink K
    k_next = ctrl.observe(accepted_tokens=2, unique_experts=32, base_top_k=8)
    assert k_next < 4
    # Great overlap (10 unique experts vs base 8 = 1.25x cost) with 4 accepted -> utility = 3.2 -> grow K
    for _ in range(5):
        k_next = ctrl.observe(accepted_tokens=4, unique_experts=10, base_top_k=8)
    assert k_next > 4
