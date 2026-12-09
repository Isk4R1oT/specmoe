"""Tests for SpecMoE zero-fork vLLM plugin and Triton/PyTorch budgeted MoE dispatch."""
from __future__ import annotations

import torch

from specmoe.config import SpecMoEConfig
from specmoe.triton_budget_moe import budgeted_moe_routing
from specmoe.vllm_plugin import SpecMoERuntimeController


def test_budgeted_moe_routing_matches_budget_and_bypass() -> None:
    torch.manual_seed(0)
    m, k, e = 8, 8, 256
    probs = torch.softmax(torch.randn((m, e)), dim=-1)
    w, ids = torch.topk(probs, k=k, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)

    # Budgeted mode caps unique experts
    b_ids, b_w = budgeted_moe_routing(ids, w, num_experts=e, budget=16, min_verify_tokens=2)
    assert b_ids.shape == ids.shape
    assert not torch.isnan(b_w).any()
    assert torch.allclose(b_w.sum(dim=-1), torch.ones(m), atol=1e-5)
    assert b_ids[b_w > 0].unique().numel() <= 16 + m

    # M == 1 bypass
    w1, ids1 = w[:1], ids[:1]
    o_ids, o_w = budgeted_moe_routing(ids1, w1, num_experts=e, budget=16, min_verify_tokens=2)
    assert torch.equal(o_ids, ids1)
    assert torch.equal(o_w, w1)


def test_vllm_plugin_controller_applies_budget_and_resident_provider() -> None:
    class _ResidentProvider:
        def get_resident_mask(self, layer_idx: int) -> torch.Tensor:
            m = torch.zeros(32, dtype=torch.float32)
            m[7] = 1.0
            return m

    cfg = SpecMoEConfig(mode="budgeted", expert_budget=1, min_verify_tokens=2, resident_bonus=0.5)
    ctrl = SpecMoERuntimeController(cfg, resident_provider=_ResidentProvider())

    ids = torch.tensor([[3, 7], [3, 7]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    out_ids, out_w = ctrl.filter_routing(layer_idx=0, topk_ids=ids, topk_weights=w, num_experts=32)

    # Resident expert 7 must win over non-resident expert 3
    assert out_ids[:, 1].tolist() == [7, 7]
    assert torch.allclose(out_w[:, 1], torch.ones(2))
    assert torch.allclose(out_w[:, 0], torch.zeros(2))


def test_vllm_plugin_controller_lossless_mode_is_passthrough() -> None:
    cfg = SpecMoEConfig(mode="lossless", expert_budget=4)
    ctrl = SpecMoERuntimeController(cfg)
    ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    w = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
    o_ids, o_w = ctrl.filter_routing(layer_idx=0, topk_ids=ids, topk_weights=w, num_experts=16)
    assert torch.equal(o_ids, ids)
    assert torch.equal(o_w, w)


def test_post_topk_filter_never_introduces_substitute_experts_and_sets_sentinel() -> None:
    cfg = SpecMoEConfig(mode="budgeted", expert_budget=2, min_verify_tokens=2)
    ctrl = SpecMoERuntimeController(cfg)
    # Token 0 picks [1, 2, 10], Token 1 picks [1, 2, 11] -> budget=2 keeps {1, 2} and drops {10, 11}
    ids = torch.tensor([[1, 2, 10], [1, 2, 11]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.4, 0.1], [0.5, 0.4, 0.1]], dtype=torch.float32)
    o_ids, o_w = ctrl.filter_routing(layer_idx=0, topk_ids=ids, topk_weights=w, num_experts=16)

    # Dropped slots get weight 0.0 (and sentinel -1 on CUDA Triton or preserved non-active on CPU),
    # NEVER substituting an unrequested expert!
    for m in range(2):
        orig_set = set(ids[m].tolist())
        kept_set = set(o_ids[m][o_w[m] > 0].tolist())
        assert kept_set.issubset(orig_set)
        assert kept_set == {1, 2}
    assert torch.allclose(o_w[:, 2], torch.zeros(2))
