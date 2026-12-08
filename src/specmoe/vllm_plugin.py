"""Zero-fork vLLM plugin (`VLLM_PLUGINS=specmoe`) for CUDA-Graph-Safe MoE-Spec Verification.

Activation:
    SPECMOE_ENABLE=1 SPECMOE_MODE=budgeted SPECMOE_EXPERT_BUDGET=16 VLLM_PLUGINS=specmoe vllm serve ...
"""
from __future__ import annotations

import os
from typing import Any

import torch

from specmoe.config import ExpertBudgetProvider, SpecMoEConfig
from specmoe.triton_budget_moe import budgeted_moe_routing


class SpecMoERuntimeController:
    """Per-engine runtime controller coordinating MoE-Spec routing filters and resident masks."""

    def __init__(
        self,
        config: SpecMoEConfig,
        resident_provider: ExpertBudgetProvider | None = None,
    ) -> None:
        self.config = config
        self.resident_provider = resident_provider

    def filter_routing(
        self,
        *,
        layer_idx: int,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.mode != "budgeted":
            return topk_ids, topk_weights
        res_mask = (
            self.resident_provider.get_resident_mask(layer_idx)
            if self.resident_provider is not None
            else None
        )
        return budgeted_moe_routing(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            num_experts=num_experts,
            budget=self.config.expert_budget,
            resident_mask=res_mask,
            resident_bonus=self.config.resident_bonus,
            min_verify_tokens=self.config.min_verify_tokens,
        )


_GLOBAL_CONTROLLER: SpecMoERuntimeController | None = None
_HOOKS_INSTALLED = False


def get_controller() -> SpecMoERuntimeController | None:
    return _GLOBAL_CONTROLLER


def set_resident_provider(provider: ExpertBudgetProvider | None) -> None:
    """Attach an external resident-expert provider (e.g. ExpertFlow LFU slot_map)."""
    if _GLOBAL_CONTROLLER is not None:
        _GLOBAL_CONTROLLER.resident_provider = provider


def _install_vllm_hooks(controller: SpecMoERuntimeController) -> bool:
    """Zero-fork hook on vLLM's `FusedMoE.select_experts` / `MoERunner` (CUDA-graph safe)."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return True
    try:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    except ImportError:
        return False

    orig_select = getattr(FusedMoE, "select_experts", None)
    if orig_select is None:
        return False

    layer_counter = {"next": 0}

    def _specmoe_select_experts(*args: Any, **kwargs: Any):
        topk_weights, topk_ids, *rest = orig_select(*args, **kwargs)
        # Only filter multi-token verification batches (M >= min_verify_tokens and M <= 64)
        # so large prefill chunks (M > 64) and single-token decodes (M == 1) remain untouched.
        m = int(topk_ids.shape[0])
        if controller.config.min_verify_tokens <= m <= 64:
            # Infer num_experts from router_logits if passed, else fallback to 256
            num_e = 256
            if "router_logits" in kwargs and kwargs["router_logits"] is not None:
                num_e = int(kwargs["router_logits"].shape[-1])
            elif len(args) >= 2 and isinstance(args[1], torch.Tensor):
                num_e = int(args[1].shape[-1])
            l_idx = layer_counter["next"]
            layer_counter["next"] = (l_idx + 1) % 64
            topk_ids, topk_weights = controller.filter_routing(
                layer_idx=l_idx,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                num_experts=num_e,
            )
        if rest:
            return (topk_weights, topk_ids, *rest)
        return topk_weights, topk_ids

    FusedMoE.select_experts = staticmethod(_specmoe_select_experts)  # type: ignore[assignment]
    _HOOKS_INSTALLED = True
    return True


def register() -> None:
    """vLLM `vllm.general_plugins` entry point."""
    global _GLOBAL_CONTROLLER
    if os.environ.get("SPECMOE_ENABLE", "0") != "1":
        return
    cfg = SpecMoEConfig.from_env()
    _GLOBAL_CONTROLLER = SpecMoERuntimeController(cfg)
    _install_vllm_hooks(_GLOBAL_CONTROLLER)
