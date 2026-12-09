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

    def filter_router_logits(self, *, layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        """Zero-sync, FULL CUDA Graph-safe top-B router_logits masking (guarantees <= B unique experts)."""
        if self.config.mode != "budgeted":
            return router_logits
        m, num_e = router_logits.shape
        b = self.config.expert_budget
        if m < self.config.min_verify_tokens or m > 64 or b <= 0 or b >= num_e:
            return router_logits
        probs = torch.softmax(router_logits.to(torch.float32), dim=-1)
        scores = probs.sum(dim=0)
        if self.resident_provider is not None:
            rm = self.resident_provider.get_resident_mask(layer_idx)
            if rm is not None:
                scores = scores * (
                    1.0 + self.config.resident_bonus * rm.to(device=scores.device, dtype=torch.float32)
                )
        top_b = torch.topk(scores, k=b, dim=0, sorted=False).indices
        keep = torch.zeros((num_e,), dtype=torch.bool, device=router_logits.device)
        keep.scatter_(0, top_b, True)
        neg_inf = torch.full_like(router_logits, -1e4)
        return torch.where(keep.unsqueeze(0), router_logits, neg_inf)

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
    """Zero-fork POST-topk hook on vLLM MoE router (`BaseMoERouter.select_experts` / `FusedMoE.select_experts`).

    Crucially filters `(topk_weights, topk_ids)` *after* top-k selection so dropped out-of-budget
    slots receive `topk_id = -1` and `topk_weight = 0.0` (physically skipped by `moe_align_block_size`
    and `MixMoE` Triton kernels) rather than polluting tokens with substitute experts before top-k.
    """
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return True

    layer_counter = {"next": 0}
    hooked = False

    # 1. Preferred vLLM 0.30+ Router class (`BaseMoERouter.select_experts` -> `(topk_weights, topk_ids)`)
    try:
        from vllm.model_executor.layers.fused_moe.router.base_moe_router import BaseMoERouter

        orig_router_select = BaseMoERouter.select_experts

        def _post_topk_router_select(
            self: Any,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ):
            topk_weights, topk_ids = orig_router_select(self, hidden_states, router_logits, *args, **kwargs)
            l_idx = layer_counter["next"]
            layer_counter["next"] = (l_idx + 1) % 64
            num_e = int(router_logits.shape[-1])
            new_ids, new_w = controller.filter_routing(
                layer_idx=l_idx,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                num_experts=num_e,
            )
            return new_w, new_ids

        BaseMoERouter.select_experts = _post_topk_router_select  # type: ignore[method-assign]
        hooked = True
    except ImportError:
        pass

    # 2. Fallback for vLLM versions exposing `FusedMoE.select_experts` static/class method
    if not hooked:
        try:
            from vllm.model_executor.layers.fused_moe.layer import FusedMoE

            if hasattr(FusedMoE, "select_experts"):
                orig_fmoe_select = FusedMoE.select_experts

                def _post_topk_fmoe_select(
                    hidden_states: torch.Tensor,
                    router_logits: torch.Tensor,
                    *args: Any,
                    **kwargs: Any,
                ):
                    topk_weights, topk_ids = orig_fmoe_select(hidden_states, router_logits, *args, **kwargs)
                    l_idx = layer_counter["next"]
                    layer_counter["next"] = (l_idx + 1) % 64
                    num_e = int(router_logits.shape[-1])
                    new_ids, new_w = controller.filter_routing(
                        layer_idx=l_idx,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        num_experts=num_e,
                    )
                    return new_w, new_ids

                FusedMoE.select_experts = staticmethod(_post_topk_fmoe_select)  # type: ignore[assignment]
                hooked = True
        except ImportError:
            pass

    _HOOKS_INSTALLED = hooked
    return hooked


def register() -> None:
    """vLLM `vllm.general_plugins` entry point."""
    global _GLOBAL_CONTROLLER
    if os.environ.get("SPECMOE_ENABLE", "0") != "1":
        return
    cfg = SpecMoEConfig.from_env()
    _GLOBAL_CONTROLLER = SpecMoERuntimeController(cfg)
    _install_vllm_hooks(_GLOBAL_CONTROLLER)
