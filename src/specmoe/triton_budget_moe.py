"""CUDA-graph-safe Triton / PyTorch budgeted MoE routing filter."""
from __future__ import annotations

import torch

from specmoe.budget_router import apply_expert_budget_torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


if HAS_TRITON:

    @triton.jit
    def _mask_renorm_kernel(
        ids_ptr,
        w_ptr,
        keep_ptr,
        out_ids_ptr,
        out_w_ptr,
        stride_m,
        E: tl.constexpr,
        K: tl.constexpr,
    ):
        """Fused 1-block-per-token mask + zero-mass fallback + weight re-normalization (0 host syncs)."""
        m = tl.program_id(0)
        k_offs = tl.arange(0, K)
        eids = tl.load(ids_ptr + m * stride_m + k_offs)
        ws = tl.load(w_ptr + m * stride_m + k_offs).to(tl.float32)

        valid = (eids >= 0) & (eids < E)
        safe_eids = tl.where(valid, eids, 0)
        ws_v = tl.where(valid, ws, 0.0)
        kept = (tl.load(keep_ptr + safe_eids) != 0) & valid

        kept_w = tl.where(kept, ws_v, 0.0)
        row_sum = tl.sum(kept_w, axis=0)

        # Fallback if token lost 100% routing mass: keep its highest-weight expert
        max_w = tl.max(ws_v, axis=0)
        is_max = (ws_v == max_w) & valid
        # Tie-break: keep lowest k_idx matching max_w
        first_max = k_offs == tl.min(tl.where(is_max, k_offs, K), axis=0)
        final_keep = tl.where(row_sum > 0.0, kept, first_max & valid)

        final_raw = tl.where(final_keep, ws_v, 0.0)
        final_sum = tl.maximum(tl.sum(final_raw, axis=0), 1e-9)
        renorm_w = tl.where(final_keep, final_raw / final_sum, 0.0)
        out_ids = tl.where(final_keep, eids, -1)

        tl.store(out_ids_ptr + m * stride_m + k_offs, out_ids)
        tl.store(out_w_ptr + m * stride_m + k_offs, renorm_w)


def budgeted_moe_routing(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    budget: int,
    resident_mask: torch.Tensor | None = None,
    resident_bonus: float = 0.25,
    min_verify_tokens: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync MoE-Spec top-`budget` routing filter (uses fused Triton mask+renorm on CUDA)."""
    m, k = topk_ids.shape
    if m < min_verify_tokens or budget <= 0 or budget >= num_experts:
        return topk_ids, topk_weights

    # Power-of-2 K (e.g. top-4, top-8) on CUDA uses the fused Triton mask+renorm kernel
    if HAS_TRITON and topk_ids.is_cuda and (k & (k - 1) == 0) and topk_ids.is_contiguous() and topk_weights.is_contiguous():
        device = topk_ids.device
        valid = (topk_ids >= 0) & (topk_ids < num_experts)
        safe_ids = topk_ids.clamp(0, num_experts - 1).to(torch.int64)
        w_f32 = torch.where(valid, topk_weights.to(torch.float32), torch.zeros_like(topk_weights, dtype=torch.float32))
        scores = torch.zeros((num_experts,), dtype=torch.float32, device=device)
        scores.scatter_add_(0, safe_ids.reshape(-1), w_f32.reshape(-1))
        if resident_mask is not None:
            scores = scores * (1.0 + resident_bonus * resident_mask.to(device=device, dtype=torch.float32))
        top_b = torch.topk(scores, k=budget, dim=0, sorted=False).indices
        keep = torch.zeros((num_experts,), dtype=torch.uint8, device=device)
        keep.scatter_(0, top_b, 1)

        out_ids = torch.empty_like(topk_ids)
        out_w = torch.empty_like(topk_weights, dtype=torch.float32)
        _mask_renorm_kernel[(m,)](
            topk_ids,
            topk_weights,
            keep,
            out_ids,
            out_w,
            topk_ids.stride(0),
            E=num_experts,
            K=k,
        )
        return out_ids, out_w.to(topk_weights.dtype)

    return apply_expert_budget_torch(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        num_experts=num_experts,
        budget=budget,
        resident_mask=resident_mask,
        resident_bonus=resident_bonus,
        min_verify_tokens=min_verify_tokens,
    )
