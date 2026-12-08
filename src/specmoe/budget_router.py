"""Zero-sync MoE-Spec expert budgeting and EcoSpec overlap scoring (CUDA-graph safe)."""
from __future__ import annotations

import torch


def apply_expert_budget_torch(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    budget: int,
    resident_mask: torch.Tensor | None = None,
    resident_bonus: float = 0.25,
    min_verify_tokens: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce a layer-wise top-`budget` expert cap during multi-token speculative verification.

    Strictly zero-sync (no `.item()`, no dynamic control flow) so it can be captured inside
    a `FULL CUDA Graph` in vLLM / SGLang.

    Args:
        topk_ids: `[M, K]` int32/int64 routed expert IDs.
        topk_weights: `[M, K]` float routing probabilities.
        num_experts: Total experts `E` in the layer.
        budget: Maximum number of unique experts `B` to keep active. `<= 0` or `>= E` is a no-op.
        resident_mask: Optional `[E]` float/bool mask of HBM-resident experts (e.g. from ExpertFlow).
        resident_bonus: Multiplicative priority boost for resident experts (`score * (1 + bonus * mask)`).
        min_verify_tokens: Bypass budgeting when `M < min_verify_tokens` (single-token decode fast path).

    Returns:
        `(masked_ids, renorm_weights)` with same shapes/dtypes; dropped slots have weight `0.0`
        and ID `-1` (native vLLM skip sentinel).
    """
    m, k = topk_ids.shape
    if m < min_verify_tokens or budget <= 0 or budget >= num_experts:
        return topk_ids, topk_weights

    device = topk_ids.device
    orig_w_dtype = topk_weights.dtype

    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    safe_ids = topk_ids.clamp(0, num_experts - 1).to(torch.int64)
    w_f32 = torch.where(valid, topk_weights.to(torch.float32), torch.zeros_like(topk_weights, dtype=torch.float32))

    # 1. Aggregate total routing mass per expert across all M verification tokens
    expert_scores = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    expert_scores.scatter_add_(0, safe_ids.reshape(-1), w_f32.reshape(-1))

    if resident_mask is not None:
        rm = resident_mask.to(device=device, dtype=torch.float32)
        expert_scores = expert_scores * (1.0 + resident_bonus * rm)

    # 2. Build [E] boolean keep-mask for top-B experts
    top_b_idx = torch.topk(expert_scores, k=budget, dim=0, sorted=False).indices
    keep_expert = torch.zeros((num_experts,), dtype=torch.bool, device=device)
    keep_expert.scatter_(0, top_b_idx, True)

    # 3. Mask routing slots outside top-B; fall back to token's argmax slot if a token loses 100% mass
    slot_keep = keep_expert[safe_ids] & valid
    kept_w = torch.where(slot_keep, w_f32, torch.zeros_like(w_f32))
    row_sum = kept_w.sum(dim=-1, keepdim=True)  # [M, 1]

    zero_mass = row_sum <= 0.0
    argmax_col = w_f32.argmax(dim=-1, keepdim=True)  # [M, 1]
    fallback_mask = torch.zeros_like(slot_keep).scatter_(1, argmax_col, True) & valid
    final_keep = torch.where(zero_mass, fallback_mask, slot_keep)
    final_w_raw = torch.where(final_keep, w_f32, torch.zeros_like(w_f32))
    final_sum = final_w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    renorm_w = torch.where(final_keep, final_w_raw / final_sum, torch.zeros_like(final_w_raw))

    masked_ids = torch.where(final_keep, topk_ids, torch.full_like(topk_ids, -1))
    return masked_ids, renorm_w.to(orig_w_dtype)


def score_draft_overlap(
    draft_expert_ids: torch.Tensor,
    base_expert_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute marginal new-expert count per draft candidate (lossless EcoSpec tree/branch scorer).

    Args:
        draft_expert_ids: `[C, K]` expert IDs predicted for `C` draft candidates.
        base_expert_mask: `[E]` boolean mask of experts already loaded by the verification prefix.

    Returns:
        `[C]` int64 tensor of how many *new* experts each candidate would pull from memory.
    """
    num_e = base_expert_mask.shape[0]
    valid = (draft_expert_ids >= 0) & (draft_expert_ids < num_e)
    safe = draft_expert_ids.clamp(0, num_e - 1).to(torch.int64)
    is_new = (~base_expert_mask[safe]) & valid
    return is_new.to(torch.int64).sum(dim=-1)
