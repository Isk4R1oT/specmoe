"""SpecMoE-MLX: Expert-Budgeted Speculative Verification & Hybrid GatedDeltaNet Rollback on Apple Silicon."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from specmoe.config import SpecMoEConfig
from specmoe.mlx_gdn_rollback import SpeculativeHybridCacheManager
from specmoe.telemetry import CascadeUtilityController


def apply_expert_budget_mlx(
    inds: mx.array,
    scores: mx.array,
    num_experts: int,
    budget: int,
    min_verify_tokens: int = 2,
) -> tuple[mx.array, mx.array]:
    """Pure Metal GPU top-`budget` expert budgeting for MLX `SwitchGLU` verification (0 CPU syncs).

    Dropped expert slots have their routing score zeroed and their index redirected to `top_b[0]`
    (already L2-hot in GPU cache) so `mx.gather_qmm` touches at most `budget` unique experts in DRAM.
    """
    orig_shape = inds.shape
    k = orig_shape[-1]
    flat_inds = inds.reshape(-1, k)
    flat_scores = scores.reshape(-1, k)
    m = int(flat_inds.shape[0])

    if m < min_verify_tokens or budget <= 0 or budget >= num_experts:
        return inds, scores

    w_f32 = flat_scores.astype(mx.float32)
    ids_i32 = flat_inds.astype(mx.int32)

    # 1. Aggregate per-expert routing mass across all M verification tokens on Metal GPU
    expert_scores = mx.zeros((num_experts,), dtype=mx.float32)
    expert_scores = expert_scores.at[ids_i32.reshape(-1)].add(w_f32.reshape(-1))

    # 2. Select top-B experts by aggregated mass
    top_b = mx.argpartition(-expert_scores, kth=budget - 1)[:budget]
    keep_expert = mx.zeros((num_experts,), dtype=mx.bool_)
    keep_expert = keep_expert.at[top_b].add(True)

    slot_keep = keep_expert[ids_i32]  # [M, K] bool
    kept_w = mx.where(slot_keep, w_f32, mx.zeros_like(w_f32))
    row_sum = mx.sum(kept_w, axis=-1, keepdims=True)  # [M, 1]

    # 3. Zero-mass fallback: if a token lost 100% mass, preserve its highest-weight expert
    zero_mass = row_sum <= 0.0
    argmax_col = mx.argmax(w_f32, axis=-1, keepdims=True)
    col_range = mx.arange(k)[None, :]
    fallback_mask = col_range == argmax_col

    final_keep = mx.where(zero_mass, fallback_mask, slot_keep)
    final_w_raw = mx.where(final_keep, w_f32, mx.zeros_like(w_f32))
    final_sum = mx.maximum(mx.sum(final_w_raw, axis=-1, keepdims=True), 1e-9)
    renorm_w = mx.where(final_keep, final_w_raw / final_sum, mx.zeros_like(final_w_raw))

    # Redirect dropped slots to L2-hot anchor expert `top_b[0]` with weight 0.0
    anchor = mx.broadcast_to(top_b[0].astype(inds.dtype), ids_i32.shape)
    new_inds = mx.where(final_keep, flat_inds, anchor)
    return new_inds.reshape(orig_shape), renorm_w.astype(scores.dtype).reshape(orig_shape)


class PromptLookupDrafter:
    """Zero-memory training-free n-gram suffix drafter (strong on coding, editing, and structured outputs)."""

    def __init__(self, max_ngram: int = 5, min_ngram: int = 2) -> None:
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

    def propose(self, history: list[int], k: int) -> list[int]:
        if k <= 0 or len(history) < self.min_ngram + 1:
            return []
        n_hist = len(history)
        for n in range(min(self.max_ngram, n_hist - 1), self.min_ngram - 1, -1):
            needle = history[n_hist - n :]
            # Search backwards for the most recent matching n-gram before the suffix
            for start in range(n_hist - n - 1, -1, -1):
                if history[start : start + n] == needle:
                    cand = history[start + n : start + n + k]
                    if cand:
                        return list(cand)
        return []


@dataclass
class SpecMoEMLXStats:
    """Measured telemetry from a SpecMoE-MLX generation run."""

    tokens_generated: int
    elapsed_s: float
    tok_s: float
    verify_steps: int
    total_accepted: int
    mean_accepted_per_step: float
    mean_unique_experts_raw: float
    mean_unique_experts_budgeted: float
    peak_memory_gib: float


class SpecMoEVerifyTracker:
    """Mutable per-step controller injected into patched MoE blocks (zero-fork)."""

    def __init__(self, config: SpecMoEConfig) -> None:
        self.config = config
        self.active_verify = False
        self.raw_unique_samples: list[int] = []
        self.budgeted_unique_samples: list[int] = []
        self.record_unique_stats = False


class _SpecMoEBlockWrapper(nn.Module):
    """Zero-fork wrapper around `SparseMoeBlock` intercepting multi-token verification passes."""

    def __init__(self, orig_mlp: nn.Module, tracker: SpecMoEVerifyTracker) -> None:
        super().__init__()
        self.orig = orig_mlp
        self.tracker = tracker
        self.num_experts = int(getattr(orig_mlp, "num_experts", 256))
        self.top_k = int(getattr(orig_mlp, "top_k", 8))
        self.norm_topk = bool(getattr(orig_mlp, "norm_topk_prob", True))

    def __call__(self, x: mx.array) -> mx.array:
        seq_len = int(x.shape[1]) if x.ndim >= 3 else int(x.shape[0])
        if not self.tracker.active_verify or seq_len < self.tracker.config.min_verify_tokens:
            return self.orig(x)

        gates = self.orig.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        if self.tracker.record_unique_stats:
            raw_u = len(set(inds.reshape(-1).tolist()))
            self.tracker.raw_unique_samples.append(raw_u)

        if self.tracker.config.mode == "budgeted":
            inds, scores = apply_expert_budget_mlx(
                inds,
                scores,
                num_experts=self.num_experts,
                budget=self.tracker.config.expert_budget,
                min_verify_tokens=self.tracker.config.min_verify_tokens,
            )

        if self.tracker.record_unique_stats:
            bud_u = len(set(inds.reshape(-1).tolist()))
            self.tracker.budgeted_unique_samples.append(bud_u)

        y = self.orig.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)

        if hasattr(self.orig, "shared_expert") and self.orig.shared_expert is not None:
            shared_y = self.orig.shared_expert(x)
            if hasattr(self.orig, "shared_expert_gate") and self.orig.shared_expert_gate is not None:
                shared_y = mx.sigmoid(self.orig.shared_expert_gate(x)) * shared_y
            y = y + shared_y
        return y


def patch_qwen3_moe_for_specmoe(model: nn.Module, tracker: SpecMoEVerifyTracker) -> int:
    """Zero-fork patch on `SparseMoeBlock` layers to apply `apply_expert_budget_mlx` during verification."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", [])
    patched = 0

    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or isinstance(mlp, _SpecMoEBlockWrapper):
            continue
        if not hasattr(mlp, "switch_mlp") or not hasattr(mlp, "gate"):
            continue
        layer.mlp = _SpecMoEBlockWrapper(mlp, tracker)
        patched += 1
    return patched


def speculative_generate_moe(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_tokens: int = 128,
    draft_k: int = 5,
    config: SpecMoEConfig | None = None,
    tracker: SpecMoEVerifyTracker | None = None,
    drafter: PromptLookupDrafter | None = None,
    use_cascade: bool = False,
) -> tuple[str, SpecMoEMLXStats]:
    """Greedy speculative decoding with exact GatedDeltaNet rollback and optional MoE-Spec budgeting."""
    import time

    from mlx_lm.models.cache import make_prompt_cache

    cfg = config or SpecMoEConfig()
    drf = drafter or PromptLookupDrafter()
    cascade = CascadeUtilityController(min_k=0, max_k=draft_k, initial_k=draft_k, utility_threshold=cfg.utility_threshold)

    prompt_ids = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    cache_mgr = SpeculativeHybridCacheManager(cache)

    mx.reset_peak_memory()
    # Chunked prefill (64 tokens/chunk) to prevent 24GB unified-memory activation spikes
    if tracker is not None:
        tracker.active_verify = False
    prefill_chunk = 64
    logits = None
    for pos in range(0, len(prompt_ids), prefill_chunk):
        chunk = prompt_ids[pos : pos + prefill_chunk]
        logits = model(mx.array([chunk]), cache=cache)
        mx.eval(logits, *[c.state for c in cache if hasattr(c, "state")])
    assert logits is not None
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    generated: list[int] = [next_tok]
    history: list[int] = list(prompt_ids) + [next_tok]

    t0 = time.perf_counter()
    verify_steps = 0
    total_accepted = 0
    cur_k = draft_k
    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [getattr(tokenizer, "eos_token_id", -1)])

    while len(generated) < max_tokens and next_tok not in eos_ids:
        rem = max_tokens - len(generated)
        draft_toks = drf.propose(history, min(cur_k, rem - 1)) if cur_k > 0 and rem > 1 else []

        if not draft_toks:
            # Standard 1-token decode step
            if tracker is not None:
                tracker.active_verify = False
            logits = model(mx.array([[next_tok]]), cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            generated.append(next_tok)
            history.append(next_tok)
            continue

        # Multi-token speculative verify step: [next_tok, d_0, d_1, ..., d_{K-1}]
        k_len = len(draft_toks)
        verify_input = [next_tok] + draft_toks
        cache_mgr.snapshot()

        if tracker is not None:
            tracker.active_verify = True
        logits = model(mx.array([verify_input]), cache=cache)
        if tracker is not None:
            tracker.active_verify = False

        preds = mx.argmax(logits[0], axis=-1).tolist()  # length k_len + 1

        # Greedy verification: find longest matching prefix
        n_match = 0
        for i in range(k_len):
            if preds[i] == draft_toks[i]:
                n_match += 1
            else:
                break

        bonus_tok = int(preds[n_match])
        accepted_seq = draft_toks[:n_match] + [bonus_tok]
        n_new = len(accepted_seq)
        verify_steps += 1
        total_accepted += n_new

        # Exact hybrid cache commit / rollback:
        # `verify_input` had `k_len + 1` tokens; we keep `n_match + 1` of them (`next_tok` + `draft_toks[:n_match]`).
        # `bonus_tok` will be fed as the first token of the next iteration.
        committed = cache_mgr.commit_or_rollback(
            n_accepted=n_match + 1,
            total_verified=k_len + 1,
            gdn_replay_fn=None,
        )
        if not committed:
            # Replay only the accepted prefix `[next_tok] + draft_toks[:n_match]` to restore exact GDN state
            _ = model(mx.array([verify_input[: n_match + 1]]), cache=cache)

        for tok_id in accepted_seq:
            generated.append(tok_id)
            history.append(tok_id)
            next_tok = tok_id
            if len(generated) >= max_tokens or tok_id in eos_ids:
                break

        if use_cascade and tracker is not None and tracker.raw_unique_samples:
            cur_k = cascade.observe(
                accepted_tokens=n_new,
                unique_experts=tracker.raw_unique_samples[-1],
                base_top_k=8,
            )

    dt = time.perf_counter() - t0
    peak_gib = mx.get_peak_memory() / (1024.0**3)
    raw_mean = (
        sum(tracker.raw_unique_samples) / len(tracker.raw_unique_samples)
        if tracker and tracker.raw_unique_samples
        else 0.0
    )
    bud_mean = (
        sum(tracker.budgeted_unique_samples) / len(tracker.budgeted_unique_samples)
        if tracker and tracker.budgeted_unique_samples
        else 0.0
    )
    stats = SpecMoEMLXStats(
        tokens_generated=len(generated),
        elapsed_s=round(dt, 3),
        tok_s=round(len(generated) / max(1e-6, dt), 2),
        verify_steps=verify_steps,
        total_accepted=total_accepted,
        mean_accepted_per_step=round(total_accepted / max(1, verify_steps), 2),
        mean_unique_experts_raw=round(raw_mean, 1),
        mean_unique_experts_budgeted=round(bud_mean, 1),
        peak_memory_gib=round(peak_gib, 2),
    )
    return tokenizer.decode(generated), stats
