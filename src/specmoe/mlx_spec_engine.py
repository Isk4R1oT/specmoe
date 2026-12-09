"""SpecMoE-MLX: Expert-Budgeted Speculative Verification & Hybrid GatedDeltaNet Rollback on Apple Silicon."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from specmoe.config import SpecMoEConfig
from specmoe.fr_vocab_and_gate import StaircaseConfidenceGate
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


class NeuralModelDrafter:
    """Model-agnostic neural draft model wrapper with exact hybrid GDN+KV rollback.

    Works with ANY smaller `mlx-lm` draft model sharing the target tokenizer
    (e.g. `Qwen3.5-0.8B-4bit` for `Qwen3.5/3.6`, `Llama-3.2-1B` for `Llama`, etc.).
    """

    def __init__(self, draft_model: nn.Module) -> None:
        self.model = draft_model
        self.tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
        patch_any_moe_for_specmoe(self.model, self.tracker)
        self.cache: list[Any] = []
        self.cache_mgr: SpeculativeHybridCacheManager | None = None

    def prefill(self, prompt_ids: list[int], chunk_size: int = 128) -> None:
        from mlx_lm.models.cache import make_prompt_cache

        self.cache = make_prompt_cache(self.model)
        self.cache_mgr = SpeculativeHybridCacheManager(self.cache)
        self.tracker.active_verify = False
        for pos in range(0, len(prompt_ids), chunk_size):
            out = self.model(mx.array([prompt_ids[pos : pos + chunk_size]]), cache=self.cache)
            mx.eval(out, *[c.state for c in self.cache if hasattr(c, "state")])

    def propose(self, last_token: int, k: int) -> list[int]:
        """Autoregressively draft `k` greedy tokens from the draft model, snapshotting cache before drafting."""
        if k <= 0 or self.cache_mgr is None:
            return []
        self.cache_mgr.snapshot()
        self.tracker.active_verify = False
        cur = last_token
        draft: list[int] = []
        for _ in range(k):
            logits = self.model(mx.array([[cur]]), cache=self.cache)
            cur = int(mx.argmax(logits[0, -1, :]).item())
            draft.append(cur)
        return draft

    def sync_after_verify(self, accepted_input: list[int], total_drafted: int, n_matched: int) -> None:
        """Align draft model cache with the target's accepted prefix (`accepted_input` = `[last_tok] + draft[:n_matched]`)."""
        if self.cache_mgr is None:
            return
        # Draft ran `total_drafted` single-token steps (`[last_tok, d_0, ..., d_{K-2}]`).
        # If `n_matched == total_drafted - 1`, draft cache is already exact; otherwise roll back to snapshot and replay.
        if n_matched + 1 == total_drafted:
            return
        self.cache_mgr.commit_or_rollback(n_accepted=0, total_verified=total_drafted, gdn_replay_fn=None)
        if accepted_input:
            self.tracker.active_verify = False
            out = self.model(mx.array([accepted_input]), cache=self.cache)
            mx.eval(out, *[c.state for c in self.cache if hasattr(c, "state")])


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
    """Mutable per-step controller injected into patched MoE & GatedDeltaNet blocks (zero-fork)."""

    def __init__(self, config: SpecMoEConfig) -> None:
        self.config = config
        self.active_verify = False
        self.raw_unique_samples: list[int] = []
        self.budgeted_unique_samples: list[int] = []
        self.record_unique_stats = False
        # Per-layer saved GDN inputs during active_verify for Zero-Replay Exact Rollback
        self.gdn_records: dict[int, tuple[Any, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]] = {}


class _SpecGDNZeroReplayWrapper(nn.Module):
    """Zero-fork wrapper around any GatedDeltaNet layer recording tiny verify inputs for O(1) exact rollback."""

    def __init__(self, orig_gdn: nn.Module, layer_idx: int, tracker: SpecMoEVerifyTracker) -> None:
        super().__init__()
        self.orig = orig_gdn
        self.layer_idx = layer_idx
        self.tracker = tracker

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        if not self.tracker.active_verify or cache is None:
            return self.orig(inputs, mask=mask, cache=cache)

        from mlx_lm.models.gated_delta import gated_delta_update
        from mlx_lm.models.qwen3_5 import normalize_qk

        gdn = self.orig
        b_sz, s_len, _ = inputs.shape
        if getattr(gdn, "sharding_group", None) is not None:
            from mlx.nn.layers.distributed import sum_gradients

            inputs = sum_gradients(gdn.sharding_group)(inputs)

        qkv = gdn.in_proj_qkv(inputs)
        z = gdn.in_proj_z(inputs).reshape(b_sz, s_len, gdn.num_v_heads, gdn.head_v_dim)
        b_gate = gdn.in_proj_b(inputs)
        a_gate = gdn.in_proj_a(inputs)

        conv_state = (
            cache[0]
            if cache[0] is not None
            else mx.zeros((b_sz, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=inputs.dtype)
        )
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        n_keep = gdn.conv_kernel_size - 1
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(gdn.conv1d(conv_input))

        q, k, v = [
            t.reshape(b_sz, s_len, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
                [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
                strict=False,
            )
        ]
        base_state = cache[1]
        q, k = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)

        # Save lightweight references for zero-replay exact rollback (0 full-model replays!)
        self.tracker.gdn_records[self.layer_idx] = (gdn, conv_input, q, k, v, a_gate, b_gate, base_state)

        out, state = gated_delta_update(
            q, k, v, a_gate, b_gate, gdn.A_log, gdn.dt_bias, base_state, mask, use_kernel=True
        )
        cache[1] = state
        if hasattr(cache, "advance"):
            cache.advance(s_len)
        out = gdn.norm(out, z)
        return gdn.out_proj(out.reshape(b_sz, s_len, -1))


def replay_recorded_gdn_layer(
    tracker: SpecMoEVerifyTracker,
    layer_idx: int,
    base_state_list: list[mx.array | None],
    n_accepted: int,
) -> list[mx.array | None]:
    """Bit-exact zero-MoE-replay rollback for a recorded GatedDeltaNet layer."""
    rec = tracker.gdn_records.get(layer_idx)
    if rec is None:
        return list(base_state_list)
    from mlx_lm.models.gated_delta import gated_delta_update

    gdn, conv_input, q, k, v, a_gate, b_gate, base_state = rec
    n_keep = gdn.conv_kernel_size - 1
    new_conv = mx.contiguous(conv_input[:, n_accepted : n_accepted + n_keep, :])
    _, new_state = gated_delta_update(
        q[:, :n_accepted],
        k[:, :n_accepted],
        v[:, :n_accepted],
        a_gate[:, :n_accepted],
        b_gate[:, :n_accepted],
        gdn.A_log,
        gdn.dt_bias,
        base_state,
        None,
        use_kernel=True,
    )
    return [new_conv, new_state]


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

        if hasattr(self.orig.switch_mlp, "forward_weighted"):
            y = self.orig.switch_mlp.forward_weighted(x, inds, scores)
        else:
            y = self.orig.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)

        if hasattr(self.orig, "shared_expert") and self.orig.shared_expert is not None:
            shared_y = self.orig.shared_expert(x)
            if hasattr(self.orig, "shared_expert_gate") and self.orig.shared_expert_gate is not None:
                shared_y = mx.sigmoid(self.orig.shared_expert_gate(x)) * shared_y
            y = y + shared_y
        return y


def patch_any_moe_for_specmoe(model: nn.Module, tracker: SpecMoEVerifyTracker) -> tuple[int, int]:
    """Model-agnostic zero-fork patch for ANY MLX MoE model (Qwen3/3.5/3.6, DeepSeek, Mixtral, Nemotron).

    Discovers all MoE layers (`switch_mlp` + `gate`) and any hybrid `GatedDeltaNet` layers
    (`linear_attn` with `in_proj_qkv` + `A_log`), returning `(num_moe_patched, num_gdn_patched)`.
    """
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", [])
    moe_patched = 0
    gdn_patched = 0

    for l_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if (
            mlp is not None
            and not isinstance(mlp, _SpecMoEBlockWrapper)
            and hasattr(mlp, "switch_mlp")
            and hasattr(mlp, "gate")
        ):
            layer.mlp = _SpecMoEBlockWrapper(mlp, tracker)
            moe_patched += 1

        lin_attn = getattr(layer, "linear_attn", None)
        if (
            lin_attn is not None
            and not isinstance(lin_attn, _SpecGDNZeroReplayWrapper)
            and hasattr(lin_attn, "in_proj_qkv")
            and hasattr(lin_attn, "A_log")
        ):
            layer.linear_attn = _SpecGDNZeroReplayWrapper(lin_attn, l_idx, tracker)
            gdn_patched += 1

    return moe_patched, gdn_patched


def patch_qwen3_moe_for_specmoe(model: nn.Module, tracker: SpecMoEVerifyTracker) -> int:
    """Backward-compatible alias for `patch_any_moe_for_specmoe` returning MoE layer count."""
    moe_n, _ = patch_any_moe_for_specmoe(model, tracker)
    return moe_n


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
    neural_drafter: NeuralModelDrafter | None = None,
    dflash2_drafter: Any | None = None,
    confidence_gate: StaircaseConfidenceGate | None = None,
    use_cascade: bool = False,
) -> tuple[str, SpecMoEMLXStats]:
    """Greedy speculative decoding with Zero-Replay GatedDeltaNet rollback, FR-Prompt DFlash2, Confidence Gate, and MoE-Spec."""
    import time

    from mlx_lm.models.cache import make_prompt_cache

    cfg = config or SpecMoEConfig()
    drf = (
        drafter
        if drafter is not None
        else (PromptLookupDrafter() if (neural_drafter is None and dflash2_drafter is None) else None)
    )
    cascade = CascadeUtilityController(min_k=0, max_k=draft_k, initial_k=draft_k, utility_threshold=cfg.utility_threshold)

    prompt_ids = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    cache_mgr = SpeculativeHybridCacheManager(cache)

    mx.reset_peak_memory()
    # Chunked prefill (64 tokens/chunk) to prevent 24GB unified-memory activation spikes
    if tracker is not None:
        tracker.active_verify = False
    if dflash2_drafter is not None and draft_k > 0:
        dflash2_drafter.reset_cache()
        if hasattr(dflash2_drafter, "update_context_tokens"):
            dflash2_drafter.update_context_tokens(prompt_ids)
        dflash2_drafter.set_capture(True)

    prefill_chunk = 64
    logits = None
    prefill_hiddens: list[mx.array] = []
    for pos in range(0, len(prompt_ids), prefill_chunk):
        chunk = prompt_ids[pos : pos + prefill_chunk]
        logits = model(mx.array([chunk]), cache=cache)
        if dflash2_drafter is not None and draft_k > 0:
            h_chunk = dflash2_drafter.pop_captured_hidden()
            mx.eval(logits, h_chunk, *[c.state for c in cache if hasattr(c, "state")])
            prefill_hiddens.append(h_chunk)
        else:
            mx.eval(logits, *[c.state for c in cache if hasattr(c, "state")])
    assert logits is not None
    pending_dflash_hidden: mx.array | None = (
        mx.concatenate(prefill_hiddens, axis=1) if prefill_hiddens else None
    )
    if neural_drafter is not None and draft_k > 0:
        neural_drafter.prefill(prompt_ids)
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    if dflash2_drafter is not None and draft_k > 0 and hasattr(dflash2_drafter, "update_context_tokens"):
        dflash2_drafter.update_context_tokens([next_tok])
    generated: list[int] = [next_tok]
    history: list[int] = list(prompt_ids) + [next_tok]

    t0 = time.perf_counter()
    verify_steps = 0
    total_accepted = 0
    cur_k = draft_k
    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [getattr(tokenizer, "eos_token_id", -1)])

    while len(generated) < max_tokens and next_tok not in eos_ids:
        rem = max_tokens - len(generated)
        k_req = min(cur_k, rem - 1) if cur_k > 0 and rem > 1 else 0
        used_neural = False
        draft_toks: list[int] = []
        draft_margins: list[float] = []
        if k_req > 0 and dflash2_drafter is not None and pending_dflash_hidden is not None:
            if hasattr(dflash2_drafter, "propose_with_margins"):
                draft_toks, draft_margins = dflash2_drafter.propose_with_margins(
                    next_tok, pending_dflash_hidden, block_size=k_req + 1
                )
            else:
                draft_toks = dflash2_drafter.propose(next_tok, pending_dflash_hidden, block_size=k_req + 1)
            pending_dflash_hidden = None
            if confidence_gate is not None and draft_margins:
                k_trunc = confidence_gate.select_prefix_length(draft_margins)
                draft_toks = draft_toks[:k_trunc]
                draft_margins = draft_margins[:k_trunc]
        if not draft_toks and k_req > 0 and drf is not None:
            draft_toks = drf.propose(history, k_req)
        if not draft_toks and k_req > 0 and neural_drafter is not None:
            draft_toks = neural_drafter.propose(next_tok, k_req)
            used_neural = True

        if not draft_toks:
            # Standard 1-token decode step
            if tracker is not None:
                tracker.active_verify = False
            logits = model(mx.array([[next_tok]]), cache=cache)
            if dflash2_drafter is not None and draft_k > 0:
                pending_dflash_hidden = dflash2_drafter.pop_captured_hidden()
            if neural_drafter is not None and draft_k > 0:
                _ = neural_drafter.model(mx.array([[next_tok]]), cache=neural_drafter.cache)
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

        if confidence_gate is not None and draft_margins:
            confidence_gate.observe_verification(draft_margins, n_match)

        if dflash2_drafter is not None and draft_k > 0:
            if hasattr(dflash2_drafter, "update_context_tokens"):
                dflash2_drafter.update_context_tokens(accepted_seq)
            pending_dflash_hidden = dflash2_drafter.pop_captured_hidden(n_keep=n_match + 1)

        # Exact hybrid cache commit / rollback:
        # With Zero-Replay GDN records, partial acceptance replays ONLY the tiny recurrent state
        # (0 full-model replays, 0 MoE FFN recomputation)!
        gdn_fn = (
            (lambda li, base_st, n_acc: replay_recorded_gdn_layer(tracker, li, base_st, n_acc))
            if (tracker is not None and tracker.gdn_records)
            else None
        )
        committed = cache_mgr.commit_or_rollback(
            n_accepted=n_match + 1,
            total_verified=k_len + 1,
            gdn_replay_fn=gdn_fn,
        )
        if tracker is not None:
            tracker.gdn_records.clear()
        if not committed:
            if dflash2_drafter is not None:
                dflash2_drafter.set_capture(False)
            _ = model(mx.array([verify_input[: n_match + 1]]), cache=cache)
            if dflash2_drafter is not None and draft_k > 0:
                dflash2_drafter.set_capture(True)

        if neural_drafter is not None and draft_k > 0:
            if used_neural:
                neural_drafter.sync_after_verify(verify_input[: n_match + 1], k_len, n_match)
            else:
                # Lookup drafted this step: advance neural drafter cache by the accepted tokens
                out_d = neural_drafter.model(mx.array([verify_input[: n_match + 1]]), cache=neural_drafter.cache)
                mx.eval(out_d, *[c.state for c in neural_drafter.cache if hasattr(c, "state")])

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
    if dflash2_drafter is not None:
        dflash2_drafter.set_capture(False)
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
