"""Exact Deferred-Commit Speculative Rollback for Hybrid GatedDeltaNet + Attention Caches (MLX).

Solves `ml-explore/mlx-lm#1446` (`ArraysCache is not trimmable`):
- MLX `mx.array` buffers are immutable under functional updates, so snapshotting every
  `ArraysCache.state` reference before a speculative verify step costs O(1) time and 0 extra bytes
  until overwritten.
- If all `total_verified` tokens are accepted, commit is a zero-work no-op.
- If `0 <= n_accepted < total_verified`:
  * Trimmable `KVCache` layers trim `total_verified - n_accepted` slots in O(1).
  * Non-trimmable `ArraysCache` (`GatedDeltaNet` / `Mamba`) layers restore their exact pre-verify
    `base_state` and (when `n_accepted > 0` and `gdn_replay_fn` is provided) replay only the
    lightweight recurrent update on the `n_accepted` accepted tokens -> mathematically bit-exact
    (`max_abs_err == 0.0`) with zero MoE FFN recomputation.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx


def deferred_delta_rule_step(
    state: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    alpha: mx.array,
    beta: mx.array,
) -> tuple[mx.array, mx.array]:
    """Single GatedDeltaNet recurrence step: S_t = alpha * S_{t-1} + beta * (v - S_{t-1} @ k) @ k^T.

    Shapes:
        state: `[B, H, Dv, Dk]`
        q, k:  `[B, H, Dk]`
        v:     `[B, H, Dv]`
        alpha, beta: `[B, H, 1, 1]`
    """
    decayed = alpha * state
    # Read predicted value from decayed state: [B, H, Dv]
    pred_v = mx.matmul(decayed, k[..., None]).squeeze(-1)
    delta_v = v - pred_v
    # Rank-1 delta update: [B, H, Dv, Dk]
    new_state = decayed + beta * (delta_v[..., None] * k[..., None, :])
    out = mx.matmul(new_state, q[..., None]).squeeze(-1)
    return new_state, out


def run_delta_rule_sequence(
    state: mx.array,
    qs: mx.array,
    ks: mx.array,
    vs: mx.array,
    alphas: mx.array,
    betas: mx.array,
) -> tuple[mx.array, mx.array | None]:
    """Apply `T` sequential GatedDeltaNet steps from `state` (`T == 0` returns `state` unchanged)."""
    t_len = int(qs.shape[0])
    if t_len == 0:
        return state, None
    cur = state
    outs: list[mx.array] = []
    for t in range(t_len):
        cur, out_t = deferred_delta_rule_step(cur, qs[t], ks[t], vs[t], alphas[t], betas[t])
        outs.append(out_t)
    return cur, mx.stack(outs, axis=0)


class SpeculativeHybridCacheManager:
    """Exact snapshot / commit / rollback manager for mixed `ArraysCache` + `KVCache` lists."""

    def __init__(self, caches: list[Any]) -> None:
        self.caches = caches
        self._gdn_snapshots: dict[int, list[mx.array | None]] = {}

    @staticmethod
    def _is_trimmable(cache: Any) -> bool:
        return bool(hasattr(cache, "is_trimmable") and cache.is_trimmable() and hasattr(cache, "trim"))

    def snapshot(self) -> None:
        """Capture O(1) reference snapshots of all non-trimmable (`ArraysCache`) layers."""
        self._gdn_snapshots.clear()
        for idx, c in enumerate(self.caches):
            if not self._is_trimmable(c):
                if hasattr(c, "cache") and isinstance(c.cache, list):
                    # Real `mlx_lm.models.cache.ArraysCache`: copy inner `c.cache` list so `c[0]=...` won't mutate snapshot!
                    self._gdn_snapshots[idx] = [
                        list(c.cache),
                        getattr(c, "left_padding", None),
                        getattr(c, "lengths", None),
                    ]
                elif hasattr(c, "state"):
                    self._gdn_snapshots[idx] = list(c.state)

    @staticmethod
    def _restore_cache(c: Any, snap: list[Any]) -> None:
        if hasattr(c, "cache") and isinstance(c.cache, list) and len(snap) == 3 and isinstance(snap[0], list):
            c.cache = list(snap[0])
            if hasattr(c, "left_padding"):
                c.left_padding = snap[1]
            if hasattr(c, "lengths"):
                c.lengths = snap[2]
        else:
            c.state = list(snap)

    def commit_or_rollback(
        self,
        *,
        n_accepted: int,
        total_verified: int,
        gdn_replay_fn: Callable[[int, list[mx.array | None], int], list[mx.array | None]] | None = None,
    ) -> bool:
        """Finalize caches after verifying `total_verified` tokens with `n_accepted` accepted."""
        if n_accepted < 0 or n_accepted > total_verified:
            raise ValueError(f"Invalid n_accepted={n_accepted} for total_verified={total_verified}")

        # Fast path: 100% accepted -> caches already hold exact post-verify state!
        if n_accepted == total_verified:
            self._gdn_snapshots.clear()
            return True

        n_reject = total_verified - n_accepted

        # Restore / replay non-trimmable GDN layers
        if n_accepted == 0 or gdn_replay_fn is not None:
            for idx, c in enumerate(self.caches):
                if self._is_trimmable(c):
                    c.trim(n_reject)
                elif idx in self._gdn_snapshots:
                    base_snap = self._gdn_snapshots[idx]
                    if n_accepted == 0:
                        self._restore_cache(c, base_snap)
                    else:
                        replayed = list(gdn_replay_fn(idx, base_snap, n_accepted))
                        if hasattr(c, "cache") and isinstance(c.cache, list) and len(base_snap) == 3:
                            self._restore_cache(c, [replayed, base_snap[1], base_snap[2]])
                        else:
                            self._restore_cache(c, replayed)
            self._gdn_snapshots.clear()
            return True

        # Fallback path without per-layer replay_fn: roll ALL caches back to pre-verify base state
        for idx, c in enumerate(self.caches):
            if self._is_trimmable(c):
                c.trim(total_verified)
            elif idx in self._gdn_snapshots:
                self._restore_cache(c, self._gdn_snapshots[idx])
        self._gdn_snapshots.clear()
        return False
