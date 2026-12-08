"""Tests for exact Deferred-Commit Rollback of GatedDeltaNet (ArraysCache) on MLX."""
from __future__ import annotations

import mlx.core as mx
import pytest

from specmoe.mlx_gdn_rollback import (
    SpeculativeHybridCacheManager,
    deferred_delta_rule_step,
    run_delta_rule_sequence,
)


class _DummyArraysCache:
    """Minimal replica of `mlx_lm.models.cache.ArraysCache` for unit testing."""

    def __init__(self, state: list[mx.array | None]) -> None:
        self.state = list(state)

    def __getitem__(self, idx: int) -> mx.array | None:
        return self.state[idx]

    def __setitem__(self, idx: int, val: mx.array | None) -> None:
        self.state[idx] = val

    def is_trimmable(self) -> bool:
        return False


class _DummyKVCache:
    """Minimal replica of `mlx_lm.models.cache.KVCache`."""

    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(n, self.offset)
        self.offset -= n
        return n


@pytest.mark.parametrize("n_accepted", [0, 3, 8])
def test_exact_gdn_rollback_bit_identical(n_accepted: int) -> None:
    mx.random.seed(123)
    b, h, dk, dv = 1, 8, 32, 32
    k_draft = 8

    # Initial recurrent state S_base after prefix
    s_base = mx.random.normal((b, h, dv, dk)) * 0.1
    conv_base = mx.random.normal((b, 3, 16)) * 0.1
    mx.eval(s_base, conv_base)

    # Draft inputs for K tokens
    qs = mx.random.normal((k_draft, b, h, dk)) * 0.2
    ks = mx.random.normal((k_draft, b, h, dk)) * 0.2
    ks = ks / (mx.linalg.norm(ks, axis=-1, keepdims=True) + 1e-6)
    vs = mx.random.normal((k_draft, b, h, dv)) * 0.2
    alphas = mx.sigmoid(mx.random.normal((k_draft, b, h, 1, 1)))
    betas = mx.sigmoid(mx.random.normal((k_draft, b, h, 1, 1)))
    mx.eval(qs, ks, vs, alphas, betas)

    # Ground truth: run ONLY the `n_accepted` tokens from `s_base`
    s_ref, _ = run_delta_rule_sequence(s_base, qs[:n_accepted], ks[:n_accepted], vs[:n_accepted], alphas[:n_accepted], betas[:n_accepted])
    mx.eval(s_ref)

    # Speculative path: snapshot -> run all K=8 tokens -> rollback/commit `n_accepted`
    gdn_cache = _DummyArraysCache([conv_base, s_base])
    kv_cache = _DummyKVCache(offset=10)
    mgr = SpeculativeHybridCacheManager([gdn_cache, kv_cache])

    mgr.snapshot()
    # Simulate verify forward mutating both caches across K=8 tokens
    s_spec, _ = run_delta_rule_sequence(gdn_cache[1], qs, ks, vs, alphas, betas)
    gdn_cache[1] = s_spec
    gdn_cache[0] = conv_base + 1.0
    kv_cache.offset += k_draft

    def _replay_gdn(layer_idx: int, base_state: list[mx.array | None], accepted: int) -> list[mx.array | None]:
        assert layer_idx == 0
        new_s, _ = run_delta_rule_sequence(
            base_state[1], qs[:accepted], ks[:accepted], vs[:accepted], alphas[:accepted], betas[:accepted]
        )
        return [base_state[0], new_s]

    mgr.commit_or_rollback(n_accepted=n_accepted, total_verified=k_draft, gdn_replay_fn=_replay_gdn)
    mx.eval(gdn_cache[1])

    max_err = float(mx.max(mx.abs(gdn_cache[1] - s_ref)).item())
    assert max_err == 0.0
    assert kv_cache.offset == 10 + n_accepted
    if n_accepted == 0:
        assert float(mx.max(mx.abs(gdn_cache[0] - conv_base)).item()) == 0.0


def test_single_deferred_delta_rule_step_shapes() -> None:
    s = mx.zeros((1, 4, 16, 16))
    q = mx.ones((1, 4, 16))
    k = mx.ones((1, 4, 16)) * 0.25
    v = mx.ones((1, 4, 16))
    a = mx.full((1, 4, 1, 1), 0.9)
    beta = mx.full((1, 4, 1, 1), 0.5)
    s_new, out = deferred_delta_rule_step(s, q, k, v, a, beta)
    mx.eval(s_new, out)
    assert s_new.shape == (1, 4, 16, 16)
    assert out.shape == (1, 4, 16)
