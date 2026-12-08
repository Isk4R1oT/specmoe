"""Unit tests for SpecMoE-MLX DFlash2 parallel block-diffusion drafter."""
from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from specmoe.mlx_dflash2 import (  # noqa: E402
    CandidateSelector,
    DFlash2Config,
    DFlash2DraftModule,
    GroupedDynamicCausalConv,
)


def test_grouped_dynamic_causal_conv_shapes() -> None:
    conv = GroupedDynamicCausalConv(hidden_size=64, kernel_size=2, group_size=16)
    x = mx.random.normal((1, 8, 64))
    prepped, dyn_post = conv.prepare(x)
    out = conv.finish(prepped, dyn_post)
    mx.eval(prepped, out)
    assert prepped.shape == (1, 8, 64)
    assert out.shape == (1, 8, 64)


def test_candidate_selector_greedy_path_shape() -> None:
    cfg = DFlash2Config(
        hidden_size=32,
        vocab_size=64,
        selector_rank=8,
        selector_top_k=4,
    )
    sel = CandidateSelector(cfg)
    h = mx.random.normal((1, 7, 32))
    logits = mx.random.normal((1, 7, 64))
    anchor = mx.array([5], dtype=mx.int32)
    path = sel.select_greedy(h, logits, anchor)
    mx.eval(path)
    assert path.shape == (1, 7)


def test_dflash2_draft_module_forward_shapes() -> None:
    cfg = DFlash2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=8,
        target_layer_ids=[0, 1],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        use_swa=False,
    )
    mod = DFlash2DraftModule(cfg)
    from mlx_lm.models.cache import KVCache

    caches = [KVCache() for _ in range(2)]
    x = mx.random.normal((1, 8, 64))
    target_h = mx.random.normal((1, 5, 2 * 64))
    x_ctx = mod.hidden_norm(mod.fc(target_h))
    for layer, c in zip(mod.layers, caches, strict=True):
        x = layer(x, x_ctx, mod.rope, c)
    h_prop = mod.norm(x)[:, 1:, :]
    mx.eval(h_prop)
    assert h_prop.shape == (1, 7, 64)
    assert caches[0].offset == 5
