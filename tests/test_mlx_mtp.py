"""Unit tests for model-agnostic NativeMTPDrafter (closing mlx-lm#1462) and FR-Sliced head."""
from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from specmoe.mlx_mtp import MTPConfig, MTPDraftModule, NativeMTPDrafter  # noqa: E402


class _DummyInner(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.norm = nn.RMSNorm(hidden)


class _DummyTarget(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 64) -> None:
        super().__init__()
        self.model = _DummyInner(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def __call__(self, toks: mx.array) -> mx.array:
        h = self.model.norm(self.model.embed_tokens(toks))
        return self.lm_head(h)


def test_native_mtp_drafter_captures_hidden_slices_vocab_and_chains_tokens() -> None:
    mx.random.seed(11)
    target = _DummyTarget(vocab=512, hidden=64)
    mx.eval(target.parameters())

    cfg = MTPConfig(
        base_model_type="generic",
        hidden_size=64,
        intermediate_size=128,
        num_mtp_layers=1,
        vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    mtp_mod = MTPDraftModule(cfg, use_generic_layers=True)
    mx.eval(mtp_mod.parameters())

    drafter = NativeMTPDrafter(mtp_mod, target, fr_vocab_size=128)
    drafter.update_context_tokens([5, 10, 400, 499])
    assert drafter.sliced_head.index.active_size == 130

    drafter.set_capture(True)
    _ = target(mx.array([[5, 10, 400]], dtype=mx.int32))
    h_cap = drafter.pop_captured_hidden()
    assert h_cap.shape == (1, 3, 64)

    toks, margins = drafter.propose_with_margins(last_token=400, accepted_hidden=h_cap, block_size=4)
    assert len(toks) == 3
    assert len(margins) == 3
    assert all(0 <= t < 512 for t in toks)
    assert all(m >= 0.0 for m in margins)


def test_sanitize_mtp_weights_handles_qwen_and_deepseek_keys() -> None:
    dummy = mx.zeros((4, 4))
    raw = {
        "mtp.enorm.weight": dummy,
        "mtp.hnorm.weight": dummy,
        "mtp.eh_proj.weight": dummy,
        "model.mtp.layers.0.input_layernorm.weight": dummy,
        "lm_head.weight": dummy,
    }
    clean = NativeMTPDrafter.sanitize_mtp_weights(raw)
    assert "pre_fc_norm_embedding.weight" in clean
    assert "pre_fc_norm_hidden.weight" in clean
    assert "fc.weight" in clean
    assert "layers.0.input_layernorm.weight" in clean
    assert "lm_head.weight" not in clean
