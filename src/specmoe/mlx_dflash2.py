"""Model-agnostic DFlash2 Block-Diffusion Parallel Drafter for SpecMoE-MLX.

Drafts an entire block of `block_size - 1` coherent tokens (e.g. 7 tokens) in ONE
single lightweight non-causal forward pass (~3-5 ms on Apple Silicon), conditioned on
captured target hidden states and sharing the target model's `embed_tokens` and `lm_head`.

Pairs directly with `SpecMoE` Expert-Budgeted Verification (`MoE-Spec`) and
Zero-Replay Exact `GatedDeltaNet` Rollback (`ArraysCache`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import KVCache, RotatingKVCache

from specmoe.fr_vocab_and_gate import FRPromptVocabIndex


@dataclass
class DFlash2Config:
    """Configuration parsed from a DFlash2 `config.json`."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 6
    vocab_size: int = 248320
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262144
    rope_theta: float = 10000000.0
    block_size: int = 8
    mask_token_id: int = 248077
    target_layer_ids: list[int] = field(default_factory=lambda: [1, 6, 11, 16, 22, 27, 32, 37])
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    use_swa: bool = True
    swa_window_size: int = 2048
    quantization: dict[str, Any] | None = None

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> DFlash2Config:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        df = raw.get("dflash_config", {})
        rope_p = raw.get("rope_parameters") or {}
        return cls(
            hidden_size=int(raw.get("hidden_size", 2048)),
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 6)),
            vocab_size=int(raw.get("vocab_size", 248320)),
            num_attention_heads=int(raw.get("num_attention_heads", 32)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 262144)),
            rope_theta=float(rope_p.get("rope_theta", raw.get("rope_theta", 10000000.0))),
            block_size=int(raw.get("block_size", df.get("block_size", 8))),
            mask_token_id=int(df.get("mask_token_id", 248077)),
            target_layer_ids=[int(i) for i in df.get("target_layer_ids", [1, 6, 11, 16, 22, 27, 32, 37])],
            conv_kernel_size=int(df.get("conv_kernel_size", 2)),
            conv_group_size=int(df.get("conv_group_size", 16)),
            selector_rank=int(df.get("selector_rank", 256)),
            selector_top_k=int(df.get("selector_top_k", 16)),
            use_swa=bool(df.get("use_swa", True)),
            swa_window_size=int(df.get("swa_window_size", 2048)),
            quantization=raw.get("quantization") or raw.get("quantization_config"),
        )


def _grouped_dynamic_conv(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    bsz, seq_len, h_dim = hidden.shape
    groups = h_dim // group_size
    blocks = hidden.reshape(bsz, seq_len, groups, group_size)
    n_taps = int(base.shape[0])
    dyn = dynamic.reshape(bsz, seq_len, n_taps, groups, 1)
    k0 = base[0].reshape(1, 1, groups, group_size).astype(hidden.dtype)
    out = (k0 + dyn[:, :, 0]) * blocks
    if n_taps == 2:
        if seq_len > 1:
            k1 = base[1].reshape(1, 1, groups, group_size).astype(hidden.dtype)
            tap1 = (k1 + dyn[:, 1:, 1]) * blocks[:, :-1]
            out = mx.concatenate([out[:, :1], out[:, 1:] + tap1], axis=1)
        return out.reshape(hidden.shape)
    for off in range(1, n_taps):
        vals = mx.concatenate([mx.zeros_like(blocks[:, :off]), blocks[:, :-off]], axis=1)
        kern = base[off].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        out = out + (kern + dyn[:, :, off]) * vals
    return out.reshape(hidden.shape)


class GroupedDynamicCausalConv(nn.Module):
    """DFlash2 two-tap grouped dynamic depthwise convolution."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * groups, bias=False)

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = int(hidden.shape[-1]) // self.group_size
        dyn = self.kernel_projection(hidden).reshape(*hidden.shape[:-1], 2, self.kernel_size, groups)
        prepped = _grouped_dynamic_conv(hidden, dyn[..., 0, :, :], self.base_kernel[0], self.group_size)
        return prepped, dyn[..., 1, :, :]

    def finish(self, hidden: mx.array, dyn_post: mx.array) -> mx.array:
        return _grouped_dynamic_conv(hidden, dyn_post, self.base_kernel[1], self.group_size)


class DFlash2Attention(nn.Module):
    """Non-causal block-diffusion attention with cached target context K/V."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        dim = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def __call__(self, x: mx.array, x_ctx: mx.array, rope: nn.RoPE, cache: Any) -> mx.array:
        bsz, l_len, _ = x.shape
        s_len = int(x_ctx.shape[1])

        q = self.q_norm(self.q_proj(x).reshape(bsz, l_len, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        x_kv = mx.concatenate([x_ctx, x], axis=1)
        k_all = self.k_norm(self.k_proj(x_kv).reshape(bsz, s_len + l_len, self.n_kv_heads, self.head_dim)).transpose(
            0, 2, 1, 3
        )
        v_all = self.v_proj(x_kv).reshape(bsz, s_len + l_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_ctx, k_prop = k_all[:, :, :s_len, :], k_all[:, :, s_len:, :]
        v_ctx, v_prop = v_all[:, :, :s_len, :], v_all[:, :, s_len:, :]

        off = int(cache.offset)
        k_ctx = rope(k_ctx, offset=off)
        q = rope(q, offset=off + s_len)
        k_prop = rope(k_prop, offset=off + s_len)

        keys, values = cache.update_and_fetch(k_ctx, v_ctx)
        keys = mx.concatenate([keys, k_prop], axis=2)
        values = mx.concatenate([values, v_prop], axis=2)

        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=None)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(bsz, l_len, -1))


class _SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    """Single DFlash2 decoder block with grouped dynamic convs around attention and MLP."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.self_attn = DFlash2Attention(cfg)
        self.mlp = _SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention_conv = GroupedDynamicCausalConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.mlp_conv = GroupedDynamicCausalConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)

    def __call__(self, x: mx.array, x_ctx: mx.array, rope: nn.RoPE, cache: Any) -> mx.array:
        h, k_post = self.attention_conv.prepare(self.input_layernorm(x))
        x = x + self.attention_conv.finish(self.self_attn(h, x_ctx, rope, cache), k_post)
        h, k_post = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return x + self.mlp_conv.finish(self.mlp(h), k_post)


class CandidateSelector(nn.Module):
    """Low-rank bilinear pairwise transition path selector over unary top-K candidates."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.predecessor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.successor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)

    def select_greedy(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_id: mx.array,
        vocab_map: mx.array | None = None,
    ) -> mx.array:
        path, _ = self.select_greedy_with_margins(hidden, logits, anchor_id, vocab_map=vocab_map)
        return path

    def select_greedy_with_margins(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_id: mx.array,
        vocab_map: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Select coherent block path and return `(path_ids [B, L], top1_top2_margins [B, L])`."""
        k_eff = min(self.top_k, int(logits.shape[-1]))
        local_cands = mx.argpartition(logits, -k_eff, axis=-1)[..., -k_eff:]
        unary = mx.take_along_axis(logits, local_cands, axis=-1)
        cands = vocab_map[local_cands] if vocab_map is not None else local_cands

        h_proj = self.hidden_projection(hidden)  # [B, L, R]
        # Precompute successor codebook * h_proj across ALL L positions in one vectorized launch!
        h_succ = h_proj[:, :, None, :] * self.successor_codebook(cands)  # [B, L, k_eff, R]
        pred = anchor_id.reshape(-1)
        path: list[mx.array] = []
        margins: list[mx.array] = []
        for pos in range(int(h_proj.shape[1])):
            pred_emb = self.predecessor_codebook(pred)[:, :, None]  # [B, R, 1]
            edges = mx.matmul(h_succ[:, pos], pred_emb).squeeze(-1)  # [B, k_eff]
            scores = unary[:, pos, :] + edges  # [B, k_eff]
            if k_eff >= 2:
                top2 = mx.partition(scores, kth=-2, axis=-1)[..., -2:]
                margin_pos = (top2[..., 1] - top2[..., 0]).astype(mx.float32)
            else:
                margin_pos = mx.full((scores.shape[0],), 10.0, dtype=mx.float32)
            margins.append(margin_pos)

            best = mx.argmax(scores, axis=-1, keepdims=True)
            pred = mx.take_along_axis(cands[:, pos, :], best, axis=-1)[:, 0]
            path.append(pred)
        return mx.stack(path, axis=1), mx.stack(margins, axis=1)


class DFlash2DraftModule(nn.Module):
    """Standalone DFlash2 MLX draft model sharing target `embed_tokens` and `lm_head`."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(len(cfg.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DFlash2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(cfg)
        self.rope = nn.RoPE(cfg.head_dim, traditional=False, base=cfg.rope_theta)


class _HiddenCaptureWrapper(nn.Module):
    """Zero-fork wrapper around a target decoder layer recording its output hidden state."""

    def __init__(self, orig_layer: nn.Module, layer_idx: int, store: dict[int, mx.array]) -> None:
        super().__init__()
        self.orig = orig_layer
        self.layer_idx = layer_idx
        self.store = store
        self.enabled = False
        self.is_linear = bool(getattr(orig_layer, "is_linear", False))

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:
        out = self.orig(*args, **kwargs)
        if self.enabled:
            self.store[self.layer_idx] = out
        return out


class _FRSlicedMLXHead:
    """Zero-dequantization FR-Prompt sliced `lm_head` projector (`248K -> ~49K + prompt IDs`)."""

    def __init__(self, lm_head: Any, full_vocab_size: int, base_vocab_size: int) -> None:
        self.lm_head = lm_head
        self.index = FRPromptVocabIndex(full_vocab_size, base_vocab_size=base_vocab_size)
        self._is_quant = all(hasattr(lm_head, a) for a in ("weight", "scales", "bits", "group_size"))
        self._is_dense = (not self._is_quant) and hasattr(lm_head, "weight")

        b_sz = self.index.base_vocab_size
        if self.index.is_sliced and self._is_quant:
            self._base_w = lm_head.weight[:b_sz]
            self._base_s = lm_head.scales[:b_sz]
            self._base_b = lm_head.biases[:b_sz] if getattr(lm_head, "biases", None) is not None else None
        elif self.index.is_sliced and self._is_dense:
            self._base_w = lm_head.weight[:b_sz]
            self._base_s = None
            self._base_b = None
        else:
            self._base_w = None
            self._base_s = None
            self._base_b = None

        self._extra_w: mx.array | None = None
        self._extra_s: mx.array | None = None
        self._extra_b: mx.array | None = None
        self._vocab_map: mx.array | None = (
            mx.arange(b_sz, dtype=mx.int32) if (self.index.is_sliced and (self._is_quant or self._is_dense)) else None
        )

    def reset_context(self) -> None:
        self.index.reset_context()
        self._extra_w = None
        self._extra_s = None
        self._extra_b = None
        if self.index.is_sliced and (self._is_quant or self._is_dense):
            self._vocab_map = mx.arange(self.index.base_vocab_size, dtype=mx.int32)

    def update_context(self, token_ids: list[int] | np.ndarray) -> None:
        if not (self.index.is_sliced and (self._is_quant or self._is_dense)):
            return
        if self.index.update_context(token_ids):
            ext = mx.array(self.index.extra_ids, dtype=mx.int32)
            self._extra_w = self.lm_head.weight[ext]
            if self._is_quant:
                self._extra_s = self.lm_head.scales[ext]
                self._extra_b = (
                    self.lm_head.biases[ext] if getattr(self.lm_head, "biases", None) is not None else None
                )
            base_ids = mx.arange(self.index.base_vocab_size, dtype=mx.int32)
            self._vocab_map = mx.concatenate([base_ids, ext], axis=0)

    def project(self, hidden: mx.array) -> tuple[mx.array, mx.array | None]:
        """Return `(logits [B, L, V_active], vocab_map [V_active] | None)`."""
        if not self.index.is_sliced or self._base_w is None:
            return self.lm_head(hidden), None

        if self._is_quant:
            lg_base = mx.quantized_matmul(
                hidden,
                self._base_w,
                self._base_s,
                self._base_b,
                transpose=True,
                group_size=self.lm_head.group_size,
                bits=self.lm_head.bits,
            )
            if self._extra_w is not None:
                lg_ext = mx.quantized_matmul(
                    hidden,
                    self._extra_w,
                    self._extra_s,
                    self._extra_b,
                    transpose=True,
                    group_size=self.lm_head.group_size,
                    bits=self.lm_head.bits,
                )
                return mx.concatenate([lg_base, lg_ext], axis=-1), self._vocab_map
            return lg_base, self._vocab_map

        lg_base = mx.matmul(hidden, self._base_w.T)
        if self._extra_w is not None:
            lg_ext = mx.matmul(hidden, self._extra_w.T)
            return mx.concatenate([lg_base, lg_ext], axis=-1), self._vocab_map
        return lg_base, self._vocab_map


class DFlash2Drafter:
    """High-speed parallel block-diffusion drafter for ANY MLX MoE target model.

    Includes:
    - FR-Prompt Sliced `lm_head` (`fr_vocab_size=49152` by default -> ~5x faster head+selector, 100% lossless)
    - Per-position top1-top2 confidence margins for `StaircaseConfidenceGate` truncation.
    """

    def __init__(
        self,
        draft_module: DFlash2DraftModule,
        target_model: nn.Module,
        layer_index_offset: int = 0,
        fr_vocab_size: int = 49152,
    ) -> None:
        self.draft = draft_module
        self.cfg = draft_module.cfg
        self.layer_index_offset = layer_index_offset

        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        self.embed_tokens = inner.embed_tokens
        self.lm_head = getattr(lm, "lm_head", None) or getattr(target_model, "lm_head", None)
        if self.lm_head is None:
            # Tied embeddings fallback
            self.lm_head = self.embed_tokens.as_linear

        base_v = fr_vocab_size if fr_vocab_size > 0 else self.cfg.vocab_size
        self.sliced_head = _FRSlicedMLXHead(self.lm_head, self.cfg.vocab_size, base_vocab_size=base_v)

        self.captured: dict[int, mx.array] = {}
        self._wrappers: list[_HiddenCaptureWrapper] = []
        layers = getattr(inner, "layers", [])
        self._capture_indices = [idx - layer_index_offset for idx in self.cfg.target_layer_ids]
        for target_i in self._capture_indices:
            if 0 <= target_i < len(layers):
                existing = layers[target_i]
                if isinstance(existing, _HiddenCaptureWrapper):
                    existing.store = self.captured
                    self._wrappers.append(existing)
                else:
                    w = _HiddenCaptureWrapper(existing, target_i, self.captured)
                    layers[target_i] = w
                    self._wrappers.append(w)

        self.cache: list[Any] = []
        self.reset_cache()

    def set_capture(self, enabled: bool) -> None:
        if not enabled:
            self.captured.clear()
        for w in self._wrappers:
            w.enabled = enabled

    def pop_captured_hidden(self, n_keep: int | None = None) -> mx.array:
        """Concatenate captured target layer hidden states `[1, T, N_layers * H]`."""
        parts = [self.captured[i] for i in self._capture_indices]
        self.captured.clear()
        if n_keep is not None:
            parts = [p[:, :n_keep, :] for p in parts]
        return mx.concatenate(parts, axis=-1)

    def reset_cache(self) -> None:
        if self.cfg.use_swa:
            self.cache = [
                RotatingKVCache(max_size=self.cfg.swa_window_size) for _ in range(self.cfg.num_hidden_layers)
            ]
        else:
            self.cache = [KVCache() for _ in range(self.cfg.num_hidden_layers)]
        self.sliced_head.reset_context()

    def update_context_tokens(self, token_ids: list[int]) -> None:
        """Register prompt/generated tokens into the dynamic FR-Prompt vocabulary union."""
        self.sliced_head.update_context(token_ids)

    def set_fr_vocab_size(self, fr_vocab_size: int) -> None:
        """Toggle FR-Prompt vocabulary slicing (`0` = full vocabulary, `>0` = sliced base + prompt union)."""
        base_v = fr_vocab_size if fr_vocab_size > 0 else self.cfg.vocab_size
        self.sliced_head = _FRSlicedMLXHead(self.lm_head, self.cfg.vocab_size, base_vocab_size=base_v)

    def propose_with_margins(
        self,
        last_token: int,
        target_hidden: mx.array,
        block_size: int | None = None,
    ) -> tuple[list[int], list[float]]:
        """Draft `block_size - 1` tokens in ONE parallel 6-layer pass + return top1-top2 confidence margins."""
        bs = int(block_size or self.cfg.block_size)
        n_prop = bs - 1
        if n_prop <= 0:
            return [], []

        anchor = mx.array([last_token], dtype=mx.int32)
        masks = mx.full((1, n_prop), self.cfg.mask_token_id, dtype=mx.int32)
        toks = mx.concatenate([anchor[:, None], masks], axis=1)  # [1, bs]

        x = self.embed_tokens(toks)
        x_ctx = self.draft.hidden_norm(self.draft.fc(target_hidden))

        for layer, c in zip(self.draft.layers, self.cache, strict=True):
            x = layer(x, x_ctx, self.draft.rope, c)

        h_prop = self.draft.norm(x)[:, 1:, :]
        logits, vocab_map = self.sliced_head.project(h_prop)
        selected, margins = self.draft.candidate_selector.select_greedy_with_margins(
            h_prop,
            logits,
            anchor,
            vocab_map=vocab_map,
        )
        mx.eval(selected, margins)
        return [int(t) for t in selected[0].tolist()], [float(m) for m in margins[0].tolist()]

    def propose(self, last_token: int, target_hidden: mx.array, block_size: int | None = None) -> list[int]:
        """Draft `block_size - 1` tokens in ONE parallel 6-layer forward pass."""
        toks, _ = self.propose_with_margins(last_token, target_hidden, block_size=block_size)
        return toks

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        target_model: nn.Module,
        layer_index_offset: int = 0,
        fr_vocab_size: int = 49152,
    ) -> DFlash2Drafter:
        p = Path(model_dir)
        cfg = DFlash2Config.from_dir(p)
        mod = DFlash2DraftModule(cfg)

        if cfg.quantization:
            bits = int(cfg.quantization.get("bits", 4))
            gs = int(cfg.quantization.get("group_size", 64))

            def _pred(path: str, m: nn.Module) -> bool:
                return isinstance(m, nn.Linear)

            nn.quantize(mod, group_size=gs, bits=bits, class_predicate=_pred)

        raw_w = mx.load(str(p / "model.safetensors"))
        codebooks = {
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        clean_w: dict[str, mx.array] = {}
        for k, v in raw_w.items():
            k2 = k.removeprefix("model.")
            if k2 in codebooks:
                k2 = f"{k2}.weight"
            clean_w[k2] = v

        mod.load_weights(list(clean_w.items()), strict=True)
        mx.eval(mod.parameters())
        return cls(mod, target_model, layer_index_offset=layer_index_offset, fr_vocab_size=fr_vocab_size)
