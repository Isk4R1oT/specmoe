"""Model-Agnostic Native Multi-Token Prediction (MTP) Drafter for MLX (closes `mlx-lm#1462`).

Supports standalone or embedded MTP heads across modern MoE & hybrid families (`qwen3_5_mtp`,
`qwen3_5_moe_mtp`, `deepseek_v3_mtp`, etc.) that fail to load in stock `mlx-lm` because `*_mtp`
is missing from `MODEL_REMAPPING`.

Features:
- Zero duplicated `embed_tokens` / `lm_head` memory (binds directly to target model)
- Automatic FR-Prompt Sliced `lm_head` (`248K -> ~49K + prompt IDs`, 100% lossless)
- Multi-step MTP chaining (`k >= 1`) with per-step `top1 - top2` confidence margins for
  `StaircaseConfidenceGate` truncation and O(1) `KVCache.trim` rollback.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

from specmoe.mlx_dflash2 import _FRSlicedMLXHead


@dataclass
class MTPConfig:
    """Normalized configuration for an MLX MTP head."""

    base_model_type: str = "qwen3_5"
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_mtp_layers: int = 1
    vocab_size: int = 248320
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    quantization: dict[str, Any] | None = None
    raw_text_config: dict[str, Any] | None = None

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> MTPConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        mtype = str(raw.get("model_type", "qwen3_5_mtp"))
        base_type = mtype.removesuffix("_mtp")
        tc = dict(raw.get("text_config") or raw)
        rope_p = tc.get("rope_parameters") or {}
        return cls(
            base_model_type=str(tc.get("model_type", base_type)).removesuffix("_mtp"),
            hidden_size=int(tc.get("hidden_size", 2048)),
            intermediate_size=int(tc.get("intermediate_size", 6144)),
            num_mtp_layers=int(tc.get("mtp_num_hidden_layers", raw.get("num_mtp_layers", 1))),
            vocab_size=int(tc.get("vocab_size", 248320)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 4)),
            head_dim=int(tc.get("head_dim", 128)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_p.get("rope_theta", tc.get("rope_theta", 10000000.0))),
            quantization=raw.get("quantization") or tc.get("quantization"),
            raw_text_config=tc,
        )


class _GenericMTPAttention(nn.Module):
    """Fallback causal GQA attention block for standalone MTP testing and generic checkpoints."""

    def __init__(self, cfg: MTPConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, mask: Any = None, cache: KVCache | None = None) -> mx.array:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        off = int(cache.offset) if cache is not None else 0
        q = self.rope(q, offset=off)
        k = self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal" if seq_len > 1 else None)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1))


class _GenericMTPDecoderLayer(nn.Module):
    def __init__(self, cfg: MTPConfig) -> None:
        super().__init__()
        self.self_attn = _GenericMTPAttention(cfg)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, x: mx.array, mask: Any = None, cache: KVCache | None = None) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


def _build_native_decoder_layers(cfg: MTPConfig) -> list[nn.Module]:
    """Resolve official `mlx_lm` DecoderLayer for `cfg.base_model_type` when available."""
    if cfg.raw_text_config is not None:
        try:
            import importlib

            mod = importlib.import_module(f"mlx_lm.models.{cfg.base_model_type}")
            args_cls = getattr(mod, "TextModelArgs", None) or getattr(mod, "ModelArgs", None)
            dec_cls = getattr(mod, "DecoderLayer", None)
            if args_cls is not None and dec_cls is not None:
                tc = dict(cfg.raw_text_config)
                tc["num_hidden_layers"] = cfg.num_mtp_layers
                tc["full_attention_interval"] = 1
                tc["layer_types"] = ["full_attention"] * cfg.num_mtp_layers
                args_obj = args_cls.from_dict(tc)
                return [dec_cls(args_obj, i) for i in range(cfg.num_mtp_layers)]
        except Exception:
            pass
    return [_GenericMTPDecoderLayer(cfg) for _ in range(cfg.num_mtp_layers)]


class MTPDraftModule(nn.Module):
    """Canonical MTP module: `fc([norm_e(embed(tok)), norm_h(target_hidden)]) -> layers -> norm`."""

    def __init__(self, cfg: MTPConfig, *, use_generic_layers: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.pre_fc_norm_embedding = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layers = (
            [_GenericMTPDecoderLayer(cfg) for _ in range(cfg.num_mtp_layers)]
            if use_generic_layers
            else _build_native_decoder_layers(cfg)
        )
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        token_embeds: mx.array,
        prev_hidden: mx.array,
        caches: list[KVCache],
    ) -> mx.array:
        ne = self.pre_fc_norm_embedding(token_embeds)
        nh = self.pre_fc_norm_hidden(prev_hidden)
        x = self.fc(mx.concatenate([ne, nh], axis=-1))
        mask = "causal" if int(x.shape[1]) > 1 else None
        for layer, c in zip(self.layers, caches, strict=True):
            x = layer(x, mask=mask, cache=c)
        return self.norm(x)


class _FinalNormCaptureWrapper(nn.Module):
    """Zero-fork wrapper around target `inner.norm` recording final pre-`lm_head` hidden states."""

    def __init__(self, orig_norm: nn.Module) -> None:
        super().__init__()
        self.orig = orig_norm
        self.enabled = False
        self.last_hidden: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        out = self.orig(x)
        if self.enabled:
            self.last_hidden = out
        return out


class NativeMTPDrafter:
    """Model-agnostic Native MTP Drafter with FR-Prompt Sliced `lm_head` & O(1) KV trim rollback."""

    def __init__(
        self,
        mtp_module: MTPDraftModule,
        target_model: nn.Module,
        *,
        fr_vocab_size: int = 49152,
    ) -> None:
        self.mtp = mtp_module
        self.cfg = mtp_module.cfg

        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        self.embed_tokens = inner.embed_tokens
        self.lm_head = getattr(lm, "lm_head", None) or getattr(target_model, "lm_head", None)
        if self.lm_head is None:
            self.lm_head = self.embed_tokens.as_linear

        base_v = fr_vocab_size if fr_vocab_size > 0 else self.cfg.vocab_size
        self.sliced_head = _FRSlicedMLXHead(self.lm_head, self.cfg.vocab_size, base_vocab_size=base_v)

        existing_norm = inner.norm
        if isinstance(existing_norm, _FinalNormCaptureWrapper):
            self._norm_wrap = existing_norm
        else:
            self._norm_wrap = _FinalNormCaptureWrapper(existing_norm)
            inner.norm = self._norm_wrap

        self.cache: list[KVCache] = []
        self.reset_cache()

    def set_capture(self, enabled: bool) -> None:
        self._norm_wrap.enabled = enabled
        if not enabled:
            self._norm_wrap.last_hidden = None

    def pop_captured_hidden(self, n_keep: int | None = None) -> mx.array:
        h = self._norm_wrap.last_hidden
        if h is None:
            raise RuntimeError("Target final hidden state was not captured")
        self._norm_wrap.last_hidden = None
        return h[:, :n_keep, :] if n_keep is not None else h

    def reset_cache(self) -> None:
        self.cache = [KVCache() for _ in range(self.cfg.num_mtp_layers)]
        self.sliced_head.reset_context()

    def update_context_tokens(self, token_ids: list[int]) -> None:
        self.sliced_head.update_context(token_ids)

    def propose_with_margins(
        self,
        last_token: int,
        accepted_hidden: mx.array,
        block_size: int = 4,
    ) -> tuple[list[int], list[float]]:
        """Advance MTP KV cache with `accepted_hidden`, then chain `k = block_size - 1` MTP steps."""
        n_prop = int(block_size) - 1
        if n_prop <= 0:
            return [], []

        # If accepted_hidden has S > 1 tokens `[h_0, ..., h_{S-1}]`, align prior context tokens first
        # Note: for MTP step t, input pair is `(embed(tok_{t}), hidden_{t-1})`.
        # On single-step or final token `last_token`, we use the last hidden vector `accepted_hidden[:, -1:, :]`.
        cur_h = accepted_hidden[:, -1:, :]
        cur_tok = last_token
        draft_toks: list[int] = []
        margins: list[float] = []

        pre_offset = int(self.cache[0].offset) if self.cache else 0
        for _ in range(n_prop):
            emb = self.embed_tokens(mx.array([[cur_tok]], dtype=mx.int32))
            cur_h = self.mtp(emb, cur_h, self.cache)
            logits, vocab_map = self.sliced_head.project(cur_h)  # [1, 1, V_active]
            row = logits[0, 0]
            if int(row.shape[0]) >= 2:
                top2_idx = mx.argpartition(row, -2)[-2:]
                top2_vals = row[top2_idx].astype(mx.float32)
                hi = mx.maximum(top2_vals[0], top2_vals[1])
                lo = mx.minimum(top2_vals[0], top2_vals[1])
                margin = float((hi - lo).item())
                best_local = top2_idx[1] if float(top2_vals[1].item()) >= float(top2_vals[0].item()) else top2_idx[0]
            else:
                margin = 10.0
                best_local = mx.argmax(row)

            tok_id = int(vocab_map[best_local].item()) if vocab_map is not None else int(best_local.item())
            draft_toks.append(tok_id)
            margins.append(margin)
            cur_tok = tok_id

        # Roll back self-chained draft steps (>1) so next verify syncs only true target states
        added = (int(self.cache[0].offset) - pre_offset) if self.cache else 0
        if added > 1:
            for c in self.cache:
                c.trim(added - 1)

        return draft_toks, margins

    def propose(self, last_token: int, target_hidden: mx.array, block_size: int = 4) -> list[int]:
        toks, _ = self.propose_with_margins(last_token, target_hidden, block_size=block_size)
        return toks

    @staticmethod
    def sanitize_mtp_weights(raw_weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Normalize MTP tensor keys across Qwen3.5/3.6 (`mtp.*`) and DeepSeek-V3 (`enorm/hnorm/eh_proj`)."""
        clean: dict[str, mx.array] = {}
        renames = {
            "enorm.weight": "pre_fc_norm_embedding.weight",
            "hnorm.weight": "pre_fc_norm_hidden.weight",
            "eh_proj.weight": "fc.weight",
            "eh_proj.scales": "fc.scales",
            "eh_proj.biases": "fc.biases",
            "shared_head.norm.weight": "norm.weight",
        }
        for k, v in raw_weights.items():
            k2 = k.removeprefix("model.").removeprefix("language_model.").removeprefix("mtp.")
            if k2.startswith("embed_tokens.") or k2.startswith("lm_head.") or k2.startswith("shared_head.head."):
                continue
            k2 = renames.get(k2, k2)
            clean[k2] = v
        return clean

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        target_model: nn.Module,
        *,
        fr_vocab_size: int = 49152,
    ) -> NativeMTPDrafter:
        p = Path(model_dir)
        cfg = MTPConfig.from_dir(p)
        mod = MTPDraftModule(cfg)
        if cfg.quantization:
            bits = int(cfg.quantization.get("bits", 4))
            gs = int(cfg.quantization.get("group_size", 64))
            nn.quantize(mod, group_size=gs, bits=bits, class_predicate=lambda _, m: isinstance(m, nn.Linear))

        shards = sorted(p.glob("*.safetensors"))
        raw_w: dict[str, mx.array] = {}
        for sh in shards:
            raw_w.update(mx.load(str(sh)))
        clean_w = cls.sanitize_mtp_weights(raw_w)
        mod.load_weights(list(clean_w.items()), strict=False)
        mx.eval(mod.parameters())
        return cls(mod, target_model, fr_vocab_size=fr_vocab_size)
