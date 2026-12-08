#!/usr/bin/env python3
"""Live Apple Silicon M5 (24GB) Benchmark for SpecMoE-MLX on Qwen3.6-35B-A3B.

Compares on a realistic code-editing / refactoring prompt (200 greedy tokens):
1. Baseline 1-token decode (`draft_k=0`, Single-Pass Fused w13 3-bit, gs=128)
2. SpecMoE `mode="lossless"` (`draft_k=6`, exact GatedDeltaNet rollback -> 100% char-for-char match!)
3. SpecMoE `mode="budgeted"` (`budget=16`, `draft_k=6`)
4. SpecMoE `mode="budgeted"` (`budget=12`, `draft_k=6`)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes, load_config

from specmoe.config import SpecMoEConfig
from specmoe.mlx_spec_engine import (
    PromptLookupDrafter,
    SpecMoEVerifyTracker,
    patch_qwen3_moe_for_specmoe,
    speculative_generate_moe,
)

MODEL_DIR = Path(
    "/Users/igor/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit"
    "/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46"
)

CODING_EDIT_USER = """Refactor the following Python `LRUCache` class to add thread safety using `threading.RLock`, keep all method names and docstrings intact, and add a `stats()` method returning hits and misses:

```python
class Node:
    \"\"\"Doubly linked list node for LRU cache.\"\"\"
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    \"\"\"O(1) LRU Cache using a hash map and doubly linked list.\"\"\"

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self.capacity = capacity
        self.cache = {}
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _add_to_front(self, node: Node) -> None:
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        node = self.cache[key]
        self._remove(node)
        self._add_to_front(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_front(node)
            return
        if len(self.cache) >= self.capacity:
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_front(node)
```
Return only the updated Python code."""


class _FusedSwitchGLU(nn.Module):
    def __init__(self, w13_w, w13_s, w13_b, d_w, d_s, d_b, gs, bits, mode, activation, inter_dim):
        super().__init__()
        self.w13_w, self.w13_s, self.w13_b = w13_w, w13_s, w13_b
        self.d_w, self.d_s, self.d_b = d_w, d_s, d_b
        self.gs, self.bits, self.mode = gs, bits, mode
        self.activation, self.inter_dim = activation, inter_dim

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_in = mx.expand_dims(x, (-2, -3))
        gu = mx.gather_qmm(
            x_in, self.w13_w, self.w13_s, self.w13_b,
            rhs_indices=indices, transpose=True, group_size=self.gs, bits=self.bits, mode=self.mode,
        )
        h = self.activation(gu[..., : self.inter_dim], gu[..., self.inter_dim :])
        return mx.gather_qmm(
            h, self.d_w, self.d_s, self.d_b,
            rhs_indices=indices, transpose=True, group_size=self.gs, bits=self.bits, mode=self.mode,
        ).squeeze(-2)


def load_qwen36_fused(model_dir: Path, moe_bits: int = 3, moe_gs: int = 128) -> tuple[nn.Module, Any]:
    config = load_config(model_dir)
    model_class, model_args_class = _get_classes(config)
    model = model_class(model_args_class.from_dict(config))
    qcfg = config.get("quantization", {})
    gs_in, bits_in, mode = int(qcfg.get("group_size", 64)), int(qcfg.get("bits", 4)), str(qcfg.get("mode", "affine"))
    mx.set_cache_limit(512 * 1024 * 1024)
    dense_w, all_keys, layer_et, conv = {}, set(), {}, {}

    def _conv(li: int) -> None:
        et = layer_et.get(li)
        if et is None:
            return
        needed = [f"{p}.{s}" for p in ("up_proj", "gate_proj", "down_proj") for s in ("weight", "scales")]
        if not all(k in et for k in needed):
            return
        layer_et.pop(li)
        u_fp = mx.dequantize(et["up_proj.weight"], et["up_proj.scales"], et.get("up_proj.biases"), group_size=gs_in, bits=bits_in, mode=mode)
        g_fp = mx.dequantize(et["gate_proj.weight"], et["gate_proj.scales"], et.get("gate_proj.biases"), group_size=gs_in, bits=bits_in, mode=mode)
        inter_dim = int(u_fp.shape[1])
        w13_w, w13_s, w13_b = mx.quantize(mx.concatenate([u_fp, g_fp], axis=1), group_size=moe_gs, bits=moe_bits, mode=mode)
        d_fp = mx.dequantize(et["down_proj.weight"], et["down_proj.scales"], et.get("down_proj.biases"), group_size=gs_in, bits=bits_in, mode=mode)
        d_w, d_s, d_b = mx.quantize(d_fp, group_size=moe_gs, bits=moe_bits, mode=mode)
        mx.eval(w13_w, w13_s, w13_b, d_w, d_s, d_b)
        conv[li] = (w13_w, w13_s, w13_b, d_w, d_s, d_b, inter_dim)
        del et, u_fp, g_fp, d_fp
        mx.clear_cache()

    for sf in sorted(model_dir.glob("*.safetensors")):
        shard = mx.load(str(sf))
        touched: set[int] = set()
        for k, v in shard.items():
            all_keys.add(k)
            if k.startswith("vision_tower") or k.startswith("model.visual"):
                continue
            if ".switch_mlp." in k:
                parts = k.split(".")
                li = int(parts[parts.index("layers") + 1])
                layer_et.setdefault(li, {})[k.split(".switch_mlp.", 1)[1]] = v
                touched.add(li)
            else:
                dense_w[k] = v
        del shard
        for li in touched:
            _conv(li)

    def _pred(p: str, m: nn.Module):
        if ".switch_mlp." in p or not hasattr(m, "to_quantized"):
            return False
        if p in qcfg and isinstance(qcfg[p], dict):
            return qcfg[p]
        if f"language_model.{p}" in qcfg and isinstance(qcfg[f"language_model.{p}"], dict):
            return qcfg[f"language_model.{p}"]
        return f"{p}.scales" in all_keys or f"language_model.{p}.scales" in all_keys

    nn.quantize(model, group_size=gs_in, bits=bits_in, mode=mode, class_predicate=_pred)
    if hasattr(model, "sanitize"):
        dense_w = model.sanitize(dense_w)
    for li, layer in enumerate(model.language_model.model.layers):
        sw = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if sw is not None and li in conv:
            layer.mlp.switch_mlp = _FusedSwitchGLU(*conv.pop(li)[:6], moe_gs, moe_bits, mode, sw.activation, 512)
    model.load_weights(list(dense_w.items()), strict=False)
    mx.eval(model.parameters())
    mx.clear_cache()
    model.eval()
    return model, load_tokenizer(model_dir)


def main() -> None:
    t0 = time.perf_counter()
    model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    print(f"Loaded Qwen3.6-35B-A3B (Fused w13 3-bit, gs=128) in {time.perf_counter() - t0:.1f}s", flush=True)

    messages = [{"role": "user", "content": CODING_EDIT_USER}]
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="lossless"))
    n_patched = patch_qwen3_moe_for_specmoe(model, tracker)
    print(f"Patched {n_patched} MoE layers for SpecMoE.", flush=True)

    # Warmup
    _ = speculative_generate_moe(model, tok, prompt, max_tokens=16, draft_k=0, tracker=tracker)

    results: dict[str, Any] = {}
    ref_text = ""

    runs = [
        ("baseline_1tok", SpecMoEConfig(mode="lossless"), 0, False),
        ("specmoe_lossless_k6", SpecMoEConfig(mode="lossless"), 6, False),
        ("specmoe_budget16_k6", SpecMoEConfig(mode="budgeted", expert_budget=16), 6, False),
        ("specmoe_budget12_k6", SpecMoEConfig(mode="budgeted", expert_budget=12), 6, False),
        # Telemetry-only run to measure exact raw vs budgeted unique experts/layer
        ("telemetry_budget16_k6", SpecMoEConfig(mode="budgeted", expert_budget=16), 6, True),
    ]

    for name, cfg, dk, rec_stats in runs:
        tracker.config = cfg
        tracker.raw_unique_samples.clear()
        tracker.budgeted_unique_samples.clear()
        tracker.record_unique_stats = rec_stats
        text, st = speculative_generate_moe(
            model, tok, prompt, max_tokens=200, draft_k=dk, config=cfg, tracker=tracker, drafter=PromptLookupDrafter()
        )
        if name == "baseline_1tok":
            ref_text = text
        exact_match = (text == ref_text)
        base_tps = results["baseline_1tok"]["tok_s"] if "baseline_1tok" in results else st.tok_s
        speedup = st.tok_s / max(0.01, base_tps)
        results[name] = {**asdict(st), "speedup_vs_1tok": round(speedup, 2), "exact_match_vs_baseline": exact_match}
        print(
            f"[{name:22s}] {st.tok_s:6.2f} tok/s ({speedup:.2f}x) | acc={st.mean_accepted_per_step:.2f} "
            f"| raw_u={st.mean_unique_experts_raw:.1f} -> bud_u={st.mean_unique_experts_budgeted:.1f} "
            f"| exact={exact_match} | peak={st.peak_memory_gib:.2f} GiB",
            flush=True,
        )

    out_dir = Path("/Users/igor/Projects/specmoe/results/exp2_m5")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "qwen36_m5_specmoe.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
