#!/usr/bin/env python3
"""Live End-to-End NVIDIA CUDA L4 (24 GB) Benchmark: Real `tok/s` on `Qwen/Qwen3-30B-A3B` (30.5B MoE).

Streams `Qwen/Qwen3-30B-A3B-FP8` (48 layers, 128 experts top-8, 30.2 GiB FP8 -> OOM in stock vLLM on 24GB L4)
shard-by-shard directly into `MixMoE 25/75 (2.50 b/w)` (~11.3 GiB VRAM), captures the full 48-layer model
inside `torch.cuda.CUDAGraph`, and measures REAL end-to-end `tok/s` + token-exact greedy verification across:
1. Python LRU Cache Refactoring (`PromptLookup` K=7 / M=8 and K=11 / M=12):
   - 1-tok baseline (`M=1` FULL CUDA Graph)
   - Speculative + Old Per-Slot Triton Kernel (`v0.3.1`, `coalesce_experts=False`)
   - Speculative + New Tensor-Core Bitmask-Coalesced Triton Kernel (`v0.4.0`, `coalesce_experts=True`, 100% Lossless)
   - Speculative + New Tensor-Core Coalesced + `SpecMoE B=16`
2. Open-Ended Dijkstra Shortest Path from Scratch (0% prompt overlap, `Qwen/Qwen3-0.6B` neural drafter + `FR-49K`):
   - 1-tok baseline (`M=1` FULL CUDA Graph)
   - Speculative `K=7 (M=8)` + Old Per-Slot Triton Kernel (`v0.3.1`, `coalesce_experts=False`)
   - Speculative `K=7 (M=8)` + New Tensor-Core Bitmask-Coalesced Triton Kernel (`v0.4.0`, `coalesce_experts=True`, 100% Lossless)
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from mixmoe.config import MixMoEConfig
from mixmoe.importance import allocate_mixed_precision_tiers, compute_proxy_importance
from mixmoe.triton_mix_moe import MixedPrecisionExpertBankTorch, triton_mix_moe_ffn
from safetensors import safe_open
from transformers import AutoTokenizer

from specmoe.fr_vocab_and_gate import FRPromptVocabIndex
from specmoe.triton_budget_moe import budgeted_moe_routing

TARGET_REPO = "Qwen/Qwen3-30B-A3B-FP8"
DRAFT_REPO = "Qwen/Qwen3-0.6B"
MAX_SEQ = 1024

OPEN_PROMPT = (
    "Write a clean, well-documented Python implementation of Dijkstra's shortest path algorithm "
    "using heapq, including a brief example with a weighted graph."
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


class PromptLookupDrafter:
    def __init__(self, max_ngram: int = 5, min_ngram: int = 2) -> None:
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

    def propose(self, history: list[int], k: int) -> list[int]:
        n_hist = len(history)
        if k <= 0 or n_hist < self.min_ngram + 1:
            return []
        for n in range(min(self.max_ngram, n_hist - 1), self.min_ngram - 1, -1):
            needle = history[n_hist - n :]
            for start in range(n_hist - n - 1, -1, -1):
                if history[start : start + n] == needle:
                    cand = history[start + n : start + n + k]
                    if cand:
                        return list(cand)
        return []


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_rope_cache(max_seq: int, head_dim: int, theta: float, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, device=dev, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.float16), emb.sin().to(torch.float16)


def deq_2d_fp8(w_cpu: torch.Tensor, s_cpu: torch.Tensor, dev: torch.device) -> torch.Tensor:
    w = w_cpu.to(dev)
    s = s_cpu.to(dev, dtype=torch.float32)
    n, k = w.shape
    wf = w.view(n // 128, 128, k // 128, 128).to(torch.float32)
    return (wf * s[:, None, :, None]).reshape(n, k).to(torch.float16).contiguous()


def deq_3d_experts_fp8(w_list: list[torch.Tensor], s_list: list[torch.Tensor], dev: torch.device) -> torch.Tensor:
    w3 = torch.stack(w_list, dim=0).to(dev)
    s3 = torch.stack(s_list, dim=0).to(dev, dtype=torch.float32)
    e, n, k = w3.shape
    wf = w3.view(e, n // 128, 128, k // 128, 128).to(torch.float32)
    return (wf * s3[:, :, None, :, None]).reshape(e, n, k).to(torch.float16).contiguous()


@dataclass
class MoELayerCUDA:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    gate_w: torch.Tensor
    b13: MixedPrecisionExpertBankTorch
    b2: MixedPrecisionExpertBankTorch
    hot_mask_f32: torch.Tensor


class Qwen3MoEMixRunner:
    """48-layer Qwen3-30B-A3B MixMoE (2.50 b/w) runner with FULL CUDA Graph capture."""

    def __init__(
        self,
        embed_w: torch.Tensor,
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        layers: list[MoELayerCUDA],
        dev: torch.device,
    ) -> None:
        self.embed_w = embed_w
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.layers = layers
        self.dev = dev
        self.n_layers = len(layers)
        self.n_heads = 32
        self.n_kv = 4
        self.head_dim = 128
        self.scale = 128**-0.5
        self.top_k = 8
        self.num_experts = 128

        self.cos, self.sin = build_rope_cache(MAX_SEQ, 128, 1000000.0, dev)
        self.k_cache = torch.zeros((self.n_layers, self.n_kv, MAX_SEQ, 128), device=dev, dtype=torch.float16)
        self.v_cache = torch.zeros((self.n_layers, self.n_kv, MAX_SEQ, 128), device=dev, dtype=torch.float16)
        self.cols = torch.arange(MAX_SEQ, device=dev, dtype=torch.int64)
        self._graphs: dict[tuple[int, bool, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset_kv(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()

    def forward_raw(
        self,
        tok_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        coalesce_experts: bool = True,
        expert_budget: int = 0,
    ) -> torch.Tensor:
        m = tok_ids.shape[0]
        h = F.embedding(tok_ids, self.embed_w)  # [M, 2048]
        cos_m = self.cos.index_select(0, pos_ids).unsqueeze(1)  # [M, 1, 128]
        sin_m = self.sin.index_select(0, pos_ids).unsqueeze(1)

        for li, lyr in enumerate(self.layers):
            xn = rms_norm(h, lyr.in_norm)
            qkv = F.linear(xn, lyr.qkv_w)
            q = rms_norm(qkv[:, :4096].view(m, 32, 128), lyr.q_norm)
            k = rms_norm(qkv[:, 4096:4608].view(m, 4, 128), lyr.k_norm)
            v = qkv[:, 4608:].view(m, 4, 128)

            q = (q * cos_m) + (rotate_half(q) * sin_m)
            k = (k * cos_m) + (rotate_half(k) * sin_m)

            self.k_cache[li].index_copy_(1, pos_ids, k.transpose(0, 1))
            self.v_cache[li].index_copy_(1, pos_ids, v.transpose(0, 1))

            q_gqa = q.transpose(0, 1).reshape(4, 8 * m, 128)
            sc = torch.bmm(q_gqa, self.k_cache[li].transpose(1, 2)) * self.scale
            sc = sc.view(4, 8, m, MAX_SEQ) + attn_mask
            probs = torch.softmax(sc.float(), dim=-1).to(torch.float16)
            ao = torch.bmm(probs.view(4, 8 * m, MAX_SEQ), self.v_cache[li])
            ao = ao.view(32, m, 128).transpose(0, 1).reshape(m, 4096)
            h = h + F.linear(ao, lyr.o_w)

            residual = h
            mn = rms_norm(h, lyr.post_norm)
            r_logits = F.linear(mn, lyr.gate_w)
            r_probs = torch.softmax(r_logits.float(), dim=-1)
            top_w, top_i = torch.topk(r_probs, self.top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            if expert_budget > 0 and m >= 2:
                top_i, top_w = budgeted_moe_routing(
                    top_i.to(torch.int32),
                    top_w,
                    num_experts=self.num_experts,
                    budget=expert_budget,
                    resident_mask=lyr.hot_mask_f32,
                    resident_bonus=0.25,
                )
            else:
                top_i = top_i.to(torch.int32)
            moe_out = triton_mix_moe_ffn(mn, top_i, top_w.to(torch.float16), lyr.b13, lyr.b2, coalesce_experts=coalesce_experts)
            h = residual + moe_out

        hn = rms_norm(h, self.final_norm_w)
        logits = F.linear(hn, self.lm_head_w)
        return torch.argmax(logits, dim=-1)

    def prefill(self, prompt_ids: list[int]) -> int:
        self.reset_kv()
        n = len(prompt_ids)
        chunk = 32
        last_pred = 0
        for start in range(0, n, chunk):
            sub = prompt_ids[start : start + chunk]
            m = len(sub)
            t_ids = torch.tensor(sub, device=self.dev, dtype=torch.int64)
            p_ids = torch.arange(start, start + m, device=self.dev, dtype=torch.int64)
            mask = torch.where(self.cols[None, :] <= p_ids[:, None], 0.0, -65504.0).to(torch.float16).view(1, 1, m, MAX_SEQ)
            preds = self.forward_raw(t_ids, p_ids, mask, coalesce_experts=True, expert_budget=0)
            last_pred = int(preds[-1].item())
        return last_pred

    def get_graph(self, m: int, coalesce_experts: bool, expert_budget: int):
        key = (m, coalesce_experts, expert_budget)
        if key not in self._graphs:
            g_tok = torch.zeros((m,), device=self.dev, dtype=torch.int64)
            g_pos = torch.arange(m, device=self.dev, dtype=torch.int64)
            g_mask = torch.zeros((1, 1, m, MAX_SEQ), device=self.dev, dtype=torch.float16)
            for _ in range(3):
                _ = self.forward_raw(g_tok, g_pos, g_mask, coalesce_experts=coalesce_experts, expert_budget=expert_budget)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = self.forward_raw(g_tok, g_pos, g_mask, coalesce_experts=coalesce_experts, expert_budget=expert_budget)
            torch.cuda.synchronize()
            self._graphs[key] = (g, g_tok, g_pos, g_mask, g_out)
        return self._graphs[key]

    def step_graph(self, m: int, tokens: list[int], cur_pos: int, coalesce_experts: bool, expert_budget: int) -> list[int]:
        g, g_tok, g_pos, g_mask, g_out = self.get_graph(m, coalesce_experts, expert_budget)
        g_tok.copy_(torch.tensor(tokens, device=self.dev, dtype=torch.int64))
        p = cur_pos + torch.arange(m, device=self.dev, dtype=torch.int64)
        g_pos.copy_(p)
        g_mask.copy_(torch.where(self.cols[None, :] <= p[:, None], 0.0, -65504.0).to(torch.float16).view(1, 1, m, MAX_SEQ))
        g.replay()
        return g_out.tolist()


@dataclass
class DenseLayerCUDA:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor


class Qwen3DenseDrafterCUDA:
    """28-layer Qwen3-0.6B neural draft model with FR-Prompt 49K sliced head & FULL CUDA Graph."""

    def __init__(self, embed_w: torch.Tensor, final_norm_w: torch.Tensor, layers: list[DenseLayerCUDA], dev: torch.device) -> None:
        self.embed_w = embed_w
        self.final_norm_w = final_norm_w
        self.layers = layers
        self.dev = dev
        self.n_layers = len(layers)
        self.scale = 128**-0.5
        self.cos, self.sin = build_rope_cache(MAX_SEQ, 128, 1000000.0, dev)
        self.k_cache = torch.zeros((self.n_layers, 8, MAX_SEQ, 128), device=dev, dtype=torch.float16)
        self.v_cache = torch.zeros((self.n_layers, 8, MAX_SEQ, 128), device=dev, dtype=torch.float16)
        self.cols = torch.arange(MAX_SEQ, device=dev, dtype=torch.int64)

        self.fr_index = FRPromptVocabIndex(int(embed_w.shape[0]), base_vocab_size=49152)
        self.max_sliced_v = 49152 + 512
        self.sliced_head_w = torch.zeros((self.max_sliced_v, 1024), device=dev, dtype=torch.float16)
        self.vocab_map_gpu = torch.arange(self.max_sliced_v, device=dev, dtype=torch.int64)
        self.active_v = 49152
        self.sliced_head_w[:49152].copy_(embed_w[:49152])
        self._graph_1tok: tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def set_prompt_vocab(self, token_ids: list[int]) -> None:
        self.fr_index.reset_context()
        self.fr_index.update_context(token_ids)
        ext = self.fr_index.extra_ids[:512]
        n_ext = int(ext.size)
        self.active_v = 49152 + n_ext
        if n_ext > 0:
            ext_t = torch.as_tensor(ext, device=self.dev, dtype=torch.int64)
            self.sliced_head_w[49152 : 49152 + n_ext].copy_(self.embed_w.index_select(0, ext_t))
            self.vocab_map_gpu[49152 : 49152 + n_ext].copy_(ext_t)
        if self.active_v < self.max_sliced_v:
            self.sliced_head_w[self.active_v :].zero_()
            self.vocab_map_gpu[self.active_v :] = 0

    def forward_raw(self, tok_ids: torch.Tensor, pos_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        m = tok_ids.shape[0]
        h = F.embedding(tok_ids, self.embed_w)
        cos_m = self.cos.index_select(0, pos_ids).unsqueeze(1)
        sin_m = self.sin.index_select(0, pos_ids).unsqueeze(1)

        for li, lyr in enumerate(self.layers):
            xn = rms_norm(h, lyr.in_norm)
            qkv = F.linear(xn, lyr.qkv_w)
            q = rms_norm(qkv[:, :2048].view(m, 16, 128), lyr.q_norm)
            k = rms_norm(qkv[:, 2048:3072].view(m, 8, 128), lyr.k_norm)
            v = qkv[:, 3072:].view(m, 8, 128)

            q = (q * cos_m) + (rotate_half(q) * sin_m)
            k = (k * cos_m) + (rotate_half(k) * sin_m)
            self.k_cache[li].index_copy_(1, pos_ids, k.transpose(0, 1))
            self.v_cache[li].index_copy_(1, pos_ids, v.transpose(0, 1))

            q_gqa = q.transpose(0, 1).reshape(8, 2 * m, 128)
            sc = torch.bmm(q_gqa, self.k_cache[li].transpose(1, 2)) * self.scale
            sc = sc.view(8, 2, m, MAX_SEQ) + attn_mask
            probs = torch.softmax(sc.float(), dim=-1).to(torch.float16)
            ao = torch.bmm(probs.view(8, 2 * m, MAX_SEQ), self.v_cache[li])
            ao = ao.view(16, m, 128).transpose(0, 1).reshape(m, 2048)
            h = h + F.linear(ao, lyr.o_w)

            mn = rms_norm(h, lyr.post_norm)
            gu = F.linear(mn, lyr.gate_up_w)
            act = F.silu(gu[:, :3072]) * gu[:, 3072:]
            h = h + F.linear(act, lyr.down_w)

        hn = rms_norm(h, self.final_norm_w)
        logits = F.linear(hn, self.sliced_head_w)
        local_id = torch.argmax(logits, dim=-1)
        return self.vocab_map_gpu.index_select(0, local_id)

    def prefill(self, prompt_ids: list[int]) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.set_prompt_vocab(prompt_ids)
        n = len(prompt_ids)
        for start in range(0, n, 64):
            sub = prompt_ids[start : start + 64]
            m = len(sub)
            t_ids = torch.tensor(sub, device=self.dev, dtype=torch.int64)
            p_ids = torch.arange(start, start + m, device=self.dev, dtype=torch.int64)
            mask = torch.where(self.cols[None, :] <= p_ids[:, None], 0.0, -65504.0).to(torch.float16).view(1, 1, m, MAX_SEQ)
            _ = self.forward_raw(t_ids, p_ids, mask)

    def _ensure_graph(self):
        if self._graph_1tok is None:
            gt = torch.zeros((1,), device=self.dev, dtype=torch.int64)
            gp = torch.zeros((1,), device=self.dev, dtype=torch.int64)
            gm = torch.zeros((1, 1, 1, MAX_SEQ), device=self.dev, dtype=torch.float16)
            for _ in range(3):
                _ = self.forward_raw(gt, gp, gm)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                go = self.forward_raw(gt, gp, gm)
            torch.cuda.synchronize()
            self._graph_1tok = (g, gt, gp, gm, go)
        return self._graph_1tok

    def step_1tok(self, tok_id: int, pos: int) -> int:
        g, gt, gp, gm, go = self._ensure_graph()
        gt.fill_(tok_id)
        gp.fill_(pos)
        gm.copy_(torch.where(self.cols[None, :] <= pos, 0.0, -65504.0).to(torch.float16).view(1, 1, 1, MAX_SEQ))
        g.replay()
        return int(go[0].item())

    def propose(self, last_token: int, base_pos: int, k: int) -> list[int]:
        cur = last_token
        out: list[int] = []
        for j in range(k):
            cur = self.step_1tok(cur, base_pos + j)
            out.append(cur)
        return out


def stream_load_qwen3_30b_mixmoe(dev: torch.device) -> Qwen3MoEMixRunner:
    t0 = time.perf_counter()
    idx_path = hf_hub_download(TARGET_REPO, "model.safetensors.index.json")
    weight_map: dict[str, str] = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values()))

    expected_per_layer: list[set[str]] = [set() for _ in range(48)]
    for k in weight_map:
        if k.startswith("model.layers."):
            li = int(k.split(".")[2])
            expected_per_layer[li].add(k)

    pending: dict[str, torch.Tensor] = {}
    built_layers: dict[int, MoELayerCUDA] = {}
    embed_w: torch.Tensor | None = None
    norm_w: torch.Tensor | None = None
    lm_head_w: torch.Tensor | None = None
    cfg = MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64, layer_adaptive=False)

    tmp_dir = Path("/tmp/qwen3_30b_stream")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, shard_name in enumerate(shards, 1):
        print(f"[Stream Load {s_idx}/{len(shards)}] Downloading {shard_name} ...", flush=True)
        sp = hf_hub_download(TARGET_REPO, shard_name, local_dir=str(tmp_dir))
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                pending[k] = f.get_tensor(k)
        if os.path.exists(sp):
            os.unlink(sp)
        shutil.rmtree(tmp_dir / ".cache", ignore_errors=True)

        if embed_w is None and "model.embed_tokens.weight" in pending:
            embed_w = pending.pop("model.embed_tokens.weight").to(dev, dtype=torch.float16).contiguous()
        if norm_w is None and "model.norm.weight" in pending:
            norm_w = pending.pop("model.norm.weight").to(dev, dtype=torch.float16).contiguous()
        if lm_head_w is None and "lm_head.weight" in pending:
            lm_head_w = pending.pop("lm_head.weight").to(dev, dtype=torch.float16).contiguous()

        for li in range(48):
            if li in built_layers:
                continue
            if not expected_per_layer[li].issubset(pending.keys()):
                continue

            pfx = f"model.layers.{li}."
            in_n = pending.pop(pfx + "input_layernorm.weight").to(dev, dtype=torch.float16).contiguous()
            post_n = pending.pop(pfx + "post_attention_layernorm.weight").to(dev, dtype=torch.float16).contiguous()
            qn = pending.pop(pfx + "self_attn.q_norm.weight").to(dev, dtype=torch.float16).contiguous()
            kn = pending.pop(pfx + "self_attn.k_norm.weight").to(dev, dtype=torch.float16).contiguous()

            qw = deq_2d_fp8(pending.pop(pfx + "self_attn.q_proj.weight"), pending.pop(pfx + "self_attn.q_proj.weight_scale_inv"), dev)
            kw = deq_2d_fp8(pending.pop(pfx + "self_attn.k_proj.weight"), pending.pop(pfx + "self_attn.k_proj.weight_scale_inv"), dev)
            vw = deq_2d_fp8(pending.pop(pfx + "self_attn.v_proj.weight"), pending.pop(pfx + "self_attn.v_proj.weight_scale_inv"), dev)
            qkv_w = torch.cat([qw, kw, vw], dim=0).contiguous()
            del qw, kw, vw
            ow = deq_2d_fp8(pending.pop(pfx + "self_attn.o_proj.weight"), pending.pop(pfx + "self_attn.o_proj.weight_scale_inv"), dev)

            gate_cpu = pending.pop(pfx + "mlp.gate.weight")
            gate_w = gate_cpu.to(dev, dtype=torch.float16).contiguous()
            imp = compute_proxy_importance(gate_cpu.float().numpy(), num_experts=128)
            alloc = allocate_mixed_precision_tiers([imp], cfg)[0]

            gw_l, gs_l, uw_l, us_l, dw_l, ds_l = [], [], [], [], [], []
            for e in range(128):
                ep = f"{pfx}mlp.experts.{e}."
                gw_l.append(pending.pop(ep + "gate_proj.weight"))
                gs_l.append(pending.pop(ep + "gate_proj.weight_scale_inv"))
                uw_l.append(pending.pop(ep + "up_proj.weight"))
                us_l.append(pending.pop(ep + "up_proj.weight_scale_inv"))
                dw_l.append(pending.pop(ep + "down_proj.weight"))
                ds_l.append(pending.pop(ep + "down_proj.weight_scale_inv"))

            w_gate = deq_3d_experts_fp8(gw_l, gs_l, dev)
            w_up = deq_3d_experts_fp8(uw_l, us_l, dev)
            w13 = torch.cat([w_gate, w_up], dim=1)
            del w_gate, w_up, gw_l, gs_l, uw_l, us_l
            b13 = MixedPrecisionExpertBankTorch.from_dense(w13, alloc, group_size=64)
            del w13

            w2 = deq_3d_experts_fp8(dw_l, ds_l, dev)
            del dw_l, ds_l
            b2 = MixedPrecisionExpertBankTorch.from_dense(w2, alloc, group_size=64)
            del w2

            hot_m = torch.as_tensor(alloc.is_hot_mask.astype(np.float32), device=dev)
            built_layers[li] = MoELayerCUDA(in_n, post_n, qkv_w, ow, qn, kn, gate_w, b13, b2, hot_m)
            torch.cuda.empty_cache()

        gc.collect()
        vram_gib = torch.cuda.memory_allocated(dev) / (1024**3)
        print(f"   -> Built {len(built_layers)}/48 layers | VRAM={vram_gib:.2f} GiB", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    assert embed_w is not None and norm_w is not None and lm_head_w is not None and len(built_layers) == 48
    ordered = [built_layers[i] for i in range(48)]
    print(
        f"[Qwen3-30B-A3B MixMoE 2.50 b/w Ready] {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )
    return Qwen3MoEMixRunner(embed_w, norm_w, lm_head_w, ordered, dev)


def load_qwen3_06b_drafter(dev: torch.device) -> Qwen3DenseDrafterCUDA:
    sp = hf_hub_download(DRAFT_REPO, "model.safetensors")
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(sp, framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    embed_w = tensors.pop("model.embed_tokens.weight").to(dev, dtype=torch.float16).contiguous()
    norm_w = tensors.pop("model.norm.weight").to(dev, dtype=torch.float16).contiguous()
    layers: list[DenseLayerCUDA] = []
    for li in range(28):
        p = f"model.layers.{li}."
        in_n = tensors.pop(p + "input_layernorm.weight").to(dev, dtype=torch.float16).contiguous()
        post_n = tensors.pop(p + "post_attention_layernorm.weight").to(dev, dtype=torch.float16).contiguous()
        qn = tensors.pop(p + "self_attn.q_norm.weight").to(dev, dtype=torch.float16).contiguous()
        kn = tensors.pop(p + "self_attn.k_norm.weight").to(dev, dtype=torch.float16).contiguous()
        qkv = torch.cat(
            [
                tensors.pop(p + "self_attn.q_proj.weight"),
                tensors.pop(p + "self_attn.k_proj.weight"),
                tensors.pop(p + "self_attn.v_proj.weight"),
            ],
            dim=0,
        ).to(dev, dtype=torch.float16).contiguous()
        ow = tensors.pop(p + "self_attn.o_proj.weight").to(dev, dtype=torch.float16).contiguous()
        gu = torch.cat([tensors.pop(p + "mlp.gate_proj.weight"), tensors.pop(p + "mlp.up_proj.weight")], dim=0).to(dev, dtype=torch.float16).contiguous()
        dw = tensors.pop(p + "mlp.down_proj.weight").to(dev, dtype=torch.float16).contiguous()
        layers.append(DenseLayerCUDA(in_n, post_n, qkv, ow, qn, kn, gu, dw))
    del tensors
    gc.collect()
    print(f"[Qwen3-0.6B Drafter Ready] Total VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB", flush=True)
    return Qwen3DenseDrafterCUDA(embed_w, norm_w, layers, dev)


def generate_live(
    target: Qwen3MoEMixRunner,
    tok: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    draft_k: int,
    coalesce_experts: bool,
    expert_budget: int = 0,
    lookup: PromptLookupDrafter | None = None,
    neural: Qwen3DenseDrafterCUDA | None = None,
) -> dict[str, Any]:
    eos_id = tok.eos_token_id
    # Capture any new CUDA graphs BEFORE prefill so dummy capture inputs at pos 0..M-1 never overwrite prompt KV cache!
    _ = target.get_graph(1, True, 0)
    if draft_k > 0:
        _ = target.get_graph(draft_k + 1, coalesce_experts, expert_budget)
    if neural is not None and draft_k > 0:
        _ = neural._ensure_graph()
    torch.cuda.synchronize()

    next_tok = target.prefill(prompt_ids)
    if neural is not None and draft_k > 0:
        neural.prefill(prompt_ids)
    torch.cuda.synchronize()

    generated: list[int] = [next_tok]
    history: list[int] = list(prompt_ids) + [next_tok]
    cur_pos = len(prompt_ids)
    verify_steps = 0
    total_accepted = 0

    t0 = time.perf_counter()
    while len(generated) < max_tokens and next_tok != eos_id:
        rem = max_tokens - len(generated)
        if draft_k <= 0 or rem <= 1:
            preds = target.step_graph(1, [next_tok], cur_pos, True, 0)
            cur_pos += 1
            next_tok = int(preds[0])
            generated.append(next_tok)
            history.append(next_tok)
            continue

        draft_toks: list[int] = []
        used_neural = False
        if lookup is not None:
            draft_toks = lookup.propose(history, draft_k)
        elif neural is not None:
            draft_toks = neural.propose(next_tok, cur_pos, draft_k)
            used_neural = True

        if not draft_toks:
            preds = target.step_graph(1, [next_tok], cur_pos, True, 0)
            if neural is not None:
                _ = neural.step_1tok(next_tok, cur_pos)
            cur_pos += 1
            next_tok = int(preds[0])
            generated.append(next_tok)
            history.append(next_tok)
            continue

        k_actual = len(draft_toks)
        m_graph = draft_k + 1
        padded_in = [next_tok] + draft_toks + [next_tok] * (draft_k - k_actual)
        preds = target.step_graph(m_graph, padded_in, cur_pos, coalesce_experts, expert_budget)

        n_match = 0
        for i in range(k_actual):
            if preds[i] == draft_toks[i]:
                n_match += 1
            else:
                break

        bonus_tok = int(preds[n_match])
        accepted = draft_toks[:n_match] + [bonus_tok]
        if used_neural and neural is not None and n_match == draft_k:
            # Drafter already wrote [next_tok, d_0, ..., d_{K-2}]; commit d_{K-1} at cur_pos + K
            _ = neural.step_1tok(draft_toks[-1], cur_pos + draft_k)

        cur_pos += n_match + 1
        verify_steps += 1
        total_accepted += len(accepted)

        for tid in accepted:
            generated.append(tid)
            history.append(tid)
            next_tok = tid
            if len(generated) >= max_tokens or tid == eos_id:
                break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    text = tok.decode(generated)
    return {
        "tokens_generated": len(generated),
        "elapsed_s": round(elapsed, 3),
        "tok_s": round(len(generated) / max(1e-6, elapsed), 2),
        "verify_steps": verify_steps,
        "mean_accepted_per_step": round(total_accepted / max(1, verify_steps), 2) if verify_steps > 0 else 0.0,
        "text": text,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Live End-to-End Qwen3-30B-A3B Benchmark on {gpu_name} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(TARGET_REPO)
    target = stream_load_qwen3_30b_mixmoe(dev)
    drafter_06b = load_qwen3_06b_drafter(dev)
    lookup = PromptLookupDrafter(max_ngram=5, min_ngram=2)

    p_edit = tok.apply_chat_template(
        [{"role": "user", "content": CODING_EDIT_USER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_open = tok.apply_chat_template(
        [{"role": "user", "content": OPEN_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    edit_ids = tok.encode(p_edit)
    open_ids = tok.encode(p_open)
    print(f"Prompt lengths: edit={len(edit_ids)} tokens | open={len(open_ids)} tokens", flush=True)

    # Warmup graphs once
    _ = generate_live(target, tok, edit_ids, max_tokens=24, draft_k=7, coalesce_experts=False, lookup=lookup)
    _ = generate_live(target, tok, edit_ids, max_tokens=24, draft_k=7, coalesce_experts=True, lookup=lookup)

    cases = [
        ("edit_1tok_baseline", edit_ids, 0, True, 0, None, None),
        ("edit_k7_old_per_slot_v031", edit_ids, 7, False, 0, lookup, None),
        ("edit_k7_new_tc_coalesced_v040", edit_ids, 7, True, 0, lookup, None),
        ("edit_k11_old_per_slot_v031", edit_ids, 11, False, 0, lookup, None),
        ("edit_k11_new_tc_coalesced_v040", edit_ids, 11, True, 0, lookup, None),
        ("edit_k11_new_tc_coalesced_b16", edit_ids, 11, True, 16, lookup, None),
        ("open_1tok_baseline", open_ids, 0, True, 0, None, None),
        ("open_k5_old_per_slot_v031", open_ids, 5, False, 0, None, drafter_06b),
        ("open_k5_new_tc_coalesced_v040", open_ids, 5, True, 0, None, drafter_06b),
    ]

    baselines: dict[str, str] = {}
    out_runs: dict[str, Any] = {}
    for name, pids, dk, coal, bud, lkp, nrl in cases:
        res = generate_live(
            target,
            tok,
            pids,
            max_tokens=200,
            draft_k=dk,
            coalesce_experts=coal,
            expert_budget=bud,
            lookup=lkp,
            neural=nrl,
        )
        grp = "edit" if name.startswith("edit_") else "open"
        if dk == 0:
            baselines[grp] = res["text"]
        exact = res["text"] == baselines.get(grp, "")
        txt = res.pop("text")
        out_runs[name] = {
            **res,
            "draft_k": dk,
            "coalesce_experts": coal,
            "expert_budget": bud,
            "exact_match": exact,
            "snippet": txt[:180],
        }
        print(
            f"[{name:32s}] {res['tok_s']:6.2f} tok/s | acc={res['mean_accepted_per_step']:5.2f} "
            f"| steps={res['verify_steps']:2d} | exact={str(exact):5s}",
            flush=True,
        )

    vram_peak_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
    final = {
        "gpu": gpu_name,
        "target_model": TARGET_REPO,
        "draft_model": DRAFT_REPO,
        "mixmoe_bits_per_weight": 2.5,
        "peak_vram_gib": vram_peak_gib,
        "runs": out_runs,
    }
    p = Path("results/exp3_breakthroughs/live_qwen3_30b_l4_toks.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {p} (peak VRAM = {vram_peak_gib:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
