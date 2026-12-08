# SpecMoE

**Expert-Budgeted & Lossless Overlap Speculative Decoding for Hybrid `GatedDeltaNet + MoE` LLMs on `vLLM` (CUDA) and `MLX` (Apple Silicon).**

Zero-fork plugin (`VLLM_PLUGINS=specmoe` for `vLLM`, drop-in `SpecMoE` wrapper for `mlx-lm`) that solves the two blockers crippling speculative decoding on 2026 fine-grained Sparse MoE models (`Qwen3.6-35B-A3B`, `openai/gpt-oss-20b`, `DeepSeek-V3`):

1. **Expert Union Explosion:** Single-token decode reads `8` experts per layer, while parallel verification of `K=6..8` draft tokens activates `33–48` unique experts (`4×` memory-bandwidth blowup). `SpecMoE` caps active experts to a layer-wise top-`B` budget (`MoE-Spec`) inside zero-sync CUDA/Metal routing or dynamically gates `K` via *Cascade* utility.
2. **Non-Trimmable Hybrid Caches (`GatedDeltaNet` / `ArraysCache`):** Standard `mlx-lm` rejects speculative decoding on hybrid `GatedDeltaNet + Attention` models (`ml-explore/mlx-lm#1446`). `SpecMoE` provides O(1) snapshot + exact deferred-commit rollback (`max_abs_err == 0.0`).

---

## Live Hardware Ablation — Apple Silicon `MacBook M5 (24 GB)` (`Qwen3.6-35B-A3B`)

Sources: [`experiments/exp2_m5_qwen36_spec.py`](experiments/exp2_m5_qwen36_spec.py), [`results/exp2_m5/qwen36_m5_specmoe.json`](results/exp2_m5/qwen36_m5_specmoe.json), [`results/exp2_m5/qwen36_m5_streamlx_baseline.json`](results/exp2_m5/qwen36_m5_streamlx_baseline.json)  
Workload: identical Python refactoring prompt (`200` greedy tokens, 40-layer `256E top-8` `GatedDeltaNet + MoE`):

| Engine / Stack (`Apple M5 24 GB`, `Qwen3.6-35B-A3B-4bit`, `20.4 GB`) | Decode Speed | vs `streamlx` | vs 1-tok | Unique Experts / Layer | Avg Accepted | Peak RAM |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: |
| Stock `mlx-lm 0.32.2` | CRASH (Metal OOM) | — | — | — | — | OOM |
| `srcterm/streamlx` (GitHub SOTA, SSD streaming) | `20.63 tok/s` | `1.00×` | — | `8.0` | — | `12.75 GiB` |
| `ExpertFlow-MLX` solo (`Fused w13 3-bit, gs=128`) | `50.95 tok/s` | `2.47×` | `1.00×` | `8.0` | — | `13.68 GiB` |
| **`ExpertFlow + SpecMoE` (`mode=lossless`, `K=6`, exact GDN rollback)** | **`89.13 tok/s`** | **`4.32×`** | **`1.75×`** | `33.3` (`4.16×` union) | `5.60` | `13.68 GiB` |
| **`ExpertFlow + SpecMoE` (`mode=budgeted`, `B=16`, `K=6`)** | **`107.09 tok/s`** | **`5.19×`** | **`2.10×`** | **`16.0` (`-52%` traffic)** | **`5.66`** | **`13.68 GiB`** |
| **`ExpertFlow + SpecMoE` (`mode=budgeted`, `B=12`, `K=6`)** | **`109.07 tok/s`** | **`5.29×`** | **`2.14×`** | **`12.0` (`-64%` traffic)** | `5.51` | **`13.68 GiB`** |

---

## Architecture & Phase-2 `ExpertFlow` Integration

- `src/specmoe/config.py`: `SpecMoEConfig` (`mode="lossless" | "budgeted"`, `expert_budget`, `utility_threshold`) and `ExpertBudgetProvider` protocol (`get_resident_mask(layer_idx)` — allows an external LFU expert cache such as `ExpertFlow` to bias speculative verification toward HBM-resident experts).
- `src/specmoe/budget_router.py`: Strictly zero-sync (`0` `.item()` calls, `FULL CUDA Graph` safe) top-`B` expert budgeting with zero-mass fallback and lossless *EcoSpec* marginal overlap scoring.
- `src/specmoe/telemetry.py`: *Cascade* per-iteration utility controller (`utility = accepted_tokens / (unique_experts / base_top_k)`).
- `src/specmoe/mlx_gdn_rollback.py`: Bit-exact `Deferred-Commit` rollback for hybrid `ArraysCache` + `KVCache` (`ml-explore/mlx-lm#1446`).
- `src/specmoe/triton_budget_moe.py` & `src/specmoe/vllm_plugin.py`: Fused Triton mask + re-normalization kernel and zero-fork `vLLM` plugin (`VLLM_PLUGINS=specmoe`).

---

## Quick Start

```bash
# Run unit tests (21/21 passing: router, Triton/PyTorch parity, bit-exact GDN rollback)
PYTHONPATH=src pytest -v

# Run live Apple Silicon M5 benchmark on Qwen3.6-35B-A3B
PYTHONPATH=src python3 experiments/exp2_m5_qwen36_spec.py

# Activate zero-fork vLLM plugin on CUDA (e.g. L4 / A100 with gpt-oss-20b + DFlash)
SPECMOE_ENABLE=1 SPECMOE_MODE=budgeted SPECMOE_EXPERT_BUDGET=12 VLLM_PLUGINS=specmoe \
    python3 experiments/exp1_l4_gpt_oss_dflash.py
```

## License
Apache-2.0
