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

### Full Neural Block-Diffusion Drafting (`DFlash2-4bit` + Zero-Replay Exact GDN Rollback, v0.2.0)

Source: [`experiments/exp4_m5_dflash2_specmoe.py`](experiments/exp4_m5_dflash2_specmoe.py), [`results/exp2_m5/qwen36_m5_dflash2_specmoe.json`](results/exp2_m5/qwen36_m5_dflash2_specmoe.json)  
Model-agnostic `patch_any_moe_for_specmoe` + `DFlash2Drafter` (`mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit`, 6 layers, `456 MB`, shared target `embed_tokens`/`lm_head`, 1 parallel pass per block) + **Zero-Replay Exact `GatedDeltaNet` Rollback** (`0` full-model MoE replays on partial acceptance):

| Workload (`Apple M5 24 GB`, `200` greedy tokens) | Mode | Decode Speed | vs 1-tok | Avg Accepted | Bit-Exact vs 1-tok | Peak RAM |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: |
| **Open-ended Dijkstra (0% prompt overlap)** | 1-tok baseline (`ExpertFlow 3-bit`) | `42.36 tok/s` | `1.00×` | — | `True` | `14.09 GiB` |
| **Open-ended Dijkstra (0% prompt overlap)** | `DFlash2` (`mode=lossless`, `K=7`) | `51.31 tok/s` | `1.21×` | `3.62 / 8` | **`True`** | `14.09 GiB` |
| **Open-ended Dijkstra (0% prompt overlap)** | **`DFlash2 + SpecMoE` (`B=16`, `K=7`)** | **`68.53 tok/s`** | **`1.62×`** | **`4.63 / 8`** | clean code | `14.09 GiB` |
| **Python LRU Refactoring** | 1-tok baseline (`ExpertFlow 3-bit`) | `39.52 tok/s` | `1.00×` | — | `True` | `14.14 GiB` |
| **Python LRU Refactoring** | **`DFlash2` (`mode=lossless`, `K=11`)** | **`107.22 tok/s`** *(warm peak `123.7`)* | **`2.71×`** | **`11.06 / 12`** | **`True`** | `14.14 GiB` |
| **Python LRU Refactoring** | **`DFlash2 + SpecMoE` (`B=16`, `K=11`)** | **`113.18 tok/s`** *(warm peak `130.5`)* | **`2.86×`** | **`10.47 / 12`** | clean code | `14.14 GiB` |

### `v0.3.0` Ablation — FR-Prompt 49K Sliced Vocab + Bucketed Staircase Confidence Gate + `MixMoE 2.50 b/w`

Sources: [`experiments/exp5_m5_specmoe_v2_ablation.py`](experiments/exp5_m5_specmoe_v2_ablation.py), [`results/exp2_m5/specmoe_v2_m5_ablation.json`](results/exp2_m5/specmoe_v2_m5_ablation.json)  
Zero-dequantization `FR-Prompt 49K` vocabulary slicing cuts `DFlash2` block proposal (`bs=8`) from **`10.40 ms` → `5.94 ms` (`1.75×` faster)** while preserving **100% lossless** target verification across `248,320` tokens:

| Paired Workload (`Apple M5 24 GB`, `MixMoE 2.50 b/w`, `200` tok) | Engine / Mode | Decode Speed | vs Paired 1-tok | Delta vs `v0.2` | Peak RAM |
| :--- | :--- | ---: | :---: | :---: | ---: |
| **Open-ended Dijkstra (0% overlap)** | 1-tok baseline | `36.17 tok/s` | `1.00×` | — | `13.14 GiB` |
| **Open-ended Dijkstra (0% overlap)** | `v0.2` Full `248K` (`K=7`, lossless) | `68.30 tok/s` | `1.89×` | `0.0%` | `13.15 GiB` |
| **Open-ended Dijkstra (0% overlap)** | **`v0.3` `FR-49K` + Staircase Gate (`K=7`, lossless)** | **`79.93 tok/s`** | **`2.21×`** | **`+17.0%`** | **`13.15 GiB`** |
| **Python LRU Refactoring** | 1-tok baseline | `30.26 tok/s` | `1.00×` | — | `13.19 GiB` |
| **Python LRU Refactoring** | `v0.2` Full `248K` (`K=11`, lossless, `exact=True`) | `137.49 tok/s` | `4.54×` | `0.0%` | `13.19 GiB` |
| **Python LRU Refactoring** | **`v0.3` `FR-49K` + Staircase Gate (`K=11`, lossless, `exact=True`)** | **`161.97 tok/s`** | **`5.35×`** | **`+17.8%`** | **`13.19 GiB`** |

---

## Live CUDA Roofline Finding — `NVIDIA A100-SXM4-80GB` (`vLLM 0.35.0`, `Qwen/Qwen3.6-35B-A3B-FP8`)

Source: [`results/exp1_cuda/a100_qwen36_fp8_mtp.json`](results/exp1_cuda/a100_qwen36_fp8_mtp.json)  
All 35 GiB FP8 weights fit 100% inside 80 GB HBM2e (`2,039 GB/s`):

| Mode (`A100-80GB`, `vLLM 0.35.0 FULL CG`) | `c=1` (`256` tok) | `c=4` (`1,024` tok) | Delta vs Stock MTP |
| :--- | ---: | ---: | :---: |
| `Stock vLLM 0.35.0` (no spec) | `173.14 tok/s` | `502.36 tok/s` | — |
| **`Stock vLLM 0.35.0 + Native MTP (k=5)`** | **`272.83 tok/s` (`1.58×`)** | **`703.14 tok/s` (`1.40×`)** | **`0.0%` (best on 2 TB/s HBM)** |
| `SpecMoE` (`mode=budgeted`, `B=24`, `MTP k=5`) | `252.57 tok/s` | `639.04 tok/s` | `-7.4%` (`c=1`) / `-9.1%` (`c=4`) |
| `SpecMoE` (`mode=budgeted`, `B=16`, `MTP k=5`) | `238.72 tok/s` | `625.45 tok/s` | `-12.5%` (`c=1`) / `-11.0%` (`c=4`) |

**Key Roofline Law (when to enable `mode="budgeted"` vs `mode="lossless"`):**
- On **`>= 1.5 TB/s` full-HBM GPUs** (`A100-80GB`, `H100`, `H200`), reading 33 FP8 experts (`~3.1 MB` each) is NOT the dominant bottleneck — expert budgeting loses more from slightly lower acceptance / routing overhead (`-7%..-13%`) than it saves in HBM time. Use **`mode="lossless"`** (`272.8 tok/s` `c=1`, `703.1 tok/s` `c=4`).
- On **bandwidth-constrained hardware** (`Apple Silicon M5 153 GB/s`, `L4 300 GB/s`, or **PCIe-offloaded MoE** via `ExpertFlow` at `12–25 GB/s`), expert union reads dominate step latency — enabling **`mode="budgeted"` (`B=16`)** cuts expert traffic by **`-52%`** and boosts throughput by **`+20.2%` on top of lossless speculation** (`89.1 → 107.1 tok/s` on M5, **`5.19×`** faster than `srcterm/streamlx`).

### CUDA `v0.3.0` Breakthrough — Post-TopK Sentinel Skip & FR-Prompt Sliced Head (`NVIDIA L4 24 GB`, `FULL CUDA Graph`)

Sources: [`experiments/exp6_cuda_specmoe_v2_bench.py`](experiments/exp6_cuda_specmoe_v2_bench.py), [`results/exp1_cuda/specmoe_v2_l4_cuda.json`](results/exp1_cuda/specmoe_v2_l4_cuda.json)  
Fixing pre-topK logit masking with **post-topK sentinel routing (`topk_id = -1, weight = 0.0`)** paired with 1-cycle pre-`w13` + `w2` zero-slot skipping in [`MixMoE v0.3.1`](https://github.com/Isk4R1oT/mixmoe) and **FR-Prompt 49K Vocabulary Slicing** (`248,320 → 49,280` active draft rows, 100% lossless):

| Component (`NVIDIA L4`, `FULL CUDA Graph`, `256E top-8`) | Baseline | `SpecMoE v0.3.0` | Speedup | Notes |
| :--- | ---: | ---: | :---: | :--- |
| Draft `lm_head` + `top-16` selector (`L=8`) | `4166.7 µs` (`248K`) | **`856.1 µs`** (`FR-Prompt 49K`) | **`4.87×`** | 100% lossless target verify |
| Full MoE FFN Verify (`M=8`, `B=20`) | `871.4 µs` (unbudgeted) | **`486.4 µs`** (`41/64` slots) | **`1.79×`** | `0` substitute experts |
| Full MoE FFN Verify (`M=8`, `B=16`) | `871.4 µs` (unbudgeted) | **`416.8 µs`** (`35/64` slots) | **`2.09×`** | **`10.10×` vs FP16 cuBLAS** |
| Full MoE FFN Verify (`M=8`, `B=12`) | `871.4 µs` (unbudgeted) | **`346.1 µs`** (`29/64` slots) | **`2.52×`** | **`12.16×` vs FP16 cuBLAS** |
| Full MoE FFN Verify (`M=12`, `B=16`) | `1366.0 µs` (unbudgeted) | **`620.5 µs`** (`54/96` slots) | **`2.20×`** | `0` substitute experts |
| Full MoE FFN Verify (`M=12`, `B=12`) | `1366.0 µs` (unbudgeted) | **`533.5 µs`** (`45/96` slots) | **`2.56×`** | `0` substitute experts |

---

## Architecture & Phase-2 `ExpertFlow` / `MixMoE` Integration

- `src/specmoe/config.py`: `SpecMoEConfig` (`mode="lossless" | "budgeted"`, `expert_budget`, `utility_threshold`) and `ExpertBudgetProvider` protocol (`get_resident_mask(layer_idx)`).
- `src/specmoe/fr_vocab_and_gate.py`: `FRPromptVocabIndex` (`[0 .. base_k) U context_ids`, 100% lossless `5×–7×` draft head compression) and `StaircaseConfidenceGate` (online self-calibrating bucketed prefix gate inspired by *DSpark*, *EVICT*, and `arXiv:2610.34440`).
- `src/specmoe/budget_router.py` & `src/specmoe/telemetry.py`: Zero-sync (`FULL CUDA Graph` safe) top-`B` expert budgeting, lossless *EcoSpec* overlap scoring, and *Cascade* utility controller.
- `src/specmoe/mlx_gdn_rollback.py`: Bit-exact Zero-Replay `Deferred-Commit` rollback for hybrid `ArraysCache` + `KVCache` (`ml-explore/mlx-lm#1446`).
- `src/specmoe/mlx_dflash2.py`, `src/specmoe/mlx_mtp.py` & `src/specmoe/mlx_spec_engine.py`: Model-agnostic `patch_any_moe_for_specmoe`, `DFlash2Drafter` with zero-dequantization FR-Prompt sliced head, `NativeMTPDrafter` (closes `ml-explore/mlx-lm#1462` for `qwen3_5_mtp` / `deepseek_v3_mtp`), `NeuralModelDrafter`, and `PromptLookupDrafter`.
- `src/specmoe/triton_budget_moe.py` & `src/specmoe/vllm_plugin.py`: Fused Triton post-topK sentinel mask+renorm kernel (`id = -1, w = 0.0`) and zero-fork `vLLM` plugin (`VLLM_PLUGINS=specmoe`).

---

## Quick Start

```bash
# Run unit tests (24/24 passing: router, Triton/PyTorch parity, bit-exact GDN rollback, DFlash2)
PYTHONPATH=src pytest -v

# Run live Apple Silicon M5 benchmark: DFlash2 + SpecMoE + ExpertFlow (113–130 tok/s)
PYTHONPATH=.:src python3 experiments/exp4_m5_dflash2_specmoe.py

# Activate zero-fork vLLM plugin on CUDA (e.g. L4 / A100 with gpt-oss-20b + DFlash)
SPECMOE_ENABLE=1 SPECMOE_MODE=budgeted SPECMOE_EXPERT_BUDGET=12 VLLM_PLUGINS=specmoe \
    python3 experiments/exp1_l4_gpt_oss_dflash.py
```

## License
Apache-2.0
