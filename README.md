# SpecMoE

`SpecMoE` is a speculative decoding runtime for hybrid `GatedDeltaNet + MoE` language models on `vLLM` (CUDA) and `MLX` (Apple Silicon).

It runs as a zero-fork `vLLM` plugin (`VLLM_PLUGINS=specmoe`) or a drop-in `mlx-lm` patcher (`patch_any_moe_for_specmoe`), addressing three concrete bottlenecks that break or slow down speculative decoding on modern sparse MoE architectures (`Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `openai/gpt-oss-20b`, and `DeepSeek-V3`):

1. When you verify `8..12` draft tokens in parallel, the router activates `26..53` unique experts across `64..96` slots instead of the `8` experts read during single-token decode. `SpecMoE v0.4.0` pairs with [`MixMoE v0.4.0`](https://github.com/Isk4R1oT/mixmoe) to deduplicate active experts on the GPU via bitmask coalescing (so each unique expert is streamed once from memory onto CUDA Tensor Cores or Apple Metal SIMD lanes without permuting tokens), and it also provides an optional post-topK sentinel budget (`topk_id = -1, weight = 0.0`) when memory bandwidth is tight.
2. In stock `mlx-lm`, speculative decoding fails whenever recurrent `GatedDeltaNet` (`ArraysCache`) layers mix with standard `KVCache` attention layers (`ml-explore/mlx-lm#1446`). `SpecMoE` takes an O(1) reference snapshot of immutable `ArraysCache` buffers before verification and replays only the lightweight recurrent delta update on accepted tokens (`max_abs_err == 0.0`, with zero MoE FFN recomputation).
3. Because `248K`-token draft heads dominate block-proposal latency, `SpecMoE` slices the drafter head down to `[0 .. 49152) U prompt_ids` (`FR-Prompt 49K`), fuses context and proposal KV projections in `DFlash2`, vectorizes `CandidateSelector` transition scoring, and snaps draft lengths to discrete `StaircaseConfidenceGate` buckets so MLX and CUDA Graphs do not recompile across shapes.

## Measured hardware performance

### 1. NVIDIA `L4 (24 GB)` (`FULL CUDA Graph`, `v0.4.0` Tensor-Core bitmask-coalesced verification)

Sources: [`experiments/exp8_cuda_breakthrough1_bench.py`](experiments/exp8_cuda_breakthrough1_bench.py), [`results/exp3_breakthroughs/breakthrough1_l4_cuda.json`](results/exp3_breakthroughs/breakthrough1_l4_cuda.json), [`results/exp1_cuda/specmoe_v2_l4_cuda.json`](results/exp1_cuda/specmoe_v2_l4_cuda.json).

| Component / regime (`NVIDIA L4`, `FULL CUDA Graph`, `256E top-8`) | `v0.3` baseline | `v0.4.0` latency | Speedup | Details |
| :--- | ---: | ---: | :---: | :--- |
| Draft `lm_head` + `top-16` selector (`L=8`) | `4166.7 us` (`248K`) | `856.1 us` (`FR-49K`) | `4.87x` | 100% lossless target verify |
| Causal speculative MoE verify (`M=8`, `U=26/64`, lossless) | `741.4 us` (per-slot) | `345.1 us` (TC coalesced) | `2.15x` | `12.20x` vs FP16 cuBLAS (`4208.6 us`) |
| Causal speculative MoE verify (`M=8`, `B=16 / B=12`) | `741.4 us` (per-slot) | `251.9 us / 240.6 us` | `2.94x / 3.08x` | `0` substitute experts |
| Independent Zipf MoE verify (`M=8`, `U=40/64`, lossless) | `878.1 us` (per-slot) | `628.7 us` (TC coalesced) | `1.40x` | `max_abs_err = 0.00098` |
| Independent Zipf MoE verify (`M=8`, `B=20 / B=16 / B=12`) | `878.1 us` (per-slot) | `292.9 / 251.9 / 239.6 us` | `3.00x / 3.49x / 3.66x` | `17.56x` vs FP16 cuBLAS |
| Causal speculative MoE verify (`M=16`, `U=45/128`, lossless) | `1758.2 us` (per-slot) | `1052.7 us` (TC coalesced) | `1.67x` | No token permutation or padding |

### 2. Apple Silicon `MacBook M5 (24 GB)` (`Qwen3.6-35B-A3B`, `200` greedy tokens)

Sources: [`experiments/exp7_m5_breakthrough1_bench.py`](experiments/exp7_m5_breakthrough1_bench.py), [`results/exp3_breakthroughs/breakthrough1_m5.json`](results/exp3_breakthroughs/breakthrough1_m5.json), [`results/exp2_m5/specmoe_v2_m5_ablation.json`](results/exp2_m5/specmoe_v2_m5_ablation.json).

| Workload (`Apple M5 24 GB`, `Qwen3.6-35B-A3B`) | Stack / version | Decode speed | vs 1-tok | Avg accepted | Bit-exact vs 1-tok | Peak RAM |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: |
| Python LRU refactoring | Stock `mlx-lm 0.32.2` (4-bit) | Metal OOM | n/a | n/a | n/a | `>20.4 GiB` |
| Python LRU refactoring | `srcterm/streamlx` (SSD streaming) | `20.63 tok/s` | n/a | n/a | n/a | `12.75 GiB` |
| Python LRU refactoring | `MixMoE 2.50 b/w` (`1-tok` baseline) | `45.23..46.41 tok/s` | `1.00x` | n/a | `True` | `13.19 GiB` |
| Python LRU refactoring | `v0.2` `DFlash2` full `248K` (`K=11`, lossless) | `137.49 tok/s` | `3.04x` | `11.06 / 12` | `True` | `13.19 GiB` |
| Python LRU refactoring | `v0.3` `FR-49K` + Staircase Gate (`K=11`, lossless) | `161.97..164.53 tok/s` | `3.58x` | `11.06 / 12` | `True` | `13.19 GiB` |
| Python LRU refactoring | `v0.4.0` inline quad-coalesced Metal (`K=11`, lossless) | `186.89 tok/s` | `4.13x` (`9.06x` vs `streamlx`) | `11.06 / 12` | `True` | `13.19 GiB` |
| Open-ended Dijkstra (`0%` overlap) | `MixMoE 2.50 b/w` (`1-tok` baseline) | `47.15 tok/s` | `1.00x` | n/a | `True` | `13.14 GiB` |
| Open-ended Dijkstra (`0%` overlap) | `v0.3` `FR-49K` + Staircase Gate (`K=7`, lossless) | `79.93 tok/s` | `1.70x` | `3.81 / 8` | `False` (3-bit cal) | `13.15 GiB` |
| Open-ended Dijkstra (`0%` overlap) | `v0.4.0` `FR-49K` + Staircase Gate (`K=7`, lossless) | `98.59 tok/s` | `2.09x` | `3.98 / 8` | `True` | `13.15 GiB` |

### 3. Roofline regime on `NVIDIA A100-SXM4-80GB` (`vLLM 0.35.0`, `Qwen3.6-35B-A3B-FP8`)

Source: [`results/exp1_cuda/a100_qwen36_fp8_mtp.json`](results/exp1_cuda/a100_qwen36_fp8_mtp.json).

When all 35 GiB of FP8 weights fit inside `2,039 GB/s` HBM2e on an `A100-80GB`, stock `vLLM + Native MTP (k=5)` runs at `272.83 tok/s` for `c=1` (`1.58x` over `173.14 tok/s`) and `703.14 tok/s` for `c=4`. In that high-bandwidth regime, you should keep `mode="lossless"` (using bitmask-coalesced verification) rather than dropping experts with `mode="budgeted"`, because trimming experts at `2 TB/s` costs `7%..12%` from slightly shorter accepted prefixes. Use `mode="budgeted"` (`B=12..20`) when expert memory reads dominate latency, such as on `L4` (`300 GB/s`), unified-memory laptops under load, or PCIe-offloaded MoE execution (`12..25 GB/s`).

### 4. Negative ablation: training-free mid-verify Logit-Lens pruning

Sources: [`experiments/exp9_m5_mid_verify_probe.py`](experiments/exp9_m5_mid_verify_probe.py), [`results/exp3_breakthroughs/breakthrough2_mid_verify_probe.json`](results/exp3_breakthroughs/breakthrough2_mid_verify_probe.json).

We also tested projecting intermediate target states `inner.norm(h_L)` (`L in {16, 20, 24, 28, 32, 35}`) onto `lm_head[top16]` (`432.6 us` per check) so that rejected causal suffixes could be sliced off mid-network. Although the projection itself matches `lm_head` to within `0.0065`, `Qwen3.6-35B`'s hybrid `GatedDeltaNet + Attention` residual stream remains in a rotated basis until layers `36..39/40`, which causes `50%..74%` false truncations (`33%..54%` accepted tokens retained) unless a separate per-layer `Tuned Lens` adapter is trained; in addition, `DFlash2` requires layer `37/40` hidden states to condition the next block. We therefore keep mid-verify pruning disabled in the training-free runtime.

## Package layout

- `src/specmoe/config.py`: `SpecMoEConfig` (`mode="lossless" | "budgeted"`, `expert_budget`, `utility_threshold`) and `ExpertBudgetProvider`.
- `src/specmoe/fr_vocab_and_gate.py`: `FRPromptVocabIndex` and `StaircaseConfidenceGate`.
- `src/specmoe/mlx_gdn_rollback.py`: Deferred-commit O(1) snapshot and recurrent-only rollback for hybrid `ArraysCache` + `KVCache` (`ml-explore/mlx-lm#1446`).
- `src/specmoe/mlx_dflash2.py`, `src/specmoe/mlx_mtp.py`, and `src/specmoe/mlx_spec_engine.py`: Model-agnostic `patch_any_moe_for_specmoe`, `DFlash2Drafter`, `NativeMTPDrafter` (`ml-explore/mlx-lm#1462`), `NeuralModelDrafter`, and `PromptLookupDrafter`.
- `src/specmoe/triton_budget_moe.py` and `src/specmoe/vllm_plugin.py`: Fused Triton post-topK sentinel filter (`id = -1, w = 0.0`) and zero-fork `VLLM_PLUGINS=specmoe` hook.

## Quick start

```bash
pip install specmoe==0.4.0 mixmoe-runtime==0.4.0

# Run unit tests (30/30 passing)
PYTHONPATH=src pytest -q

# Run paired Apple Silicon M5 benchmark (Qwen3.6-35B-A3B + MixMoE + DFlash2)
PYTHONPATH=.:src python3 experiments/exp7_m5_breakthrough1_bench.py

# Run CUDA Graph Tensor-Core bitmask-coalesced benchmark on an NVIDIA GPU
PYTHONPATH=.:src python3 experiments/exp8_cuda_breakthrough1_bench.py
```

## License

Apache-2.0
