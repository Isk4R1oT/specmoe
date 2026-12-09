"""Unit tests for FR-Prompt Vocabulary Slicing and Staircase Confidence Prefix Gate."""
from __future__ import annotations

import numpy as np
import pytest

from specmoe.fr_vocab_and_gate import FRPromptVocabIndex, StaircaseConfidenceGate


def test_fr_prompt_vocab_index_slices_and_maps_dynamic_prompt_tokens() -> None:
    idx = FRPromptVocabIndex(full_vocab_size=248320, base_vocab_size=32768)
    assert idx.is_sliced
    assert idx.active_size == 32768

    # Inject prompt with both common (<32768) and rare/multilingual (>=32768) IDs
    changed = idx.update_context([10, 500, 90715, 145000, 90715])
    assert changed
    assert idx.active_size == 32770
    assert idx.extra_ids.tolist() == [90715, 145000]

    local = np.array([10, 32767, 32768, 32769], dtype=np.int32)
    glob = idx.map_local_to_global_numpy(local)
    assert glob.tolist() == [10, 32767, 90715, 145000]


def test_staircase_confidence_gate_truncates_low_confidence_tail_and_expands_high() -> None:
    gate = StaircaseConfidenceGate(min_k=2, survival_threshold=0.30, margin_midpoint=2.0, margin_scale=1.0)

    # High-confidence block (e.g. refactoring): keeps full block of 11
    high_margins = [6.0] * 11
    assert gate.select_prefix_length(high_margins) == 11

    # Decaying open-ended block: strong first 3 tokens, weak noisy tail -> truncates to ~3-4!
    decay_margins = [5.5, 4.8, 3.5, 0.4, 0.2, 0.1, 0.1]
    k_star = gate.select_prefix_length(decay_margins)
    assert 3 <= k_star <= 4

    # Online self-calibration shifts midpoint smoothly without crashing
    for _ in range(6):
        gate.observe_verification(decay_margins[:k_star], n_matched=3)
    k_after = gate.select_prefix_length(decay_margins)
    assert 2 <= k_after <= 5


def test_staircase_confidence_gate_validation() -> None:
    with pytest.raises(ValueError):
        StaircaseConfidenceGate(min_k=0)
    with pytest.raises(ValueError):
        StaircaseConfidenceGate(survival_threshold=1.2)
