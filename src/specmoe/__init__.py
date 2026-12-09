"""SpecMoE: Expert-Budgeted & Lossless Overlap Speculative Decoding for Hybrid MoE LLMs."""
from __future__ import annotations

from specmoe.config import ExpertBudgetProvider, SpecMoEConfig, SpecMoEMode
from specmoe.fr_vocab_and_gate import FRPromptVocabIndex, StaircaseConfidenceGate

__all__ = [
    "ExpertBudgetProvider",
    "FRPromptVocabIndex",
    "SpecMoEConfig",
    "SpecMoEMode",
    "StaircaseConfidenceGate",
]
__version__ = "0.4.0"
