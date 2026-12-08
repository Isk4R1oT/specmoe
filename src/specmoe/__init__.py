"""SpecMoE: Expert-Budgeted & Lossless Overlap Speculative Decoding for Hybrid MoE LLMs."""
from __future__ import annotations

from specmoe.config import ExpertBudgetProvider, SpecMoEConfig, SpecMoEMode

__all__ = [
    "ExpertBudgetProvider",
    "SpecMoEConfig",
    "SpecMoEMode",
]
__version__ = "0.1.0"
