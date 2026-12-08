"""Configuration and cross-engine contracts for SpecMoE."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

SpecMoEMode = Literal["lossless", "budgeted"]


@runtime_checkable
class ExpertBudgetProvider(Protocol):
    """Optional external provider (e.g. ExpertFlow LFU slot_map) supplying HBM-resident expert masks."""

    def get_resident_mask(self, layer_idx: int) -> Any | None:
        """Return a 1D binary/float mask `[num_experts]` of hot resident experts, or `None`."""
        ...


@dataclass(frozen=True)
class SpecMoEConfig:
    """Runtime configuration for SpecMoE speculative verification."""

    mode: SpecMoEMode = "lossless"
    expert_budget: int = 16
    min_verify_tokens: int = 2
    utility_threshold: float = 1.05
    resident_bonus: float = 0.25

    def __post_init__(self) -> None:
        if self.mode not in ("lossless", "budgeted"):
            raise ValueError(f"Invalid SpecMoE mode {self.mode!r}; expected 'lossless' or 'budgeted'.")
        if self.min_verify_tokens < 1:
            raise ValueError(f"min_verify_tokens must be >= 1, got {self.min_verify_tokens}.")
        if self.utility_threshold <= 0.0:
            raise ValueError(f"utility_threshold must be > 0, got {self.utility_threshold}.")

    @classmethod
    def from_env(cls) -> SpecMoEConfig:
        """Build configuration from `SPECMOE_*` environment variables."""
        mode_raw = os.environ.get("SPECMOE_MODE", "lossless").strip().lower()
        return cls(
            mode=mode_raw,  # type: ignore[arg-type]
            expert_budget=int(os.environ.get("SPECMOE_EXPERT_BUDGET", "16")),
            min_verify_tokens=int(os.environ.get("SPECMOE_MIN_VERIFY_TOKENS", "2")),
            utility_threshold=float(os.environ.get("SPECMOE_UTILITY_THRESHOLD", "1.05")),
            resident_bonus=float(os.environ.get("SPECMOE_RESIDENT_BONUS", "0.25")),
        )
