"""Cascade-style per-iteration utility controller and expert-union telemetry."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpecMoETelemetry:
    """Running statistics for speculative MoE verification."""

    steps: int = 0
    total_accepted: int = 0
    total_unique_experts: int = 0
    total_base_experts: int = 0

    @property
    def mean_accepted(self) -> float:
        return self.total_accepted / max(1, self.steps)

    @property
    def mean_union_ratio(self) -> float:
        return self.total_unique_experts / max(1, self.total_base_experts)


class CascadeUtilityController:
    """Dynamically adapts speculation depth `K` from `utility = accepted_tokens / (unique_experts / base_top_k)`."""

    def __init__(
        self,
        *,
        min_k: int = 0,
        max_k: int = 8,
        initial_k: int = 4,
        ema_alpha: float = 0.2,
        utility_threshold: float = 1.05,
    ) -> None:
        self.min_k = min_k
        self.max_k = max_k
        self.current_k = max(min_k, min(max_k, initial_k))
        self.ema_alpha = ema_alpha
        self.utility_threshold = utility_threshold
        self.ema_utility: float | None = None
        self.stats = SpecMoETelemetry()

    def observe(self, *, accepted_tokens: int, unique_experts: int, base_top_k: int) -> int:
        """Record one verification step and return the recommended next speculation depth `K`."""
        self.stats.steps += 1
        self.stats.total_accepted += max(1, accepted_tokens)
        self.stats.total_unique_experts += max(1, unique_experts)
        self.stats.total_base_experts += max(1, base_top_k)

        cost_ratio = max(1.0, float(unique_experts) / float(max(1, base_top_k)))
        utility = float(max(1, accepted_tokens)) / cost_ratio
        if self.ema_utility is None:
            self.ema_utility = utility
        else:
            self.ema_utility = self.ema_alpha * utility + (1.0 - self.ema_alpha) * self.ema_utility

        if self.ema_utility < self.utility_threshold:
            self.current_k = max(self.min_k, self.current_k - 1)
        elif self.ema_utility > self.utility_threshold * 1.25:
            self.current_k = min(self.max_k, self.current_k + 1)
        return self.current_k
