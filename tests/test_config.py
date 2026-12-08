"""Tests for SpecMoEConfig and ExpertBudgetProvider."""
from __future__ import annotations

import pytest

from specmoe.config import ExpertBudgetProvider, SpecMoEConfig


def test_default_config_values() -> None:
    cfg = SpecMoEConfig()
    assert cfg.mode == "lossless"
    assert cfg.expert_budget == 16
    assert cfg.min_verify_tokens == 2
    assert cfg.utility_threshold == pytest.approx(1.05)
    assert cfg.resident_bonus == pytest.approx(0.25)


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPECMOE_MODE", "budgeted")
    monkeypatch.setenv("SPECMOE_EXPERT_BUDGET", "12")
    monkeypatch.setenv("SPECMOE_MIN_VERIFY_TOKENS", "3")
    monkeypatch.setenv("SPECMOE_UTILITY_THRESHOLD", "1.20")
    monkeypatch.setenv("SPECMOE_RESIDENT_BONUS", "0.50")

    cfg = SpecMoEConfig.from_env()
    assert cfg.mode == "budgeted"
    assert cfg.expert_budget == 12
    assert cfg.min_verify_tokens == 3
    assert cfg.utility_threshold == pytest.approx(1.20)
    assert cfg.resident_bonus == pytest.approx(0.50)


def test_config_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        SpecMoEConfig(mode="turbo")  # type: ignore[arg-type]


def test_expert_budget_provider_protocol() -> None:
    class _DummyProvider:
        def get_resident_mask(self, layer_idx: int) -> list[int] | None:
            return [1, 0] if layer_idx == 0 else None

    provider: ExpertBudgetProvider = _DummyProvider()
    assert provider.get_resident_mask(0) == [1, 0]
    assert provider.get_resident_mask(1) is None
