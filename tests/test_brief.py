"""Tests for guardrailed planner brief generation in StockGuard."""

from __future__ import annotations

from src.brief import BriefConfig, generate_brief, render_deterministic_brief


def test_deterministic_brief_handles_empty_payload() -> None:
    text = render_deterministic_brief({"horizon_days": 7, "n_cutoffs": 0})
    assert "No backtest_runs rows found" in text


def test_generate_brief_falls_back_when_ollama_unreachable() -> None:
    cfg = BriefConfig(
        horizon_days=7,
        ollama_url="http://127.0.0.1:1/api/generate",
        timeout_seconds=0.2,
        use_ollama=True,
    )
    result = generate_brief(cfg)
    assert result["source"] == "deterministic_fallback"
    assert "StockGuard Planner Brief" in result["brief"]
