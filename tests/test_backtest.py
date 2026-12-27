"""Tests for rolling-origin backtesting in StockGuard."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from data.fetch_sample import generate_sample_data
from src.backtest import BacktestConfig, run_backtest
from src.config import Settings
from src.db import get_connection
from src.ingest import ingest_csvs


def test_rolling_backtest_persists_and_bounds_metrics(tmp_path: Path, monkeypatch) -> None:
    raw_dir = tmp_path / "raw"
    generate_sample_data(raw_dir, seed=123)

    test_db = tmp_path / "test.duckdb"
    monkeypatch.setenv("STOCKGUARD_DB_PATH", str(test_db))

    settings = Settings()
    ingest_csvs(raw_dir, settings=settings)

    cfg = BacktestConfig(horizon_days=7, step_days=14, min_train_days=60)
    df = run_backtest(cfg)

    assert not df.empty
    assert {"cutoff_date", "model_mae", "naive_mae", "coverage_80", "stochastic_cost"}.issubset(df.columns)
    assert (df["model_mae"] >= 0).all()
    assert (df["coverage_80"].between(0.0, 1.0)).all()
    assert (df["stochastic_fill_rate"].between(0.0, 1.0)).all()
    assert (df["deterministic_fill_rate"].between(0.0, 1.0)).all()

    conn = get_connection(Settings().resolved_db_path)
    try:
        persisted = conn.execute(
            "SELECT COUNT(*) FROM backtest_runs WHERE horizon_days = ?",
            [cfg.horizon_days],
        ).fetchone()
    finally:
        conn.close()

    assert persisted is not None
    assert persisted[0] == len(df)
    assert isinstance(pd.Timestamp(df["cutoff_date"].iloc[0]), pd.Timestamp)
