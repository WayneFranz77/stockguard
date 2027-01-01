"""Tests for rolling-origin backtesting in StockGuard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.fetch_sample import generate_sample_data
from src.backtest import BacktestConfig, run_backtest
from src.config import Settings
from src.db import get_connection
from src.ingest import ingest_csvs


def test_rolling_backtest_persists_and_bounds_metrics(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_sample_data(raw_dir, seed=123)

    # Explicitly isolate ingestion, backtesting, and persistence
    # from the development database.
    test_db = tmp_path / "test.duckdb"
    settings = Settings(db_path=test_db)

    ingest_csvs(raw_dir, settings=settings)

    cfg = BacktestConfig(
        horizon_days=7,
        step_days=14,
        min_train_days=60,
    )

    df = run_backtest(cfg, settings=settings)

    assert not df.empty
    assert {
        "cutoff_date",
        "model_mae",
        "naive_mae",
        "coverage_80",
        "stochastic_cost",
    }.issubset(df.columns)

    assert (df["model_mae"] >= 0).all()
    assert (df["coverage_80"].between(0.0, 1.0)).all()
    assert (df["stochastic_fill_rate"].between(0.0, 1.0)).all()
    assert (df["deterministic_fill_rate"].between(0.0, 1.0)).all()

    # Verify persistence in the same temporary database used
    # for ingestion and backtesting.
    conn = get_connection(settings.resolved_db_path)

    try:
        persisted = conn.execute(
            "SELECT COUNT(*) FROM backtest_runs WHERE horizon_days = ?",
            [cfg.horizon_days],
        ).fetchone()
    finally:
        conn.close()

    assert persisted is not None
    assert persisted[0] == len(df)
    assert isinstance(
        pd.Timestamp(df["cutoff_date"].iloc[0]),
        pd.Timestamp,
    )
