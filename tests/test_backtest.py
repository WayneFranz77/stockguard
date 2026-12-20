"""Tests for rolling-origin backtesting in StockGuard."""

from __future__ import annotations

import pandas as pd

from src.backtest import BacktestConfig, run_backtest
from src.config import Settings
from src.db import get_connection


def test_rolling_backtest_persists_and_bounds_metrics() -> None:
    cfg = BacktestConfig(horizon_days=7, step_days=14, min_train_days=60)
    df = run_backtest(cfg)

    assert not df.empty
    assert {"cutoff_date", "model_mae", "naive_mae", "coverage_80", "stochastic_cost"}.issubset(
        df.columns
    )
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
