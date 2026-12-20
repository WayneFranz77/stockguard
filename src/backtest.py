"""Rolling-origin backtest for StockGuard quantile forecasts and order policies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Settings
from src.db import get_connection


@dataclass(frozen=True)
class BacktestConfig:
    horizon_days: int = 7
    step_days: int = 7
    min_train_days: int = 60
    scenario_weights: tuple[float, float, float] = (0.25, 0.50, 0.25)


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _policy_metrics(
    order_qty: np.ndarray,
    y_eval: np.ndarray,
    unit_cost: np.ndarray,
    hold_cost: np.ndarray,
    penalty: np.ndarray,
) -> tuple[float, float, int]:
    fulfilled = np.minimum(order_qty, y_eval)
    leftover = np.maximum(order_qty - y_eval, 0.0)
    shortage = np.maximum(y_eval - order_qty, 0.0)
    cost = float(np.sum(order_qty * unit_cost + leftover * hold_cost + shortage * penalty))
    demand_sum = float(np.sum(y_eval))
    fill_rate = float(np.sum(fulfilled) / demand_sum) if demand_sum > 0 else 1.0
    stockouts = int(np.sum(shortage > 0))
    return cost, fill_rate, stockouts


def _policy_metrics(
    order_qty: np.ndarray,
    y_eval: np.ndarray,
    unit_cost: np.ndarray,
    hold_cost: np.ndarray,
    penalty: np.ndarray,
) -> tuple[float, float, int]:
    fulfilled = np.minimum(order_qty, y_eval)
    leftover = np.maximum(order_qty - y_eval, 0.0)
    shortage = np.maximum(y_eval - order_qty, 0.0)
    cost = float(np.sum(order_qty * unit_cost + leftover * hold_cost + shortage * penalty))
    demand_sum = float(np.sum(y_eval))
    fill_rate = float(np.sum(fulfilled) / demand_sum) if demand_sum > 0 else 1.0
    stockouts = int(np.sum(shortage > 0))
    return cost, fill_rate, stockouts


def _ensure_backtest_table(conn) -> None:
    # Persist rolling-origin results so README and CI checks can query them deterministically.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS backtest_runs (
            cutoff_date DATE,
            horizon_days INTEGER,
            n_rows INTEGER,
            model_mae DOUBLE,
            naive_mae DOUBLE,
            pinball_q10 DOUBLE,
            pinball_q50 DOUBLE,
            pinball_q90 DOUBLE,
            coverage_80 DOUBLE,
            stochastic_cost DOUBLE,
            deterministic_cost DOUBLE,
            stochastic_fill_rate DOUBLE,
            deterministic_fill_rate DOUBLE,
            stochastic_stockouts INTEGER,
            deterministic_stockouts INTEGER
        )
        """
    )


def run_backtest(cfg: BacktestConfig | None = None) -> pd.DataFrame:
    cfg = cfg or BacktestConfig()
    conn = get_connection(Settings().resolved_db_path)
    try:
        _ensure_backtest_table(conn)
        df = conn.execute("SELECT * FROM v_demand_features ORDER BY sale_date, sku_id").df()
    finally:
        conn.close()

    if df.empty:
        raise RuntimeError("v_demand_features is empty; run ingest first.")

    df["ds"] = pd.to_datetime(df["sale_date"])
    dates = sorted(df["ds"].unique())
    start_date = dates[0] + pd.Timedelta(days=cfg.min_train_days)
    last_cutoff = dates[-1] - pd.Timedelta(days=cfg.horizon_days)

    feature_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c
        not in {
            "units_sold",
            "unit_cost",
            "holding_cost_rate",
            "stockout_penalty",
            "moq",
            "max_capacity",
        }
    ]

    cutoffs: list[pd.Timestamp] = []
    cur = start_date
    while cur <= last_cutoff:
        cutoffs.append(cur)
        cur += pd.Timedelta(days=cfg.step_days)

    records: list[dict] = []
    w10, w50, w90 = cfg.scenario_weights

    for cutoff in cutoffs:
        # Strict temporal boundary: prevent any future leakage into training or lag features.
        train = df[df["ds"] < cutoff].dropna(subset=feature_cols + ["units_sold"])
        window_end = cutoff + pd.Timedelta(days=cfg.horizon_days)
        eval_df = df[(df["ds"] >= cutoff) & (df["ds"] < window_end)].copy()
        if train.empty or eval_df.empty:
            continue

        X_train = train[feature_cols]
        y_train = train["units_sold"].to_numpy(dtype=float)
        X_eval = eval_df[feature_cols]
        y_eval = eval_df["units_sold"].to_numpy(dtype=float)

        # Lightweight fallback if lightgbm is unavailable; otherwise quantile GBDT.
        try:
            import lightgbm as lgb

            preds = {}
            for q, alpha in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=alpha,
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=42,
                    verbose=-1,
                )
                model.fit(X_train, y_train)
                preds[q] = np.clip(model.predict(X_eval), 0.0, None)
        except ImportError:
            q50_val = float(np.median(y_train))
            preds = {
                "q10": np.full_like(y_eval, max(0.0, q50_val * 0.7)),
                "q50": np.full_like(y_eval, max(0.0, q50_val)),
                "q90": np.full_like(y_eval, max(0.0, q50_val * 1.3)),
            }

        # Enforce quantile monotonicity (q10 <= q50 <= q90).
        q10 = preds["q10"]
        q50 = np.maximum(q10, preds["q50"])
        q90 = np.maximum(q50, preds["q90"])

        naive = eval_df["lag_1"].fillna(eval_df["units_sold"].mean()).to_numpy(dtype=float)
        model_mae = float(np.mean(np.abs(y_eval - q50)))
        naive_mae = float(np.mean(np.abs(y_eval - naive)))
        coverage_80 = float(np.mean((y_eval >= q10) & (y_eval <= q90)))

        # Aggregate horizon demand per SKU/warehouse to evaluate replenishment policies.
        unit_cost = eval_df["unit_cost"].fillna(10.0).to_numpy(dtype=float)
        hold_cost = eval_df["holding_cost_rate"].fillna(1.0).to_numpy(dtype=float)
        penalty = eval_df["stockout_penalty"].fillna(25.0).to_numpy(dtype=float)
        moq = eval_df["moq"].fillna(0.0).to_numpy(dtype=float)
        cap = eval_df["max_capacity"].fillna(1e9).to_numpy(dtype=float)

        q_stoch = np.minimum(cap, np.maximum(moq, w10 * q10 + w50 * q50 + w90 * q90))
        q_det = np.minimum(cap, np.maximum(moq, q50))

        s_cost, s_fill, s_stockouts = _policy_metrics(
            q_stoch, y_eval, unit_cost, hold_cost, penalty
        )
        d_cost, d_fill, d_stockouts = _policy_metrics(q_det, y_eval, unit_cost, hold_cost, penalty)

        records.append(
            {
                "cutoff_date": cutoff.date(),
                "horizon_days": cfg.horizon_days,
                "n_rows": len(eval_df),
                "model_mae": model_mae,
                "naive_mae": naive_mae,
                "pinball_q10": _pinball_loss(y_eval, q10, 0.1),
                "pinball_q50": _pinball_loss(y_eval, q50, 0.5),
                "pinball_q90": _pinball_loss(y_eval, q90, 0.9),
                "coverage_80": coverage_80,
                "stochastic_cost": s_cost,
                "deterministic_cost": d_cost,
                "stochastic_fill_rate": s_fill,
                "deterministic_fill_rate": d_fill,
                "stochastic_stockouts": s_stockouts,
                "deterministic_stockouts": d_stockouts,
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        raise RuntimeError("No valid rolling backtest cutoffs generated; check dataset date span.")

    conn = get_connection(Settings().resolved_db_path)
    try:
        _ensure_backtest_table(conn)
        conn.execute("DELETE FROM backtest_runs WHERE horizon_days = ?", [cfg.horizon_days])
        conn.register("bt_df", result)
        conn.execute("INSERT INTO backtest_runs SELECT * FROM bt_df")
    finally:
        conn.close()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling-origin backtest for StockGuard.")
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--min-train-days", type=int, default=60)
    args = parser.parse_args()

    cfg = BacktestConfig(
        horizon_days=args.horizon_days,
        step_days=args.step_days,
        min_train_days=args.min_train_days,
    )
    df = run_backtest(cfg)
    print(
        df[
            [
                "cutoff_date",
                "model_mae",
                "naive_mae",
                "coverage_80",
                "stochastic_fill_rate",
                "deterministic_fill_rate",
                "stochastic_cost",
                "deterministic_cost",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
