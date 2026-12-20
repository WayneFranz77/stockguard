from __future__ import annotations

import uuid
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import Settings
from src.db import get_connection, run_sql_file

FEATURE_COLS = [
    "promo_flag",
    "dow",
    "doy",
    "lead_time_days",
    "moq",
    "unit_cost",
    "holding_cost_rate",
    "stockout_penalty",
    "max_capacity",
    "lag_1",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_28",
]

CAT_COLS = ["sku_id", "warehouse_id"]


@dataclass(frozen=True)
class ForecastMetrics:
    run_id: str
    as_of_date: str
    rows_scored: int
    pinball_q10: float
    pinball_q50: float
    pinball_q90: float
    coverage_80: float
    naive_mae: float
    model_mae: float


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sale_date"] = pd.to_datetime(out["sale_date"])
    for col in CAT_COLS:
        out[col] = out[col].astype("category")
    return out


def train_and_forecast_quantiles(
    as_of_date: str = "2025-11-30",
    horizon_days: int = 30,
    settings: Settings | None = None,
) -> ForecastMetrics:
    cfg = settings or Settings()
    conn = get_connection(cfg.resolved_db_path)
    try:
        run_sql_file(conn, cfg.root_dir / "sql" / "schema.sql")
        run_sql_file(conn, cfg.root_dir / "sql" / "features.sql")

        df = conn.execute("SELECT * FROM v_demand_features ORDER BY sale_date, sku_id;").df()
    finally:
        conn.close()

    df = _prepare_frame(df)
    cutoff = pd.Timestamp(as_of_date)
    end_date = cutoff + pd.Timedelta(days=horizon_days)

    train_df = df[(df["sale_date"] <= cutoff) & (df["lag_14"].notna())].copy()
    test_df = df[(df["sale_date"] > cutoff) & (df["sale_date"] <= end_date)].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(f"Insufficient rows for train/test split around as_of_date={as_of_date}")

    x_train = train_df[FEATURE_COLS + CAT_COLS]
    y_train = train_df["units_sold"].to_numpy(dtype=float)

    x_test = test_df[FEATURE_COLS + CAT_COLS]
    y_test = test_df["units_sold"].to_numpy(dtype=float)

    quantiles = {0.1: "q10", 0.5: "q50", 0.9: "q90"}
    preds: dict[str, np.ndarray] = {}
    losses: dict[str, float] = {}

    for alpha, col_name in quantiles.items():
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=cfg.seed,
            verbose=-1,
        )
        model.fit(x_train, y_train)
        raw_pred = np.clip(model.predict(x_test), 0.0, None)
        preds[col_name] = raw_pred
        losses[col_name] = pinball_loss(y_test, raw_pred, alpha)

    # Enforce monotonicity: q10 <= q50 <= q90
    q10 = np.minimum(preds["q10"], preds["q50"])
    q50 = preds["q50"]
    q90 = np.maximum(preds["q90"], q50)

    coverage_80 = float(np.mean((y_test >= q10) & (y_test <= q90)))
    naive_pred = test_df["roll_mean_7"].fillna(test_df["lag_7"]).fillna(0.0).to_numpy(dtype=float)
    naive_mae = float(np.mean(np.abs(y_test - naive_pred)))
    model_mae = float(np.mean(np.abs(y_test - q50)))

    run_id = f"fcst_{cutoff.strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}"
    forecast_rows = pd.DataFrame(
        {
            "forecast_run_id": run_id,
            "as_of_date": cutoff.date(),
            "target_date": test_df["sale_date"].dt.date.to_numpy(),
            "sku_id": test_df["sku_id"].astype(str).to_numpy(),
            "warehouse_id": test_df["warehouse_id"].astype(str).to_numpy(),
            "q10": q10,
            "q50": q50,
            "q90": q90,
            "model_name": "lgbm_quantile_v1",
        }
    )

    conn = get_connection(cfg.resolved_db_path)
    try:
        conn.register("forecast_rows_df", forecast_rows)
        conn.execute("""
            INSERT INTO forecasts_quantile
            SELECT
                forecast_run_id,
                as_of_date,
                target_date,
                sku_id,
                warehouse_id,
                q10,
                q50,
                q90,
                model_name
            FROM forecast_rows_df;
            """)
    finally:
        conn.close()

    return ForecastMetrics(
        run_id=run_id,
        as_of_date=as_of_date,
        rows_scored=len(test_df),
        pinball_q10=losses["q10"],
        pinball_q50=losses["q50"],
        pinball_q90=losses["q90"],
        coverage_80=coverage_80,
        naive_mae=naive_mae,
        model_mae=model_mae,
    )


if __name__ == "__main__":
    metrics = train_and_forecast_quantiles()
    print(metrics)
