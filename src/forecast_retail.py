"""In-memory LightGBM quantile backtest for canonical retail sales."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import Settings
from src.retail_forecast_dataset import build_retail_forecast_dataset

FORECAST_HORIZON_DAYS = 14
INITIAL_STEP_DAYS = 14
SOURCE_COVERAGE_CUTOFF = date(2011, 12, 8)
TARGET_COLUMN = "target_gross_units_14d"
SEASONAL_NAIVE_FORECAST_COLUMN = "seasonal_naive_forecast_14d"
FEATURE_COLUMNS = (
    "gross_units_sold_at_cutoff",
    "is_missing_sales_record_at_cutoff",
    "lag_1",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_mean_28",
    "observed_sales_days_7",
    "observed_sales_days_28",
)

# Keep the baseline tuple unchanged; this is the only optional experiment feature set.
EXPERIMENT_FEATURE_COLUMNS = FEATURE_COLUMNS + ("seasonal_naive_forecast_14d",)
ROLL_SUM_14_FEATURE_COLUMNS = FEATURE_COLUMNS + ("roll_sum_14",)
QUANTILES = (0.1, 0.5, 0.9)
RETAIL_QUANTILE_MODEL_NAME = "lgbm_quantile_retail_v1"
RETAIL_QUANTILE_EXPERIMENT_MODEL_NAME = "lgbm_quantile_retail_v1_plus_seasonal_naive14"
RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME = "lgbm_quantile_retail_v1_plus_roll_sum14"
RETAIL_MEAN_MODEL_NAME = "lgbm_conditional_mean_retail_v1"


@dataclass(frozen=True)
class RetailBacktestResult:
    """Metrics and held-out predictions, kept in memory."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame


@dataclass(frozen=True)
class RetailSeasonalNaiveResult:
    """Point metrics and predictions for the seasonal-naive benchmark."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame


@dataclass(frozen=True)
class RetailMeanDiagnosticResult:
    """Conditional-mean metrics and predictions, kept in memory."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame


def _as_date(value: date | str, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a date or ISO-format date string") from exc


def generate_forecast_cutoffs(
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    step_days: int = INITIAL_STEP_DAYS,
) -> list[date]:
    """Return inclusive, chronological forecast cutoffs at a fixed day step."""
    first = _as_date(first_cutoff_date, "first_cutoff_date")
    last = _as_date(last_cutoff_date, "last_cutoff_date")
    if step_days <= 0:
        raise ValueError("step_days must be positive")
    if last < first:
        raise ValueError("last_cutoff_date must be on or after first_cutoff_date")

    cutoffs = []
    cutoff = first
    while cutoff <= last:
        cutoffs.append(cutoff)
        cutoff += timedelta(days=step_days)
    return cutoffs


def build_retail_forecast_examples(
    conn: duckdb.DuckDBPyConnection,
    cutoff_dates: Sequence[date | str],
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
) -> pd.DataFrame:
    """Build and concatenate examples at the requested historical cutoffs."""
    if not cutoff_dates:
        raise ValueError("cutoff_dates must contain at least one cutoff")
    examples = [
        build_retail_forecast_dataset(conn, cutoff, source_coverage_cutoff)
        for cutoff in cutoff_dates
    ]
    return pd.concat(examples, ignore_index=True)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Calculate mean pinball loss for one quantile."""
    errors = y_true - y_pred
    return float(np.mean(np.maximum(quantile * errors, (quantile - 1) * errors)))


def calculate_retail_metrics(
    y_true: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> dict[str, float]:
    """Calculate point, quantile, interval, and signed-bias metrics."""
    if len(y_true) == 0:
        raise ValueError("metrics require at least one complete target")
    return {
        "p50_mae": float(np.mean(np.abs(y_true - p50))),
        "pinball_p10": pinball_loss(y_true, p10, 0.1),
        "pinball_p50": pinball_loss(y_true, p50, 0.5),
        "pinball_p90": pinball_loss(y_true, p90, 0.9),
        "p10_p90_coverage": float(np.mean((y_true >= p10) & (y_true <= p90))),
        "mean_prediction_interval_width": float(np.mean(p90 - p10)),
        "p50_signed_bias": float(np.mean(p50 - y_true)),
    }


def calculate_point_forecast_metrics(
    y_true: np.ndarray, prediction: np.ndarray
) -> dict[str, float]:
    """Calculate point MAE and signed bias using the retail P50 definitions."""
    if len(y_true) == 0:
        raise ValueError("metrics require at least one complete target")
    return {
        "point_mae": float(np.mean(np.abs(y_true - prediction))),
        "point_signed_bias": float(np.mean(prediction - y_true)),
    }


def calculate_mean_diagnostic_metrics(
    y_true: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    """Calculate mean-model MAE, RMSE, and signed bias."""
    if len(y_true) == 0:
        raise ValueError("metrics require at least one complete target")
    error = prediction - y_true
    return {
        "mean_mae": float(np.mean(np.abs(error))),
        "mean_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mean_signed_bias": float(np.mean(error)),
    }


def _ensure_retail_backtest_predictions_table(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS retail_backtest_predictions (
            sku_id VARCHAR NOT NULL,
            cutoff_date DATE NOT NULL,
            target_end_date DATE NOT NULL,
            actual DOUBLE NOT NULL,
            p10 DOUBLE NOT NULL,
            p50 DOUBLE NOT NULL,
            p90 DOUBLE NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_name VARCHAR NOT NULL,
            PRIMARY KEY (sku_id, cutoff_date, horizon_days, model_name)
        )
        """
    )


def _persist_retail_backtest_predictions(
    conn: duckdb.DuckDBPyConnection,
    result: RetailBacktestResult,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    model_name: str = RETAIL_QUANTILE_MODEL_NAME,
) -> None:
    required = {
        "sku_id",
        "cutoff_date",
        "target_end_date",
        "actual",
        "p10",
        "p50",
        "p90",
    }
    missing = required.difference(result.predictions.columns)
    if missing:
        raise ValueError(f"retail backtest predictions are missing columns: {sorted(missing)}")
    if result.predictions.empty:
        raise ValueError("retail backtest predictions are empty")

    replacements = result.predictions.loc[:, sorted(required)].copy()
    replacements["horizon_days"] = horizon_days
    replacements["model_name"] = model_name

    _ensure_retail_backtest_predictions_table(conn)
    conn.register("retail_prediction_replacements", replacements)
    try:
        conn.execute("BEGIN TRANSACTION")
        # Replace only matching run keys so other horizons and models remain intact.
        conn.execute(
            """
            DELETE FROM retail_backtest_predictions
            WHERE EXISTS (
                SELECT 1
                FROM retail_prediction_replacements AS replacement
                WHERE retail_backtest_predictions.sku_id = replacement.sku_id
                  AND retail_backtest_predictions.cutoff_date = replacement.cutoff_date
                  AND retail_backtest_predictions.horizon_days = replacement.horizon_days
                  AND retail_backtest_predictions.model_name = replacement.model_name
            )
            """
        )
        conn.execute(
            """
            INSERT INTO retail_backtest_predictions
            SELECT
                sku_id,
                cutoff_date,
                target_end_date,
                actual,
                p10,
                p50,
                p90,
                horizon_days,
                model_name
            FROM retail_prediction_replacements
            """
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.unregister("retail_prediction_replacements")


def _ensure_retail_mean_diagnostic_predictions_table(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS retail_mean_diagnostic_predictions (
            sku_id VARCHAR NOT NULL,
            cutoff_date DATE NOT NULL,
            target_end_date DATE NOT NULL,
            actual DOUBLE NOT NULL,
            mean_prediction DOUBLE NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_name VARCHAR NOT NULL,
            PRIMARY KEY (sku_id, cutoff_date, horizon_days, model_name)
        )
        """
    )


def _persist_retail_mean_diagnostic_predictions(
    conn: duckdb.DuckDBPyConnection,
    result: RetailMeanDiagnosticResult,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    model_name: str = RETAIL_MEAN_MODEL_NAME,
) -> None:
    required = {
        "sku_id",
        "cutoff_date",
        "target_end_date",
        "actual",
        "mean_prediction",
    }
    missing = required.difference(result.predictions.columns)
    if missing:
        raise ValueError(
            f"retail mean diagnostic predictions are missing columns: {sorted(missing)}"
        )
    if result.predictions.empty:
        raise ValueError("retail mean diagnostic predictions are empty")

    replacements = result.predictions.loc[:, sorted(required)].copy()
    replacements["horizon_days"] = horizon_days
    replacements["model_name"] = model_name

    _ensure_retail_mean_diagnostic_predictions_table(conn)
    conn.register("retail_mean_replacements", replacements)
    try:
        conn.execute("BEGIN TRANSACTION")
        # Replace only matching mean-diagnostic run keys.
        conn.execute(
            """
            DELETE FROM retail_mean_diagnostic_predictions
            WHERE EXISTS (
                SELECT 1
                FROM retail_mean_replacements AS replacement
                WHERE retail_mean_diagnostic_predictions.sku_id = replacement.sku_id
                  AND retail_mean_diagnostic_predictions.cutoff_date = replacement.cutoff_date
                  AND retail_mean_diagnostic_predictions.horizon_days = replacement.horizon_days
                  AND retail_mean_diagnostic_predictions.model_name = replacement.model_name
            )
            """
        )
        conn.execute(
            """
            INSERT INTO retail_mean_diagnostic_predictions
            SELECT
                sku_id,
                cutoff_date,
                target_end_date,
                actual,
                mean_prediction,
                horizon_days,
                model_name
            FROM retail_mean_replacements
            """
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.unregister("retail_mean_replacements")


def _validate_forecast_examples(examples: pd.DataFrame, validate_features: bool = True) -> None:
    cutoff_dates = pd.to_datetime(examples["cutoff_date"]).dt.normalize()
    keys = pd.DataFrame({"sku_id": examples["sku_id"], "cutoff_date": cutoff_dates})
    if keys.duplicated().any():
        raise ValueError("forecast examples contain duplicate (sku_id, cutoff_date) rows")

    if validate_features:
        try:
            feature_values = examples.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("forecast features must be numeric") from exc
        feature_array = feature_values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(feature_array).any():
            raise ValueError("forecast features cannot contain positive or negative infinity")

    try:
        complete_targets = pd.to_numeric(examples[TARGET_COLUMN], errors="raise").dropna()
    except (TypeError, ValueError) as exc:
        raise ValueError("complete forecast targets must be numeric") from exc
    target_array = complete_targets.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(target_array).any():
        raise ValueError("complete forecast targets must be finite")
    if (target_array < 0).any():
        raise ValueError("complete forecast targets must be non-negative")


def _feature_frame(
    rows: pd.DataFrame,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    missing_columns = set(feature_columns).difference(rows.columns)
    if missing_columns:
        raise ValueError(f"forecast examples are missing features: {sorted(missing_columns)}")
    # Keep null feature values as NaN; LightGBM handles them natively.
    return rows.loc[:, list(feature_columns)].astype("float64")


def _predict_quantiles(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    seed: int,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_train = _feature_frame(train, feature_columns)
    x_evaluate = _feature_frame(evaluate, feature_columns)
    y_train = train[TARGET_COLUMN].to_numpy(dtype=float)
    raw_predictions = []

    for quantile in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            random_state=seed,
            verbose=-1,
        )
        model.fit(x_train, y_train)
        raw_predictions.append(np.maximum(np.asarray(model.predict(x_evaluate), dtype=float), 0.0))

    raw_p10, p50, raw_p90 = raw_predictions
    # Reconcile the outer quantiles around the median rather than moving P50.
    p10 = np.minimum(raw_p10, p50)
    p90 = np.maximum(raw_p90, p50)
    return p10, p50, p90


def _predict_mean(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    seed: int,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> np.ndarray:
    x_train = _feature_frame(train, feature_columns)
    x_evaluate = _feature_frame(evaluate, feature_columns)
    y_train = train[TARGET_COLUMN].to_numpy(dtype=float)
    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        random_state=seed,
        verbose=-1,
    )
    model.fit(x_train, y_train)
    return np.maximum(np.asarray(model.predict(x_evaluate), dtype=float), 0.0)


def backtest_retail_examples(
    examples: pd.DataFrame,
    settings: Settings | None = None,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> RetailBacktestResult:
    """Evaluate every cutoff after the first using only labels available then."""
    required = {"sku_id", "cutoff_date", "target_end_date", TARGET_COLUMN, *feature_columns}
    missing_columns = required.difference(examples.columns)
    if missing_columns:
        raise ValueError(f"forecast examples are missing columns: {sorted(missing_columns)}")
    if examples.empty:
        raise ValueError("forecast examples are empty")

    _validate_forecast_examples(examples)
    cfg = settings or Settings()
    rows = examples.copy()
    rows["cutoff_date"] = pd.to_datetime(rows["cutoff_date"]).dt.normalize()
    rows["target_end_date"] = pd.to_datetime(rows["target_end_date"]).dt.normalize()
    cutoffs = [pd.Timestamp(value) for value in sorted(rows["cutoff_date"].dropna().unique())]
    if len(cutoffs) < 2:
        raise ValueError("at least two historical cutoffs are required")

    metrics_records = []
    prediction_frames = []
    # The first cutoff establishes the initial historical examples; later cutoffs
    # are evaluation origins with at least one possible prior target window.
    for evaluation_cutoff in cutoffs[1:]:
        training = rows[
            (rows["cutoff_date"] < evaluation_cutoff)
            & (rows["target_end_date"] <= evaluation_cutoff)
        ].dropna(subset=[TARGET_COLUMN, "target_end_date"])
        evaluation = rows[rows["cutoff_date"] == evaluation_cutoff].dropna(
            subset=[TARGET_COLUMN, "target_end_date"]
        )
        if evaluation.empty:
            continue
        if training.empty:
            raise ValueError(
                f"no complete training targets are available by "
                f"evaluation cutoff {evaluation_cutoff.date()}"
            )

        y_true = evaluation[TARGET_COLUMN].to_numpy(dtype=float)
        p10, p50, p90 = _predict_quantiles(
            training,
            evaluation,
            cfg.seed,
            feature_columns,
        )
        metrics_records.append(
            {
                "cutoff_date": evaluation_cutoff.date(),
                "training_rows": len(training),
                "evaluation_rows": len(evaluation),
                **calculate_retail_metrics(y_true, p10, p50, p90),
            }
        )

        predicted = evaluation[["sku_id", "cutoff_date", "target_end_date"]].copy()
        predicted["actual"] = y_true
        predicted["p10"] = p10
        predicted["p50"] = p50
        predicted["p90"] = p90
        prediction_frames.append(predicted)

    if not metrics_records:
        raise ValueError("no complete evaluation targets were available")
    return RetailBacktestResult(
        metrics=pd.DataFrame(metrics_records),
        predictions=pd.concat(prediction_frames, ignore_index=True),
    )


def backtest_retail_mean_examples(
    examples: pd.DataFrame,
    settings: Settings | None = None,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> RetailMeanDiagnosticResult:
    """Evaluate an isolated conditional-mean model on the same retail origins."""
    required = {"sku_id", "cutoff_date", "target_end_date", TARGET_COLUMN, *feature_columns}
    missing_columns = required.difference(examples.columns)
    if missing_columns:
        raise ValueError(f"forecast examples are missing columns: {sorted(missing_columns)}")
    if examples.empty:
        raise ValueError("forecast examples are empty")

    _validate_forecast_examples(examples)
    cfg = settings or Settings()
    rows = examples.copy()
    rows["cutoff_date"] = pd.to_datetime(rows["cutoff_date"]).dt.normalize()
    rows["target_end_date"] = pd.to_datetime(rows["target_end_date"]).dt.normalize()
    cutoffs = [pd.Timestamp(value) for value in sorted(rows["cutoff_date"].dropna().unique())]
    if len(cutoffs) < 2:
        raise ValueError("at least two historical cutoffs are required")

    metrics_records = []
    prediction_frames = []
    for evaluation_cutoff in cutoffs[1:]:
        training = rows[
            (rows["cutoff_date"] < evaluation_cutoff)
            & (rows["target_end_date"] <= evaluation_cutoff)
        ].dropna(subset=[TARGET_COLUMN, "target_end_date"])
        evaluation = rows[rows["cutoff_date"] == evaluation_cutoff].dropna(
            subset=[TARGET_COLUMN, "target_end_date"]
        )
        if evaluation.empty:
            continue
        if training.empty:
            raise ValueError(
                f"no complete training targets are available by "
                f"evaluation cutoff {evaluation_cutoff.date()}"
            )

        y_true = evaluation[TARGET_COLUMN].to_numpy(dtype=float)
        mean_prediction = _predict_mean(
            training,
            evaluation,
            cfg.seed,
            feature_columns,
        )
        metrics_records.append(
            {
                "cutoff_date": evaluation_cutoff.date(),
                "training_rows": len(training),
                "evaluation_rows": len(evaluation),
                **calculate_mean_diagnostic_metrics(y_true, mean_prediction),
            }
        )

        predicted = evaluation[["sku_id", "cutoff_date", "target_end_date"]].copy()
        predicted["actual"] = y_true
        predicted["mean_prediction"] = mean_prediction
        prediction_frames.append(predicted)

    if not metrics_records:
        raise ValueError("no complete evaluation targets were available")
    return RetailMeanDiagnosticResult(
        metrics=pd.DataFrame(metrics_records),
        predictions=pd.concat(prediction_frames, ignore_index=True),
    )


def backtest_retail_seasonal_naive_examples(examples: pd.DataFrame) -> RetailSeasonalNaiveResult:
    """Evaluate the seasonal-naive point forecast at each rolling origin."""
    required = {
        "sku_id",
        "cutoff_date",
        "target_end_date",
        TARGET_COLUMN,
        SEASONAL_NAIVE_FORECAST_COLUMN,
    }
    missing_columns = required.difference(examples.columns)
    if missing_columns:
        raise ValueError(f"forecast examples are missing columns: {sorted(missing_columns)}")
    if examples.empty:
        raise ValueError("forecast examples are empty")

    _validate_forecast_examples(examples, validate_features=False)
    try:
        forecasts = pd.to_numeric(examples[SEASONAL_NAIVE_FORECAST_COLUMN], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("seasonal-naive forecasts must be numeric") from exc
    forecast_array = forecasts.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(forecast_array).all() or (forecast_array < 0).any():
        raise ValueError("seasonal-naive forecasts must be finite and non-negative")

    rows = examples.copy()
    rows["cutoff_date"] = pd.to_datetime(rows["cutoff_date"]).dt.normalize()
    rows["target_end_date"] = pd.to_datetime(rows["target_end_date"]).dt.normalize()
    cutoffs = [pd.Timestamp(value) for value in sorted(rows["cutoff_date"].dropna().unique())]
    if len(cutoffs) < 2:
        raise ValueError("at least two historical cutoffs are required")

    metrics_records = []
    prediction_frames = []
    # Match LightGBM's convention: the first cutoff establishes history; later ones are origins.
    for evaluation_cutoff in cutoffs[1:]:
        training = rows[
            (rows["cutoff_date"] < evaluation_cutoff)
            & (rows["target_end_date"] <= evaluation_cutoff)
        ].dropna(subset=[TARGET_COLUMN, "target_end_date"])
        evaluation = rows[rows["cutoff_date"] == evaluation_cutoff].dropna(
            subset=[TARGET_COLUMN, "target_end_date"]
        )
        if evaluation.empty:
            continue
        if training.empty:
            raise ValueError(
                f"no complete training targets are available by evaluation cutoff "
                f"{evaluation_cutoff.date()}"
            )

        y_true = evaluation[TARGET_COLUMN].to_numpy(dtype=float)
        prediction = evaluation[SEASONAL_NAIVE_FORECAST_COLUMN].to_numpy(dtype=float)
        metrics_records.append(
            {
                "cutoff_date": evaluation_cutoff.date(),
                "evaluation_rows": len(evaluation),
                **calculate_point_forecast_metrics(y_true, prediction),
            }
        )

        predicted = evaluation[["sku_id", "cutoff_date", "target_end_date"]].copy()
        predicted["actual"] = y_true
        predicted["point_forecast"] = prediction
        prediction_frames.append(predicted)

    if not metrics_records:
        raise ValueError("no complete evaluation targets were available")
    return RetailSeasonalNaiveResult(
        metrics=pd.DataFrame(metrics_records),
        predictions=pd.concat(prediction_frames, ignore_index=True),
    )


def run_retail_quantile_backtest(
    conn: duckdb.DuckDBPyConnection,
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
    step_days: int = INITIAL_STEP_DAYS,
    settings: Settings | None = None,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    model_name: str = RETAIL_QUANTILE_MODEL_NAME,
) -> RetailBacktestResult:
    """Build historical examples and run the in-memory quantile backtest."""
    cutoffs = generate_forecast_cutoffs(first_cutoff_date, last_cutoff_date, step_days)
    examples = build_retail_forecast_examples(conn, cutoffs, source_coverage_cutoff)
    result = backtest_retail_examples(examples, settings, feature_columns)
    _persist_retail_backtest_predictions(
        conn,
        result,
        horizon_days=FORECAST_HORIZON_DAYS,
        model_name=model_name,
    )
    return result


def run_retail_quantile_feature_experiment(
    conn: duckdb.DuckDBPyConnection,
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
    step_days: int = INITIAL_STEP_DAYS,
    settings: Settings | None = None,
) -> RetailBacktestResult:
    """Run only the seasonal-naive feature experiment."""
    return run_retail_quantile_backtest(
        conn,
        first_cutoff_date,
        last_cutoff_date,
        source_coverage_cutoff,
        step_days,
        settings,
        EXPERIMENT_FEATURE_COLUMNS,
        RETAIL_QUANTILE_EXPERIMENT_MODEL_NAME,
    )


def run_retail_quantile_roll_sum_14_experiment(
    conn: duckdb.DuckDBPyConnection,
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
    step_days: int = INITIAL_STEP_DAYS,
    settings: Settings | None = None,
) -> RetailBacktestResult:
    """Run only the trailing 14-day demand-total feature experiment."""
    return run_retail_quantile_backtest(
        conn,
        first_cutoff_date,
        last_cutoff_date,
        source_coverage_cutoff,
        step_days,
        settings,
        ROLL_SUM_14_FEATURE_COLUMNS,
        RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME,
    )


def run_retail_mean_diagnostic(
    conn: duckdb.DuckDBPyConnection,
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
    step_days: int = INITIAL_STEP_DAYS,
    settings: Settings | None = None,
) -> RetailMeanDiagnosticResult:
    """Run only the isolated conditional-mean retail diagnostic."""
    cutoffs = generate_forecast_cutoffs(first_cutoff_date, last_cutoff_date, step_days)
    examples = build_retail_forecast_examples(conn, cutoffs, source_coverage_cutoff)
    result = backtest_retail_mean_examples(examples, settings, FEATURE_COLUMNS)
    _persist_retail_mean_diagnostic_predictions(
        conn,
        result,
        horizon_days=FORECAST_HORIZON_DAYS,
        model_name=RETAIL_MEAN_MODEL_NAME,
    )
    return result


def run_retail_seasonal_naive_backtest(
    conn: duckdb.DuckDBPyConnection,
    first_cutoff_date: date | str,
    last_cutoff_date: date | str,
    source_coverage_cutoff: date | str = SOURCE_COVERAGE_CUTOFF,
    step_days: int = INITIAL_STEP_DAYS,
) -> RetailSeasonalNaiveResult:
    """Build the same cutoff examples and run the point-only seasonal benchmark."""
    cutoffs = generate_forecast_cutoffs(first_cutoff_date, last_cutoff_date, step_days)
    examples = build_retail_forecast_examples(conn, cutoffs, source_coverage_cutoff)
    return backtest_retail_seasonal_naive_examples(examples)
