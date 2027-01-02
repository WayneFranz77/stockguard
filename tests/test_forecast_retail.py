"""Focused tests for the real-data retail quantile baseline."""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from src import forecast_retail
from src.config import Settings


def _examples() -> pd.DataFrame:
    cutoffs = [date(2020, 1, 1), date(2020, 1, 15), date(2020, 1, 29)]
    rows = []
    for cutoff_index, cutoff in enumerate(cutoffs):
        rows.append(
            {
                "sku_id": f"SKU-{cutoff_index}",
                "cutoff_date": cutoff,
                "target_end_date": cutoff + pd.Timedelta(days=14),
                "target_gross_units_14d": float(cutoff_index + 4),
                forecast_retail.SEASONAL_NAIVE_FORECAST_COLUMN: float((cutoff_index + 1) * 2),
                **{feature: float(cutoff_index) for feature in forecast_retail.FEATURE_COLUMNS},
            }
        )
    return pd.DataFrame(rows)


def test_cutoffs_are_chronological_and_use_initial_fourteen_day_step() -> None:
    assert forecast_retail.generate_forecast_cutoffs("2020-01-01", "2020-01-30") == [
        date(2020, 1, 1),
        date(2020, 1, 15),
        date(2020, 1, 29),
    ]


def test_training_uses_only_labels_available_at_exact_evaluation_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_targets = []

    class CaptureModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, targets):
            captured_targets.append(targets.tolist())

        def predict(self, features):
            return np.full(len(features), 5.0)

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)
    forecast_retail.backtest_retail_examples(_examples(), Settings(seed=17))

    # Jan 1's target ends Jan 15 exactly; Jan 15 is not used to train Jan 15.
    assert captured_targets[:3] == [[4.0], [4.0], [4.0]]
    assert captured_targets[3:] == [[4.0, 5.0]] * 3


def test_incomplete_targets_are_excluded_from_training_and_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_targets = []

    class CaptureModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, targets):
            seen_targets.append(targets.tolist())

        def predict(self, features):
            return np.full(len(features), 5.0)

    examples = _examples()
    incomplete_train = examples.iloc[[0]].copy()
    incomplete_train["sku_id"] = "SKU-INCOMPLETE-TRAIN"
    incomplete_train["target_gross_units_14d"] = np.nan
    incomplete_evaluation = examples.iloc[[1]].copy()
    incomplete_evaluation["sku_id"] = "SKU-INCOMPLETE-EVAL"
    incomplete_evaluation["target_gross_units_14d"] = np.nan
    examples = pd.concat([examples, incomplete_train, incomplete_evaluation], ignore_index=True)
    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)

    result = forecast_retail.backtest_retail_examples(examples)

    assert seen_targets == [[4.0]] * 3 + [[4.0, 5.0]] * 3
    assert result.metrics["cutoff_date"].tolist() == [date(2020, 1, 15), date(2020, 1, 29)]
    assert result.predictions["actual"].tolist() == [5.0, 6.0]


def test_features_use_explicit_historical_allowlist_and_keep_missing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_features = []

    class CaptureModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, targets):
            captured_features.append(features.copy())

        def predict(self, features):
            return np.ones(len(features))

    examples = _examples()
    examples["sku_leakage"] = 999
    examples.loc[0, "lag_7"] = np.nan
    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)

    forecast_retail.backtest_retail_examples(examples)

    assert tuple(captured_features[0].columns) == forecast_retail.FEATURE_COLUMNS
    assert pd.isna(captured_features[0]["lag_7"].iloc[0])


def test_duplicate_sku_cutoff_examples_are_rejected() -> None:
    examples = _examples()
    examples = pd.concat([examples, examples.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate \\(sku_id, cutoff_date\\)"):
        forecast_retail.backtest_retail_examples(examples)


@pytest.mark.parametrize("infinite_value", [np.inf, -np.inf])
def test_infinite_forecasting_features_are_rejected(infinite_value: float) -> None:
    examples = _examples()
    examples.loc[0, "lag_7"] = infinite_value

    with pytest.raises(ValueError, match="forecast features cannot contain"):
        forecast_retail.backtest_retail_examples(examples)


@pytest.mark.parametrize("invalid_target", [np.inf, -np.inf, -1.0])
def test_infinite_or_negative_complete_targets_are_rejected(invalid_target: float) -> None:
    examples = _examples()
    examples.loc[0, "target_gross_units_14d"] = invalid_target

    expected_message = (
        "complete forecast targets must be finite"
        if np.isinf(invalid_target)
        else "complete forecast targets must be non-negative"
    )
    with pytest.raises(ValueError, match=expected_message):
        forecast_retail.backtest_retail_examples(examples)


def test_predictions_are_nonnegative_ordered_and_keep_median(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = iter(([8.0], [5.0], [-2.0]))

    class CrossingModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, targets):
            pass

        def predict(self, features):
            return np.asarray(next(outputs))

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CrossingModel)
    result = forecast_retail.backtest_retail_examples(_examples().iloc[:2])
    prediction = result.predictions.iloc[0]

    assert prediction["p10"] == 5.0
    assert prediction["p50"] == 5.0
    assert prediction["p90"] == 5.0
    assert 0 <= prediction["p10"] <= prediction["p50"] <= prediction["p90"]


def test_retail_metrics_match_hand_calculated_values() -> None:
    metrics = forecast_retail.calculate_retail_metrics(
        np.array([0.0, 10.0]),
        np.array([0.0, 8.0]),
        np.array([2.0, 8.0]),
        np.array([4.0, 12.0]),
    )

    assert metrics["p50_mae"] == 2.0
    assert metrics["pinball_p10"] == pytest.approx(0.1)
    assert metrics["pinball_p50"] == 1.0
    assert metrics["pinball_p90"] == pytest.approx(0.3)
    assert metrics["p10_p90_coverage"] == 1.0
    assert metrics["mean_prediction_interval_width"] == 4.0
    assert metrics["p50_signed_bias"] == 0.0


def test_point_metrics_match_the_lightgbm_p50_definitions() -> None:
    actual = np.array([0.0, 10.0])
    prediction = np.array([2.0, 8.0])

    metrics = forecast_retail.calculate_point_forecast_metrics(actual, prediction)

    assert metrics["point_mae"] == 2.0
    assert metrics["point_signed_bias"] == 0.0


def test_mean_diagnostic_metrics_match_hand_calculated_values() -> None:
    actual = np.array([0.0, 10.0])
    prediction = np.array([2.0, 8.0])

    metrics = forecast_retail.calculate_mean_diagnostic_metrics(actual, prediction)

    assert metrics["mean_mae"] == 2.0
    assert metrics["mean_rmse"] == pytest.approx(2.0)
    assert metrics["mean_signed_bias"] == 0.0


def test_mean_diagnostic_uses_same_data_and_model_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_kwargs: list[dict[str, object]] = []
    fit_frames: list[tuple[pd.DataFrame, np.ndarray]] = []
    predict_frames: list[pd.DataFrame] = []

    class CaptureModel:
        def __init__(self, **kwargs):
            constructor_kwargs.append(kwargs)

        def fit(self, features, targets):
            fit_frames.append((features.copy(), targets.copy()))

        def predict(self, features):
            predict_frames.append(features.copy())
            return np.asarray([-2.0, 7.0])

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)
    train = pd.DataFrame(
        {
            "target_gross_units_14d": [4.0, 5.0],
            **{
                feature: [0.0, float(index)]
                for index, feature in enumerate(forecast_retail.FEATURE_COLUMNS)
            },
        }
    )
    evaluate = pd.DataFrame(
        {
            "target_gross_units_14d": [6.0, 7.0],
            **{
                feature: [1.0, float(index)]
                for index, feature in enumerate(forecast_retail.FEATURE_COLUMNS)
            },
        }
    )

    prediction = forecast_retail._predict_mean(
        train,
        evaluate,
        123,
    )

    assert prediction.tolist() == [0.0, 7.0]
    assert len(constructor_kwargs) == 1
    assert constructor_kwargs[0]["objective"] == "regression"
    assert constructor_kwargs[0]["n_estimators"] == 300
    assert constructor_kwargs[0]["learning_rate"] == 0.05
    assert constructor_kwargs[0]["num_leaves"] == 15
    assert constructor_kwargs[0]["min_child_samples"] == 20
    assert constructor_kwargs[0]["random_state"] == 123
    assert tuple(fit_frames[0][0].columns) == forecast_retail.FEATURE_COLUMNS
    assert tuple(predict_frames[0].columns) == forecast_retail.FEATURE_COLUMNS
    assert len(fit_frames[0][0]) == len(fit_frames[0][1]) == 2
    assert len(predict_frames[0]) == 2


def test_mean_diagnostic_matches_quantile_evaluation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_kwargs: list[dict[str, object]] = []
    fit_frames: list[tuple[pd.DataFrame, np.ndarray]] = []
    predict_frames: list[pd.DataFrame] = []

    class CaptureModel:
        def __init__(self, **kwargs):
            constructor_kwargs.append(kwargs)

        def fit(self, features, targets):
            fit_frames.append((features.copy(), targets.copy()))

        def predict(self, features):
            predict_frames.append(features.copy())
            return np.ones(len(features))

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)
    examples = _examples()

    baseline = forecast_retail.backtest_retail_examples(
        examples,
        Settings(seed=123),
    )

    quantile_constructor_kwargs = list(constructor_kwargs)
    quantile_fit_frames = [(features.copy(), targets.copy()) for features, targets in fit_frames]
    quantile_predict_frames = [features.copy() for features in predict_frames]

    constructor_kwargs.clear()
    fit_frames.clear()
    predict_frames.clear()
    mean = forecast_retail.backtest_retail_mean_examples(
        examples,
        Settings(seed=123),
    )

    pd.testing.assert_frame_equal(
        baseline.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
        mean.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
    )

    assert len(quantile_constructor_kwargs) == 6
    assert len(quantile_fit_frames) == 6
    assert len(quantile_predict_frames) == 6
    assert len(constructor_kwargs) == 2
    assert all(kwargs["objective"] == "regression" for kwargs in constructor_kwargs)
    assert all(kwargs["random_state"] == 123 for kwargs in constructor_kwargs)
    assert all(kwargs["n_estimators"] == 300 for kwargs in constructor_kwargs)
    assert all(kwargs["learning_rate"] == 0.05 for kwargs in constructor_kwargs)
    assert all(kwargs["num_leaves"] == 15 for kwargs in constructor_kwargs)
    assert all(kwargs["min_child_samples"] == 20 for kwargs in constructor_kwargs)
    assert len(fit_frames) == len(predict_frames) == 2

    for quantile_index, mean_index in [(0, 0), (3, 1)]:
        pd.testing.assert_frame_equal(
            quantile_fit_frames[quantile_index][0],
            fit_frames[mean_index][0],
        )
        np.testing.assert_array_equal(
            quantile_fit_frames[quantile_index][1],
            fit_frames[mean_index][1],
        )
        pd.testing.assert_frame_equal(
            quantile_predict_frames[quantile_index],
            predict_frames[mean_index],
        )

    for quantile_kwargs in quantile_constructor_kwargs:
        assert quantile_kwargs["objective"] == "quantile"
        assert quantile_kwargs["random_state"] == 123
        assert quantile_kwargs["n_estimators"] == 300
        assert quantile_kwargs["learning_rate"] == 0.05
        assert quantile_kwargs["num_leaves"] == 15
        assert quantile_kwargs["min_child_samples"] == 20

    for quantile_kwargs, mean_kwargs in zip(
        quantile_constructor_kwargs[::3],
        constructor_kwargs,
    ):
        assert quantile_kwargs["random_state"] == mean_kwargs["random_state"]
        assert quantile_kwargs["n_estimators"] == mean_kwargs["n_estimators"]
        assert quantile_kwargs["learning_rate"] == mean_kwargs["learning_rate"]
        assert quantile_kwargs["num_leaves"] == mean_kwargs["num_leaves"]
        assert quantile_kwargs["min_child_samples"] == mean_kwargs["min_child_samples"]


def _retail_prediction_result(
    *,
    cutoff: date,
    sku_id: str = "SKU-A",
    actual: float = 10.0,
    p10: float = 8.0,
    p50: float | None = 8.0,
    p90: float = 12.0,
) -> forecast_retail.RetailBacktestResult:
    target_end = cutoff + pd.Timedelta(days=14)
    predictions = pd.DataFrame(
        [
            {
                "sku_id": sku_id,
                "cutoff_date": cutoff,
                "target_end_date": target_end,
                "actual": actual,
                "p10": p10,
                "p50": p50,
                "p90": p90,
            }
        ]
    )
    return forecast_retail.RetailBacktestResult(
        metrics=pd.DataFrame(),
        predictions=predictions,
    )


def _retail_mean_result(
    *,
    cutoff: date,
    sku_id: str = "SKU-A",
    actual: float = 10.0,
    mean_prediction: float | None = 9.0,
) -> forecast_retail.RetailMeanDiagnosticResult:
    target_end = cutoff + pd.Timedelta(days=14)
    predictions = pd.DataFrame(
        [
            {
                "sku_id": sku_id,
                "cutoff_date": cutoff,
                "target_end_date": target_end,
                "actual": actual,
                "mean_prediction": mean_prediction,
            }
        ]
    )
    return forecast_retail.RetailMeanDiagnosticResult(
        metrics=pd.DataFrame(),
        predictions=predictions,
    )


def test_mean_diagnostic_persistence_is_correct_and_separate() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_mean_diagnostic_predictions(
            conn,
            _retail_mean_result(cutoff=cutoff),
        )
        persisted = conn.execute("""
            SELECT sku_id, cutoff_date, target_end_date, actual,
                   mean_prediction, horizon_days, model_name
            FROM retail_mean_diagnostic_predictions
            """).fetchdf()
        quantile_exists_row = conn.execute("""
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = 'retail_backtest_predictions'
            """).fetchone()
    finally:
        conn.close()

    assert quantile_exists_row is not None
    quantile_exists = quantile_exists_row[0]
    assert quantile_exists == 0
    assert persisted.to_dict(orient="records") == [
        {
            "sku_id": "SKU-A",
            "cutoff_date": pd.Timestamp(cutoff),
            "target_end_date": pd.Timestamp(cutoff + pd.Timedelta(days=14)),
            "actual": 10.0,
            "mean_prediction": 9.0,
            "horizon_days": 14,
            "model_name": forecast_retail.RETAIL_MEAN_MODEL_NAME,
        }
    ]


def test_mean_diagnostic_replacement_is_idempotent_and_preserves_runs() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_mean_diagnostic_predictions(
            conn,
            _retail_mean_result(cutoff=cutoff, mean_prediction=9.0),
        )
        forecast_retail._persist_retail_mean_diagnostic_predictions(
            conn,
            _retail_mean_result(cutoff=cutoff, mean_prediction=11.0),
        )
        forecast_retail._persist_retail_mean_diagnostic_predictions(
            conn,
            _retail_mean_result(
                cutoff=cutoff,
                mean_prediction=12.0,
            ),
            model_name="diagnostic_comparison",
        )
        rows = conn.execute("""
            SELECT model_name, mean_prediction
            FROM retail_mean_diagnostic_predictions
            ORDER BY model_name
            """).fetchall()
    finally:
        conn.close()

    assert rows == [
        ("diagnostic_comparison", 12.0),
        (forecast_retail.RETAIL_MEAN_MODEL_NAME, 11.0),
    ]


def test_mean_diagnostic_replacement_rolls_back() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_mean_diagnostic_predictions(
            conn,
            _retail_mean_result(cutoff=cutoff, mean_prediction=9.0),
        )

        with pytest.raises(duckdb.ConstraintException):
            forecast_retail._persist_retail_mean_diagnostic_predictions(
                conn,
                _retail_mean_result(cutoff=cutoff, mean_prediction=None),
            )

        original = conn.execute("""
            SELECT actual, mean_prediction, horizon_days, model_name
            FROM retail_mean_diagnostic_predictions
            """).fetchone()
        count_row = conn.execute(
            "SELECT COUNT(*) FROM retail_mean_diagnostic_predictions"
        ).fetchone()
        usable_row = conn.execute("SELECT 1").fetchone()
    finally:
        conn.close()

    assert original is not None
    assert count_row is not None
    assert usable_row is not None
    assert original == (
        10.0,
        9.0,
        14,
        forecast_retail.RETAIL_MEAN_MODEL_NAME,
    )
    assert count_row[0] == 1
    assert usable_row[0] == 1


def test_retail_backtest_predictions_persist_correct_values() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    result = _retail_prediction_result(cutoff=cutoff)
    try:
        forecast_retail._persist_retail_backtest_predictions(conn, result)
        persisted = conn.execute("""
            SELECT sku_id, cutoff_date, target_end_date, actual, p10, p50, p90,
                   horizon_days, model_name
            FROM retail_backtest_predictions
            """).fetchdf()
    finally:
        conn.close()

    assert persisted.to_dict(orient="records") == [
        {
            "sku_id": "SKU-A",
            "cutoff_date": pd.Timestamp(cutoff),
            "target_end_date": pd.Timestamp(cutoff + pd.Timedelta(days=14)),
            "actual": 10.0,
            "p10": 8.0,
            "p50": 8.0,
            "p90": 12.0,
            "horizon_days": 14,
            "model_name": forecast_retail.RETAIL_QUANTILE_MODEL_NAME,
        }
    ]


def test_retail_backtest_predictions_replacement_is_idempotent() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    result = _retail_prediction_result(cutoff=cutoff, p50=8.0)
    try:
        forecast_retail._persist_retail_backtest_predictions(conn, result)
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=9.0),
        )
        count_row = conn.execute("SELECT COUNT(*) FROM retail_backtest_predictions").fetchone()
        p50_row = conn.execute("SELECT p50 FROM retail_backtest_predictions").fetchone()
    finally:
        conn.close()

    assert count_row is not None
    assert p50_row is not None
    assert count_row[0] == 1
    assert p50_row[0] == 9.0


def test_retail_backtest_predictions_preserve_unrelated_runs() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff),
            horizon_days=14,
            model_name="lgbm_quantile_retail_v1",
        )
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=10.0),
            horizon_days=14,
            model_name="comparison_model",
        )
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=12.0),
            horizon_days=7,
            model_name="comparison_model",
        )
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=9.0),
            horizon_days=14,
            model_name="lgbm_quantile_retail_v1",
        )
        rows = conn.execute("""
            SELECT sku_id, cutoff_date, horizon_days, model_name, p50
            FROM retail_backtest_predictions
            ORDER BY horizon_days, model_name
            """).fetchdf()
    finally:
        conn.close()

    assert rows.to_dict(orient="records") == [
        {
            "sku_id": "SKU-A",
            "cutoff_date": pd.Timestamp(cutoff),
            "horizon_days": 7,
            "model_name": "comparison_model",
            "p50": 12.0,
        },
        {
            "sku_id": "SKU-A",
            "cutoff_date": pd.Timestamp(cutoff),
            "horizon_days": 14,
            "model_name": "comparison_model",
            "p50": 10.0,
        },
        {
            "sku_id": "SKU-A",
            "cutoff_date": pd.Timestamp(cutoff),
            "horizon_days": 14,
            "model_name": "lgbm_quantile_retail_v1",
            "p50": 9.0,
        },
    ]


def test_retail_backtest_predictions_transaction_rolls_back() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=8.0),
        )

        invalid = _retail_prediction_result(cutoff=cutoff, p50=None)
        with pytest.raises(duckdb.ConstraintException):
            forecast_retail._persist_retail_backtest_predictions(conn, invalid)

        original = conn.execute("""
            SELECT actual, p10, p50, p90, horizon_days, model_name
            FROM retail_backtest_predictions
            """).fetchone()
        count_row = conn.execute("SELECT COUNT(*) FROM retail_backtest_predictions").fetchone()
        usable_row = conn.execute("SELECT 1").fetchone()
    finally:
        conn.close()

    assert original is not None
    assert original == (
        10.0,
        8.0,
        8.0,
        12.0,
        14,
        forecast_retail.RETAIL_QUANTILE_MODEL_NAME,
    )
    assert count_row is not None
    assert usable_row is not None
    assert count_row[0] == 1
    assert usable_row[0] == 1


def test_retail_backtest_predictions_reproduce_pooled_metrics() -> None:
    conn = duckdb.connect(":memory:")
    result = forecast_retail.RetailBacktestResult(
        metrics=pd.DataFrame(),
        predictions=pd.DataFrame(
            [
                {
                    "sku_id": "SKU-A",
                    "cutoff_date": date(2020, 1, 15),
                    "target_end_date": date(2020, 1, 29),
                    "actual": 0.0,
                    "p10": 0.0,
                    "p50": 2.0,
                    "p90": 4.0,
                },
                {
                    "sku_id": "SKU-B",
                    "cutoff_date": date(2020, 1, 15),
                    "target_end_date": date(2020, 1, 29),
                    "actual": 10.0,
                    "p10": 6.0,
                    "p50": 8.0,
                    "p90": 12.0,
                },
            ]
        ),
    )
    try:
        forecast_retail._persist_retail_backtest_predictions(conn, result)
        metrics_row = conn.execute("""
            SELECT
                AVG(ABS(p50 - actual)),
                AVG(p50 - actual)
            FROM retail_backtest_predictions
            """).fetchone()
    finally:
        conn.close()

    assert metrics_row is not None
    mae, bias = metrics_row
    assert mae == pytest.approx(2.0)
    assert bias == pytest.approx(0.0)


def test_retail_holdout_cutoff_remains_out_of_evaluation_origins() -> None:
    cutoffs = forecast_retail.generate_forecast_cutoffs(
        "2011-07-07",
        "2011-11-10",
        step_days=14,
    )

    assert len(cutoffs) == 10
    assert cutoffs[-1] == date(2011, 11, 10)
    assert date(2011, 11, 24) not in cutoffs


def test_retail_feature_experiment_preserves_baseline_features() -> None:
    assert forecast_retail.FEATURE_COLUMNS == (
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
    assert forecast_retail.EXPERIMENT_FEATURE_COLUMNS == (
        *forecast_retail.FEATURE_COLUMNS,
        "seasonal_naive_forecast_14d",
    )
    assert len(forecast_retail.EXPERIMENT_FEATURE_COLUMNS) == (
        len(forecast_retail.FEATURE_COLUMNS) + 1
    )
    assert forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS == (
        *forecast_retail.FEATURE_COLUMNS,
        "roll_sum_14",
    )
    assert len(forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS) == (
        len(forecast_retail.FEATURE_COLUMNS) + 1
    )
    assert forecast_retail.RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME == (
        "lgbm_quantile_retail_v1_plus_roll_sum14"
    )


def test_roll_sum_14_experiment_has_identical_keys_and_actuals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_features: list[tuple[pd.DataFrame, np.ndarray]] = []
    predict_features: list[pd.DataFrame] = []
    constructor_kwargs: list[dict[str, object]] = []

    class CaptureModel:
        def __init__(self, **kwargs):
            constructor_kwargs.append(kwargs)

        def fit(self, features, targets):
            fit_features.append((features.copy(), targets.copy()))

        def predict(self, features):
            predict_features.append(features.copy())
            return np.ones(len(features))

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)
    examples = _examples()
    examples["roll_sum_14"] = [
        float(cutoff_index + 1) * 14.0 for cutoff_index in range(len(examples))
    ]

    baseline = forecast_retail.backtest_retail_examples(examples, Settings(seed=123))
    experiment = forecast_retail.backtest_retail_examples(
        examples,
        Settings(seed=123),
        forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        baseline.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
        experiment.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
    )

    assert len(fit_features) == 12
    assert len(predict_features) == 12

    for features, targets in fit_features[:6]:
        assert tuple(features.columns) == forecast_retail.FEATURE_COLUMNS
        assert len(features) == len(targets)

    for features, targets in fit_features[6:]:
        assert tuple(features.columns) == forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS
        assert len(features) == len(targets)

    for features in predict_features[:6]:
        assert tuple(features.columns) == forecast_retail.FEATURE_COLUMNS

    for features in predict_features[6:]:
        assert tuple(features.columns) == forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS

    baseline_fit_rows = [len(features) for features, _ in fit_features[:6]]
    experiment_fit_rows = [len(features) for features, _ in fit_features[6:]]
    assert experiment_fit_rows == baseline_fit_rows

    baseline_predict_rows = [len(features) for features in predict_features[:6]]
    experiment_predict_rows = [len(features) for features in predict_features[6:]]
    assert experiment_predict_rows == baseline_predict_rows

    baseline_kwargs = constructor_kwargs[:6]
    experiment_kwargs = constructor_kwargs[6:]

    assert len(baseline_kwargs) == 6
    assert len(experiment_kwargs) == 6
    assert [kwargs["alpha"] for kwargs in baseline_kwargs] == [0.1, 0.5, 0.9] * 2
    assert [kwargs["alpha"] for kwargs in experiment_kwargs] == [0.1, 0.5, 0.9] * 2

    for baseline_kwargs_item, experiment_kwargs_item in zip(baseline_kwargs, experiment_kwargs):
        assert baseline_kwargs_item["random_state"] == experiment_kwargs_item["random_state"] == 123
        assert baseline_kwargs_item["n_estimators"] == experiment_kwargs_item["n_estimators"] == 300
        assert (
            baseline_kwargs_item["learning_rate"] == experiment_kwargs_item["learning_rate"] == 0.05
        )
        assert baseline_kwargs_item["num_leaves"] == experiment_kwargs_item["num_leaves"] == 15
        assert (
            baseline_kwargs_item["min_child_samples"]
            == experiment_kwargs_item["min_child_samples"]
            == 20
        )
        assert (
            baseline_kwargs_item["objective"] == experiment_kwargs_item["objective"] == "quantile"
        )
        assert baseline_kwargs_item["alpha"] == experiment_kwargs_item["alpha"]


def test_retail_feature_experiment_has_identical_keys_and_actuals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_features = []
    baseline_fit_frames: list[tuple[pd.DataFrame, np.ndarray]] = []
    baseline_predict_frames: list[pd.DataFrame] = []
    experiment_fit_frames: list[tuple[pd.DataFrame, np.ndarray]] = []
    experiment_predict_frames: list[pd.DataFrame] = []
    current_fit_frames = baseline_fit_frames
    current_predict_frames = baseline_predict_frames

    class CaptureModel:
        def __init__(self, **kwargs):
            captured_features.append(kwargs)

        def fit(self, features, targets):
            current_fit_frames.append((features.copy(), targets.copy()))

        def predict(self, features):
            current_predict_frames.append(features.copy())
            return np.ones(len(features))

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", CaptureModel)
    examples = _examples()

    baseline = forecast_retail.backtest_retail_examples(examples, Settings(seed=123))

    current_fit_frames = experiment_fit_frames
    current_predict_frames = experiment_predict_frames
    experiment = forecast_retail.backtest_retail_examples(
        examples,
        Settings(seed=123),
        forecast_retail.EXPERIMENT_FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        baseline.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
        experiment.predictions[["sku_id", "cutoff_date", "target_end_date", "actual"]],
    )

    assert len(captured_features) == 12
    assert all(item["random_state"] == 123 for item in captured_features)
    assert all(
        item["n_estimators"] == 300
        and item["learning_rate"] == 0.05
        and item["num_leaves"] == 15
        and item["min_child_samples"] == 20
        for item in captured_features
    )

    for features, targets in baseline_fit_frames:
        assert tuple(features.columns) == forecast_retail.FEATURE_COLUMNS
        assert len(features) == len(targets)

    for features in baseline_predict_frames:
        assert tuple(features.columns) == forecast_retail.FEATURE_COLUMNS

    for features, targets in experiment_fit_frames:
        assert tuple(features.columns) == forecast_retail.EXPERIMENT_FEATURE_COLUMNS
        assert len(features) == len(targets)

    for features in experiment_predict_frames:
        assert tuple(features.columns) == forecast_retail.EXPERIMENT_FEATURE_COLUMNS

    baseline_fit_rows = [len(features) for features, _ in baseline_fit_frames]
    experiment_fit_rows = [len(features) for features, _ in experiment_fit_frames]
    assert experiment_fit_rows == baseline_fit_rows

    baseline_predict_rows = [len(features) for features in baseline_predict_frames]
    experiment_predict_rows = [len(features) for features in experiment_predict_frames]
    assert experiment_predict_rows == baseline_predict_rows

    for features in experiment_fit_frames:
        experiment_columns = set(features[0].columns)
        baseline_columns = set(forecast_retail.FEATURE_COLUMNS)
        assert experiment_columns.difference(baseline_columns) == {"seasonal_naive_forecast_14d"}

    for features in experiment_predict_frames:
        experiment_columns = set(features.columns)
        baseline_columns = set(forecast_retail.FEATURE_COLUMNS)
        assert experiment_columns.difference(baseline_columns) == {"seasonal_naive_forecast_14d"}


def test_retail_feature_experiment_uses_separate_persistence_identifier() -> None:
    conn = duckdb.connect(":memory:")
    cutoff = date(2020, 1, 15)
    try:
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=8.0),
            model_name=forecast_retail.RETAIL_QUANTILE_MODEL_NAME,
        )
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=9.0),
            model_name=forecast_retail.RETAIL_QUANTILE_EXPERIMENT_MODEL_NAME,
        )
        forecast_retail._persist_retail_backtest_predictions(
            conn,
            _retail_prediction_result(cutoff=cutoff, p50=10.0),
            model_name=forecast_retail.RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME,
        )
        rows = conn.execute("""
            SELECT model_name, p50
            FROM retail_backtest_predictions
            ORDER BY model_name
            """).fetchall()
    finally:
        conn.close()

    assert rows == [
        (
            forecast_retail.RETAIL_QUANTILE_MODEL_NAME,
            8.0,
        ),
        (
            forecast_retail.RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME,
            10.0,
        ),
        (
            forecast_retail.RETAIL_QUANTILE_EXPERIMENT_MODEL_NAME,
            9.0,
        ),
    ]


def test_retail_feature_experiment_runner_is_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_backtest(
        conn,
        first_cutoff,
        last_cutoff,
        source_coverage_cutoff,
        step_days,
        settings,
        feature_columns,
        model_name,
    ):
        captured.update(
            first_cutoff=first_cutoff,
            last_cutoff=last_cutoff,
            source_coverage_cutoff=source_coverage_cutoff,
            step_days=step_days,
            settings=settings,
            feature_columns=feature_columns,
            model_name=model_name,
        )
        return forecast_retail.RetailBacktestResult(
            metrics=pd.DataFrame(),
            predictions=pd.DataFrame(),
        )

    monkeypatch.setattr(
        forecast_retail,
        "run_retail_quantile_backtest",
        capture_backtest,
    )

    conn = duckdb.connect(":memory:")
    try:
        result = forecast_retail.run_retail_quantile_feature_experiment(
            conn,
            "2011-06-23",
            "2011-11-10",
            source_coverage_cutoff=date(2011, 12, 8),
            step_days=14,
            settings=Settings(seed=123),
        )
    finally:
        conn.close()

    assert isinstance(result, forecast_retail.RetailBacktestResult)
    assert captured["first_cutoff"] == "2011-06-23"
    assert captured["last_cutoff"] == "2011-11-10"
    assert captured["step_days"] == 14
    assert captured["feature_columns"] == forecast_retail.EXPERIMENT_FEATURE_COLUMNS
    assert captured["model_name"] == (forecast_retail.RETAIL_QUANTILE_EXPERIMENT_MODEL_NAME)


def test_roll_sum_14_feature_experiment_runner_is_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_backtest(
        conn,
        first_cutoff,
        last_cutoff,
        source_coverage_cutoff,
        step_days,
        settings,
        feature_columns,
        model_name,
    ):
        captured.update(
            first_cutoff=first_cutoff,
            last_cutoff=last_cutoff,
            source_coverage_cutoff=source_coverage_cutoff,
            step_days=step_days,
            settings=settings,
            feature_columns=feature_columns,
            model_name=model_name,
        )
        return forecast_retail.RetailBacktestResult(
            metrics=pd.DataFrame(),
            predictions=pd.DataFrame(),
        )

    monkeypatch.setattr(
        forecast_retail,
        "run_retail_quantile_backtest",
        capture_backtest,
    )

    conn = duckdb.connect(":memory:")
    try:
        result = forecast_retail.run_retail_quantile_roll_sum_14_experiment(
            conn,
            "2011-06-23",
            "2011-11-10",
            source_coverage_cutoff=date(2011, 12, 8),
            step_days=14,
            settings=Settings(seed=123),
        )
    finally:
        conn.close()

    assert isinstance(result, forecast_retail.RetailBacktestResult)
    assert captured["first_cutoff"] == "2011-06-23"
    assert captured["last_cutoff"] == "2011-11-10"
    assert captured["step_days"] == 14
    assert captured["feature_columns"] == (forecast_retail.ROLL_SUM_14_FEATURE_COLUMNS)
    assert captured["model_name"] == (forecast_retail.RETAIL_QUANTILE_ROLL_SUM_14_MODEL_NAME)


def test_seasonal_naive_is_deterministic_and_emits_no_intervals() -> None:
    examples = _examples()

    first = forecast_retail.backtest_retail_seasonal_naive_examples(examples)
    second = forecast_retail.backtest_retail_seasonal_naive_examples(examples)

    pd.testing.assert_frame_equal(first.metrics, second.metrics)
    pd.testing.assert_frame_equal(first.predictions, second.predictions)
    assert "point_forecast" in first.predictions
    assert not {"p10", "p50", "p90"}.intersection(first.predictions.columns)


def test_seasonal_naive_does_not_require_lightgbm_features() -> None:
    examples = _examples().drop(columns=list(forecast_retail.FEATURE_COLUMNS))

    result = forecast_retail.backtest_retail_seasonal_naive_examples(examples)

    assert len(result.predictions) == 2


def test_seasonal_naive_uses_the_same_ten_rolling_origins_as_lightgbm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cutoffs = forecast_retail.generate_forecast_cutoffs("2020-01-01", "2020-05-20")
    examples = _examples().iloc[[0]].copy()
    rows = []
    for index, cutoff in enumerate(cutoffs):
        row = examples.iloc[0].to_dict()
        row.update(
            sku_id="SKU-A",
            cutoff_date=cutoff,
            target_end_date=cutoff + pd.Timedelta(days=14),
            target_gross_units_14d=float(index + 1),
            seasonal_naive_forecast_14d=float(index + 2),
        )
        rows.append(row)
    examples = pd.DataFrame(rows)

    class ConstantModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, targets):
            pass

        def predict(self, features):
            return np.full(len(features), 4.0)

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", ConstantModel)
    lightgbm_result = forecast_retail.backtest_retail_examples(examples)
    seasonal_result = forecast_retail.backtest_retail_seasonal_naive_examples(examples)

    assert len(seasonal_result.metrics) == 10
    assert (
        seasonal_result.metrics["cutoff_date"].tolist()
        == lightgbm_result.metrics["cutoff_date"].tolist()
    )
    assert seasonal_result.predictions[["sku_id", "cutoff_date", "target_end_date"]].equals(
        lightgbm_result.predictions[["sku_id", "cutoff_date", "target_end_date"]]
    )


def test_empty_training_data_fails_explicitly() -> None:
    examples = _examples().iloc[:2].copy()
    examples.loc[0, "target_gross_units_14d"] = np.nan

    with pytest.raises(ValueError, match="no complete training targets"):
        forecast_retail.backtest_retail_examples(examples)
    with pytest.raises(ValueError, match="no complete training targets"):
        forecast_retail.backtest_retail_seasonal_naive_examples(examples)


def test_models_use_requested_reproducible_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    parameters = []

    class ParameterModel:
        def __init__(self, **kwargs):
            parameters.append(kwargs)

        def fit(self, features, targets):
            pass

        def predict(self, features):
            return np.ones(len(features))

    monkeypatch.setattr(forecast_retail.lgb, "LGBMRegressor", ParameterModel)
    forecast_retail.backtest_retail_examples(_examples().iloc[:2], Settings(seed=123))

    assert [item["alpha"] for item in parameters] == [0.1, 0.5, 0.9]
    assert all(item["n_estimators"] == 300 for item in parameters)
    assert all(item["learning_rate"] == 0.05 for item in parameters)
    assert all(item["num_leaves"] == 15 for item in parameters)
    assert all(item["min_child_samples"] == 20 for item in parameters)
    assert all(item["random_state"] == 123 for item in parameters)
