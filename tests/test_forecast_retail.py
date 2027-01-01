"""Focused tests for the real-data retail quantile baseline."""

from datetime import date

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


def test_empty_training_data_fails_explicitly() -> None:
    examples = _examples().iloc[:2].copy()
    examples.loc[0, "target_gross_units_14d"] = np.nan

    with pytest.raises(ValueError, match="no complete training targets"):
        forecast_retail.backtest_retail_examples(examples)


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
