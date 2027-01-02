"""Tests for leakage-safe fixed-origin retail forecasting examples."""

from collections.abc import Generator
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.retail_forecast_dataset import build_retail_forecast_dataset

RETAIL_VIEWS_SQL = Path(__file__).resolve().parents[1] / "sql" / "retail_views.sql"
CUTOFF = date(2025, 1, 31)
COVERAGE_END = date(2025, 2, 14)


@pytest.fixture
def retail_connection() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE retail_sales_canonical (
            sku_id VARCHAR,
            sale_date DATE,
            units_sold DOUBLE,
            unit_price DOUBLE,
            source_file VARCHAR
        );
        CREATE TABLE retail_returns_canonical (
            sku_id VARCHAR,
            return_date DATE,
            quantity_signed DOUBLE,
            is_cancellation BOOLEAN,
            source_file VARCHAR
        );
        CREATE TABLE retail_quarantine (
            reject_reason VARCHAR,
            source_file VARCHAR
        );
        INSERT INTO retail_sales_canonical VALUES
            ('SKU-A', DATE '2025-01-01', 10, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-01-17', 14, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-01-24', 7, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-01-30', 1, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-01-31', 31, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-02-01', 2, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-02-14', 3, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-02-15', 1000, 2.0, 'fixture.csv'),
            ('SKU-B', DATE '2025-01-03', 100, 3.0, 'fixture.csv'),
            ('SKU-C', DATE '2025-01-04', 500, 3.0, 'fixture.csv');
    """)
    con.execute(RETAIL_VIEWS_SQL.read_text(encoding="utf-8"))
    try:
        yield con
    finally:
        con.close()


def _dataset(
    con: duckdb.DuckDBPyConnection,
    source_coverage_cutoff: date = COVERAGE_END,
) -> pd.DataFrame:
    return build_retail_forecast_dataset(con, CUTOFF, source_coverage_cutoff)


def test_dataset_has_one_row_per_sku_with_28_elapsed_history_days(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    result = _dataset(retail_connection)

    assert result["sku_id"].tolist() == ["SKU-A", "SKU-B"]
    assert result["sku_id"].is_unique
    assert result["cutoff_date"].tolist() == [pd.Timestamp(CUTOFF), pd.Timestamp(CUTOFF)]
    assert result["horizon_days"].tolist() == [14, 14]
    assert "SKU-C" not in result["sku_id"].tolist()


def test_features_use_only_cutoff_history_and_keep_missing_values_null(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    result = _dataset(retail_connection).set_index("sku_id")
    sku_a = result.loc["SKU-A"].to_dict()
    sku_b = result.loc["SKU-B"].to_dict()

    assert sku_a["gross_units_sold_at_cutoff"] == 31.0
    assert sku_a["lag_1"] == 1.0
    assert sku_a["lag_7"] == 7.0
    assert sku_a["lag_14"] == 14.0
    assert sku_a["roll_mean_7"] == 4.0
    assert sku_a["observed_sales_days_7"] == 2
    assert sku_a["roll_mean_28"] == pytest.approx(22 / 3)
    assert sku_a["observed_sales_days_28"] == 3

    assert pd.isna(sku_b["gross_units_sold_at_cutoff"])
    assert bool(sku_b["is_missing_sales_record_at_cutoff"])
    assert pd.isna(sku_b["lag_1"])
    assert pd.isna(sku_b["roll_mean_7"])
    assert sku_b["observed_sales_days_7"] == 0
    assert sku_b["roll_mean_28"] == 100.0
    assert sku_b["observed_sales_days_28"] == 1


def test_target_covers_exactly_fourteen_days_after_cutoff(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    result = _dataset(retail_connection).set_index("sku_id")
    sku_a = result.loc["SKU-A"].to_dict()
    sku_b = result.loc["SKU-B"].to_dict()

    assert sku_a["target_start_date"] == pd.Timestamp(date(2025, 2, 1))
    assert sku_a["target_end_date"] == pd.Timestamp(COVERAGE_END)
    assert sku_a["target_gross_units_14d"] == 5.0
    assert sku_b["target_gross_units_14d"] == 0.0


def test_seasonal_naive_repeats_the_last_week_profile_for_fourteen_days(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    retail_connection.executemany(
        """
        INSERT INTO retail_sales_canonical
        VALUES ('SKU-A', ?, ?, 2.0, 'fixture.csv')
        """,
        [
            (date(2025, 1, 25), 2),
            (date(2025, 1, 26), 3),
            (date(2025, 1, 27), 5),
            (date(2025, 1, 28), 7),
            (date(2025, 1, 29), 11),
        ],
    )

    result = _dataset(retail_connection).set_index("sku_id")

    # Jan 30-31 already have 1 and 31 units; all seven daily values repeat twice.
    assert result.loc["SKU-A", "seasonal_naive_forecast_14d"] == 120.0


def test_missing_historical_sales_days_contribute_zero_to_seasonal_total(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    result = _dataset(retail_connection).set_index("sku_id")

    # Only Jan 30 and Jan 31 have sales in the trailing calendar week.
    assert result.loc["SKU-A", "seasonal_naive_forecast_14d"] == 64.0
    assert result.loc["SKU-B", "seasonal_naive_forecast_14d"] == 0.0


def test_roll_sum_14_uses_exact_calendar_window(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    retail_connection.execute("""
        UPDATE retail_sales_canonical
        SET units_sold = 1400
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-01-17';
        INSERT INTO retail_sales_canonical
        VALUES ('SKU-A', DATE '2025-01-18', 23, 2.0, 'boundary.csv');
    """)

    result = _dataset(retail_connection).set_index("sku_id")

    assert result.loc["SKU-A", "roll_sum_14"] == 62.0
    assert result.loc["SKU-B", "roll_sum_14"] == 0.0

    boundary_rows = retail_connection.execute("""
        SELECT
            COALESCE(SUM(CASE WHEN sale_date = DATE '2025-01-17'
                THEN units_sold ELSE 0 END), 0) AS excluded_before_window,
            COALESCE(SUM(CASE WHEN sale_date = DATE '2025-01-18'
                THEN units_sold ELSE 0 END), 0) AS included_window_start,
            COALESCE(SUM(CASE WHEN sale_date = DATE '2025-01-31'
                THEN units_sold ELSE 0 END), 0) AS included_cutoff,
            COALESCE(SUM(CASE WHEN sale_date = DATE '2025-02-01'
                THEN units_sold ELSE 0 END), 0) AS excluded_after_cutoff
        FROM retail_sales_canonical
        WHERE sku_id = 'SKU-A'
    """).fetchone()
    assert boundary_rows == (1400.0, 23.0, 31.0, 2.0)

    missing_calendar_days = retail_connection.execute("""
        SELECT COUNT(*)
        FROM generate_series(
            DATE '2025-01-18',
            DATE '2025-01-31',
            INTERVAL '1 day'
        ) AS d(sale_date)
        LEFT JOIN v_retail_daily_sales AS s
            ON s.sku_id = 'SKU-A'
           AND s.sale_date = d.sale_date::DATE
        WHERE s.gross_units_sold IS NULL
    """).fetchone()[0]
    assert missing_calendar_days == 10


def test_roll_sum_14_isolated_by_sku(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    before = _dataset(retail_connection).set_index("sku_id")

    retail_connection.execute("""
        UPDATE retail_sales_canonical
        SET units_sold = 70000
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-01-24'
    """)

    after = _dataset(retail_connection).set_index("sku_id")
    assert before.loc["SKU-B", "roll_sum_14"] == after.loc["SKU-B", "roll_sum_14"]


def test_sales_after_cutoff_do_not_change_features(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    before = _dataset(retail_connection).set_index("sku_id").loc["SKU-A"].to_dict()

    retail_connection.execute("""
        UPDATE retail_sales_canonical
        SET units_sold = 9000
        WHERE sku_id = 'SKU-A'
          AND sale_date IN (DATE '2025-02-01', DATE '2025-02-14');
        INSERT INTO retail_sales_canonical VALUES
            ('SKU-A', DATE '2025-02-08', 9000, 2.0, 'fixture.csv');
    """)
    after = _dataset(retail_connection).set_index("sku_id").loc["SKU-A"].to_dict()

    feature_columns = [
        "gross_units_sold_at_cutoff",
        "is_missing_sales_record_at_cutoff",
        "lag_1",
        "lag_7",
        "lag_14",
        "seasonal_naive_forecast_14d",
        "roll_sum_14",
        "roll_mean_7",
        "roll_mean_28",
        "observed_sales_days_7",
        "observed_sales_days_28",
    ]
    assert all(
        (pd.isna(before[column]) and pd.isna(after[column])) or before[column] == after[column]
        for column in feature_columns
    )
    assert after["target_gross_units_14d"] == before["target_gross_units_14d"] + 26995


def test_sku_history_features_are_isolated(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_14",
        "roll_sum_14",
        "roll_mean_7",
        "roll_mean_28",
        "observed_sales_days_7",
        "observed_sales_days_28",
    ]
    before = _dataset(retail_connection).set_index("sku_id").loc["SKU-B"].to_dict()

    retail_connection.execute("""
        UPDATE retail_sales_canonical
        SET units_sold = 70000
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-01-24'
    """)
    after = _dataset(retail_connection).set_index("sku_id").loc["SKU-B"].to_dict()

    assert all(
        (pd.isna(before[column]) and pd.isna(after[column])) or before[column] == after[column]
        for column in feature_columns
    )


def test_incomplete_target_coverage_returns_null(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    result = _dataset(retail_connection, date(2025, 2, 13))

    assert result["target_gross_units_14d"].isna().all()


def test_returns_and_quarantine_do_not_change_gross_targets(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    before = _dataset(retail_connection).set_index("sku_id")["target_gross_units_14d"]

    retail_connection.execute("""
        INSERT INTO retail_returns_canonical VALUES
            ('SKU-A', DATE '2025-02-01', -5000, TRUE, 'returns.csv'),
            ('SKU-RETURN-ONLY', DATE '2025-02-02', -7000, FALSE, 'returns.csv');
        INSERT INTO retail_quarantine VALUES
            ('invalid_quantity', 'bad_rows.csv');
    """)
    after = _dataset(retail_connection).set_index("sku_id")["target_gross_units_14d"]

    pd.testing.assert_series_equal(before, after)
    assert "SKU-RETURN-ONLY" not in after.index


def test_source_coverage_must_include_the_historical_cutoff(
    retail_connection: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match="on or after cutoff_date"):
        build_retail_forecast_dataset(
            retail_connection,
            CUTOFF,
            date(2025, 1, 30),
        )
