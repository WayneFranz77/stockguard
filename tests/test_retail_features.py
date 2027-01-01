"""Tests for Stage 3 retail forecasting feature engineering."""

from pathlib import Path

import duckdb
import pytest


SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
RETAIL_VIEWS_SQL = SQL_DIR / "retail_views.sql"
RETAIL_FEATURES_SQL = SQL_DIR / "retail_features.sql"


def _setup_tables(con: duckdb.DuckDBPyConnection) -> None:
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
    """)


def _seed_deterministic_retail_data(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        INSERT INTO retail_sales_canonical VALUES
            ('SKU-A', DATE '2025-11-01', 10, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-03', 20, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-05', 30, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-07', 40, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-09', 50, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-11', 60, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-13', 70, 2.0, 'fixture.csv'),
            ('SKU-A', DATE '2025-11-15', 80, 2.0, 'fixture.csv'),
            ('SKU-B', DATE '2025-11-01', 100, 3.0, 'fixture.csv'),
            ('SKU-B', DATE '2025-11-03', 200, 3.0, 'fixture.csv');
    """)


@pytest.fixture
def retail_feature_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    _setup_tables(con)
    _seed_deterministic_retail_data(con)

    con.execute(RETAIL_VIEWS_SQL.read_text(encoding="utf-8"))
    if not RETAIL_FEATURES_SQL.exists():
        con.close()
        pytest.fail("Missing required SQL file: sql/retail_features.sql")

    feature_sql = RETAIL_FEATURES_SQL.read_text(encoding="utf-8")
    con.execute(feature_sql)
    yield con
    con.close()


def _feature_view(con: duckdb.DuckDBPyConnection) -> str:
    views = con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_type = 'VIEW'"
    ).fetchall()

    for (view_name,) in views:
        columns = {
            row[0]
            for row in con.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = ?",
                [view_name],
            ).fetchall()
        }
        if {
            "sale_date",
            "sku_id",
            "is_missing_sales_record",
            "lag_1",
            "lag_7",
            "lag_14",
            "roll_mean_7",
            "roll_mean_28",
        }.issubset(columns):
            return view_name

    pytest.fail("Retail feature SQL did not create a view with the expected feature columns")


def test_daily_calendar_generates_missing_dates(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    rows = retail_feature_connection.execute(f"""
        SELECT sale_date, is_missing_sales_record
        FROM {view_name}
        WHERE sku_id = 'SKU-A'
        AND sale_date BETWEEN DATE '2025-11-01' AND DATE '2025-11-05'
        ORDER BY sale_date
    """).fetchall()

    assert rows == [
        (rows[0][0], False),
        (rows[1][0], True),
        (rows[2][0], False),
        (rows[3][0], True),
        (rows[4][0], False),
    ]
    assert [str(row[0]) for row in rows] == [
        "2025-11-01",
        "2025-11-02",
        "2025-11-03",
        "2025-11-04",
        "2025-11-05",
    ]


def test_missing_sales_have_null_gross_sales(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    gross_column = "gross_units_sold"
    columns = {
        row[0]
        for row in retail_feature_connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = ?",
            [view_name],
        ).fetchall()
    }
    if gross_column not in columns:
        gross_column = "gross_sales"

    row = retail_feature_connection.execute(f"""
        SELECT {gross_column}, is_missing_sales_record
        FROM {view_name}
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-11-02'
    """).fetchone()

    assert row == (None, True)


def test_lag_1_excludes_current_day_demand(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    row = retail_feature_connection.execute(f"""
        SELECT lag_1
        FROM {view_name}
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-11-06'
    """).fetchone()

    assert row == (30.0,)


def test_lag_7_and_lag_14_use_historical_calendar_rows(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    lag_row = retail_feature_connection.execute(f"""
        SELECT lag_7, lag_14
        FROM {view_name}
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-11-15'
    """).fetchone()

    assert lag_row == (None, 10.0)


def test_rolling_averages_exclude_current_day_demand(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    row = retail_feature_connection.execute(f"""
        SELECT roll_mean_7, roll_mean_28
        FROM {view_name}
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-11-15'
    """).fetchone()

    assert row == (60.0, 40.0)


def test_rolling_averages_ignore_missing_sales_observations(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    row = retail_feature_connection.execute(f"""
        SELECT roll_mean_7
        FROM {view_name}
        WHERE sku_id = 'SKU-A' AND sale_date = DATE '2025-11-15'
    """).fetchone()

    assert row == (60.0,)


def test_feature_values_are_isolated_by_sku(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    view_name = _feature_view(retail_feature_connection)
    row = retail_feature_connection.execute(f"""
        SELECT lag_1, roll_mean_7
        FROM {view_name}
        WHERE sku_id = 'SKU-B' AND sale_date = DATE '2025-11-03'
    """).fetchone()

    assert row == (None, 100.0)


def test_retail_feature_sql_is_idempotent(
    retail_feature_connection: duckdb.DuckDBPyConnection,
) -> None:
    retail_feature_connection.execute(RETAIL_FEATURES_SQL.read_text(encoding="utf-8"))
    view_name = _feature_view(retail_feature_connection)

    count = retail_feature_connection.execute(f"""
        SELECT COUNT(*)
        FROM {view_name}
        WHERE sku_id = 'SKU-A'
    """).fetchone()

    assert count == (15,)
