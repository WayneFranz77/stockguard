"""Build leakage-safe, fixed-origin retail forecasting examples."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

FORECAST_HORIZON_DAYS = 14
MIN_HISTORY_DAYS = 28


def _as_date(value: date | str, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a date or ISO-format date string") from exc


def build_retail_forecast_dataset(
    conn: duckdb.DuckDBPyConnection,
    cutoff_date: date | str,
    source_coverage_cutoff: date | str,
) -> pd.DataFrame:
    """Return one retail forecast example per SKU with sufficient cutoff history.

    ``cutoff_date`` is the last fully observed historical day. The source
    coverage date is the last day known to be complete, not the last day with
    a transaction.
    """
    cutoff = _as_date(cutoff_date, "cutoff_date")
    coverage_cutoff = _as_date(source_coverage_cutoff, "source_coverage_cutoff")
    if coverage_cutoff < cutoff:
        raise ValueError("source_coverage_cutoff must be on or after cutoff_date")
    target_start = cutoff + timedelta(days=1)
    target_end = cutoff + timedelta(days=FORECAST_HORIZON_DAYS)

    return conn.execute(
        """
        WITH params AS (
            SELECT
                ?::DATE AS cutoff_date,
                ?::DATE AS source_coverage_cutoff,
                ?::DATE AS target_start_date,
                ?::DATE AS target_end_date
        ),
        eligible_skus AS (
            SELECT
                s.sku_id,
                MIN(s.sale_date) AS first_sale_date
            FROM v_retail_daily_sales AS s
            CROSS JOIN params AS p
            WHERE s.sale_date <= p.cutoff_date
            GROUP BY s.sku_id, p.cutoff_date
            HAVING date_diff('day', MIN(s.sale_date), p.cutoff_date) >= ?
        ),
        historical_calendar AS (
            SELECT
                e.sku_id,
                d.sale_date::DATE AS sale_date,
                s.gross_units_sold
            FROM eligible_skus AS e
            CROSS JOIN params AS p
            CROSS JOIN LATERAL generate_series(
                e.first_sale_date,
                p.cutoff_date,
                INTERVAL '1 day'
            ) AS d(sale_date)
            LEFT JOIN v_retail_daily_sales AS s
                ON s.sku_id = e.sku_id
               AND s.sale_date = d.sale_date::DATE
               AND s.sale_date <= p.cutoff_date
        ),
        historical_features AS (
            SELECT
                sku_id,
                sale_date,
                gross_units_sold,
                gross_units_sold IS NULL AS is_missing_sales_record,
                LAG(gross_units_sold, 1) OVER w AS lag_1,
                LAG(gross_units_sold, 7) OVER w AS lag_7,
                LAG(gross_units_sold, 14) OVER w AS lag_14,
                SUM(gross_units_sold) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
                ) AS seasonal_week_units,
                SUM(COALESCE(gross_units_sold, 0)) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
                ) AS roll_sum_14,
                AVG(gross_units_sold) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
                ) AS roll_mean_7,
                AVG(gross_units_sold) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
                ) AS roll_mean_28,
                COUNT(gross_units_sold) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
                ) AS observed_sales_days_7,
                COUNT(gross_units_sold) OVER (
                    PARTITION BY sku_id
                    ORDER BY sale_date
                    ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
                ) AS observed_sales_days_28
            FROM historical_calendar
            WINDOW w AS (PARTITION BY sku_id ORDER BY sale_date)
        ),
        target_sales AS (
            SELECT
                s.sku_id,
                SUM(s.gross_units_sold)::DOUBLE AS target_gross_units_14d
            FROM v_retail_daily_sales AS s
            CROSS JOIN params AS p
            WHERE s.sale_date >= p.target_start_date
              AND s.sale_date <= p.target_end_date
            GROUP BY s.sku_id
        )
        SELECT
            f.sku_id,
            p.cutoff_date,
            p.target_start_date,
            p.target_end_date,
            ? AS horizon_days,
            f.gross_units_sold AS gross_units_sold_at_cutoff,
            f.is_missing_sales_record AS is_missing_sales_record_at_cutoff,
            f.lag_1,
            f.lag_7,
            f.lag_14,
            -- Repeat the cutoff's observed weekly profile for both forecast weeks.
            COALESCE(f.seasonal_week_units, 0.0) * 2.0 AS seasonal_naive_forecast_14d,
            f.roll_sum_14,
            f.roll_mean_7,
            f.roll_mean_28,
            f.observed_sales_days_7,
            f.observed_sales_days_28,
            CASE
                WHEN p.source_coverage_cutoff >= p.target_end_date
                    THEN COALESCE(t.target_gross_units_14d, 0.0)
                ELSE NULL
            END AS target_gross_units_14d
        FROM historical_features AS f
        CROSS JOIN params AS p
        LEFT JOIN target_sales AS t
            ON t.sku_id = f.sku_id
        WHERE f.sale_date = p.cutoff_date
        ORDER BY f.sku_id
        """,
        [
            cutoff,
            coverage_cutoff,
            target_start,
            target_end,
            MIN_HISTORY_DAYS,
            FORECAST_HORIZON_DAYS,
        ],
    ).df()
