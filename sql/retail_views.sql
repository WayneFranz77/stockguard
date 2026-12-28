-- Stage 2: Canonical retail demand, return-rate, and quarantine QA views.
-- Leaves v_demand_features (v1 pipeline) untouched.
-- Uses CREATE OR REPLACE VIEW for idempotent re-application in DuckDB.

-- 1. Daily gross sales per SKU (excludes quarantined records by design)
CREATE OR REPLACE VIEW v_retail_daily_sales AS
SELECT
    sku_id,
    sale_date,
    SUM(units_sold)::DOUBLE AS gross_units_sold,
    COUNT(*) AS sales_line_count,
    SUM(units_sold * COALESCE(unit_price, 0.0))::DOUBLE AS gross_revenue,
    COUNT(DISTINCT source_file) AS source_file_count
FROM retail_sales_canonical
GROUP BY sku_id, sale_date;

-- 2. Daily returns & cancellations per SKU
-- Uses positive magnitudes for rate math while keeping signed totals available.
CREATE OR REPLACE VIEW v_retail_daily_returns AS
SELECT
    sku_id,
    return_date AS sale_date,
    SUM(ABS(quantity_signed))::DOUBLE AS returned_units,
    SUM(quantity_signed)::DOUBLE AS net_return_units_signed,
    SUM(CASE WHEN is_cancellation THEN ABS(quantity_signed) ELSE 0.0 END)::DOUBLE AS cancellation_units,
    COUNT(*) AS return_line_count,
    SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) AS cancellation_line_count
FROM retail_returns_canonical
GROUP BY sku_id, return_date;

-- 3. Unified daily demand & return-rate summary
-- FULL OUTER JOIN preserves return-only dates and zero-sales days.
-- return_rate is strictly NULL when gross_units_sold = 0 (no divide-by-zero, no fake 0.0).
CREATE OR REPLACE VIEW v_retail_demand_summary AS
SELECT
    COALESCE(s.sku_id, r.sku_id) AS sku_id,
    COALESCE(s.sale_date, r.sale_date) AS sale_date,
    COALESCE(s.gross_units_sold, 0.0) AS gross_units_sold,
    COALESCE(r.returned_units, 0.0) AS returned_units,
    COALESCE(r.cancellation_units, 0.0) AS cancellation_units,
    COALESCE(s.gross_units_sold, 0.0) - COALESCE(r.returned_units, 0.0) AS net_units,
    CASE
        WHEN COALESCE(s.gross_units_sold, 0.0) > 0
            THEN COALESCE(r.returned_units, 0.0) / s.gross_units_sold
        ELSE NULL
    END AS return_rate,
    CASE
        WHEN COALESCE(r.returned_units, 0.0) > 0
            THEN COALESCE(r.cancellation_units, 0.0) / r.returned_units
        ELSE NULL
    END AS cancellation_share,
    COALESCE(s.sales_line_count, 0) AS sales_line_count,
    COALESCE(r.return_line_count, 0) AS return_line_count,
    COALESCE(r.cancellation_line_count, 0) AS cancellation_line_count,
    COALESCE(s.gross_revenue, 0.0) AS gross_revenue
FROM v_retail_daily_sales AS s
FULL OUTER JOIN v_retail_daily_returns AS r
    ON s.sku_id = r.sku_id
   AND s.sale_date = r.sale_date;

-- 4. Quarantine QA summary (isolated from demand calculations)
CREATE OR REPLACE VIEW v_retail_quarantine_summary AS SELECT
    reject_reason,
    source_file,
    COUNT(*) AS quarantined_row_count
FROM retail_quarantine GROUP BY reject_reason, source_file