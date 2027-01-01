-- Stage 3: Retail demand forecasting features.
-- Builds on canonical retail sales without changing the v1 pipeline.
-- Historical features; forecast-cutoff leakage controls are applied downstream.

-- Generate daily dates between each SKU's first and last recorded sale.
CREATE OR REPLACE VIEW v_retail_daily_calendar AS
WITH sku_date_ranges AS (
    SELECT
        sku_id,
        MIN(sale_date) AS first_sale_date,
        MAX(sale_date) AS last_sale_date
    FROM v_retail_daily_sales
    GROUP BY sku_id
)
SELECT
    r.sku_id,
    d.sale_date::DATE AS sale_date
FROM sku_date_ranges AS r
CROSS JOIN LATERAL generate_series(
    r.first_sale_date,
    r.last_sale_date,
    INTERVAL '1 day'
) AS d(sale_date);

-- Join the daily calendar to recorded gross sales.
CREATE OR REPLACE VIEW v_retail_daily_demand AS
SELECT
    c.sku_id,
    c.sale_date,
    s.gross_units_sold,
    CASE
        WHEN s.sale_date IS NULL THEN TRUE
        ELSE FALSE
    END AS is_missing_sales_record
FROM v_retail_daily_calendar AS c
LEFT JOIN v_retail_daily_sales AS s
    ON c.sku_id = s.sku_id
   AND c.sale_date = s.sale_date;

-- Add calendar features for retail demand forecasting.
CREATE OR REPLACE VIEW v_retail_calendar_features AS
SELECT
    sku_id,
    sale_date,
    gross_units_sold,
    is_missing_sales_record,
    EXTRACT(DOW FROM sale_date) AS dow,
    EXTRACT(DOY FROM sale_date) AS doy
FROM v_retail_daily_demand;

-- Historical demand features, excluding the current day's sales.
CREATE OR REPLACE VIEW v_retail_history_features AS
SELECT
    *,
    LAG(gross_units_sold, 1) OVER w AS lag_1,
    LAG(gross_units_sold, 7) OVER w AS lag_7,
    LAG(gross_units_sold, 14) OVER w AS lag_14,
    AVG(gross_units_sold) OVER (
        PARTITION BY sku_id
        ORDER BY sale_date
        ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
    ) AS roll_mean_7,
    AVG(gross_units_sold) OVER (
        PARTITION BY sku_id
        ORDER BY sale_date
        ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
    ) AS roll_mean_28
FROM v_retail_calendar_features
WINDOW w AS (
    PARTITION BY sku_id
    ORDER BY sale_date
);