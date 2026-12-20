CREATE OR REPLACE VIEW v_demand_features AS
WITH base AS (
    SELECT
        s.sale_date,
        s.sku_id,
        s.warehouse_id,
        s.units_sold,
        s.promo_flag,
        EXTRACT(DOW FROM s.sale_date) AS dow,
        EXTRACT(DOY FROM s.sale_date) AS doy,
        i.lead_time_days,
        i.moq,
        i.unit_cost,
        i.holding_cost_rate,
        i.stockout_penalty,
        i.max_capacity
    FROM sales_daily s
    JOIN items i
      ON s.sku_id = i.sku_id
     AND s.warehouse_id = i.warehouse_id
)
SELECT
    *,
    LAG(units_sold, 1) OVER w AS lag_1,
    LAG(units_sold, 7) OVER w AS lag_7,
    LAG(units_sold, 14) OVER w AS lag_14,
    AVG(units_sold) OVER (PARTITION BY sku_id, warehouse_id ORDER BY sale_date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS roll_mean_7,
    AVG(units_sold) OVER (PARTITION BY sku_id, warehouse_id ORDER BY sale_date ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS roll_mean_28,
    STDDEV_SAMP(units_sold) OVER (PARTITION BY sku_id, warehouse_id ORDER BY sale_date ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS roll_std_28
FROM base
WINDOW w AS (PARTITION BY sku_id, warehouse_id ORDER BY sale_date);