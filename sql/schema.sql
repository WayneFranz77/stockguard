CREATE TABLE IF NOT EXISTS items (
    sku_id VARCHAR PRIMARY KEY,
    warehouse_id VARCHAR NOT NULL,
    lead_time_days INTEGER NOT NULL CHECK (lead_time_days >= 0),
    moq INTEGER NOT NULL CHECK (moq >= 1),
    unit_cost DOUBLE NOT NULL CHECK (unit_cost > 0),
    holding_cost_rate DOUBLE NOT NULL CHECK (holding_cost_rate >= 0),
    stockout_penalty DOUBLE NOT NULL CHECK (stockout_penalty > 0),
    max_capacity INTEGER NOT NULL CHECK (max_capacity >= 1)
);

CREATE TABLE IF NOT EXISTS sales_daily (
    sale_date DATE NOT NULL,
    sku_id VARCHAR NOT NULL,
    warehouse_id VARCHAR NOT NULL,
    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
    promo_flag INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (sale_date, sku_id, warehouse_id)
);

CREATE TABLE IF NOT EXISTS forecasts_quantile (
    forecast_run_id VARCHAR NOT NULL,
    as_of_date DATE NOT NULL,
    target_date DATE NOT NULL,
    sku_id VARCHAR NOT NULL,
    warehouse_id VARCHAR NOT NULL,
    q10 DOUBLE NOT NULL,
    q50 DOUBLE NOT NULL,
    q90 DOUBLE NOT NULL,
    model_name VARCHAR NOT NULL,
    PRIMARY KEY (forecast_run_id, target_date, sku_id, warehouse_id)
);

CREATE TABLE IF NOT EXISTS orders_sim (
    sim_run_id VARCHAR NOT NULL,
    decision_date DATE NOT NULL,
    sku_id VARCHAR NOT NULL,
    warehouse_id VARCHAR NOT NULL,
    policy_name VARCHAR NOT NULL,
    order_qty INTEGER NOT NULL CHECK (order_qty >= 0),
    realized_demand INTEGER NOT NULL CHECK (realized_demand >= 0),
    stockout_units INTEGER NOT NULL CHECK (stockout_units >= 0),
    holding_cost DOUBLE NOT NULL,
    stockout_cost DOUBLE NOT NULL,
    order_cost DOUBLE NOT NULL
);