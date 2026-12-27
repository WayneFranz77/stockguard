# StockGuard

**Probabilistic Demand Forecasting & Stochastic Inventory Optimization**

StockGuard is a zero-cost, end-to-end demand forecasting and inventory optimization pipeline built using **DuckDB**, **SQL**, **LightGBM**, and **Google OR-Tools**.

The project combines quantile-based demand forecasting with scenario-weighted inventory optimization to support data-driven replenishment decisions under demand uncertainty.

## Architecture

The pipeline consists of three main components.

### 1. Data Ingestion & Feature Engineering

**Files:** `sql/schema.sql`, `sql/features.sql`, `src/ingest.py`

- Loads daily SKU-warehouse demand and supply parameters into DuckDB.
- Uses SQL to transform historical demand into model-ready features.
- Creates the `v_demand_features` view.
- Generates lag and rolling-window features for demand forecasting.

### 2. Probabilistic Demand Forecasting

**File:** `src/forecast.py`

- Trains LightGBM quantile regression models.
- Produces three demand forecasts:
  - **P10:** Lower demand estimate (10th percentile).
  - **P50:** Median demand estimate (50th percentile).
  - **P90:** Upper demand estimate (90th percentile).
- Enforces quantile consistency: `q10 <= q50 <= q90`.
- Evaluates forecasting performance using:
  - Mean Absolute Error (MAE).
  - Pinball loss.
  - 80% prediction interval coverage.
- Persists forecasting results to `forecasts_quantile`.

### 3. Stochastic Inventory Optimization

**File:** `src/optimize.py`

- Uses Google OR-Tools to optimize replenishment quantities.
- Applies scenario-weighted demand probabilities:

  | Demand Scenario | Probability |
  |-----------------|-------------|
  | P10             | 25%         |
  | P50             | 50%         |
  | P90             | 25%         |

- Incorporates operational constraints:
  - Minimum Order Quantity (MOQ).
  - Warehouse capacity limits.
- Minimizes expected inventory costs across demand scenarios.
- Compares the stochastic optimization policy against a deterministic P50-based policy.

## Quickstart

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -e ".[dev]"
```

### 4. Download Sample Data

```powershell
python data/fetch_sample.py
```

### 5. Run the Pipeline

Execute the following commands in sequence:

**Data ingestion**

```powershell
python -m src.ingest
```

**Probabilistic forecasting**

```powershell
python -m src.forecast
```

**Inventory optimization**

```powershell
python -m src.optimize
```

### 6. Run Tests & Code Quality Checks

**Unit tests**

```powershell
pytest -v
```

**Linting**

```powershell
ruff check .
```

## Baseline Results

The initial evaluation uses a sample dataset containing **12 SKUs**.

### Forecasting Performance

| Metric                           | Result |
|----------------------------------|--------|
| Naive Baseline MAE               | 9.32   |
| LightGBM Model MAE               | 6.68   |
| MAE Improvement                  | ~28%   |
| Holdout Observations             | 360    |
| P10 Pinball Loss                 | 1.41   |
| P50 Pinball Loss                 | 3.34   |
| P90 Pinball Loss                 | 2.04   |
| 80% Prediction Interval Coverage | 71.1%  |

**Key observations:**

- LightGBM reduced forecasting MAE by approximately **28%** compared with the naive baseline.
- Prediction interval coverage reached **71.1%**, below the nominal 80% target.
- Further calibration is required to improve uncertainty estimates.

### Inventory Optimization Performance

The inventory optimization was evaluated using a **7-day replenishment horizon**.

| Metric                     | Stochastic Policy | Deterministic Policy |
|----------------------------|-------------------|----------------------|
| Expected Inventory Cost    | 263,992.41        | 263,998.69           |
| Total Ordered Units        | 3,124             | 3,124                |

**Key observations:**

- The stochastic policy achieved a slightly lower expected inventory cost.
- Both policies ordered the same total quantity in this evaluation.
- The results demonstrate a modest cost advantage from incorporating demand uncertainty.

## Failure Modes & Lessons Learned

### 1. Capacity Saturation

**Problem**

Initial experiments used a 30-day optimization horizon, summing P10, P50, and P90 forecasts against per-SKU maximum capacity constraints.

This caused both optimization policies to reach identical capacity limits.

**Initial results:**

- Total ordered quantity: `6,951` units.
- Expected inventory cost: `1,802,833.02`.
- No measurable difference between stochastic and deterministic policies.

**Resolution**

Reduced the optimization horizon to a **7-day replenishment window**, allowing differences in expected inventory costs to emerge.

### 2. Prediction Interval Under-Coverage

**Problem**

The forecasting models achieved **71.1% prediction interval coverage**, below the nominal 80% target.

Uncalibrated tree-based quantile predictions did not adequately capture demand spikes.

**Potential improvements:**

- Implement conformal prediction calibration.
- Introduce rolling backtesting.
- Add prediction interval coverage checks.

### 3. Stockout Censoring & Synthetic Parameters

**Current limitations**

- Historical `units_sold` may underestimate actual demand when products are out of stock.
- Minimum Order Quantity (MOQ) parameters are simulated.
- Inventory penalty parameters are simulated for local testing.

**Future considerations**

- Incorporate stock availability data to identify censored demand.
- Replace synthetic inventory parameters with operational data.
- Validate optimization performance against realistic inventory constraints.

## Technology Stack

| Technology      | Purpose                                     |
|-----------------|---------------------------------------------|
| Python          | Pipeline development and orchestration      |
| DuckDB          | Local analytical database                   |
| SQL             | Data transformation and feature engineering |
| LightGBM        | Quantile regression and demand forecasting  |
| Google OR-Tools | Constrained inventory optimization          |
| Pytest          | Automated testing                           |
| Ruff            | Code quality and linting                    |

## Project Status

**Current stage:** Baseline pipeline implemented and evaluated on sample data.

### Completed

- [x] Data ingestion and SQL feature engineering
- [x] LightGBM quantile forecasting
- [x] Forecast evaluation using MAE and pinball loss
- [x] Prediction interval coverage evaluation
- [x] Stochastic inventory optimization
- [x] Deterministic baseline comparison
- [x] Initial failure mode analysis

### Potential Improvements

- [ ] Conformal prediction calibration
- [ ] Rolling-window backtesting
- [ ] Stockout-aware demand estimation
- [ ] Validation using real operational inventory parameters

### 4. Rolling-Origin Backtesting

**File:** `src/backtest.py`

- Evaluates temporal cutoffs without look-ahead leakage (`horizon_days=7`, `step_days=7`, `min_train_days=60`).
- Tracks MAE, pinball loss, 80% prediction interval coverage, fill rates, stockouts, and realized costs.
- Persists evaluation runs to `backtest_runs`.

### 5. Guardrailed Planner Brief

**File:** `src/brief.py` (with unit tests in `tests/test_brief.py`)

- Queries only structured metrics from `backtest_runs` and `forecasts_quantile` (no invented numbers).
- Optionally queries a local Ollama endpoint (`llama3.2:3b` by default) and falls back deterministically when offline or unreachable.

## Schema & Date Column Notes

- **`v_demand_features`:** Keys temporal features on `sale_date`.
- **`forecasts_quantile`:** Keys forecast windows on `target_date` and `as_of_date`.

## Quick Start & Reproducibility

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m ruff check .
python -m pytest -v
```

### Data Provenance
- **Tracked / Synthetic baseline (`data/`):** Small sample/fixture data used by the v1 pipeline and unit tests so CI runs offline with zero external credentials.
- **External datasets (local only, not committed):** Datasets used for upcoming stress-testing stages—such as **UCI Online Retail II**, **M5 Forecasting**, **FreshRetailNet-50K**, and **DataCo Smart Supply Chain**—are downloaded locally into an ignored data directory rather than committed to Git.

## Rolling-Origin Backtest (10 Weekly Cutoffs, 7-Day Horizon)

Evaluated across `2025-10-17` through `2025-12-19`:

- **Forecast accuracy:** Beats `lag_1` naive MAE on all 10 cutoffs (`5.43-7.66` vs. `9.56-15.27`).
- **Interval calibration:** 80% coverage spans `63.1%` (`2025-12-19`) to `81.0%` (`2025-12-05`), averaging ~`72%`.
- **Service vs. cost trade-off:** Stochastic policy improves fill rate in 9 of 10 cutoffs (`~0.88-0.94`) and achieves lower cost in 5 of 10 cutoffs.

| Cutoff     | MAE  | Naive | Cov.  | Stoch. Fill | Det. Fill | Stoch. Cost | Det. Cost  |
| ---------- | ---- | ----- | ----- | ----------- | --------- | ----------- | ---------- |
| 2025-10-17 | 6.63 | 11.67 | 69.0% |      0.8807 |    0.8771 |  278,813.97 | 279,563.58 |
| 2025-10-24 | 5.67 | 10.88 | 76.2% |      0.9241 |    0.9225 |  264,479.15 | 264,177.69 |
| 2025-10-31 | 5.43 |  9.87 | 71.4% |      0.9404 |    0.9402 |  252,573.52 | 252,969.05 |
| 2025-11-07 | 6.73 | 11.55 | 70.2% |      0.9101 |    0.9079 |  266,157.01 | 266,612.20 |
| 2025-11-14 | 5.90 |  9.56 | 71.4% |      0.9374 |    0.9350 |  269,197.79 | 269,117.61 |
| 2025-11-21 | 6.20 | 10.13 | 71.4% |      0.9135 |    0.9134 |  272,563.97 | 272,208.83 |
| 2025-11-28 | 7.44 | 12.40 | 65.5% |      0.8962 |    0.8952 |  307,198.71 | 306,876.55 |
| 2025-12-05 | 6.36 | 12.20 | 81.0% |      0.9229 |    0.9202 |  298,526.16 | 299,110.28 |
| 2025-12-12 | 6.74 | 11.24 | 77.4% |      0.9183 |    0.9176 |  300,612.24 | 300,697.65 |
| 2025-12-19 | 7.66 | 15.27 | 63.1% |      0.9087 |    0.9090 |  320,540.82 | 320,481.68 |

## Planner Brief Snapshot (Accumulated `horizon_days=7` Runs)

Across 48 accumulated `backtest_runs` rows partitioned by `horizon_days=7` (including prior CLI and test runs):

- **Mean model MAE:** `6.75` vs. `12.42` naive.
- **Mean 80% coverage:** `73.3%`.
- **Policy wins:** Stochastic beat deterministic fill rate in `37/48` cutoffs and cost in `29/48` cutoffs.

## Repository Hygiene

- Standalone Git repository inside `stockguard` with parent `.git` metadata removed to prevent nested tracking noise.
- `.gitattributes` enforces LF line endings (`* text=auto eol=lf`), and `.gitignore` excludes `.venv/`, caches, build artifacts, and local DuckDB files.

## Updated Project Status

### Completed

- [x] Data ingestion and SQL feature engineering (`v_demand_features`)
- [x] LightGBM quantile forecasting (`P10`/`P50`/`P90` persisted to `forecasts_quantile`)
- [x] Stochastic inventory optimization vs. deterministic `P50` baseline
- [x] Rolling-origin backtesting (`src/backtest.py` -> `backtest_runs`)
- [x] Guardrailed planner brief with deterministic fallback (`src/brief.py` + `tests/test_brief.py`)
- [x] LF line-ending policy (`.gitattributes`)

### Next Iterations

- [ ] Split-conformal quantile calibration to lift 80% coverage closer to nominal target
- [ ] Cost-unit alignment for `holding_cost_rate` in `src/backtest.py`
- [ ] Stockout-aware demand censoring and operational MOQ/penalty parameters