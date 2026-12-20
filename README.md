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