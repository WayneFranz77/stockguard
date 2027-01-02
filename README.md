# StockGuard

**Probabilistic Demand Forecasting and Uncertainty-Aware Inventory Optimisation**

StockGuard is an open-source, production-oriented portfolio project connecting probabilistic demand forecasting to practical inventory replenishment decisions.

Built with **Python, DuckDB, SQL, LightGBM, and Google OR-Tools**, the system evaluates how forecast uncertainty influences inventory costs, service levels, and stockout risk.

The project emphasises:

- Probabilistic forecasting rather than point predictions alone.
- Inventory optimisation under demand uncertainty.
- Reproducible data processing and model evaluation.
- Leakage-aware rolling-origin backtesting.
- Automated testing and continuous integration.
- Transparent reporting of successful and unsuccessful modelling decisions.

> **Project maturity:** StockGuard is an actively developed AI/ML engineering portfolio project, not a commercially deployed production system. Sample-data forecasting and optimisation results are available, along with a historical rolling-origin forecasting evaluation on canonical retail data. Canonical retail monitoring, integration with inventory optimisation, and deployment remain future milestones.

---

## 1. System Architecture

StockGuard connects probabilistic demand forecasting to inventory decisions through six core components.

### 1.1 Data Ingestion and Validation

**Files:**
- `src/ingest.py`
- `src/ingest_retail.py`
- `sql/schema.sql`

The ingestion pipeline:

- Loads sample demand and supply parameters into DuckDB.
- Supports canonical ingestion of UCI-style retail transactions.
- Separates valid sales, returns, and quarantined records.
- Validates required columns, quantities, prices, and timestamps.
- Tracks source files using SHA-256 checksums and row-level identifiers.

### 1.2 SQL Feature Engineering

**File:** `sql/features.sql`

The SQL feature-engineering pipeline:

- Transforms historical demand into model-ready features.
- Generates lag and rolling-window features.
- Creates the `v_demand_features` view.
- Uses `sale_date` for temporal feature calculations.

### 1.3 Probabilistic Demand Forecasting

**File:** `src/forecast.py`

StockGuard uses LightGBM quantile regression to estimate demand uncertainty.

The models produce three demand forecasts:

| Demand Quantile | Interpretation                       |
|-----------------|--------------------------------------|
| P10             | Lower demand estimate (10th percentile) |
| P50             | Median demand estimate (50th percentile) |
| P90             | Upper demand estimate (90th percentile) |

The forecasting pipeline:

- Enforces quantile consistency: `q10 <= q50 <= q90`.
- Evaluates Mean Absolute Error (MAE).
- Calculates pinball loss.
- Measures 80% prediction interval coverage.
- Persists results to `forecasts_quantile`.

### 1.4 Stochastic Inventory Optimisation

**File:** `src/optimize.py`

StockGuard uses Google OR-Tools to optimise replenishment quantities under demand uncertainty.

The optimisation uses scenario-weighted demand forecasts:

| Demand Scenario | Probability |
|-----------------|-------------|
| P10             | 25%         |
| P50             | 50%         |
| P90             | 25%         |

Operational constraints include:

- Minimum Order Quantity (MOQ).
- Warehouse capacity limits.

The objective is to minimise expected inventory costs across demand scenarios.

The stochastic policy is compared against a deterministic policy based on P50 forecasts.

### 1.5 Rolling-Origin Backtesting

**File:** `src/backtest.py`

Rolling-origin backtesting evaluates forecasting and inventory decisions across successive historical cutoffs.

The evaluation includes:

- Mean Absolute Error.
- Pinball loss.
- Prediction interval coverage.
- Inventory fill rates.
- Stockout frequency.
- Realised inventory costs.
- Stochastic versus deterministic policy comparisons.

Results are persisted to `backtest_runs`.

### Seasonal-Naive Retail Benchmark

The canonical retail forecast pipeline provides a point-only seasonal-naive
benchmark for a 14-day rolling-origin evaluation. At each cutoff, it sums each
SKU's gross demand over the seven calendar days ending at and including the
cutoff, then repeats that weekly demand twice. It uses only observations
available at the cutoff; days 8–14 repeat the first-week forecast rather than
using future actuals. Missing sales records contribute zero to the weekly sum,
matching the existing gross-demand target aggregation.

The benchmark reports point MAE and signed bias (`forecast - actual`), using the
same definitions as LightGBM's P50 metrics. It does not produce prediction
intervals. Run `run_retail_seasonal_naive_backtest` with the same cutoff range
and step as `run_retail_quantile_backtest` to compare matching origins.

#### Canonical Retail Rolling-Origin Results

The comparison below pools **45,512 predictions** from **10 historical rolling
validation origins**, using a 14-day horizon. Origins run from 2011-07-07 through
2011-11-10.

| Model | Pooled MAE (units) | Pooled signed bias (units) |
|---|---:|---:|
| LightGBM P50 | 30.251862 | -18.778618 |
| Seasonal-naive | 39.479654 | -2.644709 |

LightGBM's pooled MAE is **9.227792 units lower** (approximately **23.37%**
lower) than the seasonal-naive MAE. The trade-off is signed bias: both models
underforecast on average, but the seasonal-naive result is closer to zero in
absolute terms. Thus LightGBM has lower absolute error, while seasonal-naive has
lower absolute pooled bias.

These are historical rolling-origin results and do not establish future
forecasting performance. The final holdout origin, **2011-11-24**, remains
untouched and was not evaluated.

#### Reproducibility Verification

The corrected historical retail evaluation used:

- Seed training cutoff: **2011-06-23**
- First evaluation origin: **2011-07-07**
- Final evaluation origin: **2011-11-10**
- Rolling step: **14 days**
- Forecast horizon: **14 days**
- Evaluation origins: **10**
- Prediction rows: **45,512**

Two repeated runs using the same local environment and database snapshot
produced **45,512** prediction records with no missing records and no differing
actual/P10/P50/P90 values. The current reproducible LightGBM P50 results are:

| Metric | Current result |
|---|---:|
| Pooled P50 MAE (units) | 30.589175 |
| Pooled signed bias (forecast - actual) | -17.502306 |

The original README benchmark remains the historical result reported above:
MAE **30.251862** and signed bias **-18.778618**. The difference between these
two runs has not been conclusively explained and should not be interpreted as
cross-environment reproducibility or evidence that the model is production-ready.

**Holdout boundary:** 2011-11-24 is excluded as an evaluation origin. It is the
final target-window end date for the 2011-11-10 evaluation cutoff.

#### Matched Real-Data Feature and Objective Diagnostics

The following controlled comparisons used the same 45,512 SKU/cutoff/target
rows and the same 14-day rolling-origin evaluation:

| Model or diagnostic | Pooled MAE (units) | Pooled signed bias (units) |
|---|---:|---:|
| Baseline LightGBM P50 | 30.589175 | -17.502306 |
| Seasonal-naive feature | 30.508887 | -17.482586 |
| `roll_sum_14` feature | 30.539419 | -17.444101 |
| Conditional mean | 33.347736 | -3.719927 |

The feature experiments changed MAE only marginally. The conditional-mean
diagnostic reduced signed underforecasting and RMSE but increased MAE
relative to the P50 baseline,
demonstrating a trade-off between absolute-error accuracy and signed bias.
Retrospective volume segmentation is used only for analysis; it is not an
operational cutoff-safe model feature.

### 1.6 Guardrailed Planning Brief

**File:** `src/brief.py`

The planning brief converts structured forecasting and inventory metrics into a readable operational summary.

It:

- Retrieves metrics from DuckDB.
- Grounds reported figures in SQL outputs.
- Optionally uses a local Ollama model (`llama3.2:3b` by default).
- Falls back to deterministic text generation when Ollama is unavailable.

The objective is to make forecasting and optimisation results easier to interpret without inventing unsupported numerical claims.

---

## 2. Repository Structure

| Component        | Files                                | Purpose                                    |
|------------------|--------------------------------------|--------------------------------------------|
| Sample data      | `data/fetch_sample.py`, `data/raw/`  | Reproducible offline fixtures              |
| SQL foundation   | `sql/schema.sql`, `sql/features.sql` | Database schema and model features         |
| Core ingestion   | `src/ingest.py`                      | Existing sample-data pipeline              |
| Retail ingestion | `src/ingest_retail.py`               | Canonical sales, returns, and quarantine   |
| Forecasting      | `src/forecast.py`                    | LightGBM quantile forecasts                |
| Optimisation     | `src/optimize.py`                    | OR-Tools inventory decisions               |
| Backtesting      | `src/backtest.py`                    | Rolling-origin evaluation                  |
| Planning brief   | `src/brief.py`                       | Grounded narrative generation              |
| Configuration    | `src/config.py`, `src/db.py`         | Settings and DuckDB connections            |
| Testing          | `tests/`                             | Regression and integration tests           |
| CI               | `.github/workflows/ci.yml`          | Ruff and pytest validation                 |

The original sample-data forecasting pipeline and the newer canonical retail
pipeline are currently separate. Canonical retail forecasting is implemented
and evaluated offline; integration with real-data inventory optimisation remains
a future milestone.

The canonical retail forecast results below are an offline historical benchmark; canonical forecasts are not yet integrated with the inventory optimisation results.

---

## 3. Stage 1: Canonical Retail Data Ingestion

**Status: Completed and merged into `master`.**

**Implementation:** `src/ingest_retail.py`

**Tests:** `tests/test_ingest_retail.py`

StockGuard supports ingestion of UCI-style retail data from:

- CSV files.
- Excel files.
- Parquet files.

The ingestion process creates three canonical DuckDB tables.

### 3.1 Canonical Sales

`retail_sales_canonical`

Contains valid positive sales quantities with:

- SKU identifiers.
- Invoice identifiers.
- Canonical dates and timestamps.
- Units sold.
- Unit prices.
- Source lineage metadata.

### 3.2 Canonical Returns

`retail_returns_canonical`

Contains negative-quantity returns and cancellation information.

Important fields include:

- `quantity_signed`
- `is_cancellation`
- `return_date`
- `return_timestamp`

### 3.3 Quarantined Records

`retail_quarantine`

Stores rejected records and their reasons.

Examples include:

- Missing SKU.
- Missing invoice.
- Invalid or zero quantity.
- Invalid price.
- Invalid timestamp.
- Positive-quantity cancellation.

Quarantined records are excluded from demand calculations.

### 3.4 Data Integrity and Reproducibility

The ingestion pipeline includes:

- Required-column validation.
- Configurable DMY, MDY, and ISO date parsing.
- Source-file SHA-256 checksums.
- Source-row identification.
- Transaction fingerprints.
- Duplicate-import prevention.
- Transactional replacement.
- Rollback protection.

### 3.5 Integration Testing

Ten integration tests verify:

1. Valid retail sales.
2. Returns and cancellations.
3. Invalid-record quarantine.
4. Duplicate-import prevention.
5. Missing required columns.
6. Date-format conventions.
7. Positive-quantity cancellations.
8. Modified-file replacement.
9. Transaction rollback.
10. Repeated schema initialisation.

**Known limitation:** Migration compatibility with older retail database schemas remains deferred.

---

## 4. Stage 2: Retail Demand and Return-Rate Views

**Status: Completed, tested, and merged into `master`.**

**Files:**
- `sql/retail_views.sql`
- `tests/test_retail_views.py`

Stage 2 introduces four DuckDB views.

### 4.1 Daily Sales

`v_retail_daily_sales`

Aggregates sales by SKU and date.

Includes:

- Gross units sold.
- Sales line count.
- Gross revenue.
- Source-file count.

### 4.2 Daily Returns

`v_retail_daily_returns`

Aggregates returns and cancellations by SKU and return date.

Includes:

- Returned units.
- Signed return quantities.
- Cancellation units.
- Return line count.
- Cancellation line count.

### 4.3 Daily Demand Summary

`v_retail_demand_summary`

Combines sales and returns into a unified daily demand view.

Calculates:

- Gross units sold.
- Returned units.
- Net units.
- Return rate.
- Cancellation share.

The view preserves return-only dates.

When gross sales equal zero, the return rate is recorded as `NULL` rather than an artificial zero.

The daily return rate compares returns recorded on a particular date with sales recorded on that date. It is not a lifetime cohort-based return rate.

### 4.4 Quarantine Diagnostics

`v_retail_quarantine_summary`

Provides ingestion-quality information without including rejected records in demand calculations.

### Stage 2 Validation

The initial SQL view integration test passed.

The complete local StockGuard suite reported:

```text
16 passed in 31.90s
```

Ruff also passed after correcting two unused-variable warnings.

### Stage 3: UCI Online Retail II Batch Ingestion

**Status: Completed and validated locally.**

**Original implementation branch:** `feat/stage3-retail-forecast`

**Implementation:** `src/ingest_retail.py`

Stage 3 extends canonical retail ingestion to support memory-efficient
processing of large Excel workbooks.

The implementation:

- Reads Excel worksheets in configurable batches.
- Processes sales, returns, and quarantined records separately.
- Preserves source-file lineage and row-level identifiers.
- Prevents duplicate imports.
- Supports transactional source-file replacement.
- Rolls back incomplete transactions.
- Accumulates ingestion statistics across batches.

#### Full Dataset Validation

The UCI Online Retail II dataset was successfully processed using
batches of 10,000 records.

| Metric | Result |
|----------------------|------------------|
| Total records | 1,067,371 |
| Sales records | 1,044,415 |
| Returns records | 22,950 |
| Quarantined records | 6 |
| Processing time | 422.08 seconds |
| Database verification | Passed |

Quarantine reasons:

- Invalid price: 5 records.
- Cancellation with positive quantity: 1 record.

The ingestion statistics matched the corresponding DuckDB table counts.

Validation was performed using a temporary database to protect the
existing StockGuard database.

#### Current Limitations

- Progress reporting is not yet implemented.
- Canonical retail forecasting is implemented as an offline historical benchmark.
- Real-data inventory optimisation integration remains a future milestone.
- Full-dataset ingestion performance has been measured in one local run.
- Historical feature experiments remain reproducibility-sensitive and are not production-ready.

---

## 5. Quickstart

The following commands run the reproducible sample-data pipeline.

### 5.1 Create a Virtual Environment

```powershell
python -m venv .venv
```

### 5.2 Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5.3 Install Dependencies

```powershell
pip install -e ".[dev]"
```

### 5.4 Generate Sample Data

```powershell
python data/fetch_sample.py
```

### 5.5 Run Data Ingestion

```powershell
python -m src.ingest
```

### 5.6 Run Probabilistic Forecasting

```powershell
python -m src.forecast
```

### 5.7 Run Inventory Optimisation

```powershell
python -m src.optimize
```

### 5.8 Run Automated Tests

```powershell
python -m pytest -v
```

### 5.9 Run Code Quality Checks

```powershell
python -m ruff check .
```

These commands exercise the sample-data pipeline.

External retail datasets are not bundled with the repository.

---

## 6. Initial Forecasting Evaluation

Sections 6-8 describe reproducible sample-data forecasting and synthetic
inventory optimisation experiments. They are separate from the canonical
real-data retail forecasting benchmark.

The initial evaluation used a reproducible sample dataset containing 12 SKUs and 360 holdout observations.

| Metric                           | Result            |
|----------------------------------|-------------------|
| Naive Baseline MAE               | 9.32              |
| LightGBM Model MAE               | 6.68              |
| MAE Improvement                  | Approximately 28% |
| Holdout Observations             | 360               |
| P10 Pinball Loss                 | 1.41              |
| P50 Pinball Loss                 | 3.34              |
| P90 Pinball Loss                 | 2.04              |
| 80% Prediction Interval Coverage | 71.1%             |

### Key Findings

- LightGBM reduced MAE by approximately 28% compared with the naive baseline.
- Prediction interval coverage reached 71.1%.
- Coverage remained below the nominal 80% target.
- Further calibration is required before claiming reliable uncertainty intervals.

---

## 7. Initial Inventory Optimisation Evaluation

The initial inventory comparison used a seven-day replenishment horizon.

| Metric                  | Stochastic Policy | Deterministic Policy |
|-------------------------|-------------------|----------------------|
| Expected Inventory Cost | 263,992.41        | 263,998.69           |
| Total Ordered Units     | 3,124             | 3,124                |

### Key Findings

- The stochastic policy achieved a modest expected-cost advantage.
- Both policies ordered the same total quantity.
- The results do not establish general superiority of stochastic optimisation.

---

## 8. Rolling-Origin Backtesting

The documented rolling-origin evaluation covers ten historical cutoffs between 17 October and 19 December 2025.

The replenishment horizon was seven days.

### Evaluation Results

| Cutoff     | Model MAE | Naive MAE | Coverage | Stoch. Fill | Det. Fill | Stoch. Cost | Det. Cost  |
|------------|-----------|-----------|----------|-------------|-----------|-------------|------------|
| 2025-10-17 | 6.63      | 11.67     | 69.0%    | 0.8807      | 0.8771    | 278,813.97  | 279,563.58 |
| 2025-10-24 | 5.67      | 10.88     | 76.2%    | 0.9241      | 0.9225    | 264,479.15  | 264,177.69 |
| 2025-10-31 | 5.43      | 9.87      | 71.4%    | 0.9404      | 0.9402    | 252,573.52  | 252,969.05 |
| 2025-11-07 | 6.73      | 11.55     | 70.2%    | 0.9101      | 0.9079    | 266,157.01  | 266,612.20 |
| 2025-11-14 | 5.90      | 9.56      | 71.4%    | 0.9374      | 0.9350    | 269,197.79  | 269,117.61 |
| 2025-11-21 | 6.20      | 10.13     | 71.4%    | 0.9135      | 0.9134    | 272,563.97  | 272,208.83 |
| 2025-11-28 | 7.44      | 12.40     | 65.5%    | 0.8962      | 0.8952    | 307,198.71  | 306,876.55 |
| 2025-12-05 | 6.36      | 12.20     | 81.0%    | 0.9229      | 0.9202    | 298,526.16  | 299,110.28 |
| 2025-12-12 | 6.74      | 11.24     | 77.4%    | 0.9183      | 0.9176    | 300,612.24  | 300,697.65 |
| 2025-12-19 | 7.66      | 15.27     | 63.1%    | 0.9087      | 0.9090    | 320,540.82  | 320,481.68 |

### Key Findings

- LightGBM outperformed the naive MAE baseline at all ten cutoffs.
- The stochastic policy achieved a higher fill rate in nine of ten cutoffs.
- The stochastic policy achieved lower inventory costs in five of ten cutoffs.
- Prediction interval coverage varied substantially.
- The lowest reported coverage was 63.1%.

**Interpretation:** Better forecasting accuracy and higher service levels did not consistently translate into lower inventory costs.

This demonstrates why forecasting and inventory optimisation must be evaluated together.

**Reproducibility note:** The exact step configuration used to produce this table should be verified against the original experiment. The README previously described a seven-day step, while an automated test used a fourteen-day step.

---

## 9. Accumulated Planner Brief Snapshot

A previous operational snapshot contained 48 stored `backtest_runs` rows for `horizon_days=7`.

| Metric                    | Result |
|---------------------------|--------|
| Mean Model MAE            | 6.75   |
| Mean Naive MAE            | 12.42  |
| Mean 80% Coverage         | 73.3%  |
| Stochastic Fill-Rate Wins | 37/48  |
| Stochastic Cost Wins      | 29/48  |

These rows include accumulated CLI and test executions.

They should not be interpreted as 48 independent backtesting experiments.

The ten-cutoff evaluation above provides the clearer performance reference.

---

## 10. Failure Modes and Lessons Learned

### 10.1 Capacity Saturation

**Problem**

Initial optimisation experiments used a 30-day horizon.

Both stochastic and deterministic policies reached identical capacity constraints.

Initial results:

- Total ordered quantity: 6,951 units.
- Expected inventory cost: 1,802,833.02.
- No measurable difference between policies.

**Resolution**

Reduced the replenishment horizon to seven days.

This allowed differences in expected inventory costs to emerge.

**Lesson:** Operational constraints can mask the effects of different forecasting and optimisation strategies.

### 10.2 Prediction Interval Under-Coverage

**Problem**

The initial 80% prediction interval achieved only 71.1% coverage.

Rolling-origin evaluation also showed substantial variation in interval coverage.
Historical real-data P90 evaluation reached 86.49% pooled P10/P90 coverage,
but coverage for the highest-volume retrospective quartile was 72.95%, with
21.26% P90 exceedance. This demonstrates volume-dependent interval coverage
rather than a single pooled calibration result.

**Potential improvements**

- Split-conformal calibration.
- Coverage monitoring.
- Additional temporal validation.

**Global frozen-offset decision**

A historical P90 residual calibration was investigated and produced a frozen
global offset of only **0.272296 units**. It was not implemented because the
offset was too small to meaningfully address high-volume upper-tail
underprediction. Retrospective volume segmentation is diagnostic only; operational
calibration must use cutoff-safe historical features.

**Lesson:** Good point-forecast accuracy does not guarantee calibrated uncertainty estimates.

### 10.3 Stockout-Censored Demand

Historical `units_sold` may underestimate actual customer demand when products are unavailable.

Future improvements should incorporate stock availability information where possible.

### 10.4 Synthetic Inventory Parameters

Some operational parameters are simulated for local testing, including:

- Minimum Order Quantities.
- Inventory penalty parameters.

These assumptions require validation before interpreting results as real operational cost savings.

### 10.5 Service-Level and Cost Trade-offs

The stochastic policy improved fill rate more frequently than it reduced costs.

This highlights the importance of reporting multiple business outcomes rather than selecting only favourable metrics.

---

## 11. Engineering Quality and Reproducibility

StockGuard uses modular Python components to separate:

- Data ingestion.
- SQL feature engineering.
- Forecasting.
- Inventory optimisation.
- Backtesting.
- Planning brief generation.

### Automated Testing

Pytest provides automated regression and integration tests.

### Code Quality

Ruff checks code quality and import formatting.

### Continuous Integration

GitHub Actions executes automated checks on pull requests.

### Repository Hygiene

- `.gitattributes` normalises LF line endings.
- `.gitignore` excludes virtual environments, caches, build artifacts, and local DuckDB files.
- Small sample fixtures are tracked for reproducibility.
- External datasets are stored locally rather than committed to Git.

---

## 12. Data Provenance

### Reproducible Sample Data

The tracked sample-data pipeline supports offline experimentation and automated CI testing.

### External Retail Datasets

Potential external datasets include:

- UCI Online Retail II.
- M5 Forecasting.
- FreshRetailNet-50K.
- DataCo Smart Supply Chain.

These are candidate sources for future evaluation.

Their inclusion here does not imply that all have already been downloaded, processed, or evaluated.

Real-data forecasting results will be reported separately from the synthetic baseline.

---

## 13. Technology Stack

| Technology      | Purpose                              |
|-----------------|--------------------------------------|
| Python          | Pipeline development                 |
| DuckDB          | Analytical database                  |
| SQL             | Data transformation and engineering  |
| pandas          | Data preparation                     |
| NumPy           | Numerical operations                 |
| LightGBM        | Probabilistic demand forecasting     |
| Google OR-Tools | Inventory optimisation               |
| Ollama          | Optional local LLM integration       |
| pytest          | Automated testing                    |
| Ruff            | Code quality and linting             |
| GitHub Actions  | Continuous integration               |
| FastAPI         | Planned lightweight API layer        |

---

## 14. Project Objectives

StockGuard aims to demonstrate how probabilistic forecasting can support inventory decisions under uncertainty.

The project focuses on:

1. Producing uncertainty-aware demand forecasts.
2. Translating forecasts into constrained inventory decisions.
3. Evaluating both statistical accuracy and business outcomes.
4. Understanding where modelling approaches underperform.
5. Building reproducible, testable engineering workflows.
6. Progressing towards a maintainable operational system.

StockGuard is a portfolio engineering project and is not currently represented as a commercially deployed production application.

---

## Stage 7: RAG-Powered Supply Chain Intelligence

**Status: Planned, not implemented.**

**Optional milestone**

Develop a lightweight retrieval-augmented assistant that explains StockGuard inventory recommendations using validated forecasting and optimisation outputs and retrieved supplier documentation.

Requirements:

- Retrieve supplier agreements, purchasing policies, and operational procedures.
- Provide source-referenced explanations.
- Keep forecasting and optimisation calculations outside the language model.
- Evaluate retrieval quality and factual accuracy.
- Prefer local, low-cost infrastructure.

---

## 15. License

This project is licensed under the MIT License.

See LICENSE for details.