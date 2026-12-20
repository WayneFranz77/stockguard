from __future__ import annotations

import math
from dataclasses import dataclass

from ortools.linear_solver import pywraplp

from src.config import Settings
from src.db import get_connection


@dataclass(frozen=True)
class OptimizationSummary:
    forecast_run_id: str
    skus_optimized: int
    stochastic_total_order_qty: int
    deterministic_total_order_qty: int
    stochastic_expected_cost: float
    deterministic_expected_cost: float


def _solve_item_stochastic(
    demand_scenarios: list[float],
    scenario_probs: list[float],
    moq: int,
    unit_cost: float,
    holding_cost_per_unit: float,
    stockout_penalty: float,
    max_capacity: int,
) -> tuple[int, float]:
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        # Fallback to deterministic/grid search if no MIP solver backend is available
        candidates = [0] + [
            max(moq, k * moq) for k in range(1, max(2, math.ceil(max_capacity / moq) + 1))
        ]
        best_q, best_cost = 0, float("inf")
        for q in candidates:
            if q > max_capacity:
                continue
            exp_cost = unit_cost * q
            for d, p in zip(demand_scenarios, scenario_probs):
                over = max(0.0, q - d)
                under = max(0.0, d - q)
                exp_cost += p * (holding_cost_per_unit * over + stockout_penalty * under)
            if exp_cost < best_cost:
                best_q, best_cost = q, exp_cost
        return best_q, float(best_cost)

    order_active = solver.BoolVar("order_active")
    order_qty = solver.IntVar(0.0, float(max_capacity), "order_qty")

    solver.Add(order_qty >= moq * order_active)
    solver.Add(order_qty <= max_capacity * order_active)

    scenario_costs = []
    for idx, d in enumerate(demand_scenarios):
        over = solver.NumVar(0.0, solver.infinity(), f"over_{idx}")
        under = solver.NumVar(0.0, solver.infinity(), f"under_{idx}")
        solver.Add(over >= order_qty - d)
        solver.Add(under >= d - order_qty)
        scenario_costs.append(
            scenario_probs[idx] * (holding_cost_per_unit * over + stockout_penalty * under)
        )

    objective = solver.Objective()
    objective.SetCoefficient(order_qty, unit_cost)
    for idx, d in enumerate(demand_scenarios):
        over = solver.LookupVariable(f"over_{idx}")
        under = solver.LookupVariable(f"under_{idx}")
        objective.SetCoefficient(over, scenario_probs[idx] * holding_cost_per_unit)
        objective.SetCoefficient(under, scenario_probs[idx] * stockout_penalty)
    objective.SetMinimization()

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"Solver failed with status={status}")

    q_opt = round(order_qty.solution_value())
    # Recompute exact expected cost from realized solution values
    exp_cost = unit_cost * q_opt
    for d, p in zip(demand_scenarios, scenario_probs):
        exp_cost += p * (
            holding_cost_per_unit * max(0.0, q_opt - d) + stockout_penalty * max(0.0, d - q_opt)
        )
    return q_opt, float(exp_cost)


def optimize_latest_forecast(settings: Settings | None = None) -> OptimizationSummary:
    cfg = settings or Settings()
    conn = get_connection(cfg.resolved_db_path)
    try:
        latest_run = conn.execute(
            """
            SELECT forecast_run_id
            FROM forecasts_quantile
            ORDER BY as_of_date DESC, forecast_run_id DESC
            LIMIT 1;
            """
        ).fetchone()
        if latest_run is None:
            raise ValueError("No rows found in forecasts_quantile. Run src.forecast first.")
        run_id = str(latest_run[0])

        fcst_df = conn.execute(
            """
            SELECT
                f.sku_id,
                f.warehouse_id,
                SUM(f.q10) AS horizon_q10,
                SUM(f.q50) AS horizon_q50,
                SUM(f.q90) AS horizon_q90,
                i.moq,
                i.unit_cost,
                i.holding_cost_rate,
                i.stockout_penalty,
                i.max_capacity
            FROM forecasts_quantile f
            JOIN items i
              ON f.sku_id = i.sku_id
             AND f.warehouse_id = i.warehouse_id
            WHERE f.forecast_run_id = ?
              AND f.target_date <= (f.as_of_date + INTERVAL '7 days')
            GROUP BY
                f.sku_id, f.warehouse_id, i.moq, i.unit_cost,
                i.holding_cost_rate, i.stockout_penalty, i.max_capacity
            ORDER BY f.sku_id;
            """,
            [run_id],
        ).df()
    finally:
        conn.close()

    probs = [0.25, 0.50, 0.25]
    stoch_qty_total = 0
    det_qty_total = 0
    stoch_cost_total = 0.0
    det_cost_total = 0.0

    for row in fcst_df.itertuples(index=False):
        scenarios = [float(row.horizon_q10), float(row.horizon_q50), float(row.horizon_q90)]
        holding_per_unit = float(row.unit_cost) * float(row.holding_cost_rate)
        penalty = float(row.stockout_penalty)
        moq = int(row.moq)
        cap = int(row.max_capacity)
        unit_cost = float(row.unit_cost)

        q_stoch, cost_stoch = _solve_item_stochastic(
            demand_scenarios=scenarios,
            scenario_probs=probs,
            moq=moq,
            unit_cost=unit_cost,
            holding_cost_per_unit=holding_per_unit,
            stockout_penalty=penalty,
            max_capacity=cap,
        )

        # Deterministic policy: optimize against P50 only, then evaluate on stochastic scenarios
        q_det, _ = _solve_item_stochastic(
            demand_scenarios=[float(row.horizon_q50)],
            scenario_probs=[1.0],
            moq=moq,
            unit_cost=unit_cost,
            holding_cost_per_unit=holding_per_unit,
            stockout_penalty=penalty,
            max_capacity=cap,
        )
        cost_det = unit_cost * q_det + sum(
            p * (holding_per_unit * max(0.0, q_det - d) + penalty * max(0.0, d - q_det))
            for d, p in zip(scenarios, probs)
        )

        stoch_qty_total += q_stoch
        det_qty_total += q_det
        stoch_cost_total += cost_stoch
        det_cost_total += cost_det

    return OptimizationSummary(
        forecast_run_id=run_id,
        skus_optimized=len(fcst_df),
        stochastic_total_order_qty=stoch_qty_total,
        deterministic_total_order_qty=det_qty_total,
        stochastic_expected_cost=round(stoch_cost_total, 2),
        deterministic_expected_cost=round(det_cost_total, 2),
    )


if __name__ == "__main__":
    summary = optimize_latest_forecast()
    print(summary)
