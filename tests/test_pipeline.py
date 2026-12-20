from src.optimize import _solve_item_stochastic


def test_solver_respects_moq_and_capacity() -> None:
    q_opt, cost = _solve_item_stochastic(
        demand_scenarios=[80.0, 120.0, 180.0],
        scenario_probs=[0.25, 0.50, 0.25],
        moq=25,
        unit_cost=50.0,
        holding_cost_per_unit=10.0,
        stockout_penalty=150.0,
        max_capacity=200,
    )
    assert 0 <= q_opt <= 200
    if q_opt > 0:
        assert q_opt >= 25
    assert cost > 0.0