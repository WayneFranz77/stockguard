"""Guardrailed planner brief generator grounded in DuckDB pipeline outputs."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from src.config import Settings
from src.db import get_connection


@dataclass(frozen=True)
class BriefConfig:
    horizon_days: int = 7
    ollama_url: str = "http://localhost:11434/api/generate"
    model: str = "llama3.2:3b"
    timeout_seconds: float = 5.0
    use_ollama: bool = True


def _table_exists(conn: Any, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """,
        [table_name],
    ).fetchone()
    return bool(row and row[0] > 0)


def collect_grounding_payload(horizon_days: int = 7, db_path: Any = None) -> dict[str, Any]:
    """Read structured metrics from DuckDB; never invent figures outside stored rows."""
    resolved_path = db_path if db_path is not None else Settings().resolved_db_path
    conn = get_connection(resolved_path)
    try:
        backtest_rows: list[dict[str, Any]] = []
        if _table_exists(conn, "backtest_runs"):
            bt_df = conn.execute(
                """
                SELECT
                    cutoff_date,
                    horizon_days,
                    n_rows,
                    model_mae,
                    naive_mae,
                    coverage_80,
                    stochastic_fill_rate,
                    deterministic_fill_rate,
                    stochastic_cost,
                    deterministic_cost
                FROM backtest_runs
                WHERE horizon_days = ?
                ORDER BY cutoff_date
                """,
                [horizon_days],
            ).df()
            if not bt_df.empty:
                bt_df["cutoff_date"] = bt_df["cutoff_date"].astype(str)
                backtest_rows = bt_df.to_dict(orient="records")

        forecast_summary: dict[str, Any] = {}
        if _table_exists(conn, "forecasts_quantile"):
            fc_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS n_rows,
                    MIN(target_date) AS min_date,
                    MAX(target_date) AS max_date
                FROM forecasts_quantile
                """
            ).fetchone()
            if fc_row and fc_row[0]:
                forecast_summary = {
                    "n_rows": int(fc_row[0]),
                    "min_date": str(fc_row[1]),
                    "max_date": str(fc_row[2]),
                }
    finally:
        conn.close()

    # Aggregate contract: compute summary statistics strictly from retrieved rows.
    summary: dict[str, Any] = {
        "horizon_days": horizon_days,
        "n_cutoffs": len(backtest_rows),
        "forecast_summary": forecast_summary,
    }
    if backtest_rows:
        n = len(backtest_rows)
        summary["mean_model_mae"] = round(sum(r["model_mae"] for r in backtest_rows) / n, 4)
        summary["mean_naive_mae"] = round(sum(r["naive_mae"] for r in backtest_rows) / n, 4)
        summary["mean_coverage_80"] = round(sum(r["coverage_80"] for r in backtest_rows) / n, 4)
        summary["stochastic_fill_wins"] = sum(
            1 for r in backtest_rows if r["stochastic_fill_rate"] > r["deterministic_fill_rate"]
        )
        summary["stochastic_cost_wins"] = sum(
            1 for r in backtest_rows if r["stochastic_cost"] < r["deterministic_cost"]
        )
        summary["latest_cutoff"] = backtest_rows[-1]

    return summary


def render_deterministic_brief(payload: dict[str, Any]) -> str:
    """Offline fallback brief using only verified fields from the payload."""
    horizon = payload["horizon_days"]
    n_cutoffs = payload["n_cutoffs"]
    if n_cutoffs == 0:
        return (
            f"StockGuard Planner Brief ({horizon}d horizon): No backtest_runs rows found. "
            "Run ingest, forecast, optimize, and backtest before generating a brief."
        )

    latest = payload["latest_cutoff"]
    lines = [
        f"StockGuard Planner Brief ({horizon}d horizon, {n_cutoffs} rolling cutoffs)",
        (
            f"- Forecast accuracy: mean model MAE {payload['mean_model_mae']:.2f} "
            f"vs naive {payload['mean_naive_mae']:.2f}."
        ),
        f"- Interval calibration: mean 80% coverage {payload['mean_coverage_80'] * 100:.1f}%.",
        (
            f"- Policy comparison: stochastic beat deterministic fill rate in "
            f"{payload['stochastic_fill_wins']}/{n_cutoffs} cutoffs and cost in "
            f"{payload['stochastic_cost_wins']}/{n_cutoffs} cutoffs."
        ),
        (
            f"- Latest cutoff ({latest['cutoff_date']}): MAE {latest['model_mae']:.2f}, "
            f"coverage {latest['coverage_80'] * 100:.1f}%, "
            f"stochastic cost {latest['stochastic_cost']:.2f} vs "
            f"deterministic {latest['deterministic_cost']:.2f}."
        ),
    ]
    return "\n".join(lines)


def _query_ollama(payload: dict[str, Any], cfg: BriefConfig) -> str | None:
    # Guardrail contract: instruct the local model to cite only numbers in the JSON payload.
    prompt = (
        "You are a supply-chain planner assistant. Summarize ONLY the JSON metrics below in "
        "4 concise bullet points. Do not invent numbers, SKUs, or dates.\n"
        f"PAYLOAD: {json.dumps(payload, default=str)}"
    )
    body = json.dumps(
        {
            "model": cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        cfg.ollama_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None

    response_text = raw.get("response") if isinstance(raw, dict) else None
    if not isinstance(response_text, str) or not response_text.strip():
        return None
    return response_text.strip()


def generate_brief(cfg: BriefConfig | None = None, db_path: Any = None) -> dict[str, Any]:
    cfg = cfg or BriefConfig()
    payload = collect_grounding_payload(horizon_days=cfg.horizon_days, db_path=db_path)

    source = "deterministic_fallback"
    brief_text = render_deterministic_brief(payload)

    if cfg.use_ollama:
        llm_text = _query_ollama(payload, cfg)
        if llm_text is not None:
            brief_text = llm_text
            source = f"ollama:{cfg.model}"

    return {
        "source": source,
        "payload": payload,
        "brief": brief_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a guardrailed StockGuard planner brief.")
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--model", type=str, default="llama3.2:3b")
    parser.add_argument("--no-ollama", action="store_true", help="Force deterministic fallback.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = parser.parse_args()

    cfg = BriefConfig(
        horizon_days=args.horizon_days,
        model=args.model,
        use_ollama=not args.no_ollama,
    )
    result = generate_brief(cfg)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"[{result['source']}]\n{result['brief']}")


if __name__ == "__main__":
    main()
