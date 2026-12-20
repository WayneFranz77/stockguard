from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_data(output_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    warehouses = ["WH_LON", "WH_MAN"]
    sku_ids = [f"SKU_{i:03d}" for i in range(1, 13)]

    items_rows = []
    for idx, sku in enumerate(sku_ids):
        base_cost = float(rng.uniform(15.0, 120.0))
        items_rows.append(
            {
                "sku_id": sku,
                "warehouse_id": warehouses[idx % len(warehouses)],
                "lead_time_days": int(rng.choice([3, 5, 7, 10])),
                "moq": int(rng.choice([10, 20, 25, 50])),
                "unit_cost": round(base_cost, 2),
                "holding_cost_rate": round(float(rng.uniform(0.15, 0.30)), 3),
                "stockout_penalty": round(base_cost * float(rng.uniform(1.5, 3.5)), 2),
                "max_capacity": int(rng.choice([400, 600, 800])),
            }
        )
    pd.DataFrame(items_rows).to_csv(output_dir / "items.csv", index=False)

    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    sales_rows = []
    for item in items_rows:
        sku = item["sku_id"]
        wh = item["warehouse_id"]
        base_demand = float(rng.uniform(18.0, 65.0))
        dow_mult = rng.uniform(0.75, 1.35, size=7)
        dow_mult = dow_mult / dow_mult.mean()

        for dt in dates:
            seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * dt.day_of_year / 365.25)
            promo = int(rng.random() < 0.06)
            spike = float(rng.uniform(1.6, 2.4)) if rng.random() < 0.015 else 1.0
            lam = max(
                1.0,
                base_demand
                * seasonal
                * dow_mult[dt.day_of_week]
                * (1.45 if promo else 1.0)
                * spike,
            )
            units = int(rng.poisson(lam=lam))
            sales_rows.append(
                {
                    "sale_date": dt.strftime("%Y-%m-%d"),
                    "sku_id": sku,
                    "warehouse_id": wh,
                    "units_sold": units,
                    "promo_flag": promo,
                }
            )

    pd.DataFrame(sales_rows).to_csv(output_dir / "sales_daily.csv", index=False)


if __name__ == "__main__":
    generate_sample_data(Path("data/raw"))
    print("Wrote data/raw/items.csv and data/raw/sales_daily.csv")
