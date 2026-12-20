from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.db import get_connection, run_sql_file


def ingest_csvs(raw_dir: Path, settings: Settings | None = None) -> dict[str, int]:
    cfg = settings or Settings()
    root = cfg.root_dir

    conn = get_connection(cfg.resolved_db_path)
    try:
        run_sql_file(conn, root / "sql" / "schema.sql")

        items_path = raw_dir / "items.csv"
        sales_path = raw_dir / "sales_daily.csv"

        conn.execute("DELETE FROM items;")
        conn.execute(
            """
            INSERT INTO items
            SELECT
                CAST(sku_id AS VARCHAR),
                CAST(warehouse_id AS VARCHAR),
                CAST(lead_time_days AS INTEGER),
                CAST(moq AS INTEGER),
                CAST(unit_cost AS DOUBLE),
                CAST(holding_cost_rate AS DOUBLE),
                CAST(stockout_penalty AS DOUBLE),
                CAST(max_capacity AS INTEGER)
            FROM read_csv_auto(?, header=True);
            """,
            [str(items_path)],
        )

        conn.execute("DELETE FROM sales_daily;")
        conn.execute(
            """
            INSERT INTO sales_daily
            SELECT
                CAST(sale_date AS DATE),
                CAST(sku_id AS VARCHAR),
                CAST(warehouse_id AS VARCHAR),
                CAST(units_sold AS INTEGER),
                CAST(promo_flag AS INTEGER)
            FROM read_csv_auto(?, header=True);
            """,
            [str(sales_path)],
        )

        run_sql_file(conn, root / "sql" / "features.sql")

        items_count = conn.execute("SELECT COUNT(*) FROM items;").fetchone()[0]
        sales_count = conn.execute("SELECT COUNT(*) FROM sales_daily;").fetchone()[0]
        return {"items": int(items_count), "sales_daily": int(sales_count)}
    finally:
        conn.close()


if __name__ == "__main__":
    counts = ingest_csvs(Path("data/raw"))
    print(f"Ingested: {counts}")
