from pathlib import Path

import duckdb

SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "retail_views.sql"


def _setup_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE retail_sales_canonical (
            sku_id VARCHAR,
            sale_date DATE,
            units_sold DOUBLE,
            unit_price DOUBLE,
            source_file VARCHAR
        );
        CREATE TABLE retail_returns_canonical (
            sku_id VARCHAR,
            return_date DATE,
            quantity_signed DOUBLE,
            is_cancellation BOOLEAN,
            source_file VARCHAR
        );
        CREATE TABLE retail_quarantine (
            reject_reason VARCHAR,
            source_file VARCHAR
        );
    """)


def test_retail_views_idempotent_and_edge_cases() -> None:
    con = duckdb.connect(":memory:")
    _setup_tables(con)

    # Seed: normal day with sale + return + cancellation
    con.execute("""
        INSERT INTO retail_sales_canonical VALUES
            ('SKU-A', DATE '2025-11-01', 10, 5.0, 'fixture.csv');
        INSERT INTO retail_returns_canonical VALUES
            ('SKU-A', DATE '2025-11-01', -2, TRUE, 'fixture.csv');
    """)

    # Seed: return-only date (no gross sales)
    con.execute("""
        INSERT INTO retail_returns_canonical VALUES
            ('SKU-A', DATE '2025-11-02', -3, FALSE, 'fixture.csv');
    """)

    # Seed: quarantined rows (must never affect demand summary)
    con.execute("""
        INSERT INTO retail_quarantine VALUES
            ('invalid_quantity', 'fixture.csv'),
            ('missing_sku', 'fixture.csv');
    """)

    sql_text = SQL_PATH.read_text(encoding="utf-8")
    # Apply twice to verify CREATE OR REPLACE VIEW idempotency
    con.execute(sql_text)
    con.execute(sql_text)

    rows = con.execute("""
        SELECT sku_id, sale_date, gross_units_sold, returned_units, net_units, return_rate, cancellation_share
        FROM v_retail_demand_summary
        ORDER BY sale_date
    """).fetchall()

    assert len(rows) == 2

    # Day 1: sale + return
    sku1, _dt1, gross1, ret1, net1, rate1, cancel_share1 = rows[0]
    assert sku1 == "SKU-A"
    assert gross1 == 10.0
    assert ret1 == 2.0
    assert net1 == 8.0
    assert rate1 == 0.2
    assert cancel_share1 == 1.0

    # Day 2: return-only date preserved with return_rate IS NULL
    sku2, _dt2, gross2, ret2, net2, rate2, cancel_share2 = rows[1]
    assert sku2 == "SKU-A"
    assert gross2 == 0.0
    assert ret2 == 3.0
    assert net2 == -3.0
    assert rate2 is None
    assert cancel_share2 == 0.0

    # Quarantine isolated in its own QA view
    row = con.execute("SELECT SUM(quarantined_row_count) FROM v_retail_quarantine_summary").fetchone()
    assert row is not None
    q_total = row[0]
    assert q_total == 2
