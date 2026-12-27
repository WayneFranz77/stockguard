"""Tests for StockGuard retail data ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.db import get_connection
from src.ingest_retail import DateOrder, ensure_retail_tables, ingest_retail_file


def test_ingest_valid_retail_sale(tmp_path: Path) -> None:
    raw_file = tmp_path / "retail.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Quantity": [6],
            "InvoiceDate": ["01/12/2010 08:26"],
            "UnitPrice": [2.55],
            "CustomerID": ["17850"],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    result = ingest_retail_file(
        raw_file,
        db_path=db_file,
        date_order="dmy",
    )

    assert result.total_rows == 1
    assert result.sales_rows == 1
    assert result.returns_rows == 0
    assert result.quarantine_rows == 0

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("SELECT COUNT(*) FROM retail_sales_canonical").fetchone()

        assert persisted is not None
        assert persisted[0] == 1
    finally:
        conn.close()


def test_ingest_retail_return(tmp_path: Path) -> None:
    raw_file = tmp_path / "returns.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["C536365"],
            "StockCode": ["85123A"],
            "Quantity": [-2],
            "InvoiceDate": ["01/12/2010 09:30"],
            "UnitPrice": [2.55],
            "CustomerID": ["17850"],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    result = ingest_retail_file(
        raw_file,
        db_path=db_file,
        date_order="dmy",
    )

    assert result.total_rows == 1
    assert result.sales_rows == 0
    assert result.returns_rows == 1
    assert result.quarantine_rows == 0

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("""
            SELECT quantity_signed, is_cancellation
            FROM retail_returns_canonical
            """).fetchone()

        assert persisted is not None
        assert persisted[0] == -2
        assert persisted[1] is True
    finally:
        conn.close()


def test_ingest_retail_quarantine(tmp_path: Path) -> None:
    raw_file = tmp_path / "invalid.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536366", "536367"],
            "StockCode": ["85123A", "", "71053"],
            "Quantity": [6, 3, 0],
            "InvoiceDate": [
                "01/12/2010 08:26",
                "01/12/2010 09:00",
                "01/12/2010 10:00",
            ],
            "UnitPrice": [2.55, 3.50, 4.25],
            "Country": ["United Kingdom"] * 3,
        }
    )

    sample.to_csv(raw_file, index=False)

    result = ingest_retail_file(
        raw_file,
        db_path=db_file,
        date_order="dmy",
    )

    assert result.total_rows == 3
    assert result.sales_rows == 1
    assert result.returns_rows == 0
    assert result.quarantine_rows == 2

    assert result.quarantine_reasons["missing_sku"] == 1
    assert result.quarantine_reasons["invalid_or_zero_quantity"] == 1

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("SELECT COUNT(*) FROM retail_quarantine").fetchone()

        assert persisted is not None
        assert persisted[0] == 2
    finally:
        conn.close()


def test_ingest_retail_prevents_duplicate_imports(tmp_path: Path) -> None:
    raw_file = tmp_path / "duplicates.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536365"],
            "StockCode": ["85123A", "85123A"],
            "Quantity": [6, 6],
            "InvoiceDate": ["01/12/2010 08:26"] * 2,
            "UnitPrice": [2.55, 2.55],
            "Country": ["United Kingdom"] * 2,
        }
    )

    sample.to_csv(raw_file, index=False)

    first = ingest_retail_file(
        raw_file,
        db_path=db_file,
        replace_existing_file=False,
    )

    second = ingest_retail_file(
        raw_file,
        db_path=db_file,
        replace_existing_file=False,
    )

    assert first.sales_rows == 2
    assert second.sales_rows == 2

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("SELECT COUNT(*) FROM retail_sales_canonical").fetchone()

        assert persisted is not None
        assert persisted[0] == 2

    finally:
        conn.close()


def test_ingest_retail_rejects_missing_columns(tmp_path: Path) -> None:
    raw_file = tmp_path / "missing_columns.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Quantity": [6],
            "InvoiceDate": ["01/12/2010 08:26"],
            # UnitPrice deliberately omitted.
        }
    )

    sample.to_csv(raw_file, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        ingest_retail_file(
            raw_file,
            db_path=db_file,
        )

    assert not db_file.exists()


def test_ingest_retail_date_order(tmp_path: Path) -> None:
    raw_file = tmp_path / "dates.csv"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Quantity": [6],
            "InvoiceDate": ["04/05/2011 10:30"],
            "UnitPrice": [2.55],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    expected_dates: dict[DateOrder, str] = {
        "dmy": "2011-05-04",
        "mdy": "2011-04-05",
        "iso": "2011-05-04",
    }

    for date_order, expected in expected_dates.items():
        if date_order == "iso":
            sample["InvoiceDate"] = ["2011-05-04 10:30"]
            sample.to_csv(raw_file, index=False)
        db_file = tmp_path / f"{date_order}.duckdb"

        ingest_retail_file(
            raw_file,
            db_path=db_file,
            date_order=date_order,
        )

        conn = get_connection(db_file)
        try:
            result = conn.execute("SELECT sale_date FROM retail_sales_canonical").fetchone()

            assert result is not None
            assert str(result[0]) == expected
        finally:
            conn.close()


def test_ingest_retail_quarantines_positive_cancellation(tmp_path: Path) -> None:
    raw_file = tmp_path / "positive_cancellation.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["C536365"],
            "StockCode": ["85123A"],
            "Quantity": [2],
            "InvoiceDate": ["01/12/2010 09:30"],
            "UnitPrice": [2.55],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    result = ingest_retail_file(
        raw_file,
        db_path=db_file,
        date_order="dmy",
    )

    assert result.total_rows == 1
    assert result.sales_rows == 0
    assert result.returns_rows == 0
    assert result.quarantine_rows == 1
    assert result.quarantine_reasons["cancellation_positive_qty"] == 1

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("""
            SELECT reject_reason
            FROM retail_quarantine
            """).fetchone()

        assert persisted is not None
        assert persisted[0] == "cancellation_positive_qty"
    finally:
        conn.close()


def test_ingest_retail_replaces_modified_file(tmp_path: Path) -> None:
    raw_file = tmp_path / "retail.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Quantity": [6],
            "InvoiceDate": ["01/12/2010 08:26"],
            "UnitPrice": [2.55],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    first = ingest_retail_file(
        raw_file,
        db_path=db_file,
        replace_existing_file=True,
    )

    sample["Quantity"] = [10]
    sample.to_csv(raw_file, index=False)

    second = ingest_retail_file(
        raw_file,
        db_path=db_file,
        replace_existing_file=True,
    )

    assert first.source_sha256 != second.source_sha256

    conn = get_connection(db_file)
    try:
        persisted = conn.execute("""
            SELECT units_sold, source_sha256
            FROM retail_sales_canonical
            """).fetchall()

        assert len(persisted) == 1
        assert persisted[0][0] == 10
        assert persisted[0][1] == second.source_sha256
    finally:
        conn.close()


def test_ingest_retail_rolls_back_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_file = tmp_path / "rollback.csv"
    db_file = tmp_path / "test.duckdb"

    sample = pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Quantity": [6],
            "InvoiceDate": ["01/12/2010 08:26"],
            "UnitPrice": [2.55],
            "Country": ["United Kingdom"],
        }
    )

    sample.to_csv(raw_file, index=False)

    # Insert the original record.
    ingest_retail_file(raw_file, db_path=db_file)

    # Change the source data before attempting replacement.
    sample["Quantity"] = [10]
    sample.to_csv(raw_file, index=False)

    import src.ingest_retail as retail_module

    original_get_connection = retail_module.get_connection

    class FailingConnection:
        def __init__(self, connection):
            self.connection = connection

        def register(self, name, dataframe):
            return self.connection.register(name, dataframe)

        def execute(self, query, parameters=None):
            if "INSERT INTO retail_sales_canonical" in query:
                raise RuntimeError("Simulated insertion failure")

            if parameters is None:
                return self.connection.execute(query)

            return self.connection.execute(query, parameters)

        def close(self):
            self.connection.close()

    def failing_get_connection(path):
        return FailingConnection(original_get_connection(path))

    monkeypatch.setattr(
        retail_module,
        "get_connection",
        failing_get_connection,
    )

    # The replacement should fail and trigger a rollback.
    with pytest.raises(RuntimeError, match="Simulated insertion failure"):
        ingest_retail_file(raw_file, db_path=db_file)

    # Inspect the database using the original connection function.
    conn = original_get_connection(db_file)

    try:
        persisted = conn.execute("SELECT units_sold FROM retail_sales_canonical").fetchall()

        assert len(persisted) == 1
        assert persisted[0][0] == 6

    finally:
        conn.close()


def test_retail_schema_initialization_is_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "test.duckdb"

    conn = get_connection(db_file)
    try:
        ensure_retail_tables(conn)

        conn.execute("""
            INSERT INTO retail_sales_canonical (
                batch_id, source_file, row_hash, invoice_id,
                sku_id, sale_date, units_sold, unit_price
            )
            VALUES (
                'test_batch', 'test.csv', 'test_hash', '536365',
                '85123A', '2010-12-01', 6, 2.55
            )
            """)

        ensure_retail_tables(conn)

        result = conn.execute("SELECT COUNT(*) FROM retail_sales_canonical").fetchone()

        assert result is not None
        assert result[0] == 1

    finally:
        conn.close()
