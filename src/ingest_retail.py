from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from src.config import Settings
from src.db import get_connection

DateOrder = Literal["dmy", "mdy", "iso"]

UCI_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "invoice_id": ("Invoice", "InvoiceNo", "invoice_id"),
    "sku_id": ("StockCode", "sku_id"),
    "description": ("Description", "description"),
    "quantity": ("Quantity", "quantity"),
    "invoice_date": ("InvoiceDate", "invoice_date"),
    "unit_price": ("Price", "UnitPrice", "unit_price"),
    "customer_id": ("Customer ID", "CustomerID", "customer_id"),
    "country": ("Country", "country"),
}

REQUIRED_CANONICAL_COLUMNS: tuple[str, ...] = (
    "invoice_id",
    "sku_id",
    "quantity",
    "invoice_date",
    "unit_price",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS retail_sales_canonical (
    batch_id VARCHAR,
    source_file VARCHAR,
    source_sha256 VARCHAR,
    row_number BIGINT,
    row_hash VARCHAR,
    transaction_fingerprint VARCHAR,
    invoice_id VARCHAR,
    sku_id VARCHAR,
    sale_date DATE,
    sale_timestamp TIMESTAMP,
    units_sold DOUBLE,
    unit_price DOUBLE,
    currency VARCHAR,
    country VARCHAR,
    customer_id VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS retail_returns_canonical (
    batch_id VARCHAR,
    source_file VARCHAR,
    source_sha256 VARCHAR,
    row_number BIGINT,
    row_hash VARCHAR,
    transaction_fingerprint VARCHAR,
    invoice_id VARCHAR,
    sku_id VARCHAR,
    return_date DATE,
    return_timestamp TIMESTAMP,
    quantity_signed DOUBLE,
    unit_price DOUBLE,
    is_cancellation BOOLEAN,
    currency VARCHAR,
    country VARCHAR,
    customer_id VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS retail_quarantine (
    batch_id VARCHAR,
    source_file VARCHAR,
    source_sha256 VARCHAR,
    row_number BIGINT,
    row_hash VARCHAR,
    reject_reason VARCHAR,
    raw_invoice_id VARCHAR,
    raw_sku_id VARCHAR,
    raw_invoice_date VARCHAR,
    raw_quantity VARCHAR,
    raw_price VARCHAR,
    raw_country VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


@dataclass(frozen=True)
class RetailIngestResult:
    batch_id: str
    source_file: str
    source_sha256: str
    total_rows: int
    sales_rows: int
    returns_rows: int
    quarantine_rows: int
    quarantine_reasons: dict[str, int]


def _resolve_column(df: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    lower_map = {col.strip().lower(): col for col in df.columns}
    for alias in aliases:
        match = lower_map.get(alias.strip().lower())
        if match is not None:
            return match
    return None


def _read_excel_batches(
    path: Path,
    batch_size: int = 10_000,
) -> Iterator[pd.DataFrame]:
    """Read all Excel worksheets in memory-efficient batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    workbook = load_workbook(path, read_only=True, data_only=True)

    try:
        for sheet in workbook.worksheets:
            rows = sheet.iter_rows(values_only=True)
            headers = next(rows, None)

            if headers is None:
                continue

            columns = [str(col).strip() for col in headers]
            batch = []

            for row in rows:
                batch.append(row)

                if len(batch) >= batch_size:
                    yield pd.DataFrame(batch, columns=columns)
                    batch = []

            if batch:
                yield pd.DataFrame(batch, columns=columns)
    finally:
        workbook.close()


def _iter_source_batches(
    path: Path,
    batch_size: int = 10_000,
) -> Iterator[pd.DataFrame]:
    """Yield Excel batches or a single CSV/Parquet DataFrame."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        yield from _read_excel_batches(path, batch_size=batch_size)
    else:
        yield _load_raw_table(path)


def _load_raw_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str)
        return pd.concat(sheets.values(), ignore_index=True)

    if suffix == ".parquet":
        return pd.read_parquet(path)

    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return None
    return text


def _parse_float(val: Any) -> float | None:
    text = _clean_str(val)
    if text is None:
        return None
    normalized = text.replace(",", "")
    try:
        num = float(normalized)
    except ValueError:
        return None
    if not np.isfinite(num):
        return None

    return num


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _project_root(settings: Settings) -> Path:
    root = getattr(settings, "root_dir", None)
    if root:
        return Path(root).resolve()
    return Path(__file__).resolve().parents[1]


def _source_key(source_path: Path, settings: Settings, source_id: str | None = None) -> str:
    if source_id:
        return source_id.strip()
    resolved = source_path.resolve()
    root = _project_root(settings)
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _sha256_parts(parts: tuple[str, ...]) -> str:
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_timestamp(
    raw_date: str | None,
    *,
    date_order: DateOrder = "dmy",
) -> pd.Timestamp | None:
    if not raw_date:
        return None

    iso_formats = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    )
    dmy_formats = ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y")
    mdy_formats = ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y")

    if date_order == "iso":
        formats = iso_formats
    elif date_order == "mdy":
        formats = iso_formats + mdy_formats
    else:
        formats = iso_formats + dmy_formats

    for fmt in formats:
        parsed = pd.to_datetime(raw_date, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return pd.Timestamp(parsed)
    return None


def ensure_retail_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(SCHEMA_SQL)


def _process_retail_batch(
    raw_df: pd.DataFrame,
    *,
    source_key: str,
    source_hash: str,
    run_batch_id: str,
    currency: str,
    date_order: DateOrder,
    start_row: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, int],
]:
    """Validate and classify one batch of retail transactions."""
    col_map = {key: _resolve_column(raw_df, aliases) for key, aliases in UCI_COLUMN_ALIASES.items()}

    missing_cols = [col for col in REQUIRED_CANONICAL_COLUMNS if col_map[col] is None]

    if missing_cols:
        raise ValueError(f"Missing required columns in {source_key}: {missing_cols}")

    sales_rows: list[dict[str, Any]] = []
    returns_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    def quarantine(row_num: int, reason: str, row: pd.Series) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

        raw_inv = _clean_str(row.get(col_map["invoice_id"])) if col_map["invoice_id"] else None
        raw_sku = _clean_str(row.get(col_map["sku_id"])) if col_map["sku_id"] else None
        raw_dt = _clean_str(row.get(col_map["invoice_date"])) if col_map["invoice_date"] else None
        raw_qty = _clean_str(row.get(col_map["quantity"])) if col_map["quantity"] else None
        raw_prc = _clean_str(row.get(col_map["unit_price"])) if col_map["unit_price"] else None
        raw_cty = _clean_str(row.get(col_map["country"])) if col_map["country"] else None

        q_hash = _sha256_parts(
            (
                source_key,
                source_hash,
                str(row_num),
                reason,
                raw_inv or "",
                raw_sku or "",
                raw_dt or "",
                raw_qty or "",
                raw_prc or "",
                raw_cty or "",
            )
        )

        quarantine_rows.append(
            {
                "batch_id": run_batch_id,
                "source_file": source_key,
                "source_sha256": source_hash,
                "row_number": row_num,
                "row_hash": q_hash,
                "reject_reason": reason,
                "raw_invoice_id": raw_inv,
                "raw_sku_id": raw_sku,
                "raw_invoice_date": raw_dt,
                "raw_quantity": raw_qty,
                "raw_price": raw_prc,
                "raw_country": raw_cty,
            }
        )

    for row_num, (_, row) in enumerate(raw_df.iterrows(), start=start_row):
        invoice_id = _clean_str(row.get(col_map["invoice_id"])) if col_map["invoice_id"] else None
        sku_id = _clean_str(row.get(col_map["sku_id"])) if col_map["sku_id"] else None
        raw_date = _clean_str(row.get(col_map["invoice_date"])) if col_map["invoice_date"] else None
        qty = _parse_float(row.get(col_map["quantity"])) if col_map["quantity"] else None
        price = _parse_float(row.get(col_map["unit_price"])) if col_map["unit_price"] else None
        country = (_clean_str(row.get(col_map["country"])) if col_map["country"] else None) or "Unspecified"
        customer_id = _clean_str(row.get(col_map["customer_id"])) if col_map["customer_id"] else None

        if not sku_id:
            quarantine(row_num, "missing_sku", row)
            continue

        if not invoice_id:
            quarantine(row_num, "missing_invoice", row)
            continue

        if qty is None or qty == 0.0:
            quarantine(row_num, "invalid_or_zero_quantity", row)
            continue

        if price is None or price < 0.0:
            quarantine(row_num, "invalid_price", row)
            continue

        parsed_ts = _parse_timestamp(raw_date, date_order=date_order)

        if parsed_ts is None:
            quarantine(row_num, "invalid_timestamp", row)
            continue

        ts = parsed_ts.to_pydatetime()
        sale_date = ts.date()
        is_cancellation = invoice_id.upper().startswith("C")

        if is_cancellation and qty >= 0.0:
            quarantine(row_num, "cancellation_positive_qty", row)
            continue

        tx_fingerprint = _sha256_parts(
            (
                invoice_id,
                sku_id.upper(),
                ts.isoformat(),
                f"{qty:.6f}",
                f"{price:.6f}",
                country,
                customer_id or "",
            )
        )

        row_hash = _sha256_parts(
            (
                source_key,
                source_hash,
                str(row_num),
                tx_fingerprint,
            )
        )

        if qty < 0.0:
            returns_rows.append(
                {
                    "batch_id": run_batch_id,
                    "source_file": source_key,
                    "source_sha256": source_hash,
                    "row_number": row_num,
                    "row_hash": row_hash,
                    "transaction_fingerprint": tx_fingerprint,
                    "invoice_id": invoice_id,
                    "sku_id": sku_id.upper(),
                    "return_date": sale_date,
                    "return_timestamp": ts,
                    "quantity_signed": qty,
                    "unit_price": price,
                    "is_cancellation": is_cancellation,
                    "currency": currency,
                    "country": country,
                    "customer_id": customer_id,
                }
            )
            continue

        sales_rows.append(
            {
                "batch_id": run_batch_id,
                "source_file": source_key,
                "source_sha256": source_hash,
                "row_number": row_num,
                "row_hash": row_hash,
                "transaction_fingerprint": tx_fingerprint,
                "invoice_id": invoice_id,
                "sku_id": sku_id.upper(),
                "sale_date": sale_date,
                "sale_timestamp": ts,
                "units_sold": qty,
                "unit_price": price,
                "currency": currency,
                "country": country,
                "customer_id": customer_id,
            }
        )

    return sales_rows, returns_rows, quarantine_rows, reason_counts


def _insert_retail_batch(
    conn: duckdb.DuckDBPyConnection,
    sales_rows: list[dict[str, Any]],
    returns_rows: list[dict[str, Any]],
    quarantine_rows: list[dict[str, Any]],
) -> None:
    """Insert one classified retail batch within an existing transaction."""

    if sales_rows:
        sales_df = pd.DataFrame(sales_rows)
        conn.register("sales_df", sales_df)

        try:
            conn.execute("""
                INSERT INTO retail_sales_canonical (
                    batch_id, source_file, source_sha256, row_number, row_hash,
                    transaction_fingerprint, invoice_id, sku_id, sale_date,
                    sale_timestamp, units_sold, unit_price, currency,
                    country, customer_id
                )
                SELECT
                    s.batch_id, s.source_file, s.source_sha256, s.row_number,
                    s.row_hash, s.transaction_fingerprint, s.invoice_id, s.sku_id,
                    s.sale_date, s.sale_timestamp, s.units_sold, s.unit_price,
                    s.currency, s.country, s.customer_id
                FROM sales_df AS s
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM retail_sales_canonical AS existing
                    WHERE existing.source_file = s.source_file
                      AND existing.source_sha256 = s.source_sha256
                      AND existing.row_hash = s.row_hash
                )
            """)
        finally:
            conn.unregister("sales_df")

    if returns_rows:
        returns_df = pd.DataFrame(returns_rows)
        conn.register("returns_df", returns_df)

        try:
            conn.execute("""
                INSERT INTO retail_returns_canonical (
                    batch_id, source_file, source_sha256, row_number, row_hash,
                    transaction_fingerprint, invoice_id, sku_id, return_date,
                    return_timestamp, quantity_signed, unit_price,
                    is_cancellation, currency, country, customer_id
                )
                SELECT
                    r.batch_id, r.source_file, r.source_sha256, r.row_number,
                    r.row_hash, r.transaction_fingerprint, r.invoice_id, r.sku_id,
                    r.return_date, r.return_timestamp, r.quantity_signed,
                    r.unit_price, r.is_cancellation, r.currency,
                    r.country, r.customer_id
                FROM returns_df AS r
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM retail_returns_canonical AS existing
                    WHERE existing.source_file = r.source_file
                      AND existing.source_sha256 = r.source_sha256
                      AND existing.row_hash = r.row_hash
                )
            """)
        finally:
            conn.unregister("returns_df")

    if quarantine_rows:
        quarantine_df = pd.DataFrame(quarantine_rows)
        conn.register("quarantine_df", quarantine_df)

        try:
            conn.execute("""
                INSERT INTO retail_quarantine (
                    batch_id, source_file, source_sha256, row_number, row_hash,
                    reject_reason, raw_invoice_id, raw_sku_id,
                    raw_invoice_date, raw_quantity, raw_price, raw_country
                )
                SELECT
                    q.batch_id, q.source_file, q.source_sha256, q.row_number,
                    q.row_hash, q.reject_reason, q.raw_invoice_id, q.raw_sku_id,
                    q.raw_invoice_date, q.raw_quantity, q.raw_price, q.raw_country
                FROM quarantine_df AS q
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM retail_quarantine AS existing
                    WHERE existing.source_file = q.source_file
                      AND existing.source_sha256 = q.source_sha256
                      AND existing.row_hash = q.row_hash
                )
            """)
        finally:
            conn.unregister("quarantine_df")


def _ingest_excel_batches(
    source_path: Path,
    *,
    resolved_db: Path,
    source_key: str,
    source_hash: str,
    run_batch_id: str,
    currency: str,
    date_order: DateOrder,
    replace_existing_file: bool,
    batch_size: int = 10_000,
) -> RetailIngestResult:
    """Import Excel worksheets in batches within one transaction."""

    conn = get_connection(resolved_db)

    try:
        ensure_retail_tables(conn)
        conn.execute("BEGIN TRANSACTION")

        try:
            if replace_existing_file:
                conn.execute(
                    "DELETE FROM retail_sales_canonical WHERE source_file = ?",
                    [source_key],
                )
                conn.execute(
                    "DELETE FROM retail_returns_canonical WHERE source_file = ?",
                    [source_key],
                )
                conn.execute(
                    "DELETE FROM retail_quarantine WHERE source_file = ?",
                    [source_key],
                )

            total_rows = 0
            sales_count = 0
            returns_count = 0
            quarantine_count = 0
            reason_counts: dict[str, int] = {}

            for raw_df in _read_excel_batches(source_path, batch_size=batch_size):
                sales_rows, returns_rows, quarantine_rows, batch_reasons = _process_retail_batch(
                    raw_df,
                    source_key=source_key,
                    source_hash=source_hash,
                    run_batch_id=run_batch_id,
                    currency=currency,
                    date_order=date_order,
                    start_row=total_rows + 1,
                )

                _insert_retail_batch(
                    conn,
                    sales_rows,
                    returns_rows,
                    quarantine_rows,
                )

                total_rows += len(raw_df)
                sales_count += len(sales_rows)
                returns_count += len(returns_rows)
                quarantine_count += len(quarantine_rows)

                for reason, count in batch_reasons.items():
                    reason_counts[reason] = reason_counts.get(reason, 0) + count

            conn.execute("COMMIT")

            return RetailIngestResult(
                batch_id=run_batch_id,
                source_file=source_key,
                source_sha256=source_hash,
                total_rows=total_rows,
                sales_rows=sales_count,
                returns_rows=returns_count,
                quarantine_rows=quarantine_count,
                quarantine_reasons=reason_counts,
            )

        except Exception:
            conn.execute("ROLLBACK")
            raise

    finally:
        conn.close()


def ingest_retail_file(
    source_path: Path,
    *,
    db_path: Path | None = None,
    currency: str = "GBP",
    date_order: DateOrder = "dmy",
    source_id: str | None = None,
    replace_existing_file: bool = True,
    batch_id: str | None = None,
) -> RetailIngestResult:
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Retail source file not found: {source_path}")

    settings = Settings()
    resolved_db = db_path or settings.resolved_db_path
    run_batch_id = batch_id or uuid.uuid4().hex[:12]
    source_key = _source_key(source_path, settings, source_id=source_id)
    source_hash = _file_sha256(source_path)

    if source_path.suffix.lower() == ".xlsx":
        return _ingest_excel_batches(
            source_path,
            resolved_db=resolved_db,
            source_key=source_key,
            source_hash=source_hash,
            run_batch_id=run_batch_id,
            currency=currency,
            date_order=date_order,
            replace_existing_file=replace_existing_file,
        )

    raw_df = _load_raw_table(source_path)
    col_map = {key: _resolve_column(raw_df, aliases) for key, aliases in UCI_COLUMN_ALIASES.items()}
    missing_cols = [col for col in REQUIRED_CANONICAL_COLUMNS if col_map[col] is None]
    if missing_cols:
        raise ValueError(f"Missing required columns in {source_key}: {missing_cols}")

    sales_rows: list[dict[str, Any]] = []
    returns_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    def quarantine(row_num: int, reason: str, row: pd.Series) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        raw_inv = _clean_str(row.get(col_map["invoice_id"])) if col_map["invoice_id"] else None
        raw_sku = _clean_str(row.get(col_map["sku_id"])) if col_map["sku_id"] else None
        raw_dt = _clean_str(row.get(col_map["invoice_date"])) if col_map["invoice_date"] else None
        raw_qty = _clean_str(row.get(col_map["quantity"])) if col_map["quantity"] else None
        raw_prc = _clean_str(row.get(col_map["unit_price"])) if col_map["unit_price"] else None
        raw_cty = _clean_str(row.get(col_map["country"])) if col_map["country"] else None

        q_hash = _sha256_parts(
            (
                source_key,
                source_hash,
                str(row_num),
                reason,
                raw_inv or "",
                raw_sku or "",
                raw_dt or "",
                raw_qty or "",
                raw_prc or "",
                raw_cty or "",
            )
        )
        quarantine_rows.append(
            {
                "batch_id": run_batch_id,
                "source_file": source_key,
                "source_sha256": source_hash,
                "row_number": row_num,
                "row_hash": q_hash,
                "reject_reason": reason,
                "raw_invoice_id": raw_inv,
                "raw_sku_id": raw_sku,
                "raw_invoice_date": raw_dt,
                "raw_quantity": raw_qty,
                "raw_price": raw_prc,
                "raw_country": raw_cty,
            }
        )

    for row_num, (_, row) in enumerate(raw_df.iterrows(), start=1):
        invoice_id = _clean_str(row.get(col_map["invoice_id"])) if col_map["invoice_id"] else None
        sku_id = _clean_str(row.get(col_map["sku_id"])) if col_map["sku_id"] else None
        raw_date = _clean_str(row.get(col_map["invoice_date"])) if col_map["invoice_date"] else None
        qty = _parse_float(row.get(col_map["quantity"])) if col_map["quantity"] else None
        price = _parse_float(row.get(col_map["unit_price"])) if col_map["unit_price"] else None
        country = (_clean_str(row.get(col_map["country"])) if col_map["country"] else None) or "Unspecified"
        customer_id = _clean_str(row.get(col_map["customer_id"])) if col_map["customer_id"] else None

        if not sku_id:
            quarantine(row_num, "missing_sku", row)
            continue
        if not invoice_id:
            quarantine(row_num, "missing_invoice", row)
            continue
        if qty is None or qty == 0.0:
            quarantine(row_num, "invalid_or_zero_quantity", row)
            continue
        if price is None or price < 0.0:
            quarantine(row_num, "invalid_price", row)
            continue

        parsed_ts = _parse_timestamp(raw_date, date_order=date_order)
        if parsed_ts is None:
            quarantine(row_num, "invalid_timestamp", row)
            continue

        ts = parsed_ts.to_pydatetime()
        sale_date = ts.date()
        is_cancellation = invoice_id.upper().startswith("C")

        if is_cancellation and qty >= 0.0:
            quarantine(row_num, "cancellation_positive_qty", row)
            continue

        tx_fingerprint = _sha256_parts(
            (
                invoice_id,
                sku_id.upper(),
                ts.isoformat(),
                f"{qty:.6f}",
                f"{price:.6f}",
                country,
                customer_id or "",
            )
        )
        row_hash = _sha256_parts(
            (
                source_key,
                source_hash,
                str(row_num),
                tx_fingerprint,
            )
        )

        if qty < 0.0:
            returns_rows.append(
                {
                    "batch_id": run_batch_id,
                    "source_file": source_key,
                    "source_sha256": source_hash,
                    "row_number": row_num,
                    "row_hash": row_hash,
                    "transaction_fingerprint": tx_fingerprint,
                    "invoice_id": invoice_id,
                    "sku_id": sku_id.upper(),
                    "return_date": sale_date,
                    "return_timestamp": ts,
                    "quantity_signed": qty,
                    "unit_price": price,
                    "is_cancellation": is_cancellation,
                    "currency": currency,
                    "country": country,
                    "customer_id": customer_id,
                }
            )
            continue

        sales_rows.append(
            {
                "batch_id": run_batch_id,
                "source_file": source_key,
                "source_sha256": source_hash,
                "row_number": row_num,
                "row_hash": row_hash,
                "transaction_fingerprint": tx_fingerprint,
                "invoice_id": invoice_id,
                "sku_id": sku_id.upper(),
                "sale_date": sale_date,
                "sale_timestamp": ts,
                "units_sold": qty,
                "unit_price": price,
                "currency": currency,
                "country": country,
                "customer_id": customer_id,
            }
        )

    conn = get_connection(resolved_db)
    try:
        ensure_retail_tables(conn)
        conn.execute("BEGIN TRANSACTION")
        try:
            if replace_existing_file:
                conn.execute("DELETE FROM retail_sales_canonical WHERE source_file = ?", [source_key])
                conn.execute("DELETE FROM retail_returns_canonical WHERE source_file = ?", [source_key])
                conn.execute("DELETE FROM retail_quarantine WHERE source_file = ?", [source_key])

            if sales_rows:
                sales_df = pd.DataFrame(sales_rows)
                conn.register("sales_df", sales_df)
                conn.execute("""
                    INSERT INTO retail_sales_canonical (
                        batch_id, source_file, source_sha256, row_number, row_hash,
                        transaction_fingerprint, invoice_id, sku_id, sale_date,
                        sale_timestamp, units_sold, unit_price, currency,
                        country, customer_id
                    )
                    SELECT
                        s.batch_id, s.source_file, s.source_sha256, s.row_number,
                        s.row_hash, s.transaction_fingerprint, s.invoice_id, s.sku_id,
                        s.sale_date, s.sale_timestamp, s.units_sold, s.unit_price,
                        s.currency, s.country, s.customer_id
                    FROM sales_df AS s
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM retail_sales_canonical AS existing
                        WHERE existing.source_file = s.source_file
                          AND existing.source_sha256 = s.source_sha256
                          AND existing.row_hash = s.row_hash
                    )
                    """)

            if returns_rows:
                returns_df = pd.DataFrame(returns_rows)
                conn.register("returns_df", returns_df)
                conn.execute("""
                    INSERT INTO retail_returns_canonical (
                        batch_id, source_file, source_sha256, row_number, row_hash,
                        transaction_fingerprint, invoice_id, sku_id, return_date,
                        return_timestamp, quantity_signed, unit_price,
                        is_cancellation, currency, country, customer_id
                    )
                    SELECT
                        r.batch_id, r.source_file, r.source_sha256, r.row_number,
                        r.row_hash, r.transaction_fingerprint, r.invoice_id, r.sku_id,
                        r.return_date, r.return_timestamp, r.quantity_signed,
                        r.unit_price, r.is_cancellation, r.currency,
                        r.country, r.customer_id
                    FROM returns_df AS r
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM retail_returns_canonical AS existing
                        WHERE existing.source_file = r.source_file
                          AND existing.source_sha256 = r.source_sha256
                          AND existing.row_hash = r.row_hash
                    )
                    """)

            if quarantine_rows:
                quarantine_df = pd.DataFrame(quarantine_rows)
                conn.register("quarantine_df", quarantine_df)
                conn.execute("""
                    INSERT INTO retail_quarantine (
                        batch_id, source_file, source_sha256, row_number, row_hash,
                        reject_reason, raw_invoice_id, raw_sku_id,
                        raw_invoice_date, raw_quantity, raw_price, raw_country
                    )
                    SELECT
                        q.batch_id, q.source_file, q.source_sha256, q.row_number,
                        q.row_hash, q.reject_reason, q.raw_invoice_id, q.raw_sku_id,
                        q.raw_invoice_date, q.raw_quantity, q.raw_price, q.raw_country
                    FROM quarantine_df AS q
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM retail_quarantine AS existing
                        WHERE existing.source_file = q.source_file
                          AND existing.source_sha256 = q.source_sha256
                          AND existing.row_hash = q.row_hash
                    )
                    """)

            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    return RetailIngestResult(batch_id=run_batch_id, source_file=source_key, source_sha256=source_hash, total_rows=len(raw_df), sales_rows=len(sales_rows), returns_rows=len(returns_rows), quarantine_rows=len(quarantine_rows), quarantine_reasons=reason_counts)
