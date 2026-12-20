from pathlib import Path

from data.fetch_sample import generate_sample_data
from src.config import Settings
from src.db import get_connection
from src.ingest import ingest_csvs


def test_ingest_and_feature_view(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_sample_data(raw_dir, seed=123)

    settings = Settings(
        root_dir=Path(__file__).resolve().parents[1],
        db_path=tmp_path / "test.duckdb",
    )
    counts = ingest_csvs(raw_dir, settings=settings)

    assert counts["items"] == 12
    assert counts["sales_daily"] == 12 * 731

    conn = get_connection(settings.resolved_db_path)
    try:
        feat_count = conn.execute("SELECT COUNT(*) FROM v_demand_features;").fetchone()[0]
        null_keys = conn.execute(
            "SELECT COUNT(*) FROM v_demand_features WHERE sku_id IS NULL OR sale_date IS NULL;"
        ).fetchone()[0]
    finally:
        conn.close()

    assert feat_count == counts["sales_daily"]
    assert null_keys == 0
