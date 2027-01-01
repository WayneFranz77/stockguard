from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    root_dir: Path = Path(__file__).resolve().parents[1]

    # Read environment variables when Settings is instantiated,
    # allowing tests to override configuration after module import.
    db_path: Path = field(default_factory=lambda: Path(os.getenv("STOCKGUARD_DB_PATH", "data/stockguard.duckdb")))

    seed: int = field(default_factory=lambda: int(os.getenv("STOCKGUARD_SEED", "42")))

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path.is_absolute() else self.root_dir / self.db_path
