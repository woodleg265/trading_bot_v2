from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RuntimeConfigurationError(ValueError):
    """Raised when local runtime configuration is missing or invalid."""


@dataclass(frozen=True)
class RuntimeConfiguration:
    """
    Locally validated configuration for the offline application boundary.

    This configuration deliberately contains no exchange credentials,
    network endpoints, gateway settings, or order-submission settings.
    """

    database_path: Path

    def __post_init__(self) -> None:
        database_path = self.database_path

        if not isinstance(database_path, Path):
            raise RuntimeConfigurationError("database_path must be a pathlib.Path.")

        if str(database_path).strip() in {"", ":memory:"}:
            raise RuntimeConfigurationError(
                "database_path must identify a durable SQLite database file."
            )

        if not database_path.is_absolute():
            raise RuntimeConfigurationError("database_path must be absolute.")

        if database_path.exists() and database_path.is_dir():
            raise RuntimeConfigurationError(
                "database_path must identify a file, not a directory."
            )

        if not database_path.parent.is_dir():
            raise RuntimeConfigurationError(
                "database_path parent directory must already exist."
            )

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> "RuntimeConfiguration":
        source = os.environ if environ is None else environ
        raw_database_path = source.get("TRADING_BOT_DATABASE_PATH")

        if not isinstance(raw_database_path, str) or not raw_database_path.strip():
            raise RuntimeConfigurationError(
                "TRADING_BOT_DATABASE_PATH must be a non-empty absolute path."
            )

        return cls(database_path=Path(raw_database_path).expanduser())

    @classmethod
    def from_json_file(cls, configuration_path: str | Path) -> "RuntimeConfiguration":
        path = Path(configuration_path)

        if not path.is_file():
            raise RuntimeConfigurationError(
                "Configuration file must exist and be a regular file."
            )

        try:
            payload: Any = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeConfigurationError(
                "Configuration file must contain valid JSON."
            ) from error

        if not isinstance(payload, dict):
            raise RuntimeConfigurationError(
                "Configuration file must contain a JSON object."
            )

        raw_database_path = payload.get("database_path")

        if not isinstance(raw_database_path, str) or not raw_database_path.strip():
            raise RuntimeConfigurationError(
                "Configuration file field 'database_path' must be a non-empty string."
            )

        return cls(database_path=Path(raw_database_path).expanduser())
