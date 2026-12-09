from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.application.runtime_configuration import (
    RuntimeConfiguration,
    RuntimeConfigurationError,
)


def test_environment_configuration_accepts_existing_absolute_parent(tmp_path) -> None:
    database_path = tmp_path / "trading.sqlite"

    configuration = RuntimeConfiguration.from_environment(
        {"TRADING_BOT_DATABASE_PATH": str(database_path)}
    )

    assert configuration.database_path == database_path


@pytest.mark.parametrize(
    "environment",
    (
        {},
        {"TRADING_BOT_DATABASE_PATH": ""},
        {"TRADING_BOT_DATABASE_PATH": "   "},
        {"TRADING_BOT_DATABASE_PATH": ":memory:"},
        {"TRADING_BOT_DATABASE_PATH": "relative.sqlite"},
    ),
)
def test_environment_configuration_rejects_missing_or_unsafe_database_path(
    environment,
) -> None:
    with pytest.raises(RuntimeConfigurationError):
        RuntimeConfiguration.from_environment(environment)


def test_configuration_rejects_missing_parent_directory(tmp_path) -> None:
    database_path = tmp_path / "missing-parent" / "trading.sqlite"

    with pytest.raises(
        RuntimeConfigurationError,
        match="parent directory must already exist",
    ):
        RuntimeConfiguration.from_environment(
            {"TRADING_BOT_DATABASE_PATH": str(database_path)}
        )


def test_json_configuration_loads_local_database_path(tmp_path) -> None:
    database_path = tmp_path / "trading.sqlite"
    configuration_path = tmp_path / "runtime.json"
    configuration_path.write_text(
        json.dumps({"database_path": str(database_path)}),
        encoding="utf-8",
    )

    configuration = RuntimeConfiguration.from_json_file(configuration_path)

    assert configuration.database_path == database_path


def test_json_configuration_rejects_missing_database_path(tmp_path) -> None:
    configuration_path = tmp_path / "runtime.json"
    configuration_path.write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeConfigurationError, match="database_path"):
        RuntimeConfiguration.from_json_file(configuration_path)


def test_json_configuration_rejects_invalid_json(tmp_path) -> None:
    configuration_path = tmp_path / "runtime.json"
    configuration_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuntimeConfigurationError, match="valid JSON"):
        RuntimeConfiguration.from_json_file(configuration_path)


def test_configuration_rejects_directory_as_database_path(tmp_path) -> None:
    with pytest.raises(RuntimeConfigurationError, match="file, not a directory"):
        RuntimeConfiguration(database_path=tmp_path)


def test_configuration_requires_path_object(tmp_path) -> None:
    with pytest.raises(RuntimeConfigurationError, match="pathlib.Path"):
        RuntimeConfiguration(database_path=str(tmp_path / "trading.sqlite"))  # type: ignore[arg-type]
