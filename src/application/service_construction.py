from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.application.preflight import PreflightApplication, PreflightReadinessReport
from src.application.runtime_configuration import RuntimeConfiguration
from src.infrastructure.sqlite_store import SQLiteStore


class ServiceConstructionError(RuntimeError):
    """Raised when durable state does not permit service construction."""


@dataclass(frozen=True)
class ServiceConstructionReport:
    """Records the outcome of an offline-only construction attempt."""

    preflight: PreflightReadinessReport
    live_services_constructed: bool = False
    gateway_constructed: bool = False
    network_execution_capable: bool = False


@dataclass(frozen=True)
class ServiceContainer:
    """
    Offline-only application container.

    This increment deliberately contains no network-capable provider,
    exchange gateway, execution service, reconciliation service, or
    operational monitor.
    """

    store: SQLiteStore
    report: ServiceConstructionReport


def build_service_container(database_path: str | Path) -> ServiceContainer:
    """
    Build the offline application container only when durable preflight passes.

    This function must never construct network-capable dependencies or
    order-submission services.
    """
    preflight_application = PreflightApplication(db_path=database_path)
    preflight = preflight_application.get_readiness_report()

    if not preflight.durably_safe_for_service_construction:
        raise ServiceConstructionError(
            "Durable preflight state is not safe for service construction."
        )

    store = SQLiteStore(database_path)

    return ServiceContainer(
        store=store,
        report=ServiceConstructionReport(preflight=preflight),
    )


def build_service_container_from_configuration(
    configuration: RuntimeConfiguration,
) -> ServiceContainer:
    """
    Build the offline-only container from already validated local configuration.
    """
    return build_service_container(configuration.database_path)


def build_service_container_from_environment(
    environ: Mapping[str, str] | None = None,
) -> ServiceContainer:
    """
    Validate local environment configuration before opening SQLite or preflight.
    """
    configuration = RuntimeConfiguration.from_environment(environ)
    return build_service_container_from_configuration(configuration)
