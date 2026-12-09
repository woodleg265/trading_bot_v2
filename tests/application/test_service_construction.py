from __future__ import annotations

import pytest

from src.application.service_construction import (
    ServiceConstructionError,
    build_service_container,
)
from src.infrastructure.sqlite_store import SQLiteStore
from src.live_reconciliation.models import (
    ReconciliationFinding,
    ReconciliationFindingType,
    ReconciliationRun,
    ReconciliationStatus,
)


def test_fresh_database_constructs_offline_only_container(tmp_path) -> None:
    database_path = tmp_path / "service-construction.sqlite"

    container = build_service_container(database_path)

    assert isinstance(container.store, SQLiteStore)
    assert container.report.preflight.durably_safe_for_service_construction is True
    assert container.report.preflight.network_execution_capable is False
    assert container.report.live_services_constructed is False
    assert container.report.gateway_constructed is False
    assert container.report.network_execution_capable is False


def test_unresolved_reconciliation_finding_blocks_construction(tmp_path) -> None:
    database_path = tmp_path / "service-construction.sqlite"
    store = SQLiteStore(database_path)
    now = store.now()

    run = ReconciliationRun(
        run_id="run-1",
        started_at=now,
        completed_at=None,
        status=ReconciliationStatus.RUNNING,
    )
    store.begin_run(run)

    store.record_finding(
        ReconciliationFinding(
            finding_id="finding-1",
            run_id=run.run_id,
            finding_type=ReconciliationFindingType.SOURCE_DATA_UNAVAILABLE,
            message="Exchange state was unavailable.",
            created_at=now,
        )
    )

    with pytest.raises(
        ServiceConstructionError,
        match="Durable preflight state is not safe for service construction",
    ):
        build_service_container(database_path)


def test_service_construction_module_has_no_live_service_or_gateway_references() -> None:
    import src.application.service_construction as service_construction

    source = open(service_construction.__file__, encoding="utf-8").read()

    prohibited_references = (
        "OperationalMonitor",
        "LiveReconciliationService",
        "ProgressiveDeploymentService",
        "ControlledLiveExecutionService",
        "ExecutionGateway",
        "ExchangeOrderStateProvider",
        "LiveAccountStateProvider",
        "MarketPriceProvider",
    )

    for prohibited_reference in prohibited_references:
        assert prohibited_reference not in source


def test_container_report_cannot_claim_network_execution_capability(tmp_path) -> None:
    container = build_service_container(tmp_path / "service-construction.sqlite")

    assert container.report.preflight.network_execution_capable is False
    assert container.report.network_execution_capable is False
    assert container.report.live_services_constructed is False
    assert container.report.gateway_constructed is False


def test_environment_builder_constructs_only_after_configuration_validation(
    tmp_path,
) -> None:
    from src.application.service_construction import (
        build_service_container_from_environment,
    )

    database_path = tmp_path / "configured.sqlite"

    container = build_service_container_from_environment(
        {"TRADING_BOT_DATABASE_PATH": str(database_path)}
    )

    assert container.report.network_execution_capable is False
    assert container.report.live_services_constructed is False
    assert container.report.gateway_constructed is False


def test_invalid_environment_fails_before_container_builder_is_called(
    monkeypatch,
) -> None:
    import src.application.service_construction as service_construction
    from src.application.runtime_configuration import RuntimeConfigurationError

    invoked = False

    def forbidden_container_builder(_database_path):
        nonlocal invoked
        invoked = True
        raise AssertionError("Container construction must not be reached.")

    monkeypatch.setattr(
        service_construction,
        "build_service_container",
        forbidden_container_builder,
    )

    with pytest.raises(RuntimeConfigurationError):
        service_construction.build_service_container_from_environment({})

    assert invoked is False
