from __future__ import annotations

from datetime import timedelta

from src.application.preflight import PreflightApplication
from src.infrastructure.sqlite_store import SQLiteStore
from src.live_reconciliation.models import (
    ReconciliationFinding,
    ReconciliationFindingType,
    ReconciliationRun,
    ReconciliationStatus,
)
from src.progressive_deployment.models import DeploymentStage, DeploymentState


def test_fresh_database_reports_fail_closed_offline_baseline(tmp_path) -> None:
    application = PreflightApplication(db_path=tmp_path / "preflight.sqlite")

    report = application.get_readiness_report()

    assert report.live_trading_enabled is False
    assert report.kill_switch_engaged is True
    assert report.reconciliation_required is True
    assert report.operationally_healthy is False
    assert report.deployment_stage is DeploymentStage.DISABLED
    assert report.latest_reconciliation_status is None
    assert report.latest_reconciliation_completed_at is None
    assert report.unresolved_finding_count == 0
    assert report.network_execution_capable is False
    assert report.durably_safe_for_service_construction is True


def test_unresolved_finding_blocks_durable_preflight_safety(tmp_path) -> None:
    db_path = tmp_path / "preflight.sqlite"
    store = SQLiteStore(db_path)
    started_at = store.now()

    run = ReconciliationRun(
        run_id="run-1",
        started_at=started_at,
        completed_at=None,
        status=ReconciliationStatus.RUNNING,
    )
    store.begin_run(run)

    finding = ReconciliationFinding(
        finding_id="finding-1",
        run_id=run.run_id,
        finding_type=ReconciliationFindingType.SOURCE_DATA_UNAVAILABLE,
        message="Exchange state was unavailable.",
        created_at=started_at,
    )
    store.record_finding(finding)

    completed = ReconciliationRun(
        run_id=run.run_id,
        started_at=started_at,
        completed_at=started_at + timedelta(seconds=1),
        status=ReconciliationStatus.FINDINGS_PRESENT,
    )
    store.complete_run(completed)

    report = PreflightApplication(db_path=db_path).get_readiness_report()

    assert report.latest_reconciliation_status is ReconciliationStatus.FINDINGS_PRESENT
    assert report.latest_reconciliation_completed_at == completed.completed_at
    assert report.unresolved_finding_count == 1
    assert report.network_execution_capable is False
    assert report.durably_safe_for_service_construction is False


def test_non_disabled_deployment_stage_blocks_durable_preflight_safety(tmp_path) -> None:
    db_path = tmp_path / "preflight.sqlite"
    store = SQLiteStore(db_path)

    store.update_deployment_state(
        DeploymentState(
            stage=DeploymentStage.PREFLIGHT,
            updated_at=store.now(),
            operator_note="Operator requested preflight review.",
        )
    )

    report = PreflightApplication(db_path=db_path).get_readiness_report()

    assert report.deployment_stage is DeploymentStage.PREFLIGHT
    assert report.network_execution_capable is False
    assert report.durably_safe_for_service_construction is False


def test_preflight_module_does_not_import_live_service_constructors() -> None:
    import src.application.preflight as preflight

    source = open(preflight.__file__, encoding="utf-8").read()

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
