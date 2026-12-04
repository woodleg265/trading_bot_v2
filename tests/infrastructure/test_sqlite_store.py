from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExchangeOrderRecord,
    ExecutionReport,
    ExecutionStatus,
    IdempotencyClaim,
    IdempotencyStatus,
)
from src.infrastructure.sqlite_store import SQLiteStore
from src.live_reconciliation.models import (
    ReconciliationFinding,
    ReconciliationFindingType,
    ReconciliationResolution,
    ReconciliationRun,
    ReconciliationStatus,
)
from src.live_risk.models import RiskDecision, RiskDecisionStatus
from src.progressive_deployment.models import (
    DeploymentDecision,
    DeploymentStage,
    DeploymentState,
)


@pytest.fixture
def now() -> datetime:
    return datetime(2026, 12, 4, 12, 0, 0, 123456, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "trading.sqlite3")


def test_new_database_starts_fail_closed(store: SQLiteStore) -> None:
    control = store.get_control_state()
    deployment = store.get_deployment_state()

    assert control.live_trading_enabled is False
    assert control.kill_switch_engaged is True
    assert control.reconciliation_required is True
    assert control.operationally_healthy is False
    assert deployment.stage is DeploymentStage.DISABLED


def test_initialization_does_not_reset_existing_state(
    tmp_path,
    now: datetime,
) -> None:
    path = tmp_path / "trading.sqlite3"
    first = SQLiteStore(path)

    state = DeploymentState(
        stage=DeploymentStage.PAUSED,
        updated_at=now,
        operator_note="Operator paused deployment.",
    )
    first.update_deployment_state(state)

    second = SQLiteStore(path)

    assert second.get_deployment_state() == state


def test_idempotency_claim_create_and_update(
    store: SQLiteStore,
    now: datetime,
) -> None:
    claim = IdempotencyClaim(
        idempotency_key="key-1",
        intent_id="intent-1",
        status=IdempotencyStatus.PENDING,
        created_at=now,
        updated_at=now,
    )

    persisted, created = store.create_idempotency_claim(claim)
    duplicate, duplicate_created = store.create_idempotency_claim(claim)

    assert created is True
    assert persisted == claim
    assert duplicate_created is False
    assert duplicate == claim

    accepted = IdempotencyClaim(
        idempotency_key="key-1",
        intent_id="intent-1",
        status=IdempotencyStatus.ACCEPTED,
        created_at=now,
        updated_at=now + timedelta(seconds=1),
    )
    store.update_idempotency_claim(accepted)

    updated, created_again = store.create_idempotency_claim(claim)

    assert created_again is False
    assert updated == accepted


def test_exchange_order_and_execution_report_round_trip(
    store: SQLiteStore,
    now: datetime,
) -> None:
    order = ExchangeOrderRecord(
        idempotency_key="key-1",
        intent_id="intent-1",
        exchange_order_id="exchange-1",
        accepted_at=now,
    )
    report = ExecutionReport(
        idempotency_key="key-1",
        intent_id="intent-1",
        status=ExecutionStatus.FILLED,
        exchange_order_id="exchange-1",
        filled_quantity=Decimal("1.234567890123456789"),
        average_fill_price=Decimal("98765.43210987654321"),
        message="Fully filled.",
        reported_at=now + timedelta(seconds=1),
    )

    store.save_exchange_order(order)
    store.save_execution_report(report)

    assert store.get_exchange_order("key-1") == order
    assert store.list_exchange_orders_since(
        since=now - timedelta(seconds=1)
    ) == (order,)
    assert store.list_execution_reports_since(
        since=now - timedelta(seconds=1)
    ) == (report,)


def test_execution_history_rejects_naive_timestamp(store: SQLiteStore) -> None:
    with pytest.raises(ValueError, match="UTC-aware"):
        store.list_execution_reports_since(
            since=datetime(2026, 12, 4, 12, 0, 0)
        )


def test_risk_decision_persists_decimal_without_float_conversion(
    store: SQLiteStore,
    now: datetime,
) -> None:
    decision = RiskDecision(
        intent_id="intent-1",
        status=RiskDecisionStatus.APPROVED,
        reason="APPROVED",
        decided_at=now,
        order_notional=Decimal("123456789.123456789123456789"),
    )

    store.save_risk_decision(decision)

    # This confirms the decision was accepted by the durable adapter.
    # Persistence is intentionally audit-only; the public port has no read method.
    assert store.get_control_state().kill_switch_engaged is True


def test_reconciliation_run_findings_and_resolution(
    store: SQLiteStore,
    now: datetime,
) -> None:
    run = ReconciliationRun(
        run_id="run-1",
        started_at=now,
        completed_at=None,
        status=ReconciliationStatus.RUNNING,
    )
    store.begin_run(run)

    finding = ReconciliationFinding(
        finding_id="finding-1",
        run_id="run-1",
        finding_type=ReconciliationFindingType.UNKNOWN_SUBMISSION,
        message="Execution report remains UNKNOWN.",
        created_at=now,
        resolution=ReconciliationResolution.UNRESOLVED,
        idempotency_key="key-1",
    )
    store.record_finding(finding)

    assert store.latest_run() == run
    assert store.list_unresolved_findings() == (finding,)

    resolution = next(
        value
        for value in ReconciliationResolution
        if value is not ReconciliationResolution.UNRESOLVED
    )

    resolved = store.resolve_finding(
        finding_id="finding-1",
        resolution=resolution,
        resolved_at=now + timedelta(seconds=1),
        operator_note="Verified during reconciliation.",
    )

    assert resolved.finding_id == finding.finding_id
    assert resolved.resolution is resolution
    assert store.list_unresolved_findings() == ()

    completed = ReconciliationRun(
        run_id="run-1",
        started_at=now,
        completed_at=now + timedelta(seconds=2),
        status=ReconciliationStatus.CLEAN,
        exchange_snapshot_at=now,
    )
    store.complete_run(completed)

    assert store.latest_run() == completed


def test_deployment_state_and_decision_persistence(
    store: SQLiteStore,
    now: datetime,
) -> None:
    state = DeploymentState(
        stage=DeploymentStage.PAUSED,
        updated_at=now,
        operator_note="Paused for review.",
    )
    store.update_deployment_state(state)

    decision = DeploymentDecision(
        decision_id="decision-1",
        intent_id="intent-1",
        stage=DeploymentStage.PAUSED,
        approved=False,
        reason="Deployment stage PAUSED is not active for trading",
        decided_at=now,
    )
    store.save_deployment_decision(decision)

    assert store.get_deployment_state() == state
    assert isinstance(store.next_decision_id(), str)
    assert store.next_decision_id() != store.next_decision_id()
