from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.infrastructure.sqlite_store import SQLiteStore
from src.live_reconciliation.models import ReconciliationStatus
from src.progressive_deployment.models import DeploymentStage


@dataclass(frozen=True, slots=True)
class PreflightReadinessReport:
    """
    Durable-state readiness report produced without external connectivity.

    This report does not establish operational readiness for live trading:
    no account, market-data, exchange-order, gateway, reconciliation, or
    execution provider is constructed or queried.
    """

    generated_at: datetime
    live_trading_enabled: bool
    kill_switch_engaged: bool
    reconciliation_required: bool
    operationally_healthy: bool
    deployment_stage: DeploymentStage
    deployment_updated_at: datetime
    latest_reconciliation_status: ReconciliationStatus | None
    latest_reconciliation_completed_at: datetime | None
    unresolved_finding_count: int
    network_execution_capable: bool
    durably_safe_for_service_construction: bool


class PreflightApplication:
    """
    Offline-only composition root for inspecting durable safety state.

    Its only concrete dependency is SQLiteStore. It cannot construct an
    exchange client, authenticate externally, retrieve market/account data,
    reconcile against an exchange, or submit/cancel orders.
    """

    def __init__(self, *, db_path: str | Path) -> None:
        self._store = SQLiteStore(db_path)

    def get_readiness_report(self) -> PreflightReadinessReport:
        generated_at = self._store.now()
        control_state = self._store.get_control_state()
        deployment_state = self._store.get_deployment_state()
        latest_run = self._store.latest_run()
        unresolved_findings = self._store.list_unresolved_findings()

        durably_safe = (
            not control_state.live_trading_enabled
            and control_state.kill_switch_engaged
            and control_state.reconciliation_required
            and not control_state.operationally_healthy
            and deployment_state.stage is DeploymentStage.DISABLED
            and not unresolved_findings
        )

        return PreflightReadinessReport(
            generated_at=generated_at,
            live_trading_enabled=control_state.live_trading_enabled,
            kill_switch_engaged=control_state.kill_switch_engaged,
            reconciliation_required=control_state.reconciliation_required,
            operationally_healthy=control_state.operationally_healthy,
            deployment_stage=deployment_state.stage,
            deployment_updated_at=deployment_state.updated_at,
            latest_reconciliation_status=(
                latest_run.status if latest_run is not None else None
            ),
            latest_reconciliation_completed_at=(
                latest_run.completed_at if latest_run is not None else None
            ),
            unresolved_finding_count=len(unresolved_findings),
            network_execution_capable=False,
            durably_safe_for_service_construction=durably_safe,
        )
