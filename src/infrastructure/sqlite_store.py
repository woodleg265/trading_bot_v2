from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from src.paper_trading.journal_models import (
    PaperFillJournalEntry,
    PaperOrderJournalEntry,
)
from src.execution.models import (
    ExchangeOrderRecord,
    ExecutionReport,
    ExecutionStatus,
    IdempotencyClaim,
    IdempotencyStatus,
)
from src.live_reconciliation.models import (
    ReconciliationFinding,
    ReconciliationFindingType,
    ReconciliationResolution,
    ReconciliationRun,
    ReconciliationStatus,
)
from src.live_risk.models import (
    LiveTradingControlState,
    RiskDecision,
    RiskDecisionStatus,
)
from src.progressive_deployment.models import (
    DeploymentDecision,
    DeploymentStage,
    DeploymentState,
)


def _require_utc_timestamp(value: datetime, field_name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(value):
        raise ValueError(f"{field_name} must be UTC-aware")


class SQLiteStore:
    """
    Durable local SQLite adapter for execution, live-risk, reconciliation, and
    progressive-deployment persistence ports.

    This class is persistence-only. It does not construct gateways and cannot
    submit, cancel, or otherwise interact with exchange orders.
    """

    def __init__(self, db_path: str | Path) -> None:
        if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
            raise ValueError("db_path must be a non-empty path")

        self._db_path = str(db_path)
        self._initialize_database()

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @staticmethod
    def _timestamp(value: datetime, field_name: str) -> str:
        _require_utc_timestamp(value, field_name)
        return value.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _parse_timestamp(value: str, field_name: str) -> datetime:
        parsed = datetime.fromisoformat(value)
        _require_utc_timestamp(parsed, field_name)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _decimal(value: Decimal | None, field_name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, Decimal):
            raise TypeError(f"{field_name} must be Decimal or None")
        return str(value)

    @staticmethod
    def _parse_decimal(value: str | None) -> Decimal | None:
        return None if value is None else Decimal(value)

    def _initialize_database(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS trading_store_schema (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                );

                INSERT OR IGNORE INTO trading_store_schema (id, version)
                VALUES (1, 1);

                CREATE TABLE IF NOT EXISTS trading_store_control_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    live_trading_enabled INTEGER NOT NULL,
                    kill_switch_engaged INTEGER NOT NULL,
                    reconciliation_required INTEGER NOT NULL,
                    operationally_healthy INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trading_store_risk_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    intent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    decided_at TEXT NOT NULL,
                    order_notional TEXT
                );

                CREATE INDEX IF NOT EXISTS trading_store_risk_decisions_intent_idx
                ON trading_store_risk_decisions (intent_id, decided_at);

                CREATE TABLE IF NOT EXISTS trading_store_idempotency_claims (
                    idempotency_key TEXT PRIMARY KEY,
                    intent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trading_store_exchange_orders (
                    idempotency_key TEXT PRIMARY KEY,
                    intent_id TEXT NOT NULL,
                    exchange_order_id TEXT NOT NULL UNIQUE,
                    accepted_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS trading_store_exchange_orders_accepted_idx
                ON trading_store_exchange_orders (accepted_at, idempotency_key);

                CREATE TABLE IF NOT EXISTS trading_store_execution_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL,
                    intent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reported_at TEXT NOT NULL,
                    exchange_order_id TEXT,
                    filled_quantity TEXT,
                    average_fill_price TEXT,
                    message TEXT
                );

                CREATE INDEX IF NOT EXISTS trading_store_execution_reports_time_idx
                ON trading_store_execution_reports (reported_at, id);

                CREATE INDEX IF NOT EXISTS trading_store_execution_reports_key_idx
                ON trading_store_execution_reports (idempotency_key, reported_at);

                CREATE TABLE IF NOT EXISTS trading_store_reconciliation_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    status TEXT NOT NULL,
                    exchange_snapshot_at TEXT
                );

                CREATE INDEX IF NOT EXISTS trading_store_reconciliation_runs_started_idx
                ON trading_store_reconciliation_runs (started_at, run_id);

                CREATE TABLE IF NOT EXISTS trading_store_reconciliation_findings (
                    finding_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    finding_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    idempotency_key TEXT,
                    exchange_order_id TEXT,
                    resolved_at TEXT,
                    operator_note TEXT,
                    FOREIGN KEY (run_id)
                        REFERENCES trading_store_reconciliation_runs (run_id)
                );

                CREATE INDEX IF NOT EXISTS trading_store_findings_unresolved_idx
                ON trading_store_reconciliation_findings (resolution, created_at);

                CREATE TABLE IF NOT EXISTS trading_store_deployment_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    stage TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    operator_note TEXT
                );

                CREATE TABLE IF NOT EXISTS trading_store_deployment_decisions (
                    decision_id TEXT PRIMARY KEY,
                    intent_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    decided_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS trading_store_deployment_decisions_intent_idx
                ON trading_store_deployment_decisions (intent_id, decided_at);

		                CREATE TABLE IF NOT EXISTS paper_orders (
                    exchange_order_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    intent_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    requested_quantity TEXT NOT NULL,
                    accepted_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_fills (
                    fill_id TEXT PRIMARY KEY,
                    exchange_order_id TEXT NOT NULL,
                    intent_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    price TEXT NOT NULL,
                    fee TEXT NOT NULL,
                    filled_at TEXT NOT NULL,
                    FOREIGN KEY(exchange_order_id)
                        REFERENCES paper_orders(exchange_order_id)
                );

                CREATE INDEX IF NOT EXISTS idx_paper_fills_exchange_order_id
                ON paper_fills(exchange_order_id);

                CREATE INDEX IF NOT EXISTS idx_paper_fills_filled_at
                ON paper_fills(filled_at, fill_id);
            """)

            connection.execute(
                """
                INSERT OR IGNORE INTO trading_store_control_state (
                    id,
                    live_trading_enabled,
                    kill_switch_engaged,
                    reconciliation_required,
                    operationally_healthy
                )
                VALUES (1, 0, 1, 1, 0)
                """
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO trading_store_deployment_state (
                    id,
                    stage,
                    updated_at,
                    operator_note
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    1,
                    DeploymentStage.DISABLED.value,
                    self._timestamp(self.now(), "updated_at"),
                    "Fail-closed initial deployment state.",
                ),
            )

    # ------------------------------------------------------------------
    # LiveTradingControlStore
    # ------------------------------------------------------------------

    def get_control_state(self) -> LiveTradingControlState:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    live_trading_enabled,
                    kill_switch_engaged,
                    reconciliation_required,
                    operationally_healthy
                FROM trading_store_control_state
                WHERE id = 1
                """
            ).fetchone()

        if row is None:
            raise RuntimeError("live trading control state is missing")

        return LiveTradingControlState(
            live_trading_enabled=bool(row["live_trading_enabled"]),
            kill_switch_engaged=bool(row["kill_switch_engaged"]),
            reconciliation_required=bool(row["reconciliation_required"]),
            operationally_healthy=bool(row["operationally_healthy"]),
        )

    def save_control_state(self, state: LiveTradingControlState) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE trading_store_control_state
                SET
                    live_trading_enabled = ?,
                    kill_switch_engaged = ?,
                    reconciliation_required = ?,
                    operationally_healthy = ?
                WHERE id = 1
                """,
                (
                    int(state.live_trading_enabled),
                    int(state.kill_switch_engaged),
                    int(state.reconciliation_required),
                    int(state.operationally_healthy),
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("live trading control state update failed")

    def save_risk_decision(self, decision: RiskDecision) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO trading_store_risk_decisions (
                    intent_id,
                    status,
                    reason,
                    decided_at,
                    order_notional
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    decision.intent_id,
                    decision.status.value,
                    decision.reason,
                    self._timestamp(decision.decided_at, "decided_at"),
                    self._decimal(decision.order_notional, "order_notional"),
                ),
            )

    # ------------------------------------------------------------------
    # ExecutionStore
    # ------------------------------------------------------------------

    def create_idempotency_claim(
        self,
        claim: IdempotencyClaim,
    ) -> tuple[IdempotencyClaim, bool]:
        with self._connection() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO trading_store_idempotency_claims (
                        idempotency_key,
                        intent_id,
                        status,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        claim.idempotency_key,
                        claim.intent_id,
                        claim.status.value,
                        self._timestamp(claim.created_at, "created_at"),
                        self._timestamp(claim.updated_at, "updated_at"),
                    ),
                )
                return claim, True
            except sqlite3.IntegrityError:
                row = connection.execute(
                    """
                    SELECT
                        idempotency_key,
                        intent_id,
                        status,
                        created_at,
                        updated_at
                    FROM trading_store_idempotency_claims
                    WHERE idempotency_key = ?
                    """,
                    (claim.idempotency_key,),
                ).fetchone()

        if row is None:
            raise RuntimeError("idempotency claim conflict could not be read")

        return self._claim_from_row(row), False

    def update_idempotency_claim(self, claim: IdempotencyClaim) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE trading_store_idempotency_claims
                SET status = ?, updated_at = ?
                WHERE idempotency_key = ?
                  AND intent_id = ?
                  AND created_at = ?
                """,
                (
                    claim.status.value,
                    self._timestamp(claim.updated_at, "updated_at"),
                    claim.idempotency_key,
                    claim.intent_id,
                    self._timestamp(claim.created_at, "created_at"),
                ),
            )

            if cursor.rowcount != 1:
                raise RuntimeError(
                    "idempotency claim does not exist or immutable fields differ"
                )

    def get_exchange_order(
        self,
        idempotency_key: str,
    ) -> ExchangeOrderRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    accepted_at
                FROM trading_store_exchange_orders
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()

        return None if row is None else self._exchange_order_from_row(row)

    def save_exchange_order(self, record: ExchangeOrderRecord) -> None:
        with self._connection() as connection:
            existing = connection.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    accepted_at
                FROM trading_store_exchange_orders
                WHERE idempotency_key = ?
                """,
                (record.idempotency_key,),
            ).fetchone()

            if existing is not None:
                if self._exchange_order_from_row(existing) != record:
                    raise RuntimeError(
                        "cannot overwrite an existing idempotency-to-order mapping"
                    )
                return

            connection.execute(
                """
                INSERT INTO trading_store_exchange_orders (
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    accepted_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    record.idempotency_key,
                    record.intent_id,
                    record.exchange_order_id,
                    self._timestamp(record.accepted_at, "accepted_at"),
                ),
            )

    def save_execution_report(self, report: ExecutionReport) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO trading_store_execution_reports (
                    idempotency_key,
                    intent_id,
                    status,
                    reported_at,
                    exchange_order_id,
                    filled_quantity,
                    average_fill_price,
                    message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.idempotency_key,
                    report.intent_id,
                    report.status.value,
                    self._timestamp(report.reported_at, "reported_at"),
                    report.exchange_order_id,
                    self._decimal(report.filled_quantity, "filled_quantity"),
                    self._decimal(
                        report.average_fill_price,
                        "average_fill_price",
                    ),
                    report.message,
                ),
            )

    # ------------------------------------------------------------------
    # ExecutionHistoryProvider
    # ------------------------------------------------------------------

    def list_exchange_orders_since(
        self,
        *,
        since: datetime,
    ) -> tuple[ExchangeOrderRecord, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    accepted_at
                FROM trading_store_exchange_orders
                WHERE accepted_at >= ?
                ORDER BY accepted_at, idempotency_key
                """,
                (self._timestamp(since, "since"),),
            ).fetchall()

        return tuple(self._exchange_order_from_row(row) for row in rows)

    def list_execution_reports_since(
        self,
        *,
        since: datetime,
    ) -> tuple[ExecutionReport, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    status,
                    reported_at,
                    exchange_order_id,
                    filled_quantity,
                    average_fill_price,
                    message
                FROM trading_store_execution_reports
                WHERE reported_at >= ?
                ORDER BY reported_at, id
                """,
                (self._timestamp(since, "since"),),
            ).fetchall()

        return tuple(self._execution_report_from_row(row) for row in rows)

    # ------------------------------------------------------------------
    # ReconciliationStore
    # ------------------------------------------------------------------

    def begin_run(self, run: ReconciliationRun) -> None:
        if run.completed_at is not None:
            raise ValueError("a reconciliation run cannot begin completed")

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO trading_store_reconciliation_runs (
                    run_id,
                    started_at,
                    completed_at,
                    status,
                    exchange_snapshot_at
                )
                VALUES (?, ?, NULL, ?, ?)
                """,
                (
                    run.run_id,
                    self._timestamp(run.started_at, "started_at"),
                    run.status.value,
                    self._optional_timestamp(
                        run.exchange_snapshot_at,
                        "exchange_snapshot_at",
                    ),
                ),
            )

    def complete_run(self, run: ReconciliationRun) -> None:
        if run.completed_at is None:
            raise ValueError("a completed reconciliation run requires completed_at")

        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE trading_store_reconciliation_runs
                SET
                    completed_at = ?,
                    status = ?,
                    exchange_snapshot_at = ?
                WHERE run_id = ?
                  AND completed_at IS NULL
                """,
                (
                    self._timestamp(run.completed_at, "completed_at"),
                    run.status.value,
                    self._optional_timestamp(
                        run.exchange_snapshot_at,
                        "exchange_snapshot_at",
                    ),
                    run.run_id,
                ),
            )

            if cursor.rowcount != 1:
                raise RuntimeError("reconciliation run is missing or already completed")

    def latest_run(self) -> ReconciliationRun | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    run_id,
                    started_at,
                    completed_at,
                    status,
                    exchange_snapshot_at
                FROM trading_store_reconciliation_runs
                ORDER BY started_at DESC, run_id DESC
                LIMIT 1
                """
            ).fetchone()

        return None if row is None else self._reconciliation_run_from_row(row)

    def record_finding(self, finding: ReconciliationFinding) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO trading_store_reconciliation_findings (
                    finding_id,
                    run_id,
                    finding_type,
                    message,
                    created_at,
                    resolution,
                    idempotency_key,
                    exchange_order_id,
                    resolved_at,
                    operator_note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    finding.finding_id,
                    finding.run_id,
                    finding.finding_type.value,
                    finding.message,
                    self._timestamp(finding.created_at, "created_at"),
                    finding.resolution.value,
                    finding.idempotency_key,
                    finding.exchange_order_id,
                ),
            )

    def list_unresolved_findings(self) -> tuple[ReconciliationFinding, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    finding_id,
                    run_id,
                    finding_type,
                    message,
                    created_at,
                    resolution,
                    idempotency_key,
                    exchange_order_id
                FROM trading_store_reconciliation_findings
                WHERE resolution = ?
                ORDER BY created_at, finding_id
                """,
                (ReconciliationResolution.UNRESOLVED.value,),
            ).fetchall()

        return tuple(self._reconciliation_finding_from_row(row) for row in rows)

    def resolve_finding(
        self,
        *,
        finding_id: str,
        resolution: ReconciliationResolution,
        resolved_at: datetime,
        operator_note: str,
    ) -> ReconciliationFinding:
        if resolution is ReconciliationResolution.UNRESOLVED:
            raise ValueError("resolution cannot remain UNRESOLVED")
        if not operator_note or not operator_note.strip():
            raise ValueError("operator_note must be non-empty")

        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE trading_store_reconciliation_findings
                SET
                    resolution = ?,
                    resolved_at = ?,
                    operator_note = ?
                WHERE finding_id = ?
                  AND resolution = ?
                """,
                (
                    resolution.value,
                    self._timestamp(resolved_at, "resolved_at"),
                    operator_note,
                    finding_id,
                    ReconciliationResolution.UNRESOLVED.value,
                ),
            )

            if cursor.rowcount != 1:
                raise RuntimeError("finding is missing or already resolved")

            row = connection.execute(
                """
                SELECT
                    finding_id,
                    run_id,
                    finding_type,
                    message,
                    created_at,
                    resolution,
                    idempotency_key,
                    exchange_order_id
                FROM trading_store_reconciliation_findings
                WHERE finding_id = ?
                """,
                (finding_id,),
            ).fetchone()

        if row is None:
            raise RuntimeError("resolved finding could not be read")

        return self._reconciliation_finding_from_row(row)

    # ------------------------------------------------------------------
    # DeploymentStore
    # ------------------------------------------------------------------

    def get_deployment_state(self) -> DeploymentState:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT stage, updated_at, operator_note
                FROM trading_store_deployment_state
                WHERE id = 1
                """
            ).fetchone()

        if row is None:
            raise RuntimeError("deployment state is missing")

        return DeploymentState(
            stage=DeploymentStage(row["stage"]),
            updated_at=self._parse_timestamp(row["updated_at"], "updated_at"),
            operator_note=row["operator_note"],
        )

    def update_deployment_state(self, state: DeploymentState) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE trading_store_deployment_state
                SET
                    stage = ?,
                    updated_at = ?,
                    operator_note = ?
                WHERE id = 1
                """,
                (
                    state.stage.value,
                    self._timestamp(state.updated_at, "updated_at"),
                    state.operator_note,
                ),
            )

            if cursor.rowcount != 1:
                raise RuntimeError("deployment state update failed")

    def next_decision_id(self) -> str:
        return str(uuid4())

    def save_deployment_decision(self, decision: DeploymentDecision) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO trading_store_deployment_decisions (
                    decision_id,
                    intent_id,
                    stage,
                    approved,
                    reason,
                    decided_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_id,
                    decision.intent_id,
                    decision.stage.value,
                    int(decision.approved),
                    decision.reason,
                    self._timestamp(decision.decided_at, "decided_at"),
                ),
            )

    # ------------------------------------------------------------------
    # Row reconstruction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _optional_timestamp(
        value: datetime | None,
        field_name: str,
    ) -> str | None:
        return None if value is None else SQLiteStore._timestamp(value, field_name)

    @classmethod
    def _claim_from_row(cls, row: sqlite3.Row) -> IdempotencyClaim:
        return IdempotencyClaim(
            idempotency_key=row["idempotency_key"],
            intent_id=row["intent_id"],
            status=IdempotencyStatus(row["status"]),
            created_at=cls._parse_timestamp(row["created_at"], "created_at"),
            updated_at=cls._parse_timestamp(row["updated_at"], "updated_at"),
        )

    @classmethod
    def _exchange_order_from_row(cls, row: sqlite3.Row) -> ExchangeOrderRecord:
        return ExchangeOrderRecord(
            idempotency_key=row["idempotency_key"],
            intent_id=row["intent_id"],
            exchange_order_id=row["exchange_order_id"],
            accepted_at=cls._parse_timestamp(row["accepted_at"], "accepted_at"),
        )

    @classmethod
    def _execution_report_from_row(cls, row: sqlite3.Row) -> ExecutionReport:
        return ExecutionReport(
            idempotency_key=row["idempotency_key"],
            intent_id=row["intent_id"],
            status=ExecutionStatus(row["status"]),
            reported_at=cls._parse_timestamp(row["reported_at"], "reported_at"),
            exchange_order_id=row["exchange_order_id"],
            filled_quantity=cls._parse_decimal(row["filled_quantity"]),
            average_fill_price=cls._parse_decimal(row["average_fill_price"]),
            message=row["message"],
        )

    @classmethod
    def _reconciliation_run_from_row(cls, row: sqlite3.Row) -> ReconciliationRun:
        return ReconciliationRun(
            run_id=row["run_id"],
            started_at=cls._parse_timestamp(row["started_at"], "started_at"),
            completed_at=(
                None
                if row["completed_at"] is None
                else cls._parse_timestamp(row["completed_at"], "completed_at")
            ),
            status=ReconciliationStatus(row["status"]),
            exchange_snapshot_at=(
                None
                if row["exchange_snapshot_at"] is None
                else cls._parse_timestamp(
                    row["exchange_snapshot_at"],
                    "exchange_snapshot_at",
                )
            ),
        )

    @classmethod
    def _reconciliation_finding_from_row(
        cls,
        row: sqlite3.Row,
    ) -> ReconciliationFinding:
        return ReconciliationFinding(
            finding_id=row["finding_id"],
            run_id=row["run_id"],
            finding_type=ReconciliationFindingType(row["finding_type"]),
            message=row["message"],
            created_at=cls._parse_timestamp(row["created_at"], "created_at"),
            resolution=ReconciliationResolution(row["resolution"]),
            idempotency_key=row["idempotency_key"],
            exchange_order_id=row["exchange_order_id"],
        )


    def persist_paper_order(self, entry: PaperOrderJournalEntry) -> None:
        with self._connection() as conn:
            existing = conn.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    symbol,
                    side,
                    requested_quantity,
                    accepted_at
                FROM paper_orders
                WHERE exchange_order_id = ?
                   OR idempotency_key = ?
                """,
                (entry.exchange_order_id, entry.idempotency_key),
            ).fetchone()

            if existing is not None:
                persisted = PaperOrderJournalEntry(
                    idempotency_key=existing["idempotency_key"],
                    intent_id=existing["intent_id"],
                    exchange_order_id=existing["exchange_order_id"],
                    symbol=existing["symbol"],
                    side=existing["side"],
                    requested_quantity=Decimal(existing["requested_quantity"]),
                    accepted_at=datetime.fromisoformat(existing["accepted_at"]),
                )

                if persisted != entry:
                    raise ValueError(
                        "Paper order identity already exists with different data."
                    )

                return

            conn.execute(
                """
                INSERT INTO paper_orders (
                    exchange_order_id,
                    idempotency_key,
                    intent_id,
                    symbol,
                    side,
                    requested_quantity,
                    accepted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.exchange_order_id,
                    entry.idempotency_key,
                    entry.intent_id,
                    entry.symbol,
                    entry.side,
                    str(entry.requested_quantity),
                    entry.accepted_at.isoformat(),
                ),
            )

    def persist_paper_fill(self, entry: PaperFillJournalEntry) -> None:
        with self._connection() as conn:
            order = conn.execute(
                """
                SELECT exchange_order_id
                FROM paper_orders
                WHERE exchange_order_id = ?
                """,
                (entry.exchange_order_id,),
            ).fetchone()

            if order is None:
                raise ValueError(
                    "Cannot persist a paper fill for an unknown paper order."
                )

            existing = conn.execute(
                """
                SELECT
                    fill_id,
                    exchange_order_id,
                    intent_id,
                    symbol,
                    side,
                    quantity,
                    price,
                    fee,
                    filled_at
                FROM paper_fills
                WHERE fill_id = ?
                """,
                (entry.fill_id,),
            ).fetchone()

            if existing is not None:
                persisted = PaperFillJournalEntry(
                    fill_id=existing["fill_id"],
                    exchange_order_id=existing["exchange_order_id"],
                    intent_id=existing["intent_id"],
                    symbol=existing["symbol"],
                    side=existing["side"],
                    quantity=Decimal(existing["quantity"]),
                    price=Decimal(existing["price"]),
                    fee=Decimal(existing["fee"]),
                    filled_at=datetime.fromisoformat(existing["filled_at"]),
                )

                if persisted != entry:
                    raise ValueError(
                        "Paper fill identity already exists with different data."
                    )

                return

            conn.execute(
                """
                INSERT INTO paper_fills (
                    fill_id,
                    exchange_order_id,
                    intent_id,
                    symbol,
                    side,
                    quantity,
                    price,
                    fee,
                    filled_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.fill_id,
                    entry.exchange_order_id,
                    entry.intent_id,
                    entry.symbol,
                    entry.side,
                    str(entry.quantity),
                    str(entry.price),
                    str(entry.fee),
                    entry.filled_at.isoformat(),
                ),
            )

    def retrieve_paper_orders(self) -> tuple[PaperOrderJournalEntry, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    idempotency_key,
                    intent_id,
                    exchange_order_id,
                    symbol,
                    side,
                    requested_quantity,
                    accepted_at
                FROM paper_orders
                ORDER BY accepted_at ASC, exchange_order_id ASC
                """
            ).fetchall()

        return tuple(
            PaperOrderJournalEntry(
                idempotency_key=row["idempotency_key"],
                intent_id=row["intent_id"],
                exchange_order_id=row["exchange_order_id"],
                symbol=row["symbol"],
                side=row["side"],
                requested_quantity=Decimal(row["requested_quantity"]),
                accepted_at=datetime.fromisoformat(row["accepted_at"]),
            )
            for row in rows
        )

    def retrieve_paper_fills(self) -> tuple[PaperFillJournalEntry, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    fill_id,
                    exchange_order_id,
                    intent_id,
                    symbol,
                    side,
                    quantity,
                    price,
                    fee,
                    filled_at
                FROM paper_fills
                ORDER BY filled_at ASC, fill_id ASC
                """
            ).fetchall()

        return tuple(
            PaperFillJournalEntry(
                fill_id=row["fill_id"],
                exchange_order_id=row["exchange_order_id"],
                intent_id=row["intent_id"],
                symbol=row["symbol"],
                side=row["side"],
                quantity=Decimal(row["quantity"]),
                price=Decimal(row["price"]),
                fee=Decimal(row["fee"]),
                filled_at=datetime.fromisoformat(row["filled_at"]),
            )
            for row in rows
        )
