from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class PaperExecutionOutcome:
    """
    The result supplied by the paper-execution adapter.

    `order_entry` and `fill_entry` must be durable journal entries accepted by
    SQLiteStore.persist_paper_order() and SQLiteStore.persist_paper_fill().

    `request` and `fill` must be the exact objects accepted by
    PaperPortfolioLedger.apply_fill(request=..., fill=...).
    """

    order_entry: object
    fill_entry: object
    request: object
    fill: object


class PaperExecutionPort(Protocol):
    """
    Adapter boundary around the existing paper execution gateway.

    The adapter is responsible for translating the gateway's native accepted
    order/fill records into journal entries and ledger-domain objects.
    """

    def execute(self, request: object) -> PaperExecutionOutcome:
        ...


class PaperJournalPort(Protocol):
    def persist_paper_order(self, entry: object) -> None:
        ...

    def persist_paper_fill(self, entry: object) -> None:
        ...


class PaperLedgerPort(Protocol):
    def apply_fill(self, *, request: object, fill: object) -> None:
        ...


class PaperTradingOrchestrationService:
    """
    Coordinates paper execution, durable journaling, and ledger projection.

    Write ordering is intentionally strict:

      1. execution adapter creates an outcome;
      2. persist order;
      3. persist fill;
      4. mutate the in-memory ledger.

    The SQLite journal is authoritative. If the process fails after a journal
    write but before projection, replay reconstructs the correct ledger state.
    Journal records are never deleted as compensation.
    """

    def __init__(
        self,
        *,
        execution: PaperExecutionPort,
        store: PaperJournalPort,
        ledger: PaperLedgerPort,
    ) -> None:
        self._execution = execution
        self._store = store
        self._ledger = ledger

    def submit(self, request: object) -> PaperExecutionOutcome:
        """
        Execute one paper request and project its durably journaled fill.

        Exceptions deliberately propagate unchanged. In particular:
        - order-persistence failure prevents fill persistence and projection;
        - fill-persistence failure prevents projection;
        - ledger failure leaves the journal intact for deterministic replay.
        """
        outcome = self._execution.execute(request)

        self._store.persist_paper_order(outcome.order_entry)
        self._store.persist_paper_fill(outcome.fill_entry)
        self._ledger.apply_fill(
            request=outcome.request,
            fill=outcome.fill,
        )

        return outcome
