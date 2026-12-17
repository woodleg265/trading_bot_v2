from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.paper_trading.orchestration_service import (
    PaperExecutionOutcome,
    PaperTradingOrchestrationService,
)


@dataclass(frozen=True)
class Request:
    intent_id: str


@dataclass(frozen=True)
class OrderEntry:
    exchange_order_id: str


@dataclass(frozen=True)
class FillEntry:
    fill_id: str


@dataclass(frozen=True)
class LedgerFill:
    fill_id: str


class FakeExecution:
    def __init__(self, events: list[str], outcome: PaperExecutionOutcome) -> None:
        self._events = events
        self._outcome = outcome

    def execute(self, request: object) -> PaperExecutionOutcome:
        self._events.append("execute")
        return self._outcome


class FakeStore:
    def __init__(
        self,
        events: list[str],
        *,
        fail_order: bool = False,
        fail_fill: bool = False,
    ) -> None:
        self._events = events
        self._fail_order = fail_order
        self._fail_fill = fail_fill
        self.orders: list[object] = []
        self.fills: list[object] = []

    def persist_paper_order(self, entry: object) -> None:
        self._events.append("persist_order")
        if self._fail_order:
            raise RuntimeError("order journal unavailable")
        self.orders.append(entry)

    def persist_paper_fill(self, entry: object) -> None:
        self._events.append("persist_fill")
        if self._fail_fill:
            raise RuntimeError("fill journal unavailable")
        self.fills.append(entry)


class FakeLedger:
    def __init__(self, events: list[str], *, fail: bool = False) -> None:
        self._events = events
        self._fail = fail
        self.applied: list[tuple[object, object]] = []

    def apply_fill(self, *, request: object, fill: object) -> None:
        self._events.append("apply_fill")
        if self._fail:
            raise RuntimeError("ledger projection failed")
        self.applied.append((request, fill))


@pytest.fixture
def paper_request() -> Request:
    return Request(intent_id="intent-1")


@pytest.fixture
def outcome(paper_request: Request) -> PaperExecutionOutcome:
    return PaperExecutionOutcome(
        order_entry=OrderEntry(exchange_order_id="paper-order-1"),
        fill_entry=FillEntry(fill_id="fill-1"),
        request=paper_request,
        fill=LedgerFill(fill_id="fill-1"),
    )


def test_submit_journals_before_mutating_ledger(
    paper_request: Request,
    outcome: PaperExecutionOutcome,
) -> None:
    events: list[str] = []
    store = FakeStore(events)
    ledger = FakeLedger(events)
    service = PaperTradingOrchestrationService(
        execution=FakeExecution(events, outcome),
        store=store,
        ledger=ledger,
    )

    result = service.submit(paper_request)

    assert result is outcome
    assert events == [
        "execute",
        "persist_order",
        "persist_fill",
        "apply_fill",
    ]
    assert store.orders == [outcome.order_entry]
    assert store.fills == [outcome.fill_entry]
    assert ledger.applied == [(paper_request, outcome.fill)]


def test_order_journal_failure_prevents_fill_and_ledger_projection(
    paper_request: Request,
    outcome: PaperExecutionOutcome,
) -> None:
    events: list[str] = []
    store = FakeStore(events, fail_order=True)
    ledger = FakeLedger(events)
    service = PaperTradingOrchestrationService(
        execution=FakeExecution(events, outcome),
        store=store,
        ledger=ledger,
    )

    with pytest.raises(RuntimeError, match="order journal unavailable"):
        service.submit(paper_request)

    assert events == ["execute", "persist_order"]
    assert store.orders == []
    assert store.fills == []
    assert ledger.applied == []


def test_fill_journal_failure_prevents_ledger_projection(
    paper_request: Request,
    outcome: PaperExecutionOutcome,
) -> None:
    events: list[str] = []
    store = FakeStore(events, fail_fill=True)
    ledger = FakeLedger(events)
    service = PaperTradingOrchestrationService(
        execution=FakeExecution(events, outcome),
        store=store,
        ledger=ledger,
    )

    with pytest.raises(RuntimeError, match="fill journal unavailable"):
        service.submit(paper_request)

    assert events == ["execute", "persist_order", "persist_fill"]
    assert store.orders == [outcome.order_entry]
    assert store.fills == []
    assert ledger.applied == []


def test_ledger_failure_preserves_durable_journal_entries(
    paper_request: Request,
    outcome: PaperExecutionOutcome,
) -> None:
    events: list[str] = []
    store = FakeStore(events)
    ledger = FakeLedger(events, fail=True)
    service = PaperTradingOrchestrationService(
        execution=FakeExecution(events, outcome),
        store=store,
        ledger=ledger,
    )

    with pytest.raises(RuntimeError, match="ledger projection failed"):
        service.submit(paper_request)

    assert events == [
        "execute",
        "persist_order",
        "persist_fill",
        "apply_fill",
    ]
    assert store.orders == [outcome.order_entry]
    assert store.fills == [outcome.fill_entry]
    assert ledger.applied == []
