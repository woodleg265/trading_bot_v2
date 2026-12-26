from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import ExecutionSide, OrderSubmissionRequest
from src.execution.paper_gateway import PaperExecutionGateway
from src.infrastructure.sqlite_store import SQLiteStore
from src.paper_trading.composition import (
    PaperFillInstruction,
    create_paper_trading_service,
)
from src.paper_trading.portfolio_ledger import PaperPortfolioLedger
from src.paper_trading.replay_service import PaperPortfolioReplayService


NOW = datetime(2026, 12, 26, 20, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class FixedFillPolicy:
    fill_id: str = "fill-001"
    quantity: Decimal = Decimal("2")
    price: Decimal = Decimal("100")
    fee: Decimal = Decimal("1")
    filled_at: datetime = NOW

    def create_fill(self, *, request, order) -> PaperFillInstruction:
        return PaperFillInstruction(
            fill_id=self.fill_id,
            quantity=self.quantity,
            price=self.price,
            fee=self.fee,
            filled_at=self.filled_at,
        )


def _request() -> OrderSubmissionRequest:
    return OrderSubmissionRequest(
        idempotency_key="paper-key-001",
        intent_id="paper-intent-001",
        symbol="BTC/USD",
        side=ExecutionSide.BUY,
        quantity=Decimal("2"),
    )


def _gateway() -> PaperExecutionGateway:
    return PaperExecutionGateway(clock=lambda: NOW)


def test_runtime_persists_and_projects_a_concrete_paper_fill(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "paper.db")
    service = create_paper_trading_service(
        gateway=_gateway(),
        fill_policy=FixedFillPolicy(),
        store=store,
        starting_cash=Decimal("1000"),
    )

    outcome = service.submit(_request())

    assert outcome.order_entry.exchange_order_id == "paper-paper-key-001"
    assert outcome.fill_entry.fill_id == "fill-001"

    assert len(store.retrieve_paper_orders()) == 1
    assert len(store.retrieve_paper_fills()) == 1

    replayed = PaperPortfolioReplayService(
        store=store,
        starting_cash=Decimal("1000"),
    ).rebuild_snapshot()

    assert replayed.cash == Decimal("799")
    assert replayed.realized_pnl == Decimal("0")
    assert len(replayed.positions) == 1
    assert replayed.positions[0].symbol == "BTC/USD"
    assert replayed.positions[0].quantity == Decimal("2")
    assert replayed.positions[0].average_cost == Decimal("100.5")


def test_duplicate_submission_is_idempotent_in_gateway_journal_and_ledger(
    tmp_path,
) -> None:
    store = SQLiteStore(tmp_path / "paper.db")
    service = create_paper_trading_service(
        gateway=_gateway(),
        fill_policy=FixedFillPolicy(),
        store=store,
        starting_cash=Decimal("1000"),
    )
    request = _request()

    first = service.submit(request)
    second = service.submit(request)

    assert second == first
    assert len(store.retrieve_paper_orders()) == 1
    assert len(store.retrieve_paper_fills()) == 1

    replayed = PaperPortfolioReplayService(
        store=store,
        starting_cash=Decimal("1000"),
    ).rebuild_snapshot()

    assert replayed.cash == Decimal("799")
    assert replayed.positions[0].quantity == Decimal("2")


class FailingLedger(PaperPortfolioLedger):
    def apply_fill(self, *, request, fill):
        raise RuntimeError("projection unavailable")


def test_durable_journal_survives_projection_failure(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "paper.db")
    service = create_paper_trading_service(
        gateway=_gateway(),
        fill_policy=FixedFillPolicy(),
        store=store,
        starting_cash=Decimal("1000"),
    )

    service._ledger = FailingLedger(starting_cash=Decimal("1000"))

    with pytest.raises(RuntimeError, match="projection unavailable"):
        service.submit(_request())

    assert len(store.retrieve_paper_orders()) == 1
    assert len(store.retrieve_paper_fills()) == 1

    replayed = PaperPortfolioReplayService(
        store=store,
        starting_cash=Decimal("1000"),
    ).rebuild_snapshot()

    assert replayed.cash == Decimal("799")
    assert replayed.positions[0].quantity == Decimal("2")
