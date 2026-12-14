from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import ExecutionSide, OrderSubmissionRequest
from src.execution.paper_gateway import PaperFillRecord
from src.paper_trading.portfolio_ledger import (
    PaperPortfolioLedger,
    PaperPortfolioLedgerError,
)


NOW = datetime(2026, 11, 23, 16, 0, tzinfo=timezone.utc)


def _request(
    *,
    idempotency_key: str = "key-001",
    intent_id: str = "intent-001",
    symbol: str = "BTC/USD",
    side: ExecutionSide = ExecutionSide.BUY,
    quantity: Decimal = Decimal("1"),
) -> OrderSubmissionRequest:
    return OrderSubmissionRequest(
        idempotency_key=idempotency_key,
        intent_id=intent_id,
        symbol=symbol,
        side=side,
        quantity=quantity,
    )


def _fill(
    request: OrderSubmissionRequest,
    *,
    fill_id: str = "fill-001",
    quantity: Decimal = Decimal("1"),
    price: Decimal = Decimal("100"),
    fee: Decimal = Decimal("1"),
) -> PaperFillRecord:
    return PaperFillRecord(
        fill_id=fill_id,
        intent_id=request.intent_id,
        exchange_order_id=f"paper-{request.idempotency_key}",
        quantity=quantity,
        price=price,
        fee=fee,
        filled_at=NOW,
    )


def test_new_ledger_starts_with_explicit_cash_and_no_positions() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))

    snapshot = ledger.snapshot()

    assert snapshot.cash == Decimal("1000")
    assert snapshot.positions == ()
    assert snapshot.realized_pnl == Decimal("0")


def test_buy_fill_reduces_cash_and_includes_fee_in_average_cost() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request(quantity=Decimal("2"))
    fill = _fill(request, quantity=Decimal("2"), price=Decimal("100"), fee=Decimal("4"))

    snapshot = ledger.apply_fill(request=request, fill=fill)

    assert snapshot.cash == Decimal("796")
    assert snapshot.realized_pnl == Decimal("0")
    assert snapshot.positions[0].symbol == "BTC/USD"
    assert snapshot.positions[0].quantity == Decimal("2")
    assert snapshot.positions[0].average_cost == Decimal("102")


def test_multiple_buys_calculate_weighted_average_cost() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))

    first_request = _request(idempotency_key="key-001", quantity=Decimal("1"))
    second_request = _request(idempotency_key="key-002", quantity=Decimal("3"))

    ledger.apply_fill(
        request=first_request,
        fill=_fill(
            first_request,
            fill_id="fill-001",
            quantity=Decimal("1"),
            price=Decimal("100"),
            fee=Decimal("1"),
        ),
    )
    snapshot = ledger.apply_fill(
        request=second_request,
        fill=_fill(
            second_request,
            fill_id="fill-002",
            quantity=Decimal("3"),
            price=Decimal("110"),
            fee=Decimal("3"),
        ),
    )

    assert snapshot.cash == Decimal("566")
    assert snapshot.positions[0].quantity == Decimal("4")
    assert snapshot.positions[0].average_cost == Decimal("108.5")


def test_partial_sale_preserves_average_cost_and_calculates_realized_pnl() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))

    buy_request = _request(idempotency_key="buy-001", quantity=Decimal("4"))
    ledger.apply_fill(
        request=buy_request,
        fill=_fill(
            buy_request,
            fill_id="fill-buy-001",
            quantity=Decimal("4"),
            price=Decimal("100"),
            fee=Decimal("4"),
        ),
    )

    sell_request = _request(
        idempotency_key="sell-001",
        side=ExecutionSide.SELL,
        quantity=Decimal("1.5"),
    )
    snapshot = ledger.apply_fill(
        request=sell_request,
        fill=_fill(
            sell_request,
            fill_id="fill-sell-001",
            quantity=Decimal("1.5"),
            price=Decimal("120"),
            fee=Decimal("3"),
        ),
    )

    assert snapshot.cash == Decimal("773")
    assert snapshot.realized_pnl == Decimal("25.5")
    assert snapshot.positions[0].quantity == Decimal("2.5")
    assert snapshot.positions[0].average_cost == Decimal("101")


def test_final_sale_removes_position_and_preserves_realized_pnl() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))

    buy_request = _request(idempotency_key="buy-001")
    ledger.apply_fill(
        request=buy_request,
        fill=_fill(buy_request, fill_id="fill-buy-001"),
    )

    sell_request = _request(
        idempotency_key="sell-001",
        side=ExecutionSide.SELL,
    )
    snapshot = ledger.apply_fill(
        request=sell_request,
        fill=_fill(
            sell_request,
            fill_id="fill-sell-001",
            price=Decimal("120"),
            fee=Decimal("2"),
        ),
    )

    assert snapshot.cash == Decimal("1017")
    assert snapshot.positions == ()
    assert snapshot.realized_pnl == Decimal("17")


def test_buy_requiring_more_cash_than_available_is_rejected() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("100"))
    request = _request()
    fill = _fill(request, price=Decimal("100"), fee=Decimal("1"))

    with pytest.raises(PaperPortfolioLedgerError, match="more cash"):
        ledger.apply_fill(request=request, fill=fill)


def test_sell_quantity_above_available_position_is_rejected() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request(idempotency_key="sell-001", side=ExecutionSide.SELL)
    fill = _fill(request)

    with pytest.raises(PaperPortfolioLedgerError, match="available long position"):
        ledger.apply_fill(request=request, fill=fill)


def test_identical_fill_reapplication_is_idempotent() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request()
    fill = _fill(request)

    first = ledger.apply_fill(request=request, fill=fill)
    second = ledger.apply_fill(request=request, fill=fill)

    assert second == first
    assert second.cash == Decimal("899")
    assert second.positions[0].quantity == Decimal("1")


def test_conflicting_fill_id_reuse_is_rejected() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request()
    ledger.apply_fill(request=request, fill=_fill(request))

    conflicting = _fill(
        request,
        quantity=Decimal("1"),
        price=Decimal("101"),
    )

    with pytest.raises(PaperPortfolioLedgerError, match="fill id"):
        ledger.apply_fill(request=request, fill=conflicting)


def test_mismatched_fill_intent_is_rejected() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request()

    mismatched_fill = PaperFillRecord(
        fill_id="fill-001",
        intent_id="another-intent",
        exchange_order_id=f"paper-{request.idempotency_key}",
        quantity=Decimal("1"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )

    with pytest.raises(PaperPortfolioLedgerError, match="intent_id"):
        ledger.apply_fill(request=request, fill=mismatched_fill)


def test_mismatched_fill_exchange_order_identity_is_rejected() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))
    request = _request()

    mismatched_fill = PaperFillRecord(
        fill_id="fill-001",
        intent_id=request.intent_id,
        exchange_order_id="paper-another-key",
        quantity=Decimal("1"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )

    with pytest.raises(PaperPortfolioLedgerError, match="exchange_order_id"):
        ledger.apply_fill(request=request, fill=mismatched_fill)


def test_positions_are_sorted_by_symbol() -> None:
    ledger = PaperPortfolioLedger(starting_cash=Decimal("1000"))

    eth_request = _request(
        idempotency_key="eth-buy",
        symbol="ETH/USD",
    )
    btc_request = _request(
        idempotency_key="btc-buy",
        symbol="BTC/USD",
    )

    ledger.apply_fill(
        request=eth_request,
        fill=_fill(eth_request, fill_id="eth-fill", price=Decimal("10")),
    )
    snapshot = ledger.apply_fill(
        request=btc_request,
        fill=_fill(btc_request, fill_id="btc-fill", price=Decimal("100")),
    )

    assert [position.symbol for position in snapshot.positions] == [
        "BTC/USD",
        "ETH/USD",
    ]
