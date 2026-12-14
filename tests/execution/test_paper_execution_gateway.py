from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionSide,
    ExecutionStatus,
    OrderSubmissionRequest,
)
from src.execution.paper_gateway import PaperExecutionGateway, PaperFillError


NOW = datetime(2026, 11, 23, 16, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 11, 23, 16, 1, tzinfo=timezone.utc)


def _request(
    *,
    idempotency_key: str = "key-001",
    intent_id: str = "intent-001",
    symbol: str = "BTC/USD",
    side: ExecutionSide = ExecutionSide.BUY,
    quantity: Decimal = Decimal("0.25"),
) -> OrderSubmissionRequest:
    return OrderSubmissionRequest(
        idempotency_key=idempotency_key,
        intent_id=intent_id,
        symbol=symbol,
        side=side,
        quantity=quantity,
    )


def _submitted_order(
    gateway: PaperExecutionGateway,
    *,
    quantity: Decimal = Decimal("0.25"),
):
    return gateway.submit_order(_request(quantity=quantity))


def test_submit_returns_deterministic_local_acknowledgement() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)

    record = gateway.submit_order(_request())

    assert record.idempotency_key == "key-001"
    assert record.intent_id == "intent-001"
    assert record.exchange_order_id == "paper-key-001"
    assert record.accepted_at == NOW


def test_duplicate_submission_returns_the_original_acknowledgement() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    request = _request()

    first = gateway.submit_order(request)
    second = gateway.submit_order(request)

    assert second == first


def test_same_idempotency_key_cannot_describe_another_order() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    gateway.submit_order(_request())

    with pytest.raises(ValueError, match="idempotency key"):
        gateway.submit_order(
            _request(
                intent_id="intent-002",
                quantity=Decimal("0.50"),
            )
        )


def test_new_paper_order_is_accepted_without_a_fill() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    record = gateway.submit_order(_request())

    report = gateway.fetch_order_status(record.exchange_order_id)

    assert report.status is ExecutionStatus.ACCEPTED
    assert report.idempotency_key == record.idempotency_key
    assert report.intent_id == record.intent_id
    assert report.exchange_order_id == record.exchange_order_id
    assert report.filled_quantity is None
    assert report.average_fill_price is None
    assert report.reported_at == NOW


def test_records_a_deterministic_fill_and_preserves_intent_identity() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway)

    fill = gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("0.25"),
        price=Decimal("60000"),
        fee=Decimal("3"),
        filled_at=LATER,
    )

    assert fill.fill_id == "fill-001"
    assert fill.intent_id == order.intent_id
    assert fill.exchange_order_id == order.exchange_order_id
    assert fill.quantity == Decimal("0.25")
    assert fill.price == Decimal("60000")
    assert fill.fee == Decimal("3")
    assert fill.filled_at == LATER


def test_partial_fills_update_status_and_weighted_average_price() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway, quantity=Decimal("10"))

    gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("3"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )
    partially_filled = gateway.fetch_order_status(order.exchange_order_id)

    gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-002",
        quantity=Decimal("7"),
        price=Decimal("110"),
        fee=Decimal("0"),
        filled_at=LATER,
    )
    filled = gateway.fetch_order_status(order.exchange_order_id)

    assert partially_filled.status is ExecutionStatus.PARTIALLY_FILLED
    assert partially_filled.filled_quantity == Decimal("3")
    assert partially_filled.average_fill_price == Decimal("100")

    assert filled.status is ExecutionStatus.FILLED
    assert filled.filled_quantity == Decimal("10")
    assert filled.average_fill_price == Decimal("107")


def test_get_fills_for_order_preserves_insertion_order() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway, quantity=Decimal("2"))

    first = gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("1"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )
    second = gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-002",
        quantity=Decimal("1"),
        price=Decimal("101"),
        fee=Decimal("0"),
        filled_at=LATER,
    )

    assert gateway.get_fills_for_order(order.exchange_order_id) == (first, second)


def test_duplicate_identical_fill_is_idempotent() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway)

    first = gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("0.25"),
        price=Decimal("60000"),
        fee=Decimal("3"),
        filled_at=LATER,
    )
    second = gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("0.25"),
        price=Decimal("60000"),
        fee=Decimal("3"),
        filled_at=LATER,
    )

    assert second == first
    assert gateway.get_fills_for_order(order.exchange_order_id) == (first,)


def test_conflicting_fill_id_reuse_is_rejected() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway)

    gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("0.25"),
        price=Decimal("60000"),
        fee=Decimal("3"),
        filled_at=NOW,
    )

    with pytest.raises(PaperFillError, match="fill id"):
        gateway.record_fill(
            exchange_order_id=order.exchange_order_id,
            fill_id="fill-001",
            quantity=Decimal("0.25"),
            price=Decimal("60001"),
            fee=Decimal("3"),
            filled_at=NOW,
        )


def test_overfill_is_rejected() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway, quantity=Decimal("10"))

    gateway.record_fill(
        exchange_order_id=order.exchange_order_id,
        fill_id="fill-001",
        quantity=Decimal("7"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )

    with pytest.raises(PaperFillError, match="exceeds"):
        gateway.record_fill(
            exchange_order_id=order.exchange_order_id,
            fill_id="fill-002",
            quantity=Decimal("4"),
            price=Decimal("100"),
            fee=Decimal("0"),
            filled_at=LATER,
        )


def test_unknown_paper_order_fill_is_rejected() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)

    with pytest.raises(ValueError, match="unknown paper exchange order id"):
        gateway.record_fill(
            exchange_order_id="paper-missing",
            fill_id="fill-001",
            quantity=Decimal("1"),
            price=Decimal("100"),
            fee=Decimal("0"),
            filled_at=NOW,
        )


@pytest.mark.parametrize(
    ("quantity", "price", "fee"),
    [
        (Decimal("0"), Decimal("100"), Decimal("0")),
        (Decimal("-1"), Decimal("100"), Decimal("0")),
        (Decimal("1"), Decimal("0"), Decimal("0")),
        (Decimal("1"), Decimal("-100"), Decimal("0")),
        (Decimal("1"), Decimal("100"), Decimal("-0.01")),
    ],
)
def test_invalid_paper_fill_amounts_are_rejected(
    quantity: Decimal,
    price: Decimal,
    fee: Decimal,
) -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway)

    with pytest.raises(PaperFillError):
        gateway.record_fill(
            exchange_order_id=order.exchange_order_id,
            fill_id="fill-001",
            quantity=quantity,
            price=price,
            fee=fee,
            filled_at=NOW,
        )


def test_cancel_transitions_an_accepted_paper_order_to_cancelled() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    record = gateway.submit_order(_request())

    cancellation = gateway.cancel_order(record.exchange_order_id)
    fetched = gateway.fetch_order_status(record.exchange_order_id)

    assert cancellation.status is ExecutionStatus.CANCELLED
    assert cancellation.exchange_order_id == record.exchange_order_id
    assert fetched.status is ExecutionStatus.CANCELLED


def test_cancelling_an_order_twice_is_idempotent() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    record = gateway.submit_order(_request())

    first = gateway.cancel_order(record.exchange_order_id)
    second = gateway.cancel_order(record.exchange_order_id)

    assert first.status is ExecutionStatus.CANCELLED
    assert second.status is ExecutionStatus.CANCELLED
    assert second.exchange_order_id == first.exchange_order_id


def test_cancelled_paper_order_cannot_receive_a_fill() -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)
    order = _submitted_order(gateway)
    gateway.cancel_order(order.exchange_order_id)

    with pytest.raises(PaperFillError, match="cancelled"):
        gateway.record_fill(
            exchange_order_id=order.exchange_order_id,
            fill_id="fill-001",
            quantity=Decimal("0.25"),
            price=Decimal("60000"),
            fee=Decimal("0"),
            filled_at=NOW,
        )


@pytest.mark.parametrize(
    "operation",
    [
        lambda gateway: gateway.fetch_order_status("paper-missing"),
        lambda gateway: gateway.cancel_order("paper-missing"),
        lambda gateway: gateway.get_fills_for_order("paper-missing"),
    ],
)
def test_unknown_paper_order_is_rejected(operation) -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)

    with pytest.raises(ValueError, match="unknown paper exchange order id"):
        operation(gateway)
