from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionSide,
    ExecutionStatus,
    OrderSubmissionRequest,
)
from src.execution.paper_gateway import PaperExecutionGateway


NOW = datetime(2026, 11, 23, 16, 0, tzinfo=timezone.utc)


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


@pytest.mark.parametrize(
    "operation",
    [
        lambda gateway: gateway.fetch_order_status("paper-missing"),
        lambda gateway: gateway.cancel_order("paper-missing"),
    ],
)
def test_unknown_paper_order_is_rejected(operation) -> None:
    gateway = PaperExecutionGateway(clock=lambda: NOW)

    with pytest.raises(ValueError, match="unknown paper exchange order id"):
        operation(gateway)
