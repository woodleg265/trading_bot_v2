from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable

from src.execution.models import (
    ExchangeOrderRecord,
    ExecutionReport,
    ExecutionStatus,
    OrderSubmissionRequest,
)


class PaperFillError(ValueError):
    """Raised when a deterministic paper fill is invalid."""


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PaperFillError(f"{field_name} must be a non-empty string")


def _require_utc_timestamp(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise PaperFillError(f"{field_name} must be timezone-aware")
    if value.utcoffset() != timezone.utc.utcoffset(value):
        raise PaperFillError(f"{field_name} must use UTC")


def _require_positive_decimal(value: Decimal, field_name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= Decimal("0"):
        raise PaperFillError(f"{field_name} must be a finite Decimal greater than zero")


def _require_non_negative_decimal(value: Decimal, field_name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value < Decimal("0"):
        raise PaperFillError(
            f"{field_name} must be a finite Decimal greater than or equal to zero"
        )


@dataclass(frozen=True, slots=True)
class PaperFillRecord:
    """A deterministic fill recorded only in the local paper gateway."""

    fill_id: str
    intent_id: str
    exchange_order_id: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    filled_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty(self.fill_id, "fill_id")
        _require_non_empty(self.intent_id, "intent_id")
        _require_non_empty(self.exchange_order_id, "exchange_order_id")
        _require_positive_decimal(self.quantity, "quantity")
        _require_positive_decimal(self.price, "price")
        _require_non_negative_decimal(self.fee, "fee")
        _require_utc_timestamp(self.filled_at, "filled_at")


@dataclass(frozen=True, slots=True)
class _PaperOrder:
    request: OrderSubmissionRequest
    record: ExchangeOrderRecord
    status: ExecutionStatus


class PaperExecutionGateway:
    """Deterministic, in-memory implementation of the ExecutionGateway port.

    This adapter performs no network activity. Orders and fills exist only for
    the lifetime of this gateway instance. Fill prices and timestamps are
    supplied explicitly by the caller, so no market-data or system-clock
    dependency is introduced for fill simulation.
    """

    def __init__(self, *, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._orders_by_idempotency_key: dict[str, _PaperOrder] = {}
        self._orders_by_exchange_order_id: dict[str, _PaperOrder] = {}
        self._fills_by_order_id: dict[str, list[PaperFillRecord]] = {}
        self._fills_by_id: dict[str, PaperFillRecord] = {}

    def submit_order(
        self,
        request: OrderSubmissionRequest,
    ) -> ExchangeOrderRecord:
        existing = self._orders_by_idempotency_key.get(request.idempotency_key)
        if existing is not None:
            if existing.request != request:
                raise ValueError(
                    "idempotency key is already associated with another paper order"
                )
            return existing.record

        record = ExchangeOrderRecord(
            idempotency_key=request.idempotency_key,
            intent_id=request.intent_id,
            exchange_order_id=f"paper-{request.idempotency_key}",
            accepted_at=self._clock(),
        )
        order = _PaperOrder(
            request=request,
            record=record,
            status=ExecutionStatus.ACCEPTED,
        )
        self._orders_by_idempotency_key[request.idempotency_key] = order
        self._orders_by_exchange_order_id[record.exchange_order_id] = order
        self._fills_by_order_id[record.exchange_order_id] = []
        return record

    def record_fill(
        self,
        *,
        exchange_order_id: str,
        fill_id: str,
        quantity: Decimal,
        price: Decimal,
        fee: Decimal,
        filled_at: datetime,
    ) -> PaperFillRecord:
        _require_non_empty(exchange_order_id, "exchange_order_id")
        _require_non_empty(fill_id, "fill_id")
        _require_positive_decimal(quantity, "quantity")
        _require_positive_decimal(price, "price")
        _require_non_negative_decimal(fee, "fee")
        _require_utc_timestamp(filled_at, "filled_at")

        order = self._get_order(exchange_order_id)
        existing = self._fills_by_id.get(fill_id)
        if existing is not None:
            proposed = PaperFillRecord(
                fill_id=fill_id,
                intent_id=order.record.intent_id,
                exchange_order_id=exchange_order_id,
                quantity=quantity,
                price=price,
                fee=fee,
                filled_at=filled_at,
            )
            if existing != proposed:
                raise PaperFillError(
                    "fill id is already associated with another paper fill"
                )
            return existing

        if order.status is ExecutionStatus.CANCELLED:
            raise PaperFillError("cannot record a fill for a cancelled paper order")
        if order.status is ExecutionStatus.FILLED:
            raise PaperFillError("cannot record a fill for a filled paper order")

        existing_fills = self._fills_by_order_id[exchange_order_id]
        filled_quantity = sum(
            (fill.quantity for fill in existing_fills),
            start=Decimal("0"),
        )
        if filled_quantity + quantity > order.request.quantity:
            raise PaperFillError("paper fill quantity exceeds submitted order quantity")

        fill = PaperFillRecord(
            fill_id=fill_id,
            intent_id=order.record.intent_id,
            exchange_order_id=exchange_order_id,
            quantity=quantity,
            price=price,
            fee=fee,
            filled_at=filled_at,
        )
        existing_fills.append(fill)
        self._fills_by_id[fill.fill_id] = fill

        updated_filled_quantity = filled_quantity + quantity
        updated_status = (
            ExecutionStatus.FILLED
            if updated_filled_quantity == order.request.quantity
            else ExecutionStatus.PARTIALLY_FILLED
        )
        self._replace_order(order, status=updated_status)
        return fill

    def get_fills_for_order(
        self,
        exchange_order_id: str,
    ) -> tuple[PaperFillRecord, ...]:
        self._get_order(exchange_order_id)
        return tuple(self._fills_by_order_id[exchange_order_id])

    def cancel_order(self, exchange_order_id: str) -> ExecutionReport:
        order = self._get_order(exchange_order_id)

        if order.status is ExecutionStatus.FILLED:
            raise ValueError("cannot cancel a filled paper order")

        if order.status is not ExecutionStatus.CANCELLED:
            order = self._replace_order(order, status=ExecutionStatus.CANCELLED)

        return self._report_for(order)

    def fetch_order_status(self, exchange_order_id: str) -> ExecutionReport:
        return self._report_for(self._get_order(exchange_order_id))

    def _replace_order(
        self,
        order: _PaperOrder,
        *,
        status: ExecutionStatus,
    ) -> _PaperOrder:
        replacement = _PaperOrder(
            request=order.request,
            record=order.record,
            status=status,
        )
        self._orders_by_idempotency_key[replacement.request.idempotency_key] = replacement
        self._orders_by_exchange_order_id[replacement.record.exchange_order_id] = (
            replacement
        )
        return replacement

    def _get_order(self, exchange_order_id: str) -> _PaperOrder:
        order = self._orders_by_exchange_order_id.get(exchange_order_id)
        if order is None:
            raise ValueError("unknown paper exchange order id")
        return order

    def _report_for(self, order: _PaperOrder) -> ExecutionReport:
        fills = self._fills_by_order_id[order.record.exchange_order_id]
        filled_quantity = sum(
            (fill.quantity for fill in fills),
            start=Decimal("0"),
        )

        average_fill_price = None
        if filled_quantity > Decimal("0"):
            total_notional = sum(
                (fill.quantity * fill.price for fill in fills),
                start=Decimal("0"),
            )
            average_fill_price = total_notional / filled_quantity

        return ExecutionReport(
            idempotency_key=order.record.idempotency_key,
            intent_id=order.record.intent_id,
            status=order.status,
            exchange_order_id=order.record.exchange_order_id,
            filled_quantity=filled_quantity if fills else None,
            average_fill_price=average_fill_price,
            reported_at=self._clock(),
        )
