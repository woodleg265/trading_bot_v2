from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from src.execution.models import (
    ExchangeOrderRecord,
    ExecutionReport,
    ExecutionStatus,
    OrderSubmissionRequest,
)


@dataclass(frozen=True, slots=True)
class _PaperOrder:
    request: OrderSubmissionRequest
    record: ExchangeOrderRecord
    status: ExecutionStatus


class PaperExecutionGateway:
    """Deterministic, in-memory implementation of the ExecutionGateway port.

    This adapter performs no network activity and never simulates a fill. A
    submitted order is acknowledged as ACCEPTED until it is explicitly
    cancelled. State exists only for the lifetime of this gateway instance.
    """

    def __init__(self, *, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._orders_by_idempotency_key: dict[str, _PaperOrder] = {}
        self._orders_by_exchange_order_id: dict[str, _PaperOrder] = {}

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
        return record

    def cancel_order(self, exchange_order_id: str) -> ExecutionReport:
        order = self._get_order(exchange_order_id)

        if order.status is not ExecutionStatus.CANCELLED:
            order = _PaperOrder(
                request=order.request,
                record=order.record,
                status=ExecutionStatus.CANCELLED,
            )
            self._orders_by_idempotency_key[order.request.idempotency_key] = order
            self._orders_by_exchange_order_id[exchange_order_id] = order

        return self._report_for(order)

    def fetch_order_status(self, exchange_order_id: str) -> ExecutionReport:
        return self._report_for(self._get_order(exchange_order_id))

    def _get_order(self, exchange_order_id: str) -> _PaperOrder:
        order = self._orders_by_exchange_order_id.get(exchange_order_id)
        if order is None:
            raise ValueError("unknown paper exchange order id")
        return order

    def _report_for(self, order: _PaperOrder) -> ExecutionReport:
        return ExecutionReport(
            idempotency_key=order.record.idempotency_key,
            intent_id=order.record.intent_id,
            status=order.status,
            exchange_order_id=order.record.exchange_order_id,
            reported_at=self._clock(),
        )
