from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol

from src.execution.models import ExchangeOrderRecord, OrderSubmissionRequest
from src.execution.paper_gateway import PaperExecutionGateway
from src.paper_trading.journal_models import (
    PaperFillJournalEntry,
    PaperOrderJournalEntry,
)
from src.paper_trading.orchestration_service import (
    PaperExecutionOutcome,
    PaperTradingOrchestrationService,
)
from src.paper_trading.portfolio_ledger import PaperPortfolioLedger

if TYPE_CHECKING:
    from src.infrastructure.sqlite_store import SQLiteStore


@dataclass(frozen=True, slots=True)
class PaperFillInstruction:
    fill_id: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    filled_at: datetime


class PaperFillPolicy(Protocol):
    def create_fill(
        self,
        *,
        request: OrderSubmissionRequest,
        order: ExchangeOrderRecord,
    ) -> PaperFillInstruction:
        ...


class PaperGatewayExecutionAdapter:
    def __init__(
        self,
        *,
        gateway: PaperExecutionGateway,
        fill_policy: PaperFillPolicy,
    ) -> None:
        self._gateway = gateway
        self._fill_policy = fill_policy

    def execute(self, request: object) -> PaperExecutionOutcome:
        if not isinstance(request, OrderSubmissionRequest):
            raise TypeError("request must be an OrderSubmissionRequest")

        order = self._gateway.submit_order(request)

        instruction = self._fill_policy.create_fill(
            request=request,
            order=order,
        )

        fill = self._gateway.record_fill(
            exchange_order_id=order.exchange_order_id,
            fill_id=instruction.fill_id,
            quantity=instruction.quantity,
            price=instruction.price,
            fee=instruction.fee,
            filled_at=instruction.filled_at,
        )

        return PaperExecutionOutcome(
            order_entry=PaperOrderJournalEntry(
                idempotency_key=request.idempotency_key,
                intent_id=request.intent_id,
                exchange_order_id=order.exchange_order_id,
                symbol=request.symbol,
                side=request.side.value,
                requested_quantity=request.quantity,
                accepted_at=order.accepted_at,
            ),
            fill_entry=PaperFillJournalEntry(
                fill_id=fill.fill_id,
                exchange_order_id=fill.exchange_order_id,
                intent_id=fill.intent_id,
                symbol=request.symbol,
                side=request.side.value,
                quantity=fill.quantity,
                price=fill.price,
                fee=fill.fee,
                filled_at=fill.filled_at,
            ),
            request=request,
            fill=fill,
        )


def create_paper_trading_service(
    *,
    gateway: PaperExecutionGateway,
    fill_policy: PaperFillPolicy,
    store: SQLiteStore,
    starting_cash: Decimal,
    ledger: PaperPortfolioLedger | None = None,
) -> PaperTradingOrchestrationService:
    """Compose the local paper-trading runtime from caller-owned dependencies."""
    execution = PaperGatewayExecutionAdapter(
        gateway=gateway,
        fill_policy=fill_policy,
    )

    return PaperTradingOrchestrationService(
        execution=execution,
        store=store,
        ledger=(
            ledger
            if ledger is not None
            else PaperPortfolioLedger(starting_cash=starting_cash)
        ),
    )
