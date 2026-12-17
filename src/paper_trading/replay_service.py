from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from src.execution.models import ExecutionSide, OrderSubmissionRequest
from src.execution.paper_gateway import PaperFillRecord
from src.paper_trading.portfolio_ledger import PaperPortfolioLedger

if TYPE_CHECKING:
    from src.infrastructure.sqlite_store import SQLiteStore
    from src.paper_trading.models import PaperPortfolioSnapshot


class PaperPortfolioReplayError(ValueError):
    """Raised when a durable paper-trading journal cannot be replayed safely."""


class PaperPortfolioReplayService:
    """
    Read-only service that reconstructs paper-portfolio state by replaying
    durable paper order and fill journal entries into a fresh ledger.
    """

    def __init__(
        self,
        *,
        store: SQLiteStore,
        starting_cash: Decimal,
    ) -> None:
        self._store = store
        self._starting_cash = starting_cash

    def rebuild_ledger(self) -> PaperPortfolioLedger:
        """
        Build a fresh ledger from durable orders and fills.

        The journal is never modified. Each stored order is reconstructed as
        an OrderSubmissionRequest, then each stored fill is applied through
        the ledger's established apply_fill(request=..., fill=...) API.
        """
        ledger = PaperPortfolioLedger(starting_cash=self._starting_cash)

        requests_by_exchange_order_id: dict[str, OrderSubmissionRequest] = {}

        for order in self._store.retrieve_paper_orders():
            if order.exchange_order_id in requests_by_exchange_order_id:
                raise PaperPortfolioReplayError(
                    "duplicate paper exchange_order_id in the durable order journal"
                )

            try:
                side = (
                    order.side
                    if isinstance(order.side, ExecutionSide)
                    else ExecutionSide[order.side.upper()]
                )
            except KeyError as exc:
                raise PaperPortfolioReplayError(
                    f"unsupported paper-order side: {order.side!r}"
                ) from exc


            requests_by_exchange_order_id[order.exchange_order_id] = (
                OrderSubmissionRequest(
                    intent_id=order.intent_id,
                    symbol=order.symbol,
                    side=side,
                    quantity=order.requested_quantity,
                    idempotency_key=order.idempotency_key,
                )
            )

        for fill_entry in self._store.retrieve_paper_fills():
            request = requests_by_exchange_order_id.get(
                fill_entry.exchange_order_id
            )

            if request is None:
                raise PaperPortfolioReplayError(
                    "paper fill references an exchange order that is absent "
                    "from the durable order journal"
                )

            fill = PaperFillRecord(
                fill_id=fill_entry.fill_id,
                exchange_order_id=fill_entry.exchange_order_id,
                intent_id=fill_entry.intent_id,
                quantity=fill_entry.quantity,
                price=fill_entry.price,
                fee=fill_entry.fee,
                filled_at=fill_entry.filled_at,
            )

            ledger.apply_fill(request=request, fill=fill)

        return ledger

    def rebuild_snapshot(self) -> PaperPortfolioSnapshot:
        """Return an immutable portfolio snapshot reconstructed from the journal."""
        return self.rebuild_ledger().snapshot()
