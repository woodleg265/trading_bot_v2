from __future__ import annotations

from decimal import Decimal

from src.execution.models import ExecutionSide, OrderSubmissionRequest
from src.execution.paper_gateway import PaperFillRecord
from src.paper_trading.models import PaperPortfolioSnapshot, PaperPosition


ZERO = Decimal("0")


class PaperPortfolioLedgerError(ValueError):
    """Raised when a paper fill cannot be safely applied to the portfolio."""


def _require_non_negative_decimal(value: Decimal, field_name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value < ZERO:
        raise PaperPortfolioLedgerError(
            f"{field_name} must be a finite Decimal greater than or equal to zero"
        )


class PaperPortfolioLedger:
    """Local, deterministic, long-only accounting for paper-execution fills.

    The ledger deliberately has no persistence, network, exchange, or market-data
    dependency. A future persistence/replay service can rebuild this state by
    applying durable paper fills in their stored sequence.
    """

    def __init__(self, *, starting_cash: Decimal) -> None:
        _require_non_negative_decimal(starting_cash, "starting_cash")

        self._cash = starting_cash
        self._realized_pnl = ZERO
        self._positions: dict[str, PaperPosition] = {}
        self._applied_fills: dict[
            str,
            tuple[OrderSubmissionRequest, PaperFillRecord],
        ] = {}

    def snapshot(self) -> PaperPortfolioSnapshot:
        return PaperPortfolioSnapshot(
            cash=self._cash,
            positions=tuple(
                sorted(
                    self._positions.values(),
                    key=lambda position: position.symbol,
                )
            ),
            realized_pnl=self._realized_pnl,
        )

    def apply_fill(
        self,
        *,
        request: OrderSubmissionRequest,
        fill: PaperFillRecord,
    ) -> PaperPortfolioSnapshot:
        """Apply one paper fill exactly once and return the current snapshot."""
        self._validate_request_and_fill_relationship(request=request, fill=fill)

        existing = self._applied_fills.get(fill.fill_id)
        if existing is not None:
            if existing != (request, fill):
                raise PaperPortfolioLedgerError(
                    "fill id is already associated with another paper fill"
                )
            return self.snapshot()

        if request.side is ExecutionSide.BUY:
            self._apply_buy(request=request, fill=fill)
        elif request.side is ExecutionSide.SELL:
            self._apply_sell(request=request, fill=fill)
        else:
            raise PaperPortfolioLedgerError("paper order side is unsupported")

        self._applied_fills[fill.fill_id] = (request, fill)
        return self.snapshot()

    def _validate_request_and_fill_relationship(
        self,
        *,
        request: OrderSubmissionRequest,
        fill: PaperFillRecord,
    ) -> None:
        expected_exchange_order_id = f"paper-{request.idempotency_key}"

        if fill.intent_id != request.intent_id:
            raise PaperPortfolioLedgerError(
                "paper fill intent_id does not match the submitted order intent_id"
            )

        if fill.exchange_order_id != expected_exchange_order_id:
            raise PaperPortfolioLedgerError(
                "paper fill exchange_order_id does not match the submitted paper order"
            )

        if fill.quantity > request.quantity:
            raise PaperPortfolioLedgerError(
                "paper fill quantity exceeds submitted order quantity"
            )

    def _apply_buy(
        self,
        *,
        request: OrderSubmissionRequest,
        fill: PaperFillRecord,
    ) -> None:
        notional = fill.quantity * fill.price
        total_cost = notional + fill.fee

        if total_cost > self._cash:
            raise PaperPortfolioLedgerError(
                "paper buy fill requires more cash than is available"
            )

        current = self._positions.get(
            request.symbol,
            PaperPosition(
                symbol=request.symbol,
                quantity=ZERO,
                average_cost=ZERO,
            ),
        )

        combined_quantity = current.quantity + fill.quantity
        combined_cost = (current.quantity * current.average_cost) + total_cost

        self._cash -= total_cost
        self._positions[request.symbol] = PaperPosition(
            symbol=request.symbol,
            quantity=combined_quantity,
            average_cost=combined_cost / combined_quantity,
        )

    def _apply_sell(
        self,
        *,
        request: OrderSubmissionRequest,
        fill: PaperFillRecord,
    ) -> None:
        current = self._positions.get(request.symbol)

        if current is None or current.quantity < fill.quantity:
            raise PaperPortfolioLedgerError(
                "paper sell fill exceeds the available long position quantity"
            )

        gross_proceeds = fill.quantity * fill.price
        net_proceeds = gross_proceeds - fill.fee
        cost_basis = fill.quantity * current.average_cost
        remaining_quantity = current.quantity - fill.quantity

        self._cash += net_proceeds
        self._realized_pnl += net_proceeds - cost_basis

        if remaining_quantity == ZERO:
            del self._positions[request.symbol]
            return

        self._positions[request.symbol] = PaperPosition(
            symbol=request.symbol,
            quantity=remaining_quantity,
            average_cost=current.average_cost,
        )
