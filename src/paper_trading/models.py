from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class PaperTradingModelError(ValueError):
    """Raised when a paper-trading domain model is invalid."""


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PaperTradingModelError(f"{field_name} must be a non-empty string")


def _require_non_negative_decimal(value: Decimal, field_name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value < Decimal("0"):
        raise PaperTradingModelError(
            f"{field_name} must be a finite Decimal greater than or equal to zero"
        )


@dataclass(frozen=True, slots=True)
class PaperPosition:
    """A long-only paper position valued at its average acquisition cost."""

    symbol: str
    quantity: Decimal
    average_cost: Decimal

    def __post_init__(self) -> None:
        _require_non_empty(self.symbol, "symbol")
        _require_non_negative_decimal(self.quantity, "quantity")
        _require_non_negative_decimal(self.average_cost, "average_cost")

        if self.quantity == Decimal("0") and self.average_cost != Decimal("0"):
            raise PaperTradingModelError(
                "average_cost must be zero when quantity is zero"
            )


@dataclass(frozen=True, slots=True)
class PaperPortfolioSnapshot:
    """An immutable, deterministic view of a paper account."""

    cash: Decimal
    positions: tuple[PaperPosition, ...]
    realized_pnl: Decimal

    def __post_init__(self) -> None:
        _require_non_negative_decimal(self.cash, "cash")
        _require_non_negative_decimal(
            self.realized_pnl if self.realized_pnl >= Decimal("0") else -self.realized_pnl,
            "realized_pnl magnitude",
        )

        symbols = [position.symbol for position in self.positions]
        if len(symbols) != len(set(symbols)):
            raise PaperTradingModelError("positions must not contain duplicate symbols")

        if tuple(sorted(self.positions, key=lambda position: position.symbol)) != self.positions:
            raise PaperTradingModelError("positions must be sorted by symbol")
