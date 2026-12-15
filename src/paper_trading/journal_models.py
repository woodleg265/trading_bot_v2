from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


def _require_non_empty(value: str, name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{name} must not be empty.")


def _require_non_negative(value: Decimal, name: str) -> None:
    if value < Decimal("0"):
        raise ValueError(f"{name} must not be negative.")


@dataclass(frozen=True)
class PaperOrderJournalEntry:
    idempotency_key: str
    intent_id: str
    exchange_order_id: str
    symbol: str
    side: str
    requested_quantity: Decimal
    accepted_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty(self.idempotency_key, "idempotency_key")
        _require_non_empty(self.intent_id, "intent_id")
        _require_non_empty(self.exchange_order_id, "exchange_order_id")
        _require_non_empty(self.symbol, "symbol")
        _require_non_empty(self.side, "side")
        _require_non_negative(self.requested_quantity, "requested_quantity")

        if self.requested_quantity == Decimal("0"):
            raise ValueError("requested_quantity must be greater than zero.")


@dataclass(frozen=True)
class PaperFillJournalEntry:
    fill_id: str
    exchange_order_id: str
    intent_id: str
    symbol: str
    side: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    filled_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty(self.fill_id, "fill_id")
        _require_non_empty(self.exchange_order_id, "exchange_order_id")
        _require_non_empty(self.intent_id, "intent_id")
        _require_non_empty(self.symbol, "symbol")
        _require_non_empty(self.side, "side")
        _require_non_negative(self.quantity, "quantity")
        _require_non_negative(self.price, "price")
        _require_non_negative(self.fee, "fee")

        if self.quantity == Decimal("0"):
            raise ValueError("quantity must be greater than zero.")

        if self.price == Decimal("0"):
            raise ValueError("price must be greater than zero.")
