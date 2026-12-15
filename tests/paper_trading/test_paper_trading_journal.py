from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.infrastructure.sqlite_store import SQLiteStore
from src.paper_trading.journal_models import (
    PaperFillJournalEntry,
    PaperOrderJournalEntry,
)


NOW = datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path) -> SQLiteStore:
    return SQLiteStore(str(tmp_path / "paper_trading.db"))


@pytest.fixture
def order_entry() -> PaperOrderJournalEntry:
    return PaperOrderJournalEntry(
        idempotency_key="paper-key-001",
        intent_id="intent-001",
        exchange_order_id="paper-order-001",
        symbol="BTC/USDT",
        side="BUY",
        requested_quantity=Decimal("1.25000000"),
        accepted_at=NOW,
    )


@pytest.fixture
def fill_entry() -> PaperFillJournalEntry:
    return PaperFillJournalEntry(
        fill_id="paper-fill-001",
        exchange_order_id="paper-order-001",
        intent_id="intent-001",
        symbol="BTC/USDT",
        side="BUY",
        quantity=Decimal("0.25000000"),
        price=Decimal("98765.43210987"),
        fee=Decimal("12.34567890"),
        filled_at=NOW,
    )


def test_persist_and_retrieve_paper_order(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)

    assert store.retrieve_paper_orders() == (order_entry,)


def test_persist_and_retrieve_paper_fill_preserves_decimals(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
    fill_entry: PaperFillJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)
    store.persist_paper_fill(fill_entry)

    retrieved = store.retrieve_paper_fills()

    assert retrieved == (fill_entry,)
    assert retrieved[0].price == Decimal("98765.43210987")
    assert retrieved[0].fee == Decimal("12.34567890")


def test_paper_orders_are_sorted_by_timestamp_then_order_id(
    store: SQLiteStore,
) -> None:
    later = PaperOrderJournalEntry(
        idempotency_key="key-later",
        intent_id="intent-later",
        exchange_order_id="order-z",
        symbol="BTC/USDT",
        side="BUY",
        requested_quantity=Decimal("1"),
        accepted_at=datetime(2026, 12, 14, 17, 0, tzinfo=timezone.utc),
    )
    same_time_first = PaperOrderJournalEntry(
        idempotency_key="key-first",
        intent_id="intent-first",
        exchange_order_id="order-a",
        symbol="ETH/USDT",
        side="BUY",
        requested_quantity=Decimal("2"),
        accepted_at=NOW,
    )
    same_time_second = PaperOrderJournalEntry(
        idempotency_key="key-second",
        intent_id="intent-second",
        exchange_order_id="order-b",
        symbol="SOL/USDT",
        side="SELL",
        requested_quantity=Decimal("3"),
        accepted_at=NOW,
    )

    store.persist_paper_order(later)
    store.persist_paper_order(same_time_second)
    store.persist_paper_order(same_time_first)

    assert store.retrieve_paper_orders() == (
        same_time_first,
        same_time_second,
        later,
    )


def test_paper_fills_are_sorted_by_timestamp_then_fill_id(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)

    first = PaperFillJournalEntry(
        fill_id="fill-a",
        exchange_order_id=order_entry.exchange_order_id,
        intent_id=order_entry.intent_id,
        symbol=order_entry.symbol,
        side=order_entry.side,
        quantity=Decimal("0.1"),
        price=Decimal("100"),
        fee=Decimal("0.01"),
        filled_at=NOW,
    )
    second = PaperFillJournalEntry(
        fill_id="fill-b",
        exchange_order_id=order_entry.exchange_order_id,
        intent_id=order_entry.intent_id,
        symbol=order_entry.symbol,
        side=order_entry.side,
        quantity=Decimal("0.2"),
        price=Decimal("101"),
        fee=Decimal("0.02"),
        filled_at=NOW,
    )

    store.persist_paper_fill(second)
    store.persist_paper_fill(first)

    assert store.retrieve_paper_fills() == (first, second)


def test_persisting_identical_paper_order_is_idempotent(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)
    store.persist_paper_order(order_entry)

    assert store.retrieve_paper_orders() == (order_entry,)


def test_changed_existing_paper_order_is_rejected(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)

    changed = PaperOrderJournalEntry(
        idempotency_key=order_entry.idempotency_key,
        intent_id=order_entry.intent_id,
        exchange_order_id=order_entry.exchange_order_id,
        symbol=order_entry.symbol,
        side=order_entry.side,
        requested_quantity=Decimal("2"),
        accepted_at=order_entry.accepted_at,
    )

    with pytest.raises(ValueError, match="different data"):
        store.persist_paper_order(changed)


def test_persisting_identical_paper_fill_is_idempotent(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
    fill_entry: PaperFillJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)
    store.persist_paper_fill(fill_entry)
    store.persist_paper_fill(fill_entry)

    assert store.retrieve_paper_fills() == (fill_entry,)


def test_changed_existing_paper_fill_is_rejected(
    store: SQLiteStore,
    order_entry: PaperOrderJournalEntry,
    fill_entry: PaperFillJournalEntry,
) -> None:
    store.persist_paper_order(order_entry)
    store.persist_paper_fill(fill_entry)

    changed = PaperFillJournalEntry(
        fill_id=fill_entry.fill_id,
        exchange_order_id=fill_entry.exchange_order_id,
        intent_id=fill_entry.intent_id,
        symbol=fill_entry.symbol,
        side=fill_entry.side,
        quantity=Decimal("0.5"),
        price=fill_entry.price,
        fee=fill_entry.fee,
        filled_at=fill_entry.filled_at,
    )

    with pytest.raises(ValueError, match="different data"):
        store.persist_paper_fill(changed)


def test_paper_fill_for_unknown_order_is_rejected(
    store: SQLiteStore,
) -> None:
    fill = PaperFillJournalEntry(
        fill_id="unknown-fill",
        exchange_order_id="unknown-order",
        intent_id="unknown-intent",
        symbol="BTC/USDT",
        side="BUY",
        quantity=Decimal("1"),
        price=Decimal("100"),
        fee=Decimal("0"),
        filled_at=NOW,
    )

    with pytest.raises(ValueError, match="unknown paper order"):
        store.persist_paper_fill(fill)


def test_paper_journal_survives_store_restart(
    tmp_path,
    order_entry: PaperOrderJournalEntry,
    fill_entry: PaperFillJournalEntry,
) -> None:
    database_path = str(tmp_path / "restartable-paper-journal.db")

    first_store = SQLiteStore(database_path)
    first_store.persist_paper_order(order_entry)
    first_store.persist_paper_fill(fill_entry)

    restarted_store = SQLiteStore(database_path)

    assert restarted_store.retrieve_paper_orders() == (order_entry,)
    assert restarted_store.retrieve_paper_fills() == (fill_entry,)
