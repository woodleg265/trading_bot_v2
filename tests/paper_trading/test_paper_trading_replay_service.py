import os
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.infrastructure.sqlite_store import SQLiteStore
from src.paper_trading.journal_models import (
    PaperFillJournalEntry,
    PaperOrderJournalEntry,
)
from src.paper_trading.replay_service import PaperPortfolioReplayService

NOW = datetime(2026, 12, 15, 18, 0, 0, tzinfo=timezone.utc)
STARTING_CASH = Decimal("10000.00")


@pytest.fixture
def store_path(tmp_path):
    return os.path.join(tmp_path, "paper_trading.db")


@pytest.fixture
def store(store_path):
    result = SQLiteStore(store_path)
    return result


@pytest.fixture
def replay_service(store):
    return PaperPortfolioReplayService(
        store=store,
        starting_cash=STARTING_CASH,
    )


def test_rebuild_empty_journal(replay_service):
    snapshot = replay_service.rebuild_snapshot()

    assert snapshot.cash == STARTING_CASH
    assert snapshot.realized_pnl == Decimal("0")
    assert snapshot.positions == ()


def test_rebuild_single_buy(store, replay_service):
    order = PaperOrderJournalEntry(
        exchange_order_id="paper-replay-intent-1",
        intent_id="intent-1",
        idempotency_key="replay-intent-1",
        symbol="BTC/USDT",
        side="buy",
        requested_quantity=Decimal("0.1"),
        accepted_at=NOW,
    )
    fill = PaperFillJournalEntry(
        fill_id="fill-1",
        exchange_order_id="paper-replay-intent-1",
        intent_id="intent-1",
        symbol="BTC/USDT",
        side="buy",
        quantity=Decimal("0.1"),
        price=Decimal("50000.00"),
        fee=Decimal("5.00"),
        filled_at=NOW,
    )

    store.persist_paper_order(order)
    store.persist_paper_fill(fill)

    snapshot = replay_service.rebuild_snapshot()

    assert snapshot.cash == Decimal("4995.00")
    assert snapshot.realized_pnl == Decimal("0")
    assert len(snapshot.positions) == 1

    position = snapshot.positions[0]
    assert position.symbol == "BTC/USDT"
    assert position.quantity == Decimal("0.1")
    assert position.average_cost == Decimal("50050.00")


def test_rebuild_partial_buy_fills(store, replay_service):
    store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            idempotency_key="replay-intent-1",
            symbol="BTC/USDT",
            side="buy",
            requested_quantity=Decimal("0.1"),
            accepted_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-1",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="BTC/USDT",
            side="buy",
            quantity=Decimal("0.04"),
            price=Decimal("50000.00"),
            fee=Decimal("2.00"),
            filled_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-2",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="BTC/USDT",
            side="buy",
            quantity=Decimal("0.06"),
            price=Decimal("51000.00"),
            fee=Decimal("3.00"),
            filled_at=NOW,
        )
    )

    snapshot = replay_service.rebuild_snapshot()

    # Total cost: (0.04 * 50000 + 2) + (0.06 * 51000 + 3) = 5065.
    assert snapshot.cash == Decimal("4935.00")
    assert snapshot.realized_pnl == Decimal("0")
    assert len(snapshot.positions) == 1

    position = snapshot.positions[0]
    assert position.symbol == "BTC/USDT"
    assert position.quantity == Decimal("0.1")
    assert position.average_cost == Decimal("50650.00")


def test_rebuild_buy_sell_sequence_deterministic(store, replay_service):
    store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            idempotency_key="replay-intent-1",
            symbol="BTC/USDT",
            side="buy",
            requested_quantity=Decimal("0.1"),
            accepted_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-1",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="BTC/USDT",
            side="buy",
            quantity=Decimal("0.1"),
            price=Decimal("50000.00"),
            fee=Decimal("5.00"),
            filled_at=NOW,
        )
    )

    store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-2",
            intent_id="intent-2",
            idempotency_key="replay-intent-2",
            symbol="BTC/USDT",
            side="sell",
            requested_quantity=Decimal("0.05"),
            accepted_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-2",
            exchange_order_id="paper-replay-intent-2",
            intent_id="intent-2",
            symbol="BTC/USDT",
            side="sell",
            quantity=Decimal("0.05"),
            price=Decimal("60000.00"),
            fee=Decimal("6.00"),
            filled_at=NOW,
        )
    )

    snapshot = replay_service.rebuild_snapshot()

    assert snapshot.cash == Decimal("7989.00")
    assert snapshot.realized_pnl == Decimal("491.50")
    assert len(snapshot.positions) == 1

    position = snapshot.positions[0]
    assert position.symbol == "BTC/USDT"
    assert position.quantity == Decimal("0.05")
    assert position.average_cost == Decimal("50050.00")


def test_replay_repeatability(store, replay_service):
    store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            idempotency_key="replay-intent-1",
            symbol="ETH/USDT",
            side="buy",
            requested_quantity=Decimal("1.0"),
            accepted_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-1",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="ETH/USDT",
            side="buy",
            quantity=Decimal("1.0"),
            price=Decimal("2000.00"),
            fee=Decimal("2.00"),
            filled_at=NOW,
        )
    )

    first_snapshot = replay_service.rebuild_snapshot()
    second_snapshot = replay_service.rebuild_snapshot()

    assert first_snapshot == second_snapshot
    assert first_snapshot.cash == Decimal("7998.00")


def test_restart_reconstruction(store_path):
    first_store = SQLiteStore(store_path)
    first_store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            idempotency_key="replay-intent-1",
            symbol="LTC/USDT",
            side="buy",
            requested_quantity=Decimal("10"),
            accepted_at=NOW,
        )
    )
    first_store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-1",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="LTC/USDT",
            side="buy",
            quantity=Decimal("10"),
            price=Decimal("100"),
            fee=Decimal("1"),
            filled_at=NOW,
        )
    )

    restarted_store = SQLiteStore(store_path)
    restarted_service = PaperPortfolioReplayService(
        store=restarted_store,
        starting_cash=Decimal("2000"),
    )

    snapshot = restarted_service.rebuild_snapshot()

    assert snapshot.cash == Decimal("999")
    assert snapshot.realized_pnl == Decimal("0")
    assert len(snapshot.positions) == 1
    assert snapshot.positions[0].symbol == "LTC/USDT"
    assert snapshot.positions[0].quantity == Decimal("10")
    assert snapshot.positions[0].average_cost == Decimal("100.10")


def test_replay_does_not_mutate_journal(store, replay_service):
    store.persist_paper_order(
        PaperOrderJournalEntry(
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            idempotency_key="replay-intent-1",
            symbol="BTC/USDT",
            side="buy",
            requested_quantity=Decimal("0.1"),
            accepted_at=NOW,
        )
    )
    store.persist_paper_fill(
        PaperFillJournalEntry(
            fill_id="fill-1",
            exchange_order_id="paper-replay-intent-1",
            intent_id="intent-1",
            symbol="BTC/USDT",
            side="buy",
            quantity=Decimal("0.1"),
            price=Decimal("50000"),
            fee=Decimal("5"),
            filled_at=NOW,
        )
    )

    orders_before = store.retrieve_paper_orders()
    fills_before = store.retrieve_paper_fills()

    replay_service.rebuild_snapshot()

    assert store.retrieve_paper_orders() == orders_before
    assert store.retrieve_paper_fills() == fills_before
