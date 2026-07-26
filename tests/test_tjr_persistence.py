from __future__ import annotations

import sqlite3

from engine.decision import TradeDirection
from engine.entry import EntryModel
from engine.market.candle import Candle
from engine.persistence import AtlasRepository
from engine.runtime_models import RuntimeSignalStatus, TradeSignal
from engine.tjr_models import (
    LiquidityDirection,
    LiquidityLevel,
    LiquidityLevelType,
    SessionName,
    SessionState,
    TjrResult,
    TjrSequence,
    TjrStatus,
    TjrSweep,
)


def tjr_result() -> TjrResult:
    candle = Candle(1_700_000_000_000, 100, 102, 95, 101, 10, True)
    level = LiquidityLevel(
        "level-1",
        "BTC-USDT-SWAP",
        96,
        LiquidityDirection.SELL_SIDE,
        LiquidityLevelType.OLD_LOW,
        "5m",
        candle.timestamp - 300_000,
        None,
        swept=True,
    )
    sweep = TjrSweep(
        "sweep-1",
        level.level_id,
        level.price,
        95,
        candle.timestamp,
        candle.timestamp,
        TradeDirection.LONG,
        "sequence-1",
        candle,
        False,
    )
    sequence = TjrSequence(
        "sequence-1",
        "BTC-USDT-SWAP",
        TradeDirection.LONG,
        SessionName.LONDON,
        TjrStatus.WAITING_FOR_MSS,
        level,
        sweep,
        created_at=candle.timestamp,
        updated_at=candle.timestamp,
    )
    session = SessionState(
        SessionName.LONDON,
        True,
        "2026-07-24 07:00:00 EDT",
        "2026-07-24 13:00:00 CEST",
        candle.timestamp,
        "2026-07-24",
        "handelbar",
    )
    return TjrResult(
        "TJR_EXACT",
        "BTC-USDT-SWAP",
        TjrStatus.WAITING_FOR_MSS,
        TradeDirection.LONG,
        session,
        (level,),
        sequence,
        25,
        "Sweep bestätigt",
        "Wartet auf MSS",
        "MSS",
    )


def signal() -> TradeSignal:
    return TradeSignal(
        "signal-1",
        "sequence-1",
        "reaction-1",
        "BTC-USDT-SWAP",
        TradeDirection.LONG,
        1,
        EntryModel.MITIGATION,
        "hash",
        RuntimeSignalStatus.NEW,
        1,
        100,
        99,
        101,
        95,
        94,
        108,
        112,
        2,
        1.8,
        85,
        100,
        100,
        0,
        strategy_id="TJR_EXACT",
    )


def test_schema_v2_database_migrates_without_destroying_existing_data(tmp_path) -> None:
    database = tmp_path / "atlas.db"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            CREATE TABLE schema_version(version INTEGER PRIMARY KEY, applied_at INTEGER);
            INSERT INTO schema_version VALUES (2, 1);
            CREATE TABLE preserved(value TEXT);
            INSERT INTO preserved VALUES ('jamie');
            """)

    repository = AtlasRepository(database)

    assert repository.status().schema_version == 7
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT value FROM preserved").fetchone()[0] == "jamie"
        )
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {"liquidity_levels", "tjr_sequences", "broker_orders"} <= tables


def test_tjr_sequence_levels_and_events_survive_restart(tmp_path) -> None:
    database = tmp_path / "atlas.db"
    repository = AtlasRepository(database)
    repository.save_tjr_result(tjr_result())

    restarted = AtlasRepository(database)
    payloads = restarted.load_tjr_sequence_payloads("BTC-USDT-SWAP")

    assert payloads[0]["sequence_id"] == "sequence-1"
    assert payloads[0]["sweep"]["liquidity_level_id"] == "level-1"


def test_traded_sequence_restores_consumed_liquidity_level(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    repository.save_tjr_result(tjr_result())
    item = signal()
    assert repository.register_signal(
        signal_id=item.signal_id,
        sequence_id=item.sequence_id,
        entry_event_id=item.entry_event_id,
        symbol=item.symbol,
        direction=item.direction.value,
        status="traded",
        validation_hash=item.validation_hash,
        payload=item,
    )

    assert repository.load_consumed_liquidity_level_ids("BTC-USDT-SWAP") == ("level-1",)


def test_broker_order_is_idempotent_and_reconciliation_is_persisted(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    assert repository.save_broker_order(
        client_order_id="client-1",
        sequence_id="sequence-1",
        broker_mode="OKX_DEMO",
        status="requested",
        payload={"state": "requested"},
    )
    assert not repository.save_broker_order(
        client_order_id="client-1",
        sequence_id="sequence-1",
        broker_mode="OKX_DEMO",
        status="requested",
        payload={"state": "requested"},
    )
    repository.update_broker_order(
        "client-1", status="filled", payload={"state": "filled"}
    )
    repository.save_broker_reconciliation(
        state_id="okx-demo", status="consistent", payload={"positions": []}
    )
    assert repository.load_broker_order("client-1") == {"state": "filled"}
