from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from engine.configuration import (
    AtlasConfig,
    ManagementConfig,
    PaperConfig,
    PersistenceConfig,
    ScannerConfig,
)
from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryModel
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.paper_manager import PaperBroker, PositionMonitor
from engine.paper_trading import PaperTradeStatus
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingResult
from engine.runtime_models import RuntimeSignalStatus, TradeSignal
from engine.scanner import AnalysisCoordinator

BASE = 1_800_000_000_000


def signal(direction: TradeDirection = TradeDirection.LONG) -> TradeSignal:
    long = direction == TradeDirection.LONG
    return TradeSignal(
        signal_id=f"signal-{direction.value}",
        sequence_id=f"sequence-{direction.value}",
        entry_event_id=f"reaction-{direction.value}",
        symbol="BTC-USDT-SWAP",
        direction=direction,
        created_at=BASE,
        entry_model=EntryModel.MITIGATION,
        validation_hash="hash",
        status=RuntimeSignalStatus.NEW,
        entry_timestamp=BASE,
        requested_entry=102 if long else 98,
        zone_lower=99,
        zone_upper=101,
        execution_stop=96 if long else 104,
        setup_invalidation=95 if long else 105,
        minimum_target=108 if long else 92,
        dynamic_target=112 if long else 88,
        gross_rr=2,
        net_rr=1.8,
        direction_evidence=85,
        setup_quality=100,
        trade_readiness=100,
        signal_age_bars=0,
        strategy_id="TJR_EXACT",
        planned_entry=102 if long else 98,
        confirmation_candle_time=BASE,
        tp1=108 if long else 92,
        tp2=112 if long else 88,
    )


def sizing(direction: TradeDirection = TradeDirection.LONG) -> PositionSizingResult:
    long = direction == TradeDirection.LONG
    return PositionSizingResult(
        True,
        1_000,
        0.5,
        5,
        102 if long else 98,
        96 if long else 104,
        1,
        102,
        1,
        102,
        6,
        6.1,
        "test",
    )


def broker_and_monitor():
    management = ManagementConfig(
        trailing_enabled=False,
        break_even_enabled=True,
        max_trade_duration_minutes=1_000,
    )
    broker = PaperBroker(
        config=PaperConfig(entry_mode="LIMIT_AT_FVG_MIDDLE", use_slippage=False),
        management=management,
        cost_engine=TradingCostEngine(),
        slippage_rate=0,
    )
    return broker, PositionMonitor(broker=broker, management=management)


def market_candle(
    timestamp: int, high: float, low: float, close: float = 104
) -> Candle:
    return Candle(timestamp, 103, high, low, close, 10, True)


def test_tjr_entry_uses_reaction_close_not_retroactive_poi_price() -> None:
    broker, _ = broker_and_monitor()
    created = broker.create_trade(signal(), sizing(), BASE)
    assert created.status == PaperTradeStatus.ACTIVE
    assert created.entry == 102
    assert created.planned_entry == 102
    assert created.entry != (created.requested_entry - 2)
    assert created.strategy_id == "TJR_EXACT"


def test_tp1_closes_exactly_half_moves_break_even_and_tp2_closes_rest() -> None:
    broker, monitor = broker_and_monitor()
    trade = broker.create_trade(signal(), sizing(), BASE)

    tp1, events = monitor.update(
        trade, market_candle(BASE + 60_000, high=108, low=101, close=107)
    )
    closed, final_events = monitor.update(
        tp1, market_candle(BASE + 120_000, high=112, low=103, close=111)
    )

    assert tp1.status == PaperTradeStatus.TP1_HIT
    assert tp1.remaining_quantity == trade.quantity * 0.5
    assert tp1.execution_stop > trade.entry
    assert tp1.execution_stop == (trade.entry + trade.estimated_cost_points_per_unit)
    assert tp1.break_even_activated
    assert events[0].fill_quantity == trade.quantity * 0.5
    assert closed.status == PaperTradeStatus.CLOSED_TP2
    assert closed.remaining_quantity == 0
    assert final_events[-1].event_type == "CLOSED_TP2"


def test_complete_short_trade_uses_same_tp1_break_even_tp2_rules() -> None:
    broker, monitor = broker_and_monitor()
    trade = broker.create_trade(
        signal(TradeDirection.SHORT), sizing(TradeDirection.SHORT), BASE
    )
    tp1_candle = Candle(BASE + 60_000, 97, 99, 92, 93, 10, True)
    tp2_candle = Candle(BASE + 120_000, 96, 97, 88, 89, 10, True)
    tp1, _ = monitor.update(trade, tp1_candle)
    closed, _ = monitor.update(tp1, tp2_candle)
    assert tp1.status == PaperTradeStatus.TP1_HIT
    assert tp1.execution_stop < trade.entry
    assert closed.status == PaperTradeStatus.CLOSED_TP2
    assert closed.realized_r > 0


def test_break_even_after_tp1_keeps_realized_profit() -> None:
    broker, monitor = broker_and_monitor()
    trade = broker.create_trade(signal(), sizing(), BASE)
    tp1, _ = monitor.update(
        trade, market_candle(BASE + 60_000, high=108, low=101, close=107)
    )
    realized_at_tp1 = tp1.realized_pnl

    closed, _ = monitor.update(
        tp1, market_candle(BASE + 120_000, high=106, low=102, close=103)
    )

    assert closed.status == PaperTradeStatus.BREAK_EVEN_EXIT
    assert closed.realized_pnl == pytest.approx(realized_at_tp1)
    assert closed.realized_pnl > 0


def test_stop_before_tp1_closes_full_position() -> None:
    broker, monitor = broker_and_monitor()
    trade = broker.create_trade(signal(), sizing(), BASE)
    stopped, _ = monitor.update(
        trade, market_candle(BASE + 60_000, high=104, low=96, close=97)
    )
    assert stopped.status == PaperTradeStatus.STOPPED
    assert stopped.remaining_quantity == 0


def test_active_trade_is_monitored_even_when_session_would_be_closed() -> None:
    broker, monitor = broker_and_monitor()
    trade = broker.create_trade(signal(), sizing(), BASE)
    # PositionMonitor intentionally has no session gate.
    updated, _ = monitor.update(
        trade, market_candle(BASE + 8 * 60 * 60_000, high=105, low=100)
    )
    assert updated.last_processed_candle_timestamp == BASE + 8 * 60 * 60_000
    assert updated.is_open


def test_tjr_scanner_does_not_call_legacy_analysis(tmp_path) -> None:
    config = AtlasConfig(
        persistence=PersistenceConfig(False, str(tmp_path / "atlas.db")),
        scanner=ScannerConfig(
            polling_seconds=1,
            initial_candle_limit=20,
            incremental_candle_limit=2,
        ),
    )
    repository = AtlasRepository(tmp_path / "atlas.db")
    coordinator = AnalysisCoordinator(config=config, repository=repository)
    context = coordinator.create_context("BTC-USDT-SWAP")
    market = MarketData()
    timestamp = BASE
    intervals = {
        "4H": 14_400_000,
        "1H": 3_600_000,
        "15m": 900_000,
        "5m": 300_000,
        "1m": 60_000,
    }
    for timeframe, interval in intervals.items():
        newest = timestamp // interval * interval - interval
        market.add_timeframe(
            timeframe,
            [
                Candle(
                    newest - (19 - index) * interval,
                    100,
                    101,
                    99,
                    100,
                    10,
                    True,
                )
                for index in range(20)
            ],
        )
    context.atlas.market = market
    context.atlas.last_data_health = SimpleNamespace(
        is_usable=True, status=SimpleNamespace(name="HEALTHY")
    )

    def legacy_must_not_run():
        raise AssertionError("Legacy-Analyse wurde aufgerufen")

    context.atlas.analyze = legacy_must_not_run
    scan = asyncio.run(coordinator.scan(context, timestamp=timestamp))

    assert scan.error is None
    assert context.tjr_result is not None
    assert context.tjr_result.strategy_id == "TJR_VIDEO_EXACT_V1"
    assert context.setup_state is None
