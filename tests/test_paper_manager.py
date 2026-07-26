from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

from engine.configuration import (
    CorrelationGroupsConfig,
    ManagementConfig,
    PaperConfig,
    PortfolioConfig,
)
from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryModel, EntryStatus
from engine.market.candle import Candle
from engine.notifications import NullNotifier
from engine.paper_manager import PaperBroker, PaperTradeManager, PositionMonitor
from engine.paper_trading import PaperTradeStatus
from engine.persistence import AtlasRepository
from engine.portfolio import DailyRiskState, PortfolioRiskManager
from engine.position_sizing import PositionSizingResult
from engine.risk import RiskStatus
from engine.runtime_models import RuntimeSignalStatus, TradeSignal
from engine.setup_state import SetupState
from engine.take_profit import TakeProfitStatus
from engine.trade_plan_validation import ValidationStatus

BASE_TIMESTAMP = 1_700_000_000_000


def make_signal(
    *,
    symbol: str = "BTC-USDT-SWAP",
    sequence_id: str = "seq-1",
    entry_event_id: str = "entry-1",
    direction: TradeDirection = TradeDirection.LONG,
) -> TradeSignal:
    long = direction == TradeDirection.LONG
    return TradeSignal(
        signal_id=f"signal-{sequence_id}-{entry_event_id}",
        sequence_id=sequence_id,
        entry_event_id=entry_event_id,
        symbol=symbol,
        direction=direction,
        created_at=1_000,
        entry_model=EntryModel.MITIGATION,
        validation_hash=f"hash-{sequence_id}-{entry_event_id}",
        status=RuntimeSignalStatus.NEW,
        entry_timestamp=900,
        requested_entry=100.0,
        zone_lower=99.0,
        zone_upper=101.0,
        execution_stop=95.0 if long else 105.0,
        setup_invalidation=94.0 if long else 106.0,
        minimum_target=110.0 if long else 90.0,
        dynamic_target=112.0 if long else 88.0,
        gross_rr=2.4,
        net_rr=2.1,
        direction_evidence=80,
        setup_quality=85,
        trade_readiness=90,
        signal_age_bars=1,
    )


class FakeAtlas:
    config = SimpleNamespace(
        strategy=SimpleNamespace(minimum_rr=2.0),
        freshness=SimpleNamespace(max_entry_age_bars=3),
    )

    def position_size(self) -> PositionSizingResult:
        return PositionSizingResult(
            is_valid=True,
            account_balance=1_000,
            risk_percent=0.5,
            risk_budget=5,
            entry=100,
            stop=95,
            quantity=1,
            nominal_position_value=100,
            leverage=1,
            margin=100,
            maximum_loss_before_costs=5,
            maximum_loss_with_costs=5.2,
            reason="test",
        )


def make_context(signal: TradeSignal, state: SetupState = SetupState.TRADE_READY):
    return SimpleNamespace(
        setup_state=SimpleNamespace(status=state, direction=signal.direction),
        validation_result=SimpleNamespace(
            is_valid=True,
            sequence_id=signal.sequence_id,
            status=ValidationStatus.VALID,
        ),
        entry_plan=SimpleNamespace(
            status=EntryStatus.READY,
            entry_ready=True,
            parent_sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        risk_plan=SimpleNamespace(
            status=RiskStatus.READY,
            sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        target_plan=SimpleNamespace(
            status=TakeProfitStatus.VALID,
            target_ready=True,
            sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        data_health=SimpleNamespace(is_usable=True),
        atlas=FakeAtlas(),
        open_paper_position_ids=set(),
    )


def make_manager(
    tmp_path,
    *,
    entry_mode: str = "LIMIT_AT_PREFERRED_ENTRY",
    portfolio_config: PortfolioConfig | None = None,
    trailing_enabled: bool = False,
    use_slippage: bool = False,
    slippage_rate: float = 0.0,
    max_trade_duration_minutes: int = 240,
) -> tuple[PaperTradeManager, AtlasRepository, PositionMonitor]:
    repository = AtlasRepository(tmp_path / "atlas.db")
    paper_config = PaperConfig(entry_mode=entry_mode, use_slippage=use_slippage)
    management = ManagementConfig(
        trailing_enabled=trailing_enabled,
        max_trade_duration_minutes=max_trade_duration_minutes,
    )
    broker = PaperBroker(
        config=paper_config,
        management=management,
        cost_engine=TradingCostEngine(),
        slippage_rate=slippage_rate,
    )
    monitor = PositionMonitor(broker=broker, management=management)
    portfolio = PortfolioRiskManager(
        config=portfolio_config or PortfolioConfig(),
        correlation_groups=CorrelationGroupsConfig(),
        repository=repository,
    )
    return (
        PaperTradeManager(
            broker=broker,
            monitor=monitor,
            portfolio=portfolio,
            repository=repository,
            notifier=NullNotifier(),
        ),
        repository,
        monitor,
    )


def test_non_trade_ready_context_never_creates_a_paper_trade(tmp_path) -> None:
    manager, repository, _ = make_manager(tmp_path)
    signal = make_signal()

    result = asyncio.run(
        manager.submit(
            signal,
            make_context(signal, SetupState.ARMED),
            timestamp=BASE_TIMESTAMP,
        )
    )

    assert result is None
    assert not repository.signal_exists(signal.signal_id)
    assert manager.open_trades() == ()


def test_invalid_validation_and_expired_signal_never_open(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    invalid_signal = make_signal(sequence_id="invalid")
    invalid_context = make_context(invalid_signal)
    invalid_context.validation_result.is_valid = False
    stale_signal = replace(make_signal(sequence_id="stale"), signal_age_bars=4)

    invalid_trade = asyncio.run(
        manager.submit(
            invalid_signal,
            invalid_context,
            timestamp=BASE_TIMESTAMP,
        )
    )
    stale_trade = asyncio.run(
        manager.submit(
            stale_signal,
            make_context(stale_signal),
            timestamp=BASE_TIMESTAMP,
        )
    )

    assert invalid_trade is None
    assert stale_trade is None


def test_signal_and_trade_are_atomically_deduplicated(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal()
    context = make_context(signal)

    first = asyncio.run(manager.submit(signal, context, timestamp=BASE_TIMESTAMP))
    duplicate = asyncio.run(
        manager.submit(signal, context, timestamp=BASE_TIMESTAMP + 1)
    )

    assert first is not None
    assert duplicate is None
    assert len(manager.open_trades()) == 1


def test_changed_entry_event_is_a_new_signal_but_sequence_trade_stays_unique(
    tmp_path,
) -> None:
    manager, repository, _ = make_manager(tmp_path)
    first = make_signal()
    changed = make_signal(entry_event_id="entry-2")

    asyncio.run(manager.submit(first, make_context(first), timestamp=BASE_TIMESTAMP))
    second_trade = asyncio.run(
        manager.submit(changed, make_context(changed), timestamp=BASE_TIMESTAMP + 1)
    )

    assert repository.signal_exists(changed.signal_id)
    assert second_trade is None
    assert len(manager.open_trades()) == 1


def test_pending_entry_fills_only_on_a_new_closed_candle(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None
    assert trade.status == PaperTradeStatus.PENDING_ENTRY

    same_candle = Candle(BASE_TIMESTAMP, 99, 101, 98, 100, 10, True)
    assert asyncio.run(manager.process_candle(signal.symbol, same_candle)) == ()

    future_candle = Candle(BASE_TIMESTAMP + 60_000, 99, 101, 98, 100, 10, True)
    updates = asyncio.run(manager.process_candle(signal.symbol, future_candle))

    assert updates[-1].status == PaperTradeStatus.ACTIVE
    assert updates[-1].simulated_fill_price == 100


def test_short_pending_entry_fills_and_keeps_short_geometry(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal(direction=TradeDirection.SHORT)
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None

    updates = asyncio.run(
        manager.process_candle(
            signal.symbol,
            Candle(BASE_TIMESTAMP + 60_000, 101, 102, 99, 100, 10, True),
        )
    )

    assert updates[-1].status == PaperTradeStatus.ACTIVE
    assert updates[-1].execution_stop > updates[-1].entry
    assert updates[-1].target < updates[-1].entry


def test_restart_restores_open_pending_trade_without_duplicate(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal()
    opened = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert opened is not None

    restarted, _, _ = make_manager(tmp_path)

    assert [trade.trade_id for trade in restarted.open_trades()] == [opened.trade_id]
    duplicate = asyncio.run(
        restarted.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP + 1_000)
    )
    assert duplicate is None


def test_default_paper_limits_allow_only_one_open_position(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signals = (
        make_signal(symbol="BTC-USDT-SWAP", sequence_id="btc"),
        make_signal(symbol="ETH-USDT-SWAP", sequence_id="eth"),
        make_signal(
            symbol="SOL-USDT-SWAP",
            sequence_id="sol",
            direction=TradeDirection.SHORT,
        ),
    )

    for index, signal in enumerate(signals):
        asyncio.run(
            manager.submit(
                signal,
                make_context(signal),
                timestamp=BASE_TIMESTAMP + index,
            )
        )

    assert {trade.symbol for trade in manager.open_trades()} == {"BTC-USDT-SWAP"}


def test_portfolio_correlation_limit_blocks_lower_ranked_signal(tmp_path) -> None:
    config = PortfolioConfig(
        max_open_positions=3,
        max_same_direction_positions=3,
        max_correlated_positions=1,
        max_correlated_risk_percent=0.5,
    )
    manager, _, _ = make_manager(tmp_path, portfolio_config=config)
    btc = make_signal(symbol="BTC-USDT-SWAP", sequence_id="btc")
    eth = make_signal(symbol="ETH-USDT-SWAP", sequence_id="eth")

    first = asyncio.run(
        manager.submit(btc, make_context(btc), timestamp=BASE_TIMESTAMP)
    )
    second = asyncio.run(
        manager.submit(eth, make_context(eth), timestamp=BASE_TIMESTAMP + 1)
    )

    assert first is not None
    assert second is None


def test_daily_limits_block_new_trade(tmp_path) -> None:
    manager, _, _ = make_manager(
        tmp_path,
        portfolio_config=PortfolioConfig(max_new_trades_per_day=1),
    )
    manager.portfolio.daily_state = DailyRiskState(
        day=manager.portfolio.daily_state.day,
        new_trades=1,
    )
    signal = make_signal()

    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )

    assert trade is None


def test_same_direction_and_total_risk_limits_are_never_exceeded(tmp_path) -> None:
    config = PortfolioConfig(
        max_open_positions=3,
        max_total_risk_percent=0.5,
        max_risk_per_trade_percent=0.5,
        max_same_direction_positions=1,
    )
    manager, _, _ = make_manager(tmp_path, portfolio_config=config)
    first = make_signal(symbol="BTC-USDT-SWAP", sequence_id="first")
    second = make_signal(symbol="DOGE-USDT-SWAP", sequence_id="second")

    asyncio.run(manager.submit(first, make_context(first), timestamp=BASE_TIMESTAMP))
    blocked = asyncio.run(
        manager.submit(
            second,
            make_context(second),
            timestamp=BASE_TIMESTAMP + 1,
        )
    )

    assert blocked is None
    assert sum(trade.risk_percent for trade in manager.open_trades()) <= 0.5


def test_conservative_intrabar_rule_uses_stop_before_target(tmp_path) -> None:
    manager, _, monitor = make_manager(tmp_path, entry_mode="MARKET_SIMULATION")
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None
    candle = Candle(BASE_TIMESTAMP + 60_000, 100, 113, 94, 105, 10, True)

    updated, events = monitor.update(trade, candle)

    assert updated.status == PaperTradeStatus.STOPPED
    assert updated.intrabar_ambiguity
    assert events[-1].event_type == "STOPPED"


def test_main_target_closes_active_trade(tmp_path) -> None:
    manager, _, monitor = make_manager(tmp_path, entry_mode="MARKET_SIMULATION")
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None

    updated, events = monitor.update(
        trade,
        Candle(BASE_TIMESTAMP + 60_000, 100, 113, 96, 112, 10, True),
    )

    assert updated.status == PaperTradeStatus.TARGET_HIT
    assert updated.realized_r > 0
    assert events[-1].event_type == "TARGET_HIT"


def test_pending_trade_expires_and_invalidates_without_retroactive_fill(
    tmp_path,
) -> None:
    manager, _, monitor = make_manager(tmp_path)
    signal = make_signal()
    pending = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert pending is not None
    invalidated, _ = monitor.update(
        pending,
        Candle(BASE_TIMESTAMP + 60_000, 96, 99, 93, 95, 10, True),
    )
    assert invalidated.status == PaperTradeStatus.INVALIDATED
    assert invalidated.simulated_fill_price is None

    expiry_manager, _, expiry_monitor = make_manager(tmp_path / "expiry")
    second = make_signal(sequence_id="expires")
    expiring = asyncio.run(
        expiry_manager.submit(second, make_context(second), timestamp=BASE_TIMESTAMP)
    )
    assert expiring is not None
    expired, _ = expiry_monitor.update(
        expiring,
        Candle(
            BASE_TIMESTAMP + 31 * 60_000,
            100,
            101,
            99,
            100,
            10,
            True,
        ),
    )
    assert expired.status == PaperTradeStatus.EXPIRED


def test_active_setup_invalidation_and_time_stop_are_terminal(tmp_path) -> None:
    manager, _, monitor = make_manager(
        tmp_path,
        entry_mode="MARKET_SIMULATION",
        max_trade_duration_minutes=1,
    )
    invalidation_signal = make_signal(sequence_id="invalidation")
    active = asyncio.run(
        manager.submit(
            invalidation_signal,
            make_context(invalidation_signal),
            timestamp=BASE_TIMESTAMP,
        )
    )
    assert active is not None
    active = replace(active, execution_stop=93)
    invalidated, _ = monitor.update(
        active,
        Candle(BASE_TIMESTAMP + 60_000, 100, 101, 93.5, 95, 10, True),
    )
    assert invalidated.status == PaperTradeStatus.INVALIDATED

    time_manager, _, time_monitor = make_manager(
        tmp_path / "time",
        entry_mode="MARKET_SIMULATION",
        max_trade_duration_minutes=1,
    )
    time_signal = make_signal(sequence_id="time-stop")
    timed = asyncio.run(
        time_manager.submit(
            time_signal,
            make_context(time_signal),
            timestamp=BASE_TIMESTAMP,
        )
    )
    assert timed is not None
    stopped, events = time_monitor.update(
        timed,
        Candle(BASE_TIMESTAMP + 60_000, 100, 104, 96, 101, 10, True),
    )
    assert stopped.status == PaperTradeStatus.EXPIRED
    assert events[-1].event_type == "TIME_STOP"


def test_fees_and_slippage_are_recorded_without_live_execution(tmp_path) -> None:
    manager, _, _ = make_manager(
        tmp_path,
        entry_mode="MARKET_SIMULATION",
        use_slippage=True,
        slippage_rate=0.001,
    )
    signal = make_signal()

    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )

    assert trade is not None
    assert trade.simulated_fill_price == 100.1
    assert trade.slippage > 0
    assert trade.estimated_costs > 0


def test_unclosed_candle_never_changes_position(tmp_path) -> None:
    manager, _, monitor = make_manager(tmp_path, entry_mode="MARKET_SIMULATION")
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None

    updated, events = monitor.update(
        trade,
        Candle(BASE_TIMESTAMP + 60_000, 100, 113, 94, 105, 10, False),
    )

    assert updated == trade
    assert events == ()


def test_partial_target_and_break_even_apply_for_future_candles(tmp_path) -> None:
    manager, _, monitor = make_manager(tmp_path, entry_mode="MARKET_SIMULATION")
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None

    updated, events = monitor.update(
        trade,
        Candle(BASE_TIMESTAMP + 60_000, 100, 105.5, 99, 105, 10, True),
    )

    assert updated.status == PaperTradeStatus.BREAK_EVEN
    assert updated.remaining_quantity == 0.75
    assert updated.execution_stop == 100
    assert {event.event_type for event in events} == {"PARTIAL_TP", "BREAK_EVEN"}


def test_paper_trade_mapping_roundtrip_is_restart_safe(tmp_path) -> None:
    manager, repository, _ = make_manager(tmp_path)
    signal = make_signal()
    opened = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert opened is not None

    payload = repository.load_paper_trade_payloads()[0]
    restored = type(opened).from_mapping(payload)

    assert restored == opened
    assert restored.partial_targets == opened.partial_targets


def test_manual_pending_cancel_has_no_synthetic_loss(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None

    closed = asyncio.run(
        manager.close(trade.trade_id, timestamp=BASE_TIMESTAMP + 60_000)
    )

    assert closed.status == PaperTradeStatus.CANCELLED
    assert closed.realized_pnl == 0
    assert closed.realized_r == 0


def test_trailing_stop_requires_a_confirmed_three_candle_swing(tmp_path) -> None:
    manager, _, monitor = make_manager(
        tmp_path,
        entry_mode="MARKET_SIMULATION",
        trailing_enabled=True,
    )
    signal = make_signal()
    trade = asyncio.run(
        manager.submit(signal, make_context(signal), timestamp=BASE_TIMESTAMP)
    )
    assert trade is not None
    candles = (
        Candle(BASE_TIMESTAMP + 60_000, 102, 104, 101, 103, 10, True),
        Candle(BASE_TIMESTAMP + 120_000, 103, 104.2, 100.5, 102, 10, True),
        Candle(BASE_TIMESTAMP + 180_000, 102, 104.4, 101.5, 104, 10, True),
    )

    updated = trade
    events = ()
    for candle in candles:
        updated, events = monitor.update(updated, candle)

    assert updated.status == PaperTradeStatus.TRAILING
    assert updated.execution_stop == 100.5
    assert events[-1].event_type == "TRAILING"


def test_concurrent_duplicate_signal_opens_at_most_one_trade(tmp_path) -> None:
    manager, _, _ = make_manager(tmp_path)
    signal = make_signal()
    context = make_context(signal)

    async def submit_concurrently():
        return await asyncio.gather(
            *(
                manager.submit(
                    signal,
                    context,
                    timestamp=BASE_TIMESTAMP + index,
                )
                for index in range(10)
            )
        )

    results = asyncio.run(submit_concurrently())

    assert sum(item is not None for item in results) == 1
    assert len(manager.open_trades()) == 1


def test_trade_geometry_properties_hold_for_long_and_short_signals(tmp_path) -> None:
    manager, _, _ = make_manager(
        tmp_path,
        entry_mode="MARKET_SIMULATION",
        portfolio_config=PortfolioConfig(max_open_positions=2),
    )
    for index, direction in enumerate((TradeDirection.LONG, TradeDirection.SHORT)):
        signal = make_signal(
            symbol=f"TEST{index}-USDT-SWAP",
            sequence_id=f"geometry-{index}",
            direction=direction,
        )
        trade = asyncio.run(
            manager.submit(
                signal,
                make_context(signal),
                timestamp=BASE_TIMESTAMP + index,
            )
        )
        assert trade is not None
        if direction == TradeDirection.LONG:
            assert trade.execution_stop < trade.entry < trade.target
        else:
            assert trade.target < trade.entry < trade.execution_stop
