from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal

import pytest

from engine.backtesting import TjrVideoEventBacktester
from engine.configuration import AtlasConfig, SessionsConfig
from engine.decision import TradeDirection
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.okx_demo import InstrumentRules
from engine.persistence import AtlasRepository
from engine.statistics import StatisticsEngine
from engine.timezones import resolve_timezone
from engine.tjr_models import (
    LiquidityDirection,
    LiquidityLevel,
    LiquidityLevelType,
    TjrPoiType,
    TjrStatus,
)
from engine.tjr_sessions import TjrSessionEngine
from engine.tjr_video_state import (
    InvalidVideoStateTransition,
    TjrVideoStateMachine,
)
from engine.tjr_video_strategy import (
    TjrVideoExactEngine,
    TjrVideoPoiEngine,
    TjrVideoReactionEngine,
    TjrVideoStructureEngine,
    TjrVideoSweepEngine,
    TjrVideoTradePlanEngine,
)
from engine.tjr_video_validation import (
    TjrVideoValidationEngine,
    VideoValidationInput,
)
from engine.trade_recap import TradeRecapEngine

NY = resolve_timezone("America/New_York")
STEP = 300_000


def ts(hour: int, minute: int = 0, *, day: int = 24) -> int:
    return int(datetime(2026, 7, day, hour, minute, tzinfo=NY).timestamp() * 1000)


def bar(
    index: int,
    open_: float,
    high: float,
    low: float,
    close: float,
    *,
    volume: float = 10,
    closed: bool = True,
) -> Candle:
    return Candle(ts(4) + index * STEP, open_, high, low, close, volume, closed)


def level(
    identifier: str,
    price: float,
    direction: LiquidityDirection,
    kind: LiquidityLevelType,
) -> LiquidityLevel:
    return LiquidityLevel(
        level_id=identifier,
        symbol="BTC-USDT-SWAP",
        price=price,
        direction=direction,
        level_type=kind,
        timeframe="1H",
        created_at=ts(3),
        session=None,
        origin_reference_time=ts(2),
        confirmation_timestamp=ts(3),
        source="CONFIRMED_1H_SWING",
    )


def long_candles(
    *, reaction_closed: bool = True, reaction_bullish: bool = True, volume: float = 10
) -> list[Candle]:
    reaction = (
        bar(5, 101.6, 103.2, 101.55, 103.0, volume=volume, closed=reaction_closed)
        if reaction_bullish
        else bar(5, 102.8, 103.0, 101.55, 101.7, volume=volume, closed=reaction_closed)
    )
    return [
        bar(0, 100, 101, 99, 100, volume=volume),
        bar(1, 100, 102, 99.5, 101, volume=volume),
        bar(2, 101, 101.5, 99.8, 100.5, volume=volume),
        bar(3, 100, 101, 97, 97.5, volume=volume),
        bar(4, 102, 104, 101.8, 103, volume=volume),
        reaction,
    ]


def short_candles(*, volume: float = 10) -> list[Candle]:
    return [
        bar(0, 100, 101, 99, 100, volume=volume),
        bar(1, 100, 100.5, 98, 99, volume=volume),
        bar(2, 99, 100.2, 98.5, 99.5, volume=volume),
        bar(3, 100, 103, 99, 102.5, volume=volume),
        bar(4, 98, 98.2, 96, 97, volume=volume),
        bar(5, 98.25, 98.3, 96.5, 97, volume=volume),
    ]


def long_levels(*, target_count: int = 2) -> tuple[LiquidityLevel, ...]:
    items = [
        level(
            "sell-1", 98, LiquidityDirection.SELL_SIDE, LiquidityLevelType.SWING_1H_LOW
        )
    ]
    for index, price in enumerate((106, 110)[:target_count], 1):
        items.append(
            level(
                f"buy-{index}",
                price,
                LiquidityDirection.BUY_SIDE,
                LiquidityLevelType.SWING_1H_HIGH,
            )
        )
    return tuple(items)


def short_levels() -> tuple[LiquidityLevel, ...]:
    return (
        level(
            "buy-1", 102, LiquidityDirection.BUY_SIDE, LiquidityLevelType.SWING_1H_HIGH
        ),
        level(
            "sell-1", 94, LiquidityDirection.SELL_SIDE, LiquidityLevelType.SWING_1H_LOW
        ),
        level(
            "sell-2", 90, LiquidityDirection.SELL_SIDE, LiquidityLevelType.SWING_4H_LOW
        ),
    )


def components(direction: TradeDirection = TradeDirection.LONG, *, volume: float = 10):
    config = AtlasConfig()
    candles = (
        long_candles(volume=volume)
        if direction == TradeDirection.LONG
        else short_candles(volume=volume)
    )
    levels = long_levels() if direction == TradeDirection.LONG else short_levels()
    sweep_engine = TjrVideoSweepEngine(TjrSessionEngine(config.sessions))
    sweep = sweep_engine.detect_all(levels, candles, consumed_level_ids=set())[0]
    mss = TjrVideoStructureEngine(config).detect_mss(sweep, candles)
    assert mss is not None
    poi = TjrVideoPoiEngine(config).detect(sweep=sweep, mss=mss, candles=candles[:5])
    assert poi is not None
    return config, candles, levels, sweep, mss, poi


class FixedLiquidity:
    def __init__(self, levels: tuple[LiquidityLevel, ...]) -> None:
        self.levels = levels

    def detect(self, *, symbol: str, market: MarketData, as_of: int):
        del symbol, market, as_of
        return self.levels


@pytest.mark.parametrize(
    ("direction", "expected_sweep"),
    [
        (TradeDirection.LONG, LiquidityDirection.SELL_SIDE),
        (TradeDirection.SHORT, LiquidityDirection.BUY_SIDE),
    ],
)
def test_valid_long_and_short_follow_video_sequence(direction, expected_sweep) -> None:
    config, candles, levels, sweep, mss, poi = components(direction)
    reaction, touched, invalidated = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles)
    assert sweep.direction == direction
    assert (
        next(
            item for item in levels if item.level_id == sweep.liquidity_level_id
        ).direction
        == expected_sweep
    )
    assert sweep.sweep_timestamp < mss.break_timestamp
    assert sweep.event_id == sweep.sweep_id
    assert sweep.penetration_points > 0
    assert sweep.timeframe == "5m" and sweep.status == "CONFIRMED"
    assert poi.created_at >= mss.break_timestamp
    assert reaction is not None and reaction.timestamp > poi.created_at
    assert touched and not invalidated


def test_body_sweep_needs_no_reclaim() -> None:
    config = AtlasConfig()
    levels = long_levels()
    candles = long_candles()
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        levels, candles[:4], consumed_level_ids=set()
    )[0]
    assert sweep.body_sweep
    assert sweep.sweep_kind == "BODY"
    assert sweep.candle.close < sweep.sweep_price


def test_multiple_same_side_levels_have_deterministic_primary() -> None:
    config = AtlasConfig()
    levels = (
        level(
            "asia-low", 98.5, LiquidityDirection.SELL_SIDE, LiquidityLevelType.ASIA_LOW
        ),
        level(
            "four-low",
            98,
            LiquidityDirection.SELL_SIDE,
            LiquidityLevelType.SWING_4H_LOW,
        ),
    )
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        levels, long_candles()[:4], consumed_level_ids=set()
    )[0]
    assert set(sweep.swept_level_ids) == {"asia-low", "four-low"}
    assert sweep.primary_sweep_level_id == "four-low"


def test_double_sided_sweep_is_ambiguous_and_not_emitted() -> None:
    engine = TjrVideoSweepEngine(TjrSessionEngine(SessionsConfig()))
    levels = (
        level(
            "high", 102, LiquidityDirection.BUY_SIDE, LiquidityLevelType.SWING_1H_HIGH
        ),
        level("low", 98, LiquidityDirection.SELL_SIDE, LiquidityLevelType.SWING_1H_LOW),
    )
    sweeps = engine.detect_all(
        levels, [bar(0, 100, 103, 97, 100)], consumed_level_ids=set()
    )
    assert sweeps == ()
    assert engine.ambiguous_events[0][0] == bar(0, 100, 103, 97, 100).timestamp


def test_full_engine_reports_double_sided_sweep_as_ambiguous() -> None:
    levels = (
        level(
            "high", 102, LiquidityDirection.BUY_SIDE, LiquidityLevelType.ONE_HOUR_HIGH
        ),
        level("low", 98, LiquidityDirection.SELL_SIDE, LiquidityLevelType.ONE_HOUR_LOW),
    )
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(levels)  # type: ignore[assignment]
    result = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": [bar(0, 100, 103, 97, 100)]}),
        as_of=bar(0, 100, 103, 97, 100).timestamp,
    )
    assert result.status == TjrStatus.AMBIGUOUS
    assert result.direction == TradeDirection.NONE
    assert "AMBIGUOUS_DOUBLE_SIDED_SWEEP" in result.warnings
    assert all(item.status == "AMBIGUOUS_SWEEP" for item in result.liquidity_levels)


def test_consumed_level_is_not_reused() -> None:
    engine = TjrVideoSweepEngine(TjrSessionEngine(SessionsConfig()))
    assert (
        engine.detect_all(long_levels(), long_candles(), consumed_level_ids={"sell-1"})
        == ()
    )


def test_liquidity_level_must_be_available_before_sweep() -> None:
    config = AtlasConfig()
    future = LiquidityLevel(
        level_id="future-low",
        symbol="BTC-USDT-SWAP",
        price=98,
        direction=LiquidityDirection.SELL_SIDE,
        level_type=LiquidityLevelType.ONE_HOUR_LOW,
        timeframe="1H",
        created_at=ts(3),
        session=None,
        confirmation_timestamp=ts(3),
        first_available_at=bar(3, 100, 101, 97, 97.5).timestamp + STEP,
    )
    assert future.confirmed_at == ts(3)
    assert future.source_event_id == future.level_id
    sweeps = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        (future,), long_candles()[:4], consumed_level_ids=set()
    )
    assert sweeps == ()


def test_sweep_without_mss_is_not_ready() -> None:
    config = AtlasConfig()
    candles = long_candles()[:4] + [bar(4, 100, 101, 99, 100)]
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    assert TjrVideoStructureEngine(config).detect_mss(sweep, candles) is None


def test_mss_before_sweep_is_not_reused() -> None:
    config = AtlasConfig()
    candles = long_candles()[:4]
    candles[2] = bar(2, 100, 104, 99, 103)
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    assert TjrVideoStructureEngine(config).detect_mss(sweep, candles) is None


def test_wick_only_structure_break_is_not_mss() -> None:
    config = AtlasConfig()
    candles = long_candles()[:4] + [bar(4, 101, 105, 100, 101.5)]
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    assert TjrVideoStructureEngine(config).detect_mss(sweep, candles) is None


def test_mss_and_later_bos_are_distinct_events() -> None:
    config, candles, _, sweep, mss, _ = components()
    later = candles + [bar(6, 103, 106, 102.5, 105)]
    bos = TjrVideoStructureEngine(config).detect_bos(mss, later)
    assert bos is not None
    assert mss.event_type == "MSS" and bos.event_type == "BOS"
    assert bos.break_timestamp > mss.break_timestamp
    assert bos.bos_id != mss.mss_id


def test_fvg_is_selected_first_and_is_not_from_before_mss() -> None:
    _, candles, _, sweep, mss, poi = components()
    assert poi.primary_type == TjrPoiType.FVG
    assert poi.created_at >= mss.break_timestamp > sweep.sweep_timestamp
    assert poi.sequence_id == sweep.sequence_id


def test_invalidated_fvg_falls_back_to_active_orderblock() -> None:
    config, candles, _, sweep, mss, _ = components()
    candles[5] = bar(5, 101.7, 101.8, 100, 100.5)
    poi = TjrVideoPoiEngine(config).detect(
        sweep=sweep,
        mss=mss,
        candles=candles,
    )
    assert poi is not None
    assert poi.primary_type == TjrPoiType.ORDERBLOCK


def test_orderblock_is_last_opposite_of_three_before_mss() -> None:
    config = AtlasConfig()
    candles = long_candles()
    candles[4] = bar(4, 101, 104, 100, 103)  # no bullish FVG
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    mss = TjrVideoStructureEngine(config).detect_mss(sweep, candles)
    assert mss is not None
    poi = TjrVideoPoiEngine(config).detect(
        sweep=sweep,
        mss=mss,
        candles=candles[:5],
    )
    assert poi is not None and poi.primary_type == TjrPoiType.ORDERBLOCK
    assert poi.full_candle_lower is not None and poi.body_lower is not None
    assert poi.created_at == mss.break_timestamp


def test_orderblock_reaction_can_create_valid_trade() -> None:
    candles = long_candles()
    candles[4] = bar(4, 101, 104, 100, 103)
    candles[5] = bar(5, 100.2, 103, 100, 102.5)
    levels = long_levels(target_count=0) + (
        level(
            "buy-1",
            110,
            LiquidityDirection.BUY_SIDE,
            LiquidityLevelType.ONE_HOUR_HIGH,
        ),
        level(
            "buy-2",
            116,
            LiquidityDirection.BUY_SIDE,
            LiquidityLevelType.FOUR_HOUR_HIGH,
        ),
    )
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(levels)  # type: ignore[assignment]

    result = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": candles}),
        as_of=candles[-1].timestamp,
    )

    assert result.status == TjrStatus.TRADE_READY
    assert result.sequence is not None and result.sequence.poi is not None
    assert result.sequence.poi.primary_type == TjrPoiType.ORDERBLOCK


def test_fibonacci_is_fallback_when_no_fvg_or_opposite_candle() -> None:
    config = AtlasConfig()
    candles = [
        bar(0, 99, 101, 99, 100),
        bar(1, 100, 102, 99.5, 101),
        bar(2, 100, 101.5, 99.8, 101),
        bar(3, 97, 101, 96, 100),
        bar(4, 101, 104, 100, 103),
    ]
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    mss = TjrVideoStructureEngine(config).detect_mss(sweep, candles)
    assert mss is not None
    poi = TjrVideoPoiEngine(config).detect(sweep=sweep, mss=mss, candles=candles)
    assert poi is not None and poi.primary_type == TjrPoiType.FIBONACCI_50
    expected = (sweep.sweep_extreme + mss.impulse_extreme) / 2
    assert poi.midpoint == pytest.approx(expected)


def test_fibonacci_reaction_must_close_back_across_midpoint() -> None:
    config = AtlasConfig()
    candles = [
        bar(0, 99, 101, 99, 100),
        bar(1, 100, 102, 99.5, 101),
        bar(2, 100, 101.5, 99.8, 101),
        bar(3, 97, 101, 96, 100),
        bar(4, 101, 104, 100, 103),
    ]
    sweep = TjrVideoSweepEngine(TjrSessionEngine(config.sessions)).detect_all(
        long_levels(), candles, consumed_level_ids=set()
    )[0]
    mss = TjrVideoStructureEngine(config).detect_mss(sweep, candles)
    assert mss is not None
    poi = TjrVideoPoiEngine(config).detect(sweep=sweep, mss=mss, candles=candles)
    assert poi is not None and poi.primary_type == TjrPoiType.FIBONACCI_50
    reaction_engine = TjrVideoReactionEngine(config, TjrSessionEngine(config.sessions))

    below_midpoint = bar(5, 99.996, 100.01, 99.99, 99.999)
    reaction, touched, invalidated = reaction_engine.detect(
        sweep=sweep,
        mss=mss,
        poi=poi,
        candles=candles + [below_midpoint],
    )
    assert reaction is None and touched and not invalidated

    above_midpoint = bar(5, 99.996, 100.02, 99.99, 100.01)
    reaction, _, _ = reaction_engine.detect(
        sweep=sweep,
        mss=mss,
        poi=poi,
        candles=candles + [above_midpoint],
    )
    assert reaction is not None


def test_fibonacci_reaction_can_create_valid_trade() -> None:
    candles = [
        bar(0, 99, 101, 99, 100),
        bar(1, 100, 102, 99.5, 101),
        bar(2, 100, 101.5, 99.8, 101),
        bar(3, 97, 101, 96, 100),
        bar(4, 101, 104, 100, 103),
        bar(5, 99.996, 100.8, 99.99, 100.5),
    ]
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(long_levels())  # type: ignore[assignment]

    result = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": candles}),
        as_of=candles[-1].timestamp,
    )

    assert result.status == TjrStatus.TRADE_READY
    assert result.sequence is not None and result.sequence.poi is not None
    assert result.sequence.poi.primary_type == TjrPoiType.FIBONACCI_50


@pytest.mark.parametrize(
    ("closed", "bullish"),
    [(False, True), (True, False)],
)
def test_poi_without_closed_directional_reaction_has_no_entry(closed, bullish) -> None:
    config, candles, _, sweep, mss, poi = components()
    changed = long_candles(reaction_closed=closed, reaction_bullish=bullish)
    reaction, _, _ = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=changed)
    assert reaction is None


def test_bullish_reaction_at_short_poi_cannot_create_short_entry() -> None:
    config, candles, _, sweep, mss, poi = components(TradeDirection.SHORT)
    candles[5] = bar(5, 97, 98.3, 96.5, 98.25)
    reaction, touched, invalidated = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles)
    assert reaction is None and touched and not invalidated


def test_asia_reaction_cannot_create_new_entry() -> None:
    config, candles, _, sweep, mss, poi = components()
    asia = Candle(ts(20), 101.6, 103.2, 101.55, 103.0, 10, True)
    reaction, touched, invalidated = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles[:5] + [asia])
    assert reaction is None and touched and not invalidated


def test_closed_session_keeps_candidate_but_never_confirms_entry() -> None:
    shifted = [
        Candle(
            ts(20) + index * STEP,
            candle.open,
            candle.high,
            candle.low,
            candle.close,
            candle.volume,
            candle.is_closed,
        )
        for index, candle in enumerate(long_candles())
    ]
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(long_levels())  # type: ignore[assignment]

    result = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": shifted}),
        as_of=shifted[-1].timestamp,
    )

    assert result.sequence is not None
    assert result.sequence.sweep is not None
    assert result.sequence.reaction is None
    assert not result.session.is_tradable
    assert not result.execution_permission


def test_volume_is_informational_and_decision_invariant() -> None:
    low = components(volume=1)
    high = components(volume=1_000_000)
    assert low[3].direction == high[3].direction
    assert low[4].break_timestamp == high[4].break_timestamp
    assert low[5].primary_type == high[5].primary_type
    assert low[3].volume != high[3].volume


def test_high_volume_without_sweep_is_no_setup() -> None:
    engine = TjrVideoSweepEngine(TjrSessionEngine(SessionsConfig()))
    candles = [bar(0, 100, 101, 99, 100, volume=9_999_999)]
    assert engine.detect_all(long_levels(), candles, consumed_level_ids=set()) == ()


def test_trade_plan_requires_two_preexisting_targets() -> None:
    config, candles, _, sweep, mss, poi = components()
    reaction, _, _ = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles)
    assert reaction is not None
    plan, status, _, _, failures = TjrVideoTradePlanEngine(config).build(
        symbol="BTC-USDT-SWAP",
        sweep=sweep,
        mss=mss,
        poi=poi,
        reaction=reaction,
        levels=long_levels(target_count=1),
        candles=candles,
        as_of=reaction.timestamp,
    )
    assert plan is None and status == TjrStatus.BLOCKED_BY_RISK
    assert "TWO_LIQUIDITY_TARGETS_AVAILABLE" in failures


def test_trade_plan_uses_tick_buffer_half_split_and_net_costs() -> None:
    config, candles, levels, sweep, mss, poi = components()
    reaction, _, _ = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles)
    assert reaction is not None
    plan, status, _, passed, failed = TjrVideoTradePlanEngine(config).build(
        symbol="BTC-USDT-SWAP",
        sweep=sweep,
        mss=mss,
        poi=poi,
        reaction=reaction,
        levels=levels,
        candles=candles,
        as_of=reaction.timestamp,
        tick_size=0.5,
    )
    assert plan is not None and status == TjrStatus.TRADE_READY and not failed
    assert plan.tick_size == 0.5 and plan.stop_buffer_ticks == 2
    assert plan.tp1_fraction == plan.tp2_fraction == 0.5
    assert plan.net_rr_tp1 < plan.gross_rr_tp1
    assert "POSITION_SPLIT_50_50" in passed


def test_stale_reaction_blocks_execution_but_keeps_strategy_match() -> None:
    config, candles, levels, sweep, mss, poi = components()
    reaction, _, _ = TjrVideoReactionEngine(
        config, TjrSessionEngine(config.sessions)
    ).detect(sweep=sweep, mss=mss, poi=poi, candles=candles)
    assert reaction is not None
    plan, status, _, _, failures = TjrVideoTradePlanEngine(config).build(
        symbol="BTC-USDT-SWAP",
        sweep=sweep,
        mss=mss,
        poi=poi,
        reaction=reaction,
        levels=levels,
        candles=candles,
        as_of=reaction.timestamp + 2 * STEP,
    )
    assert plan is not None and plan.strategy_match
    assert status == TjrStatus.BLOCKED_BY_RISK
    assert "SIGNAL_FRESH" in failures


def test_full_engine_trade_ready_and_1m_data_does_not_change_result() -> None:
    levels = long_levels()
    candles = long_candles()
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(levels)  # type: ignore[assignment]
    market = MarketData({"5m": candles, "1m": [bar(5, 1, 999, 0.1, 500)]})
    first = engine.evaluate(
        symbol="BTC-USDT-SWAP", market=market, as_of=candles[-1].timestamp
    )
    second = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": candles}),
        as_of=candles[-1].timestamp,
    )
    assert first.status == second.status == TjrStatus.TRADE_READY
    assert first.sequence_id == second.sequence_id
    assert first.strategy_match and first.execution_permission
    assert first.sequence is not None and first.sequence.poi is not None
    assert first.sequence.poi.first_touch_at == candles[-1].timestamp
    assert 0 < first.sequence.poi.mitigation_percent < 100


def test_unhealthy_market_data_blocks_video_engine() -> None:
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(long_levels())  # type: ignore[assignment]
    result = engine.evaluate(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": long_candles()}),
        as_of=long_candles()[-1].timestamp,
        data_healthy=False,
    )
    assert result.status == TjrStatus.DATA_UNHEALTHY
    assert not result.execution_permission


def test_event_backtester_uses_next_candle_open_and_tp1_before_break_even() -> None:
    candles = long_candles() + [
        bar(6, 103, 104, 102.5, 103.5),
        bar(7, 103.5, 106.5, 102.5, 106),
        bar(8, 105, 105.5, 102.9, 103),
    ]
    engine = TjrVideoExactEngine(AtlasConfig())
    engine.liquidity = FixedLiquidity(long_levels())  # type: ignore[assignment]
    trades = TjrVideoEventBacktester(engine).run(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": candles}),
    )
    assert len(trades) == 1
    trade = trades[0]
    assert trade.entry_timestamp == candles[6].timestamp
    assert trade.entry == candles[6].open
    assert trade.status == "PARTIAL_WIN_BE"
    assert trade.exit_timestamp == candles[8].timestamp


def test_instrument_size_must_split_exactly_half_after_rounding() -> None:
    rules = InstrumentRules(
        "BTC-USDT-SWAP", Decimal("0.1"), Decimal("1"), Decimal("1"), Decimal("1")
    )
    assert rules.normalize_and_split_half(2) == (
        Decimal("2"),
        Decimal("1"),
        Decimal("1"),
    )
    with pytest.raises(ValueError):
        rules.normalize_and_split_half(3)


def all_validation_facts(**overrides: bool) -> VideoValidationInput:
    values = {name: True for name in VideoValidationInput.__dataclass_fields__}
    values.update(overrides)
    return VideoValidationInput(**values)


def test_strategy_match_and_execution_permission_are_separate() -> None:
    result = TjrVideoValidationEngine().validate(
        all_validation_facts(net_rr_sufficient=False)
    )
    assert result.strategy_match.is_match
    assert not result.execution_permission.is_permitted
    assert "WEIGHTED_NET_RR_SUFFICIENT" in result.failed_checks


def test_every_checklist_failure_fails_closed() -> None:
    validation = TjrVideoValidationEngine()
    for field in VideoValidationInput.__dataclass_fields__:
        result = validation.validate(all_validation_facts(**{field: False}))
        assert not result.is_valid, field


def test_state_machine_accepts_full_lifecycle_and_rejects_jump() -> None:
    machine = TjrVideoStateMachine()
    path = (
        TjrStatus.NO_SETUP,
        TjrStatus.WAITING_SESSION,
        TjrStatus.WAITING_SWEEP,
        TjrStatus.SWEEP_DETECTED,
        TjrStatus.WAITING_MSS,
        TjrStatus.MSS_CONFIRMED,
        TjrStatus.WAITING_POI,
        TjrStatus.POI_AVAILABLE,
        TjrStatus.WAITING_REACTION,
        TjrStatus.ENTRY_READY,
        TjrStatus.TRADE_READY,
        TjrStatus.ENTRY_SUBMITTING,
        TjrStatus.POSITION_ACTIVE,
        TjrStatus.TP1_PENDING,
        TjrStatus.TP1_FILLED,
        TjrStatus.BREAK_EVEN_PENDING,
        TjrStatus.BREAK_EVEN_ACTIVE,
        TjrStatus.TP2_PENDING,
        TjrStatus.TP2_FILLED,
        TjrStatus.POSITION_CLOSED,
    )
    for index, (previous, current) in enumerate(zip(path, path[1:])):
        event = machine.transition(
            sequence_id="seq",
            previous=previous,
            current=current,
            timestamp=index,
            reason="test",
            trade_id="trade" if current == TjrStatus.ENTRY_SUBMITTING else None,
            triggering_event="TEST_EVENT",
        )
        assert event.accepted and len(event.audit_id) == 64
        assert event.triggering_event == "TEST_EVENT"
    with pytest.raises(InvalidVideoStateTransition):
        machine.transition(
            sequence_id="other",
            previous=TjrStatus.WAITING_SWEEP,
            current=TjrStatus.TRADE_READY,
            timestamp=99,
            reason="jump",
        )
    assert not machine.audit_log[-1].accepted


def test_persistent_reservation_blocks_symbol_and_sequence(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    assert repository.reserve_execution(
        reservation_id="one",
        sequence_id="seq-1",
        symbol="SOL-USDT-SWAP",
        mode="PAPER",
        payload={},
    )
    assert not repository.reserve_execution(
        reservation_id="two",
        sequence_id="seq-2",
        symbol="SOL-USDT-SWAP",
        mode="PAPER",
        payload={},
    )
    assert not repository.reserve_execution(
        reservation_id="three",
        sequence_id="seq-1",
        symbol="BTC-USDT-SWAP",
        mode="PAPER",
        payload={},
    )


def test_trade_recaps_are_unique_and_immutable(tmp_path) -> None:
    database = tmp_path / "atlas.db"
    repository = AtlasRepository(database)
    payload = {
        "trade_id": "trade-1",
        "sequence_id": "seq-1",
        "symbol": "BTC-USDT-SWAP",
        "closed_at": 1,
    }
    assert repository.save_trade_recap(
        recap_id="recap-1",
        trade_id="trade-1",
        sequence_id="seq-1",
        symbol="BTC-USDT-SWAP",
        closed_at=1,
        payload=payload,
    )
    assert not repository.save_trade_recap(
        recap_id="recap-2",
        trade_id="trade-1",
        sequence_id="seq-1",
        symbol="BTC-USDT-SWAP",
        closed_at=2,
        payload=payload,
    )
    with sqlite3.connect(database) as connection, pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE trade_recaps SET closed_at = 2 WHERE recap_id = 'recap-1'"
        )


def test_result_classification_and_statistics_epsilon() -> None:
    assert TradeRecapEngine.classify_result(-1.0, "stopped") == "LOSS"
    assert TradeRecapEngine.classify_result(0.0, "break_even_exit") == "BREAKEVEN"
    assert TradeRecapEngine.classify_result(0.5, "break_even_exit") == "PARTIAL_WIN_BE"
    assert TradeRecapEngine.classify_result(2.0, "closed_tp2") == "FULL_WIN"
    assert (
        TradeRecapEngine.classify_result(-0.25, "stopped", tp1_hit=True)
        == "PARTIAL_WIN_LOSS"
    )
    assert TradeRecapEngine.classify_result(0.5, "manual_close") == "MANUAL_CLOSE"
    rows = (
        {"closed_at": 1, "realized_r": 2.0, "symbol": "BTC"},
        {"closed_at": 2, "realized_r": -1.0, "symbol": "BTC"},
        {"closed_at": 3, "realized_r": 1e-7, "symbol": "ETH"},
    )
    result = StatisticsEngine().calculate(rows)
    assert result.closed_trades == 3
    assert result.wins == 1 and result.losses == 1 and result.break_evens == 1
    assert result.win_rate_percent == pytest.approx(100 / 3)
    assert result.total_r == pytest.approx(1.0000001)


def test_statistics_separates_net_gross_break_even_and_management_hits() -> None:
    rows = (
        {
            "closed_at": 1,
            "realized_r": 2.0,
            "gross_r": 2.2,
            "realized_pnl_usdt": 200.0,
            "result_class": "FULL_WIN",
            "fees_usdt": 2.0,
            "slippage_usdt": 1.0,
            "holding_duration_ms": 60_000,
            "tp1_hit": True,
            "tp2_hit": True,
            "break_even_after_tp1": False,
            "setup_quality": 90,
            "trade_readiness": 100,
        },
        {
            "closed_at": 2,
            "realized_r": -1.0,
            "gross_r": -0.8,
            "realized_pnl_usdt": -100.0,
            "result_class": "LOSS",
            "fees_usdt": 2.0,
            "slippage_usdt": 1.0,
            "holding_duration_ms": 120_000,
            "tp1_hit": False,
            "tp2_hit": False,
            "break_even_after_tp1": False,
            "setup_quality": 70,
            "trade_readiness": 100,
        },
        {
            "closed_at": 3,
            "realized_r": 1e-7,
            "gross_r": 0.2,
            "realized_pnl_usdt": 0.0,
            "result_class": "PARTIAL_WIN_BE",
            "fees_usdt": 1.0,
            "slippage_usdt": 0.5,
            "holding_duration_ms": 180_000,
            "tp1_hit": True,
            "tp2_hit": False,
            "break_even_after_tp1": True,
            "setup_quality": 80,
            "trade_readiness": 100,
        },
    )

    result = StatisticsEngine().calculate(rows)

    assert result.win_rate_excluding_break_even_percent == pytest.approx(50.0)
    assert result.win_rate_including_break_even_percent == pytest.approx(100 / 3)
    assert result.full_wins == 1 and result.partial_win_break_evens == 1
    assert result.total_gross_r == pytest.approx(1.6)
    assert result.total_net_r == pytest.approx(1.0000001)
    assert result.max_drawdown_usdt == pytest.approx(100.0)
    assert result.total_fees_usdt == pytest.approx(5.0)
    assert result.total_slippage_usdt == pytest.approx(2.5)
    assert result.average_holding_duration_seconds == pytest.approx(120.0)
    assert result.tp1_hit_rate_percent == pytest.approx(200 / 3)
    assert result.tp2_hit_rate_percent == pytest.approx(100 / 3)
    assert result.break_even_after_tp1_percent == pytest.approx(50.0)
    assert result.by_weekday and result.by_month
