from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from engine.configuration import AtlasConfig, SessionsConfig, StrategyConfig
from engine.decision import TradeDirection
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.timezones import resolve_timezone
from engine.tjr_models import (
    DisplacementMetrics,
    LiquidityDirection,
    LiquidityLevel,
    LiquidityLevelType,
    SessionName,
    TjrMss,
    TjrPoi,
    TjrPoiType,
    TjrReaction,
    TjrStatus,
    TjrSweep,
)
from engine.tjr_sessions import TjrSessionEngine
from engine.tjr_strategy import (
    TjrExactEngine,
    TjrLiquidityEngine,
    TjrMssEngine,
    TjrPoiEngine,
    TjrReactionEngine,
    TjrSweepEngine,
    TjrTradePlanEngine,
)

NY = resolve_timezone("America/New_York")


def timestamp(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=NY).timestamp() * 1000)


def candle(
    minute: int,
    open_: float,
    high: float,
    low: float,
    close: float,
    *,
    day: int = 24,
) -> Candle:
    return Candle(
        timestamp=timestamp(2026, 7, day, 8, minute),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=100,
        is_closed=True,
    )


def liquidity_level(
    *,
    direction: LiquidityDirection,
    price: float,
    level_id: str = "level-1",
    level_type: LiquidityLevelType = LiquidityLevelType.OLD_LOW,
) -> LiquidityLevel:
    return LiquidityLevel(
        level_id=level_id,
        symbol="BTC-USDT-SWAP",
        price=price,
        direction=direction,
        level_type=level_type,
        timeframe="5m",
        created_at=timestamp(2026, 7, 24, 7, 0),
        session=None,
    )


def sequence_parts(direction: TradeDirection = TradeDirection.LONG):
    level = liquidity_level(
        direction=(
            LiquidityDirection.SELL_SIDE
            if direction == TradeDirection.LONG
            else LiquidityDirection.BUY_SIDE
        ),
        price=96 if direction == TradeDirection.LONG else 104,
    )
    sweep_candle = (
        candle(0, 98, 99, 95, 97)
        if direction == TradeDirection.LONG
        else candle(0, 102, 105, 101, 103)
    )
    sequence_id = f"seq-{direction.value}"
    sweep = TjrSweep(
        sweep_id="sweep-1",
        liquidity_level_id=level.level_id,
        sweep_price=level.price,
        sweep_extreme=(95 if direction == TradeDirection.LONG else 105),
        sweep_timestamp=sweep_candle.timestamp,
        confirmation_timestamp=sweep_candle.timestamp,
        direction=direction,
        sequence_id=sequence_id,
        candle=sweep_candle,
        body_sweep=False,
    )
    mss_candle = (
        candle(10, 100, 105, 100, 104)
        if direction == TradeDirection.LONG
        else candle(10, 100, 100, 95, 96)
    )
    displacement = DisplacementMetrics(0.8, 1.2, 0.2, 2.0, 4.0, 5.0, True)
    mss = TjrMss(
        mss_id="mss-1",
        sequence_id=sequence_id,
        direction=direction,
        structure_price=102 if direction == TradeDirection.LONG else 98,
        structure_timestamp=timestamp(2026, 7, 24, 7, 30),
        break_timestamp=mss_candle.timestamp,
        impulse_extreme=105 if direction == TradeDirection.LONG else 95,
        displacement=displacement,
        candle=mss_candle,
    )
    poi = TjrPoi(
        poi_id="poi-1",
        sequence_id=sequence_id,
        poi_types=(TjrPoiType.FVG,),
        lower=99,
        upper=101,
        midpoint=100,
        created_at=mss.break_timestamp,
        confluence_rank=1,
    )
    reaction_candle = (
        candle(15, 99.5, 103, 99.2, 102)
        if direction == TradeDirection.LONG
        else candle(15, 100.5, 100.8, 97, 98)
    )
    reaction = TjrReaction(
        reaction_id="reaction-1",
        sequence_id=sequence_id,
        direction=direction,
        timestamp=reaction_candle.timestamp,
        body_to_range=0.7,
        candle=reaction_candle,
    )
    return level, sweep, mss, poi, reaction


def test_default_strategy_is_video_exact_and_legacy_can_be_selected() -> None:
    assert AtlasConfig().strategy.active == "TJR_VIDEO_EXACT_V1"
    assert (
        AtlasConfig(strategy=StrategyConfig(active="LEGACY_ATLAS")).strategy.active
        == "LEGACY_ATLAS"
    )
    with pytest.raises(ValueError):
        StrategyConfig(active="UNKNOWN")


def test_flat_tjr_displacement_config_shape_is_supported() -> None:
    config = AtlasConfig.from_mapping(
        {
            "strategy": {
                "active": "TJR_EXACT",
                "tjr_exact": {
                    "atr_period": 21,
                    "body_to_range_min": 0.7,
                    "body_to_atr_min": 0.9,
                    "close_beyond_structure_atr_min": 0.1,
                },
            }
        }
    )
    assert config.tjr_exact.displacement.atr_period == 21
    assert config.tjr_exact.displacement.body_to_range_min == 0.7


def test_session_engine_is_dst_safe_and_blocks_asia() -> None:
    engine = TjrSessionEngine(SessionsConfig())
    winter = engine.state(timestamp(2026, 1, 15, 8))
    summer = engine.state(timestamp(2026, 7, 15, 8))
    asia = engine.state(timestamp(2026, 7, 15, 20))

    assert winter.session == SessionName.NEW_YORK
    assert summer.session == SessionName.NEW_YORK
    assert winter.is_tradable and summer.is_tradable
    assert "EST" in winter.new_york_time
    assert "EDT" in summer.new_york_time
    assert asia.session == SessionName.ASIA
    assert not asia.is_tradable


def test_sweep_maps_sell_side_to_long_and_buy_side_to_short() -> None:
    sessions = TjrSessionEngine(SessionsConfig())
    engine = TjrSweepEngine(sessions)
    sell_side = liquidity_level(direction=LiquidityDirection.SELL_SIDE, price=96)
    buy_side = liquidity_level(
        direction=LiquidityDirection.BUY_SIDE,
        price=104,
        level_id="level-2",
        level_type=LiquidityLevelType.OLD_HIGH,
    )
    candles = [
        candle(0, 98, 99, 95, 97),
        candle(5, 102, 105, 101, 103),
    ]

    sweeps = engine.detect_all((sell_side, buy_side), candles, consumed_level_ids=set())

    assert {item.direction for item in sweeps} == {
        TradeDirection.LONG,
        TradeDirection.SHORT,
    }
    assert all(item.confirmation_timestamp >= item.sweep_timestamp for item in sweeps)


def test_body_sweep_needs_a_later_reclaim() -> None:
    engine = TjrSweepEngine(TjrSessionEngine(SessionsConfig()))
    level = liquidity_level(direction=LiquidityDirection.BUY_SIDE, price=104)
    no_reclaim = [candle(0, 103, 106, 102, 105), candle(5, 105, 107, 104, 106)]
    reclaimed = no_reclaim + [candle(10, 105, 106, 102, 103)]

    assert not engine.detect_all((level,), no_reclaim, consumed_level_ids=set())
    result = engine.detect_all((level,), reclaimed, consumed_level_ids=set())
    assert result[0].body_sweep
    assert result[0].confirmation_timestamp == reclaimed[-1].timestamp


def test_no_level_break_is_no_sweep_and_consumed_level_is_not_reused() -> None:
    engine = TjrSweepEngine(TjrSessionEngine(SessionsConfig()))
    level = liquidity_level(direction=LiquidityDirection.SELL_SIDE, price=96)
    no_break = [candle(0, 98, 99, 96, 97)]
    actual_break = [candle(0, 98, 99, 95, 97)]
    assert not engine.detect_all((level,), no_break, consumed_level_ids=set())
    assert not engine.detect_all(
        (level,), actual_break, consumed_level_ids={level.level_id}
    )


def test_mss_requires_close_break_and_aggressive_displacement() -> None:
    config = AtlasConfig()
    engine = TjrMssEngine(config)
    _, sweep, _, _, _ = sequence_parts(TradeDirection.LONG)
    start = timestamp(2026, 7, 24, 6, 30)
    candles = [
        Candle(start + index * 300_000, 99, 100, 98, 99, 100) for index in range(20)
    ]
    # Confirmed swing high before the sweep confirmation.
    candles[5] = Candle(candles[5].timestamp, 100, 103, 99, 101, 100)
    sweep = replace(
        sweep,
        sweep_timestamp=candles[15].timestamp,
        confirmation_timestamp=candles[15].timestamp,
        candle=candles[15],
    )
    candles[16] = Candle(candles[16].timestamp, 100, 104, 99, 102.8, 100)
    candles[17] = Candle(candles[17].timestamp, 100, 106, 99.5, 105, 100)

    result = engine.detect(sweep, candles)

    assert result is not None
    assert result.break_timestamp == candles[17].timestamp
    assert result.candle.close > result.structure_price
    assert result.displacement.is_aggressive


def test_bearish_mss_requires_close_and_displacement_after_sweep() -> None:
    engine = TjrMssEngine(AtlasConfig())
    _, sweep, _, _, _ = sequence_parts(TradeDirection.SHORT)
    start = timestamp(2026, 7, 24, 6, 30)
    candles = [
        Candle(start + index * 300_000, 100, 101, 99, 100, 100) for index in range(20)
    ]
    candles[5] = Candle(candles[5].timestamp, 99, 100, 97, 99, 100)
    sweep = replace(
        sweep,
        sweep_timestamp=candles[15].timestamp,
        confirmation_timestamp=candles[15].timestamp,
        candle=candles[15],
    )
    candles[16] = Candle(candles[16].timestamp, 100, 101, 98, 99, 100)
    candles[17] = Candle(candles[17].timestamp, 100, 100.5, 93, 94, 100)
    result = engine.detect(sweep, candles)
    assert result is not None
    assert result.direction == TradeDirection.SHORT
    assert result.candle.close < result.structure_price


def test_wick_only_or_weak_displacement_is_not_mss() -> None:
    engine = TjrMssEngine(AtlasConfig())
    _, sweep, _, _, _ = sequence_parts(TradeDirection.SHORT)
    start = timestamp(2026, 7, 24, 6, 30)
    candles = [
        Candle(start + index * 300_000, 100, 101, 99, 100, 100) for index in range(20)
    ]
    candles[5] = Candle(candles[5].timestamp, 99, 100, 97, 99, 100)
    sweep = replace(
        sweep,
        sweep_timestamp=candles[15].timestamp,
        confirmation_timestamp=candles[15].timestamp,
        candle=candles[15],
    )
    candles[17] = Candle(candles[17].timestamp, 97.4, 99, 94, 97.2, 100)
    assert engine.detect(sweep, candles) is None


@pytest.mark.parametrize("direction", [TradeDirection.LONG, TradeDirection.SHORT])
def test_poi_contains_impulse_fvg_orderblock_and_fibonacci(
    direction: TradeDirection,
) -> None:
    _, sweep, mss, _, _ = sequence_parts(direction)
    if direction == TradeDirection.LONG:
        middle = candle(5, 100, 100.2, 99, 99.5)
    else:
        middle = candle(5, 99, 101, 98.8, 100)
    detected = TjrPoiEngine(AtlasConfig()).detect(
        sweep=sweep,
        mss=mss,
        candles=[sweep.candle, middle, mss.candle],
    )
    assert detected is not None
    assert TjrPoiType.FVG in detected.poi_types
    assert TjrPoiType.ORDERBLOCK in detected.poi_types
    assert TjrPoiType.FIBONACCI_50 in detected.poi_types
    assert detected.sequence_id == sweep.sequence_id


def test_reaction_requires_touch_direction_and_body_ratio() -> None:
    config = AtlasConfig()
    engine = TjrReactionEngine(config)
    _, sweep, mss, poi, _ = sequence_parts(TradeDirection.LONG)
    weak = candle(15, 99.8, 101, 99.2, 100.1)
    strong = candle(20, 99.5, 103, 99.2, 102)

    result, touched, invalidated = engine.detect(
        sweep=sweep, mss=mss, poi=poi, candles=[weak, strong]
    )

    assert touched and not invalidated
    assert result is not None
    assert result.timestamp == strong.timestamp


def test_open_reaction_candle_is_ignored_and_touch_alone_is_not_entry() -> None:
    engine = TjrReactionEngine(AtlasConfig())
    _, sweep, mss, poi, _ = sequence_parts(TradeDirection.LONG)
    weak = candle(15, 99.8, 101, 99.2, 100.1)
    open_strong = replace(candle(20, 99.5, 103, 99.2, 102), is_closed=False)
    result, touched, invalidated = engine.detect(
        sweep=sweep, mss=mss, poi=poi, candles=[weak, open_strong]
    )
    assert result is None
    assert touched
    assert not invalidated


def test_poi_break_without_reaction_invalidates_sequence_step() -> None:
    engine = TjrReactionEngine(AtlasConfig())
    _, sweep, mss, poi, _ = sequence_parts(TradeDirection.LONG)
    invalid = candle(15, 100, 100.5, 97, 98)
    result, touched, invalidated = engine.detect(
        sweep=sweep, mss=mss, poi=poi, candles=[invalid]
    )
    assert result is None
    assert touched and invalidated


@pytest.mark.parametrize("direction", [TradeDirection.LONG, TradeDirection.SHORT])
def test_trade_plan_uses_two_liquidity_targets_and_cost_adjusted_rr(
    direction: TradeDirection,
) -> None:
    config = AtlasConfig()
    engine = TjrTradePlanEngine(config)
    _, sweep, mss, poi, reaction = sequence_parts(direction)
    if direction == TradeDirection.LONG:
        target_prices = (106, 110)
        target_direction = LiquidityDirection.BUY_SIDE
        level_type = LiquidityLevelType.OLD_HIGH
    else:
        target_prices = (94, 90)
        target_direction = LiquidityDirection.SELL_SIDE
        level_type = LiquidityLevelType.OLD_LOW
    levels = tuple(
        liquidity_level(
            direction=target_direction,
            price=price,
            level_id=f"target-{index}",
            level_type=level_type,
        )
        for index, price in enumerate(target_prices)
    )

    plan, status, _ = engine.build(
        symbol="BTC-USDT-SWAP",
        sweep=sweep,
        mss=mss,
        poi=poi,
        reaction=reaction,
        levels=levels,
        as_of=reaction.timestamp,
    )

    assert plan is not None
    assert status == TjrStatus.TRADE_READY
    assert plan.is_valid
    assert plan.net_rr_tp1 < plan.gross_rr_tp1
    assert plan.net_rr_tp2 < plan.gross_rr_tp2
    assert plan.weighted_net_rr >= config.tjr_exact.minimum_weighted_net_rr


def test_trade_plan_blocks_missing_second_target() -> None:
    engine = TjrTradePlanEngine(AtlasConfig())
    _, sweep, mss, poi, reaction = sequence_parts(TradeDirection.LONG)
    only_one = (
        liquidity_level(
            direction=LiquidityDirection.BUY_SIDE,
            price=110,
            level_id="only-target",
            level_type=LiquidityLevelType.OLD_HIGH,
        ),
    )
    plan, status, reason = engine.build(
        symbol="BTC-USDT-SWAP",
        sweep=sweep,
        mss=mss,
        poi=poi,
        reaction=reaction,
        levels=only_one,
        as_of=reaction.timestamp,
    )
    assert plan is None
    assert status == TjrStatus.NO_VALID_TARGETS
    assert "Zwei" in reason


def test_liquidity_pivots_exist_only_after_confirmation_candle() -> None:
    config = AtlasConfig()
    engine = TjrLiquidityEngine(config)
    base = timestamp(2026, 7, 24, 8)
    candles = [Candle(base + i * 300_000, 100, 101, 99, 100, 10) for i in range(8)]
    candles[3] = Candle(candles[3].timestamp, 100, 110, 99, 100, 10)
    market = MarketData({"5m": candles})

    before_confirmation = engine.detect(
        symbol="BTC-USDT-SWAP", market=market, as_of=candles[5].timestamp
    )
    after_confirmation = engine.detect(
        symbol="BTC-USDT-SWAP", market=market, as_of=candles[6].timestamp
    )

    assert not any(level.price == 110 for level in before_confirmation)
    confirmed = [level for level in after_confirmation if level.price == 110]
    assert confirmed
    assert confirmed[0].created_at == candles[6].timestamp


def test_completed_asia_range_becomes_liquidity_but_asia_is_not_traded() -> None:
    config = AtlasConfig()
    engine = TjrLiquidityEngine(config)
    asia_candles = [
        Candle(timestamp(2026, 7, 23, 18), 100, 105, 99, 102, 10),
        Candle(timestamp(2026, 7, 23, 23), 102, 104, 97, 100, 10),
        Candle(timestamp(2026, 7, 24, 2, 55), 100, 103, 98, 101, 10),
    ]
    as_of = timestamp(2026, 7, 24, 3)
    levels = engine.detect(
        symbol="BTC-USDT-SWAP",
        market=MarketData({"5m": asia_candles}),
        as_of=as_of,
    )
    assert any(
        level.level_type == LiquidityLevelType.ASIA_HIGH and level.price == 105
        for level in levels
    )
    assert any(
        level.level_type == LiquidityLevelType.ASIA_LOW and level.price == 97
        for level in levels
    )
    assert (
        not TjrSessionEngine(config.sessions)
        .state(timestamp(2026, 7, 23, 20))
        .is_tradable
    )


def test_outside_session_exact_engine_reports_session_closed() -> None:
    as_of = timestamp(2026, 7, 24, 20)
    market = MarketData({"5m": [Candle(as_of, 100, 101, 99, 100, 10, True)]})
    result = TjrExactEngine(AtlasConfig()).evaluate(
        symbol="BTC-USDT-SWAP", market=market, as_of=as_of
    )
    assert result.status == TjrStatus.SESSION_CLOSED
    assert not result.is_trade_ready


def test_session_timestamp_is_utc_roundtrip() -> None:
    engine = TjrSessionEngine(SessionsConfig())
    original = datetime(2026, 7, 24, 12, tzinfo=timezone.utc)
    assert engine.timestamp_ms(original) == int(original.timestamp() * 1000)
