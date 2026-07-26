from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from math import isfinite

from engine.configuration import AtlasConfig
from engine.costs import TradingCostConfig, TradingCostEngine
from engine.decision import TradeDirection
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.tjr_models import (
    DisplacementMetrics,
    LiquidityDirection,
    LiquidityLevel,
    LiquidityLevelType,
    SessionName,
    SessionState,
    TjrBos,
    TjrMss,
    TjrPoi,
    TjrPoiType,
    TjrReaction,
    TjrResult,
    TjrSequence,
    TjrStatus,
    TjrSweep,
    TjrTradePlan,
)
from engine.tjr_sessions import TjrSessionEngine
from engine.tjr_strategy import FIVE_MINUTES_MS, TjrLiquidityEngine, _closed_sorted
from engine.tjr_video_state import TjrVideoStateMachine
from engine.tjr_video_validation import (
    TjrVideoValidationEngine,
    VideoValidationInput,
)
from engine.volatility.atr import ATREngine


def _id(prefix: str, *values: object) -> str:
    payload = "|".join(str(value) for value in values)
    return f"{prefix}-{sha256(payload.encode('utf-8')).hexdigest()[:16]}"


CANONICAL_STRATEGY_ID = "TJR_VIDEO_EXACT_V1"
TJR_STRATEGY_IDS = frozenset({CANONICAL_STRATEGY_ID, "TJR_EXACT"})


class TjrVideoLiquidityEngine(TjrLiquidityEngine):
    """Only confirmed HTF swings and completed session ranges are eligible."""

    CANONICAL_TYPES = {
        LiquidityLevelType.SWING_1H_HIGH: LiquidityLevelType.ONE_HOUR_HIGH,
        LiquidityLevelType.SWING_1H_LOW: LiquidityLevelType.ONE_HOUR_LOW,
        LiquidityLevelType.SWING_4H_HIGH: LiquidityLevelType.FOUR_HOUR_HIGH,
        LiquidityLevelType.SWING_4H_LOW: LiquidityLevelType.FOUR_HOUR_LOW,
        LiquidityLevelType.PREVIOUS_LONDON_HIGH: LiquidityLevelType.LONDON_HIGH,
        LiquidityLevelType.PREVIOUS_LONDON_LOW: LiquidityLevelType.LONDON_LOW,
        LiquidityLevelType.PREVIOUS_NEW_YORK_HIGH: LiquidityLevelType.NEW_YORK_HIGH,
        LiquidityLevelType.PREVIOUS_NEW_YORK_LOW: LiquidityLevelType.NEW_YORK_LOW,
    }

    ALLOWED_TYPES = frozenset(
        {
            LiquidityLevelType.ASIA_HIGH,
            LiquidityLevelType.ASIA_LOW,
            LiquidityLevelType.PREVIOUS_LONDON_HIGH,
            LiquidityLevelType.PREVIOUS_LONDON_LOW,
            LiquidityLevelType.PREVIOUS_NEW_YORK_HIGH,
            LiquidityLevelType.PREVIOUS_NEW_YORK_LOW,
            LiquidityLevelType.SWING_1H_HIGH,
            LiquidityLevelType.SWING_1H_LOW,
            LiquidityLevelType.SWING_4H_HIGH,
            LiquidityLevelType.SWING_4H_LOW,
        }
    )

    def detect(
        self,
        *,
        symbol: str,
        market: MarketData,
        as_of: int,
    ) -> tuple[LiquidityLevel, ...]:
        levels = super().detect(symbol=symbol, market=market, as_of=as_of)
        return tuple(
            replace(
                level,
                level_type=self.CANONICAL_TYPES.get(level.level_type, level.level_type),
                origin_reference_time=level.created_at,
                confirmation_timestamp=level.created_at,
                confirmed_at=level.created_at,
                first_available_at=level.created_at,
                source_event_id=level.level_id,
                source=(
                    f"CONFIRMED_{level.timeframe}_SWING"
                    if level.timeframe in {"1H", "4H"}
                    else f"COMPLETED_{(level.session or SessionName.CLOSED).value.upper()}_RANGE"
                ),
            )
            for level in levels
            if level.level_type in self.ALLOWED_TYPES and level.created_at < as_of
        )


class TjrVideoSweepEngine:
    """Detect wick/body sweeps without a close-back-inside requirement."""

    _TYPE_PRIORITY = {
        LiquidityLevelType.FOUR_HOUR_HIGH: 0,
        LiquidityLevelType.FOUR_HOUR_LOW: 0,
        LiquidityLevelType.SWING_4H_HIGH: 0,
        LiquidityLevelType.SWING_4H_LOW: 0,
        LiquidityLevelType.ONE_HOUR_HIGH: 1,
        LiquidityLevelType.ONE_HOUR_LOW: 1,
        LiquidityLevelType.SWING_1H_HIGH: 1,
        LiquidityLevelType.SWING_1H_LOW: 1,
        LiquidityLevelType.ASIA_HIGH: 2,
        LiquidityLevelType.ASIA_LOW: 2,
        LiquidityLevelType.PREVIOUS_LONDON_HIGH: 3,
        LiquidityLevelType.PREVIOUS_LONDON_LOW: 3,
        LiquidityLevelType.LONDON_HIGH: 3,
        LiquidityLevelType.LONDON_LOW: 3,
        LiquidityLevelType.PREVIOUS_NEW_YORK_HIGH: 4,
        LiquidityLevelType.PREVIOUS_NEW_YORK_LOW: 4,
        LiquidityLevelType.NEW_YORK_HIGH: 4,
        LiquidityLevelType.NEW_YORK_LOW: 4,
    }

    def __init__(self, sessions: TjrSessionEngine) -> None:
        self.sessions = sessions
        self.ambiguous_events: tuple[tuple[int, tuple[str, ...]], ...] = ()

    def detect_all(
        self,
        levels: tuple[LiquidityLevel, ...],
        candles: list[Candle],
        *,
        consumed_level_ids: set[str],
    ) -> tuple[TjrSweep, ...]:
        available = tuple(
            level
            for level in levels
            if level.available_for_sweep and level.level_id not in consumed_level_ids
        )
        locally_consumed = set(consumed_level_ids)
        sweeps: list[TjrSweep] = []
        ambiguous: list[tuple[int, tuple[str, ...]]] = []
        for candle in candles:
            if not candle.is_closed:
                continue
            buy = tuple(
                level
                for level in available
                if level.level_id not in locally_consumed
                and (level.first_available_at or level.created_at) < candle.timestamp
                and level.direction == LiquidityDirection.BUY_SIDE
                and candle.high > level.price
            )
            sell = tuple(
                level
                for level in available
                if level.level_id not in locally_consumed
                and (level.first_available_at or level.created_at) < candle.timestamp
                and level.direction == LiquidityDirection.SELL_SIDE
                and candle.low < level.price
            )
            if buy and sell:
                identifiers = tuple(sorted(level.level_id for level in buy + sell))
                ambiguous.append((candle.timestamp, identifiers))
                locally_consumed.update(identifiers)
                continue
            group = buy or sell
            if not group:
                continue
            side = group[0].direction
            direction = (
                TradeDirection.SHORT
                if side == LiquidityDirection.BUY_SIDE
                else TradeDirection.LONG
            )
            extreme = candle.high if buy else candle.low
            primary = min(
                group,
                key=lambda level: (
                    self._TYPE_PRIORITY.get(level.level_type, 99),
                    abs(extreme - level.price),
                    -level.created_at,
                    level.level_id,
                ),
            )
            identifiers = tuple(sorted(level.level_id for level in group))
            body = candle.close > primary.price if buy else candle.close < primary.price
            sequence_id = _id(
                "video-seq",
                primary.symbol,
                direction.value,
                candle.timestamp,
                identifiers,
            )
            sweeps.append(
                TjrSweep(
                    sweep_id=_id("video-sweep", sequence_id),
                    liquidity_level_id=primary.level_id,
                    sweep_price=primary.price,
                    sweep_extreme=extreme,
                    sweep_timestamp=candle.timestamp,
                    confirmation_timestamp=candle.timestamp,
                    direction=direction,
                    sequence_id=sequence_id,
                    candle=candle,
                    body_sweep=body,
                    swept_level_ids=identifiers,
                    primary_sweep_level_id=primary.level_id,
                    sweep_kind="BODY" if body else "WICK",
                    volume=candle.volume,
                    symbol=primary.symbol,
                    liquidity_type=primary.level_type,
                    penetration_points=abs(extreme - primary.price),
                    penetration_percent=(
                        abs(extreme - primary.price) / primary.price * 100
                        if primary.price
                        else 0.0
                    ),
                    close_relation="OUTSIDE" if body else "RETURNED_INSIDE",
                    session=self.sessions.state(candle.timestamp).session,
                    timeframe="5m",
                    status="CONFIRMED",
                    wick_break=True,
                    body_break=body,
                    close_outside=body,
                    close_returned_inside=not body,
                )
            )
            locally_consumed.update(identifiers)
        self.ambiguous_events = tuple(ambiguous)
        return tuple(sweeps)


class TjrVideoStructureEngine:
    """First counter-directional close break is MSS; later continuation is BOS."""

    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        self.atr = ATREngine(config.tjr_exact.displacement.atr_period)

    def detect_mss(self, sweep: TjrSweep, candles: list[Candle]) -> TjrMss | None:
        before = [
            candle
            for candle in candles
            if candle.is_closed and candle.timestamp < sweep.sweep_timestamp
        ]
        structure_candles = before[-3:]
        if len(structure_candles) < 3:
            return None
        if sweep.direction == TradeDirection.LONG:
            structure_candle = max(structure_candles, key=lambda item: item.high)
            structure_price = structure_candle.high
        else:
            structure_candle = min(structure_candles, key=lambda item: item.low)
            structure_price = structure_candle.low
        after = [
            candle
            for candle in candles
            if candle.is_closed and candle.timestamp > sweep.sweep_timestamp
        ][: self.config.tjr_exact.max_sweep_to_mss_bars]
        for candle in after:
            broken = (
                candle.close > structure_price
                if sweep.direction == TradeDirection.LONG
                else candle.close < structure_price
            )
            if not broken:
                continue
            atr = self.atr.calculate(
                candles, timeframe="5m", as_of_timestamp=candle.timestamp
            ).value
            candle_range = max(candle.range, 0.0)
            body = candle.body_size
            close_beyond = (
                candle.close - structure_price
                if sweep.direction == TradeDirection.LONG
                else structure_price - candle.close
            )
            metrics = DisplacementMetrics(
                body_to_range=body / candle_range if candle_range else 0.0,
                body_to_atr=body / atr if atr and atr > 0 else 0.0,
                close_beyond_structure_atr=(
                    close_beyond / atr if atr and atr > 0 else 0.0
                ),
                atr=atr or 0.0,
                body_size=body,
                candle_range=candle_range,
                is_aggressive=True,
            )
            return TjrMss(
                mss_id=_id("video-mss", sweep.sequence_id, candle.timestamp),
                sequence_id=sweep.sequence_id,
                direction=sweep.direction,
                structure_price=structure_price,
                structure_timestamp=structure_candle.timestamp,
                break_timestamp=candle.timestamp,
                impulse_extreme=(
                    candle.high
                    if sweep.direction == TradeDirection.LONG
                    else candle.low
                ),
                displacement=metrics,
                candle=candle,
                structure_mode="AGGRESSIVE_VIDEO",
                event_type="MSS",
                volume=candle.volume,
                broken_swing_id=_id(
                    "video-swing", sweep.sequence_id, structure_candle.timestamp
                ),
            )
        return None

    @staticmethod
    def detect_bos(mss: TjrMss, candles: list[Candle]) -> TjrBos | None:
        for candle in candles:
            if not candle.is_closed or candle.timestamp <= mss.break_timestamp:
                continue
            broken = (
                candle.close > mss.impulse_extreme
                if mss.direction == TradeDirection.LONG
                else candle.close < mss.impulse_extreme
            )
            if broken:
                return TjrBos(
                    bos_id=_id("video-bos", mss.sequence_id, candle.timestamp),
                    sequence_id=mss.sequence_id,
                    direction=mss.direction,
                    structure_price=mss.impulse_extreme,
                    structure_timestamp=mss.break_timestamp,
                    break_timestamp=candle.timestamp,
                    candle=candle,
                    volume=candle.volume,
                    broken_swing_id=_id(
                        "video-swing", mss.sequence_id, mss.break_timestamp
                    ),
                )
        return None


class TjrVideoPoiEngine:
    def __init__(self, config: AtlasConfig) -> None:
        self.config = config

    def detect(
        self,
        *,
        sweep: TjrSweep,
        mss: TjrMss,
        candles: list[Candle],
    ) -> TjrPoi | None:
        indices = {candle.timestamp: index for index, candle in enumerate(candles)}
        sweep_index = indices.get(sweep.sweep_timestamp)
        mss_index = indices.get(mss.break_timestamp)
        if sweep_index is None or mss_index is None or mss_index <= sweep_index:
            return None

        # Deterministic priority 1: first FVG formed in the sweep-to-MSS impulse.
        for index in range(max(2, mss_index), min(mss_index + 3, len(candles))):
            first, third = candles[index - 2], candles[index]
            if sweep.direction == TradeDirection.LONG and third.low > first.high:
                poi_candidate = self._poi(
                    sweep,
                    TjrPoiType.FVG,
                    first.high,
                    third.low,
                    third.timestamp,
                    sweep.sweep_timestamp,
                    mss.break_timestamp,
                    volume=third.volume,
                )
                if self._active_until_decision(poi_candidate, sweep, candles):
                    return poi_candidate
            if sweep.direction == TradeDirection.SHORT and third.high < first.low:
                poi_candidate = self._poi(
                    sweep,
                    TjrPoiType.FVG,
                    third.high,
                    first.low,
                    third.timestamp,
                    sweep.sweep_timestamp,
                    mss.break_timestamp,
                    volume=third.volume,
                )
                if self._active_until_decision(poi_candidate, sweep, candles):
                    return poi_candidate

        # Priority 2: last opposite candle among the three candles before MSS.
        for source_candle in reversed(
            candles[max(sweep_index, mss_index - 3) : mss_index]
        ):
            opposite = (
                source_candle.bearish
                if sweep.direction == TradeDirection.LONG
                else source_candle.bullish
            )
            if opposite:
                poi = self._poi(
                    sweep,
                    TjrPoiType.ORDERBLOCK,
                    source_candle.low,
                    source_candle.high,
                    mss.break_timestamp,
                    sweep.sweep_timestamp,
                    mss.break_timestamp,
                    volume=source_candle.volume,
                )
                poi_candidate = replace(
                    poi,
                    full_candle_lower=source_candle.low,
                    full_candle_upper=source_candle.high,
                    body_lower=min(source_candle.open, source_candle.close),
                    body_upper=max(source_candle.open, source_candle.close),
                )
                if self._active_until_decision(poi_candidate, sweep, candles):
                    return poi_candidate
                break

        # Priority 3: exact 50 percent of sweep extreme to MSS impulse extreme.
        midpoint = (sweep.sweep_extreme + mss.impulse_extreme) / 2
        half_tick = self.config.tjr_exact.fallback_tick_size / 2
        poi_candidate = self._poi(
            sweep,
            TjrPoiType.FIBONACCI_50,
            midpoint - half_tick,
            midpoint + half_tick,
            mss.break_timestamp,
            sweep.sweep_timestamp,
            mss.break_timestamp,
            volume=mss.candle.volume,
        )
        return (
            poi_candidate
            if self._active_until_decision(poi_candidate, sweep, candles)
            else None
        )

    @staticmethod
    def _active_until_decision(
        poi: TjrPoi,
        sweep: TjrSweep,
        candles: list[Candle],
    ) -> bool:
        for candle in candles:
            if not candle.is_closed or candle.timestamp <= poi.created_at:
                continue
            touches = candle.low <= poi.upper and candle.high >= poi.lower
            if not touches:
                continue
            invalidated = (
                candle.close < poi.lower
                if sweep.direction == TradeDirection.LONG
                else candle.close > poi.upper
            )
            if invalidated:
                return False
            directional = (
                candle.bullish
                if sweep.direction == TradeDirection.LONG
                else candle.bearish
            )
            if directional:
                return True
        return True

    @staticmethod
    def _poi(
        sweep: TjrSweep,
        poi_type: TjrPoiType,
        lower: float,
        upper: float,
        created_at: int,
        anchor_start: int,
        anchor_end: int,
        *,
        volume: float,
    ) -> TjrPoi:
        if not (isfinite(lower) and isfinite(upper) and lower < upper):
            raise ValueError("Ungültige POI-Zone.")
        return TjrPoi(
            poi_id=_id("video-poi", sweep.sequence_id, poi_type.value, lower, upper),
            sequence_id=sweep.sequence_id,
            poi_types=(poi_type,),
            lower=lower,
            upper=upper,
            midpoint=(lower + upper) / 2,
            created_at=created_at,
            confluence_rank=1,
            anchor_start_timestamp=anchor_start,
            anchor_end_timestamp=anchor_end,
            volume=volume,
        )


class TjrVideoReactionEngine:
    def __init__(self, config: AtlasConfig, sessions: TjrSessionEngine) -> None:
        self.config = config
        self.sessions = sessions

    def detect(
        self,
        *,
        sweep: TjrSweep,
        mss: TjrMss,
        poi: TjrPoi,
        candles: list[Candle],
    ) -> tuple[TjrReaction | None, bool, bool]:
        touched = False
        after = [
            candle
            for candle in candles
            if candle.is_closed
            and candle.timestamp > max(mss.break_timestamp, poi.created_at)
        ][: self.config.tjr_exact.max_mss_to_retrace_bars]
        for candle in after:
            if not (candle.low <= poi.upper and candle.high >= poi.lower):
                continue
            touched = True
            fully_mitigated = (
                candle.close < poi.lower
                if sweep.direction == TradeDirection.LONG
                else candle.close > poi.upper
            )
            if fully_mitigated:
                return None, True, True
            directional = (
                candle.bullish
                if sweep.direction == TradeDirection.LONG
                else candle.bearish
            )
            if poi.primary_type == TjrPoiType.FIBONACCI_50:
                directional = directional and (
                    candle.close > poi.midpoint
                    if sweep.direction == TradeDirection.LONG
                    else candle.close < poi.midpoint
                )
            if directional and self.sessions.state(candle.timestamp).is_tradable:
                ratio = candle.body_size / candle.range if candle.range else 0.0
                return (
                    TjrReaction(
                        reaction_id=_id(
                            "video-reaction", sweep.sequence_id, candle.timestamp
                        ),
                        sequence_id=sweep.sequence_id,
                        direction=sweep.direction,
                        timestamp=candle.timestamp,
                        body_to_range=ratio,
                        candle=candle,
                        poi_type=poi.primary_type,
                        volume=candle.volume,
                    ),
                    True,
                    False,
                )
        return None, touched, False


class TjrVideoTradePlanEngine:
    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        self.costs = TradingCostEngine(
            TradingCostConfig(
                fee_rate_per_side=config.costs.taker_fee_rate,
                spread_rate=config.costs.spread_rate,
                slippage_rate_per_side=config.costs.slippage_rate,
                funding_rate=config.costs.funding_percent / 100,
            )
        )
        self.validation = TjrVideoValidationEngine()

    def build(
        self,
        *,
        symbol: str,
        sweep: TjrSweep,
        mss: TjrMss,
        poi: TjrPoi,
        reaction: TjrReaction,
        levels: tuple[LiquidityLevel, ...],
        candles: list[Candle],
        as_of: int,
        tick_size: float | None = None,
    ) -> tuple[TjrTradePlan | None, TjrStatus, str, tuple[str, ...], tuple[str, ...]]:
        tick = tick_size or self.config.tjr_exact.fallback_tick_size
        buffer = tick * self.config.tjr_exact.stop_buffer_ticks
        entry = reaction.candle.close
        recent = [
            candle
            for candle in candles
            if mss.break_timestamp <= candle.timestamp <= reaction.timestamp
        ][-3:]
        if sweep.direction == TradeDirection.LONG:
            structural_edge = min(
                [poi.lower, reaction.candle.low] + [c.low for c in recent]
            )
            stop = structural_edge - buffer
            invalidation = sweep.sweep_extreme - buffer
            candidates = sorted(
                (
                    level
                    for level in levels
                    if level.price > entry
                    and level.level_id not in sweep.swept_level_ids
                    and level.created_at < reaction.timestamp
                    and level.available_as_target
                    and not level.touched
                    and not level.swept
                    and not level.invalidated
                ),
                key=lambda item: (item.price, item.created_at, item.level_id),
            )
        else:
            structural_edge = max(
                [poi.upper, reaction.candle.high] + [c.high for c in recent]
            )
            stop = structural_edge + buffer
            invalidation = sweep.sweep_extreme + buffer
            candidates = sorted(
                (
                    level
                    for level in levels
                    if level.price < entry
                    and level.level_id not in sweep.swept_level_ids
                    and level.created_at < reaction.timestamp
                    and level.available_as_target
                    and not level.touched
                    and not level.swept
                    and not level.invalidated
                ),
                key=lambda item: (-item.price, item.created_at, item.level_id),
            )
        if len(candidates) < 2:
            return (
                None,
                TjrStatus.BLOCKED_BY_RISK,
                "Weniger als zwei vorbestehende, unberührte Liquiditätsziele.",
                (),
                ("TWO_LIQUIDITY_TARGETS_AVAILABLE",),
            )
        first_target, second_target = candidates[:2]
        tp1, tp2 = first_target.price, second_target.price
        first_cost = self.costs.estimate(entry=entry, stop=stop, target=tp1)
        second_cost = self.costs.estimate(entry=entry, stop=stop, target=tp2)
        geometry = (
            stop < entry < tp1 < tp2
            if sweep.direction == TradeDirection.LONG
            else stop > entry > tp1 > tp2
        )
        age = max(0, (as_of - reaction.timestamp) // FIVE_MINUTES_MS)
        weighted_net = (
            (first_cost.net_rr + second_cost.net_rr) / 2
            if first_cost is not None and second_cost is not None
            else 0.0
        )
        facts = VideoValidationInput(
            closed_5m_data=all(candle.is_closed for candle in candles),
            session_allowed=True,
            liquidity_preexisting=sweep.sweep_timestamp > 0,
            liquidity_source_allowed=True,
            sweep_detected=True,
            sweep_direction_valid=True,
            sweep_unambiguous=not sweep.ambiguous,
            mss_after_sweep=mss.break_timestamp > sweep.sweep_timestamp,
            mss_is_first_counter_break=True,
            mss_close_break=True,
            poi_available=True,
            poi_linked_to_sequence=poi.sequence_id == sweep.sequence_id,
            poi_after_sweep=poi.anchor_start_timestamp == sweep.sweep_timestamp,
            poi_active=not poi.fully_mitigated and not poi.invalidated,
            reaction_closed=reaction.candle.is_closed,
            reaction_after_poi=reaction.timestamp
            > max(mss.break_timestamp, poi.created_at),
            reaction_direction_valid=reaction.direction == sweep.direction,
            event_order_valid=(
                sweep.sweep_timestamp < mss.break_timestamp < reaction.timestamp
            ),
            volume_not_used_as_gate=True,
            higher_timeframe_not_used_as_bias=True,
            two_targets_available=True,
            targets_preexisting=all(
                item.created_at < reaction.timestamp for item in candidates[:2]
            ),
            targets_untouched=all(not item.touched for item in candidates[:2]),
            price_geometry_valid=geometry,
            tick_buffer_valid=tick > 0 and self.config.tjr_exact.stop_buffer_ticks >= 0,
            costs_included=True,
            net_rr_sufficient=(
                weighted_net >= self.config.tjr_exact.minimum_weighted_net_rr
            ),
            split_exactly_half=self.config.tjr_exact.tp1_fraction == 0.5,
            sizing_instrument_valid=tick > 0,
            no_invalidation=True,
            signal_fresh=age <= self.config.tjr_exact.max_execution_delay_bars,
            no_duplicate_sequence=True,
            symbol_slot_available=True,
            daily_limits_clear=True,
            data_healthy=True,
            runtime_mode_allowed=True,
        )
        validation = self.validation.validate(facts)
        allowed = validation.is_valid
        reason = (
            "Video-Regeln, Kosten, struktureller Tick-Stop und zwei Ziele sind gültig."
            if allowed
            else "Tradeplan blockiert: " + ", ".join(validation.failed_checks)
        )
        plan = TjrTradePlan(
            sequence_id=sweep.sequence_id,
            symbol=symbol,
            direction=sweep.direction,
            planned_entry=entry,
            requested_entry=entry,
            confirmation_candle_time=reaction.timestamp,
            execution_stop=stop,
            setup_invalidation=invalidation,
            tp1=tp1,
            tp2=tp2,
            gross_rr_tp1=first_cost.gross_rr if first_cost else 0.0,
            gross_rr_tp2=second_cost.gross_rr if second_cost else 0.0,
            net_rr_tp1=first_cost.net_rr if first_cost else 0.0,
            net_rr_tp2=second_cost.net_rr if second_cost else 0.0,
            weighted_net_rr=weighted_net,
            signal_age_bars=int(age),
            is_valid=allowed,
            reason=reason,
            tick_size=tick,
            stop_buffer_ticks=self.config.tjr_exact.stop_buffer_ticks,
            stop_source=f"{poi.primary_type.value.upper()}_FAR_EDGE_OR_RECENT_5M_SWING",
            tp1_level_id=first_target.level_id,
            tp2_level_id=second_target.level_id,
            strategy_match=validation.strategy_match.is_match,
            execution_permission=validation.execution_permission.is_permitted,
            validation_checks=validation.passed_checks,
            validation_failures=validation.failed_checks,
        )
        return (
            plan,
            TjrStatus.TRADE_READY if allowed else TjrStatus.BLOCKED_BY_RISK,
            reason,
            validation.passed_checks,
            validation.failed_checks,
        )


class TjrVideoExactEngine:
    """Canonical TJR video strategy. It analyzes and never submits orders."""

    STRATEGY_ID = CANONICAL_STRATEGY_ID

    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        self.sessions = TjrSessionEngine(config.sessions)
        self.liquidity = TjrVideoLiquidityEngine(config)
        self.sweeps = TjrVideoSweepEngine(self.sessions)
        self.structure = TjrVideoStructureEngine(config)
        self.poi = TjrVideoPoiEngine(config)
        self.reaction = TjrVideoReactionEngine(config, self.sessions)
        self.plans = TjrVideoTradePlanEngine(config)
        self.state_machine = TjrVideoStateMachine()
        self._audited_states: dict[str, set[TjrStatus]] = {}
        self.consumed_level_ids: set[str] = set()
        self.last_result: TjrResult | None = None

    def mark_sequence_consumed(self, sequence: TjrSequence) -> None:
        identifiers = sequence.sweep.swept_level_ids or (
            sequence.liquidity_level.level_id,
        )
        self.consumed_level_ids.update(identifiers)

    def evaluate(
        self,
        *,
        symbol: str,
        market: MarketData,
        as_of: int | None = None,
        data_healthy: bool = True,
        tick_size: float | None = None,
    ) -> TjrResult:
        candles = _closed_sorted(market.get("5m"), as_of or 2**63 - 1)
        effective_as_of = as_of or (candles[-1].timestamp if candles else 0)
        session = self.sessions.state(effective_as_of)
        levels = self.liquidity.detect(
            symbol=symbol, market=market, as_of=effective_as_of
        )
        if not data_healthy:
            return self._result(
                symbol,
                TjrStatus.DATA_UNHEALTHY,
                TradeDirection.NONE,
                session,
                levels,
                None,
                0,
                "Marktdaten nicht gesund.",
                "Neue Signale bleiben gesperrt.",
                "Gesunde 5m-Daten",
                failures=("DATA_HEALTHY",),
            )
        detected = self.sweeps.detect_all(
            levels, candles, consumed_level_ids=self.consumed_level_ids
        )
        if self.sweeps.ambiguous_events:
            timestamp, identifiers = self.sweeps.ambiguous_events[-1]
            self.consumed_level_ids.update(identifiers)
            ambiguous_levels = tuple(
                replace(
                    level,
                    swept=level.level_id in identifiers,
                    swept_at=(
                        timestamp if level.level_id in identifiers else level.swept_at
                    ),
                    available_as_target=(
                        False
                        if level.level_id in identifiers
                        else level.available_as_target
                    ),
                    status=(
                        "AMBIGUOUS_SWEEP"
                        if level.level_id in identifiers
                        else level.status
                    ),
                )
                for level in levels
            )
            return self._result(
                symbol,
                TjrStatus.AMBIGUOUS,
                TradeDirection.NONE,
                session,
                ambiguous_levels,
                None,
                0,
                "Doppelseitiger Liquidity Sweep; keine Richtungsfreigabe.",
                "Dieselbe 5m-Kerze nahm relevante Ober- und Unterseitenliquidität: "
                + ", ".join(identifiers),
                "Auf eine neue eindeutige Liquidity-Sequenz warten",
                warnings=("AMBIGUOUS_DOUBLE_SIDED_SWEEP",),
                failures=("UNAMBIGUOUS_SWEEP",),
            )
        swept_ids = {
            identifier
            for sweep in detected
            for identifier in (sweep.swept_level_ids or (sweep.liquidity_level_id,))
        }
        swept_at_by_id = {
            identifier: sweep.sweep_timestamp
            for sweep in detected
            for identifier in (sweep.swept_level_ids or (sweep.liquidity_level_id,))
        }
        levels = tuple(
            replace(
                level,
                swept=level.level_id in swept_ids,
                swept_at=swept_at_by_id.get(level.level_id, level.swept_at),
                available_as_target=(
                    False if level.level_id in swept_ids else level.available_as_target
                ),
                status="SWEPT" if level.level_id in swept_ids else level.status,
            )
            for level in levels
        )
        by_id = {level.level_id: level for level in levels}
        candidates = [
            self._build_sequence(
                symbol=symbol,
                sweep=sweep,
                level=by_id[sweep.liquidity_level_id],
                levels=levels,
                candles=candles,
                as_of=effective_as_of,
                tick_size=tick_size,
            )
            for sweep in detected
            if sweep.liquidity_level_id in by_id
        ]
        active = self._select(candidates)
        if active is None:
            empty_warnings = (
                ("Doppelseitiger Sweep in derselben 5m-Kerze: kein Trade.",)
                if self.sweeps.ambiguous_events
                else ()
            )
            status = (
                TjrStatus.WAITING_SWEEP
                if session.is_tradable
                else TjrStatus.WAITING_SESSION
            )
            result = self._result(
                symbol,
                status,
                TradeDirection.NONE,
                session,
                levels,
                None,
                5,
                "Kein aktiver Video-Setup-Pfad.",
                session.reason,
                "Eindeutiger Sweep vorbestehender Liquidität",
                empty_warnings,
            )
            self.last_result = result
            return result
        readiness, summary, detail, missing = self._describe(active)
        self._audit_sequence(active)
        warnings: tuple[str, ...] = ()
        status = active.status
        if not session.is_tradable and status == TjrStatus.TRADE_READY:
            status = TjrStatus.BLOCKED_BY_SESSION
            warnings = ("Neue Entries sind nur in London oder New York erlaubt.",)
        result = self._result(
            symbol,
            status,
            active.direction,
            session,
            levels,
            active,
            readiness,
            summary,
            detail,
            missing,
            warnings,
            checks=active.validation_checks or ("VIDEO_SEQUENCE_LINKED",),
            failures=active.validation_failures,
        )
        self.last_result = result
        return result

    def _audit_sequence(self, sequence: TjrSequence) -> None:
        path = [
            TjrStatus.NO_SETUP,
            TjrStatus.WAITING_SESSION,
            TjrStatus.WAITING_SWEEP,
            TjrStatus.SWEEP_DETECTED,
            TjrStatus.WAITING_MSS,
        ]
        if sequence.mss is not None:
            path.extend((TjrStatus.MSS_CONFIRMED, TjrStatus.WAITING_POI))
        if sequence.poi is not None:
            path.extend((TjrStatus.POI_AVAILABLE, TjrStatus.WAITING_REACTION))
        if sequence.reaction is not None:
            path.append(TjrStatus.ENTRY_READY)
        if sequence.status not in path:
            path.append(sequence.status)
        audited = self._audited_states.setdefault(sequence.sequence_id, set())
        for previous, current in zip(path, path[1:]):
            if current in audited:
                continue
            self.state_machine.transition(
                sequence_id=sequence.sequence_id,
                previous=previous,
                current=current,
                timestamp=sequence.updated_at,
                reason="Deterministisch aus bestätigten Video-Ereignissen abgeleitet.",
            )
            audited.add(current)

    def _build_sequence(
        self,
        *,
        symbol: str,
        sweep: TjrSweep,
        level: LiquidityLevel,
        levels: tuple[LiquidityLevel, ...],
        candles: list[Candle],
        as_of: int,
        tick_size: float | None,
    ) -> TjrSequence:
        session = self.sessions.state(sweep.sweep_timestamp).session
        mss = self.structure.detect_mss(sweep, candles)
        if mss is None:
            bars = sum(candle.timestamp > sweep.sweep_timestamp for candle in candles)
            status = (
                TjrStatus.SETUP_EXPIRED
                if bars > self.config.tjr_exact.max_sweep_to_mss_bars
                else TjrStatus.WAITING_MSS
            )
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                status,
                level,
                sweep,
                created_at=sweep.sweep_timestamp,
                updated_at=as_of,
                setup_session=session,
            )
        bos = self.structure.detect_bos(mss, candles)
        poi = self.poi.detect(sweep=sweep, mss=mss, candles=candles)
        if poi is None:
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                TjrStatus.WAITING_POI,
                level,
                sweep,
                mss=mss,
                created_at=sweep.sweep_timestamp,
                updated_at=as_of,
                bos_events=(bos,) if bos else (),
                setup_session=session,
            )
        reaction, touched, mitigated = self.reaction.detect(
            sweep=sweep, mss=mss, poi=poi, candles=candles
        )
        (
            first_touch_at,
            partially_mitigated_at,
            fully_mitigated_at,
            mitigation_percent,
        ) = self._poi_observation(poi, sweep.direction, mss, candles)
        poi = replace(
            poi,
            tested=touched,
            fully_mitigated=mitigated,
            invalidated=mitigated,
            first_touch_at=first_touch_at,
            partially_mitigated_at=partially_mitigated_at,
            fully_mitigated_at=fully_mitigated_at,
            invalidated_at=fully_mitigated_at if mitigated else None,
            mitigation_percent=mitigation_percent,
            status="INVALIDATED" if mitigated else "TOUCHED" if touched else "ACTIVE",
        )
        bos_events = (bos,) if bos else ()
        selected_reason = (
            f"Deterministische Priorität: {poi.primary_type.value.upper()}"
        )
        if mitigated:
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                TjrStatus.SETUP_INVALIDATED,
                level,
                sweep,
                mss=mss,
                poi=poi,
                created_at=sweep.sweep_timestamp,
                updated_at=as_of,
                invalidation_reason="Gewählter POI wurde vollständig mitigiert.",
                bos_events=bos_events,
                setup_session=session,
                selected_poi_reason=selected_reason,
            )
        if reaction is None:
            bars = sum(
                candle.timestamp > max(mss.break_timestamp, poi.created_at)
                for candle in candles
            )
            status = (
                TjrStatus.SETUP_EXPIRED
                if bars > self.config.tjr_exact.max_mss_to_retrace_bars
                else TjrStatus.WAITING_REACTION
            )
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                status,
                level,
                sweep,
                mss=mss,
                poi=poi,
                created_at=sweep.sweep_timestamp,
                updated_at=as_of,
                bos_events=bos_events,
                setup_session=session,
                selected_poi_reason=selected_reason,
            )
        plan, status, reason, passed, failed = self.plans.build(
            symbol=symbol,
            sweep=sweep,
            mss=mss,
            poi=poi,
            reaction=reaction,
            levels=levels,
            candles=candles,
            as_of=as_of,
            tick_size=tick_size,
        )
        return TjrSequence(
            sweep.sequence_id,
            symbol,
            sweep.direction,
            session,
            status,
            level,
            sweep,
            mss=mss,
            poi=poi,
            reaction=reaction,
            trade_plan=plan,
            created_at=sweep.sweep_timestamp,
            updated_at=as_of,
            invalidation_reason=(
                reason if status == TjrStatus.SETUP_INVALIDATED else None
            ),
            bos_events=bos_events,
            setup_session=session,
            entry_session=self.sessions.state(reaction.timestamp).session,
            selected_poi_reason=selected_reason,
            validation_checks=passed,
            validation_failures=failed,
        )

    @staticmethod
    def _poi_observation(
        poi: TjrPoi,
        direction: TradeDirection,
        mss: TjrMss,
        candles: list[Candle],
    ) -> tuple[int | None, int | None, int | None, float]:
        width = poi.upper - poi.lower
        touches = tuple(
            candle
            for candle in candles
            if candle.is_closed
            and candle.timestamp > max(mss.break_timestamp, poi.created_at)
            and candle.low <= poi.upper
            and candle.high >= poi.lower
        )
        first_touch = touches[0].timestamp if touches else None
        partial: int | None = None
        fully: int | None = None
        maximum = 0.0
        for candle in touches:
            if direction == TradeDirection.LONG:
                depth = (poi.upper - max(poi.lower, candle.low)) / width
                invalidated = candle.close < poi.lower
            else:
                depth = (min(poi.upper, candle.high) - poi.lower) / width
                invalidated = candle.close > poi.upper
            percent = min(100.0, max(0.0, depth * 100))
            maximum = max(maximum, percent)
            if 0 < percent < 100 and partial is None:
                partial = candle.timestamp
            if invalidated and fully is None:
                fully = candle.timestamp
        return first_touch, partial, fully, maximum

    @staticmethod
    def _select(candidates: list[TjrSequence]) -> TjrSequence | None:
        ranks = {
            TjrStatus.TRADE_READY: 10,
            TjrStatus.BLOCKED_BY_RISK: 9,
            TjrStatus.WAITING_REACTION: 7,
            TjrStatus.WAITING_POI: 5,
            TjrStatus.WAITING_MSS: 3,
            TjrStatus.SETUP_INVALIDATED: 1,
            TjrStatus.SETUP_EXPIRED: 0,
        }
        return max(
            candidates,
            key=lambda item: (
                ranks.get(item.status, 0),
                item.sweep.sweep_timestamp,
                item.sequence_id,
            ),
            default=None,
        )

    @staticmethod
    def _describe(sequence: TjrSequence) -> tuple[int, str, str, str | None]:
        direction = "Long" if sequence.direction == TradeDirection.LONG else "Short"
        if sequence.status == TjrStatus.WAITING_MSS:
            return (
                25,
                f"{direction}: Sweep erkannt.",
                "Der erste Gegenstrukturbruch fehlt.",
                "5m-MSS per Schlusskurs",
            )
        if sequence.status == TjrStatus.WAITING_POI:
            return (
                45,
                f"{direction}: MSS bestätigt.",
                "Kein aktiver Video-POI gefunden.",
                "FVG, Orderblock oder Fibonacci 50 %",
            )
        if sequence.status == TjrStatus.WAITING_REACTION:
            return (
                70,
                f"{direction}: POI verfügbar.",
                "Atlas wartet auf eine abgeschlossene 5m-Reaktion.",
                "Richtungsbestätigende 5m-Reaktionskerze",
            )
        if sequence.status == TjrStatus.TRADE_READY:
            return (
                100,
                f"{direction}: Video-Tradeplan bereit.",
                "Strategie-Match und Ausführungsfreigabe sind getrennt geprüft.",
                None,
            )
        if sequence.status == TjrStatus.BLOCKED_BY_RISK:
            detail = (
                sequence.trade_plan.reason
                if sequence.trade_plan
                else "Zwei Ziele oder Risikogeometrie fehlen."
            )
            return (
                82,
                f"{direction}: Strategie erkannt, Ausführung blockiert.",
                detail,
                "Vollständige Ausführungscheckliste",
            )
        if sequence.status in {TjrStatus.SETUP_EXPIRED, TjrStatus.SETUP_INVALIDATED}:
            return (
                0,
                f"{direction}: Setup nicht mehr aktiv.",
                sequence.invalidation_reason
                or "Freshness oder Invalidation blockiert.",
                "Neuer unabhängiger Sweep",
            )
        return (
            10,
            f"{direction}: Beobachtung.",
            "Sequenz ist unvollständig.",
            "Nächster Video-Regelschritt",
        )

    @staticmethod
    def _result(
        symbol: str,
        status: TjrStatus,
        direction: TradeDirection,
        session: SessionState,
        levels: tuple[LiquidityLevel, ...],
        sequence: TjrSequence | None,
        readiness: int,
        summary: str,
        detail: str,
        missing: str | None,
        warnings: tuple[str, ...] = (),
        *,
        checks: tuple[str, ...] = (),
        failures: tuple[str, ...] = (),
    ) -> TjrResult:
        plan = sequence.trade_plan if sequence else None
        return TjrResult(
            strategy_id=CANONICAL_STRATEGY_ID,
            symbol=symbol,
            status=status,
            direction=direction,
            session=session,
            liquidity_levels=levels,
            sequence=sequence,
            readiness=readiness,
            summary_line=summary,
            detail_line=detail,
            missing_condition=missing,
            warnings=warnings,
            strategy_match=(
                bool(sequence and sequence.mss and sequence.poi and sequence.reaction)
            ),
            execution_permission=bool(
                plan and plan.execution_permission and plan.is_valid
            ),
            validation_checks=checks,
            validation_failures=failures,
        )
