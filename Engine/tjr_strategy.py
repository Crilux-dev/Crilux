from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha1
from math import isfinite
from typing import Iterable

from engine.configuration import AtlasConfig
from engine.costs import TradingCostConfig, TradingCostEngine
from engine.decision import TradeDirection
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.market.swing_detector import SwingDetector, SwingPoint
from engine.tjr_models import (
    DisplacementMetrics,
    LiquidityDirection,
    LiquidityLevel,
    LiquidityLevelType,
    SessionName,
    SessionState,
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
from engine.volatility.atr import ATREngine

FIVE_MINUTES_MS = 5 * 60 * 1000


def _stable_id(prefix: str, *values: object) -> str:
    raw = "|".join(str(value) for value in values)
    return f"{prefix}-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"


def _closed_sorted(candles: Iterable[Candle], as_of: int) -> list[Candle]:
    return sorted(
        (
            candle
            for candle in candles
            if candle.is_closed and candle.timestamp <= as_of
        ),
        key=lambda candle: candle.timestamp,
    )


class TjrLiquidityEngine:
    """Builds only observable, timestamp-safe liquidity references."""

    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        self.sessions = TjrSessionEngine(config.sessions)
        pivot = config.tjr_exact.pivot_length
        self.swing_detector = SwingDetector(left=pivot, right=pivot)
        self.atr_engine = ATREngine(config.tjr_exact.displacement.atr_period)

    def detect(
        self,
        *,
        symbol: str,
        market: MarketData,
        as_of: int,
    ) -> tuple[LiquidityLevel, ...]:
        candles_5m = _closed_sorted(market.get("5m"), as_of)
        if not candles_5m:
            return ()
        session_state = self.sessions.state(as_of)
        anchor = date.fromisoformat(session_state.anchor_date)
        levels: list[LiquidityLevel] = []

        # The current Asia range is usable only after the range has finished.
        asia = self.sessions.bounds(SessionName.ASIA, anchor)
        if self.sessions.timestamp_ms(asia.end) <= as_of:
            levels.extend(
                self._range_levels(
                    symbol=symbol,
                    candles=candles_5m,
                    start=self.sessions.timestamp_ms(asia.start),
                    end=self.sessions.timestamp_ms(asia.end),
                    high_type=LiquidityLevelType.ASIA_HIGH,
                    low_type=LiquidityLevelType.ASIA_LOW,
                    session=SessionName.ASIA,
                    timeframe="5m",
                )
            )

        levels.extend(
            self._most_recent_completed_session(
                symbol=symbol,
                candles=candles_5m,
                session=SessionName.LONDON,
                anchor=anchor,
                as_of=as_of,
                high_type=LiquidityLevelType.PREVIOUS_LONDON_HIGH,
                low_type=LiquidityLevelType.PREVIOUS_LONDON_LOW,
            )
        )
        levels.extend(
            self._most_recent_completed_session(
                symbol=symbol,
                candles=candles_5m,
                session=SessionName.NEW_YORK,
                anchor=anchor,
                as_of=as_of,
                high_type=LiquidityLevelType.PREVIOUS_NEW_YORK_HIGH,
                low_type=LiquidityLevelType.PREVIOUS_NEW_YORK_LOW,
            )
        )
        levels.extend(
            self._previous_day_levels(
                symbol=symbol,
                candles=candles_5m,
                anchor=anchor,
            )
        )

        for timeframe, high_type, low_type in (
            (
                "1H",
                LiquidityLevelType.SWING_1H_HIGH,
                LiquidityLevelType.SWING_1H_LOW,
            ),
            (
                "4H",
                LiquidityLevelType.SWING_4H_HIGH,
                LiquidityLevelType.SWING_4H_LOW,
            ),
            ("5m", LiquidityLevelType.OLD_HIGH, LiquidityLevelType.OLD_LOW),
        ):
            levels.extend(
                self._pivot_levels(
                    symbol=symbol,
                    candles=_closed_sorted(market.get(timeframe), as_of),
                    timeframe=timeframe,
                    high_type=high_type,
                    low_type=low_type,
                )
            )

        atr = self.atr_engine.calculate(
            candles_5m,
            timeframe="5m",
            as_of_timestamp=as_of,
        ).value
        levels.extend(
            self._equal_levels(
                symbol=symbol,
                candles=candles_5m,
                atr=atr,
            )
        )
        unique: dict[tuple[LiquidityLevelType, int, int], LiquidityLevel] = {}
        for level in levels:
            key = (level.level_type, round(level.price * 1_000_000), level.created_at)
            unique[key] = level
        return tuple(sorted(unique.values(), key=lambda item: item.created_at))

    def _most_recent_completed_session(
        self,
        *,
        symbol: str,
        candles: list[Candle],
        session: SessionName,
        anchor: date,
        as_of: int,
        high_type: LiquidityLevelType,
        low_type: LiquidityLevelType,
    ) -> tuple[LiquidityLevel, ...]:
        for candidate_anchor in (anchor, anchor - timedelta(days=1)):
            bounds = self.sessions.bounds(session, candidate_anchor)
            end = self.sessions.timestamp_ms(bounds.end)
            if end > as_of:
                continue
            result = self._range_levels(
                symbol=symbol,
                candles=candles,
                start=self.sessions.timestamp_ms(bounds.start),
                end=end,
                high_type=high_type,
                low_type=low_type,
                session=session,
                timeframe="5m",
            )
            if result:
                return result
        return ()

    def _previous_day_levels(
        self,
        *,
        symbol: str,
        candles: list[Candle],
        anchor: date,
    ) -> tuple[LiquidityLevel, ...]:
        start = self.sessions.bounds(SessionName.ASIA, anchor - timedelta(days=1)).start
        end = self.sessions.bounds(SessionName.ASIA, anchor).start
        return self._range_levels(
            symbol=symbol,
            candles=candles,
            start=self.sessions.timestamp_ms(start),
            end=self.sessions.timestamp_ms(end),
            high_type=LiquidityLevelType.PREVIOUS_DAY_HIGH,
            low_type=LiquidityLevelType.PREVIOUS_DAY_LOW,
            session=None,
            timeframe="5m",
        )

    @staticmethod
    def _range_levels(
        *,
        symbol: str,
        candles: list[Candle],
        start: int,
        end: int,
        high_type: LiquidityLevelType,
        low_type: LiquidityLevelType,
        session: SessionName | None,
        timeframe: str,
    ) -> tuple[LiquidityLevel, ...]:
        selected = [candle for candle in candles if start <= candle.timestamp < end]
        if not selected:
            return ()
        created_at = selected[-1].timestamp
        high = max(candle.high for candle in selected)
        low = min(candle.low for candle in selected)
        return (
            TjrLiquidityEngine._level(
                symbol,
                high,
                LiquidityDirection.BUY_SIDE,
                high_type,
                timeframe,
                created_at,
                session,
            ),
            TjrLiquidityEngine._level(
                symbol,
                low,
                LiquidityDirection.SELL_SIDE,
                low_type,
                timeframe,
                created_at,
                session,
            ),
        )

    def _pivot_levels(
        self,
        *,
        symbol: str,
        candles: list[Candle],
        timeframe: str,
        high_type: LiquidityLevelType,
        low_type: LiquidityLevelType,
    ) -> tuple[LiquidityLevel, ...]:
        if not candles:
            return ()
        levels: list[LiquidityLevel] = []
        for swing in self.swing_detector.find_all(candles)[-24:]:
            confirmation_index = swing.index + self.config.tjr_exact.pivot_length
            if confirmation_index >= len(candles):
                continue
            level_type = high_type if swing.swing_type == "HIGH" else low_type
            direction = (
                LiquidityDirection.BUY_SIDE
                if swing.swing_type == "HIGH"
                else LiquidityDirection.SELL_SIDE
            )
            levels.append(
                self._level(
                    symbol,
                    swing.price,
                    direction,
                    level_type,
                    timeframe,
                    candles[confirmation_index].timestamp,
                    None,
                )
            )
        return tuple(levels)

    def _equal_levels(
        self,
        *,
        symbol: str,
        candles: list[Candle],
        atr: float | None,
    ) -> tuple[LiquidityLevel, ...]:
        if atr is None or atr <= 0:
            return ()
        swings = self.swing_detector.find_all(candles)[-20:]
        tolerance = atr * self.config.tjr_exact.equal_level_tolerance_atr
        levels: list[LiquidityLevel] = []
        for first, second in zip(swings, swings[1:]):
            if first.swing_type != second.swing_type:
                continue
            if abs(first.price - second.price) > tolerance:
                continue
            confirmation = second.index + self.config.tjr_exact.pivot_length
            if confirmation >= len(candles):
                continue
            high = second.swing_type == "HIGH"
            levels.append(
                self._level(
                    symbol,
                    (first.price + second.price) / 2,
                    (
                        LiquidityDirection.BUY_SIDE
                        if high
                        else LiquidityDirection.SELL_SIDE
                    ),
                    (
                        LiquidityLevelType.EQUAL_HIGHS
                        if high
                        else LiquidityLevelType.EQUAL_LOWS
                    ),
                    "5m",
                    candles[confirmation].timestamp,
                    None,
                )
            )
        return tuple(levels)

    @staticmethod
    def _level(
        symbol: str,
        price: float,
        direction: LiquidityDirection,
        level_type: LiquidityLevelType,
        timeframe: str,
        created_at: int,
        session: SessionName | None,
    ) -> LiquidityLevel:
        return LiquidityLevel(
            level_id=_stable_id(
                "liq", symbol, level_type.value, timeframe, created_at, round(price, 8)
            ),
            symbol=symbol,
            price=price,
            direction=direction,
            level_type=level_type,
            timeframe=timeframe,
            created_at=created_at,
            session=session,
        )


class TjrSweepEngine:
    def __init__(self, sessions: TjrSessionEngine) -> None:
        self.sessions = sessions

    def detect_all(
        self,
        levels: tuple[LiquidityLevel, ...],
        candles: list[Candle],
        *,
        consumed_level_ids: set[str],
    ) -> tuple[TjrSweep, ...]:
        sweeps: dict[tuple[str, int], TjrSweep] = {}
        for level in levels:
            if level.level_id in consumed_level_ids or not level.available_for_sweep:
                continue
            for index, candle in enumerate(candles):
                if not candle.is_closed:
                    continue
                if candle.timestamp <= level.created_at:
                    continue
                if not self.sessions.state(candle.timestamp).is_tradable:
                    continue
                if level.direction == LiquidityDirection.BUY_SIDE:
                    swept = candle.high > level.price
                    reclaimed = candle.close < level.price
                    trade_direction = TradeDirection.SHORT
                else:
                    swept = candle.low < level.price
                    reclaimed = candle.close > level.price
                    trade_direction = TradeDirection.LONG
                if not swept:
                    continue
                confirmation_index = index
                body_sweep = not reclaimed
                if body_sweep:
                    for later_index in range(index + 1, min(index + 3, len(candles))):
                        later = candles[later_index]
                        if not later.is_closed:
                            continue
                        if (
                            level.direction == LiquidityDirection.BUY_SIDE
                            and later.close < level.price
                        ) or (
                            level.direction == LiquidityDirection.SELL_SIDE
                            and later.close > level.price
                        ):
                            confirmation_index = later_index
                            reclaimed = True
                            break
                if not reclaimed:
                    continue
                confirmation = candles[confirmation_index]
                sequence_id = _stable_id(
                    "tjr",
                    level.symbol,
                    trade_direction.value,
                    level.level_id,
                    candle.timestamp,
                )
                sweep = TjrSweep(
                    sweep_id=_stable_id("sweep", sequence_id, confirmation.timestamp),
                    liquidity_level_id=level.level_id,
                    sweep_price=level.price,
                    sweep_extreme=(
                        candle.high
                        if level.direction == LiquidityDirection.BUY_SIDE
                        else candle.low
                    ),
                    sweep_timestamp=candle.timestamp,
                    confirmation_timestamp=confirmation.timestamp,
                    direction=trade_direction,
                    sequence_id=sequence_id,
                    candle=candle,
                    body_sweep=body_sweep,
                )
                sweeps[(level.level_id, candle.timestamp)] = sweep
                break
        return tuple(sorted(sweeps.values(), key=lambda item: item.sweep_timestamp))


class TjrMssEngine:
    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        pivot = config.tjr_exact.pivot_length
        self.detector = SwingDetector(left=pivot, right=pivot)
        self.atr = ATREngine(config.tjr_exact.displacement.atr_period)

    def detect(self, sweep: TjrSweep, candles: list[Candle]) -> TjrMss | None:
        pivot = self.config.tjr_exact.pivot_length
        confirmed_swings: list[SwingPoint] = []
        for swing in self.detector.find_all(candles):
            confirmation = swing.index + pivot
            if (
                confirmation < len(candles)
                and candles[confirmation].timestamp <= sweep.confirmation_timestamp
            ):
                confirmed_swings.append(swing)
        wanted_type = "HIGH" if sweep.direction == TradeDirection.LONG else "LOW"
        relevant = [item for item in confirmed_swings if item.swing_type == wanted_type]
        if not relevant:
            return None
        structure = relevant[-1]
        after = [
            candle
            for candle in candles
            if candle.is_closed and candle.timestamp > sweep.confirmation_timestamp
        ][: self.config.tjr_exact.max_sweep_to_mss_bars]
        for candle in after:
            close_break = (
                candle.close > structure.price
                if sweep.direction == TradeDirection.LONG
                else candle.close < structure.price
            )
            if not close_break:
                continue
            atr = self.atr.calculate(
                candles,
                timeframe="5m",
                as_of_timestamp=candle.timestamp,
            ).value
            metrics = self._metrics(candle, structure.price, sweep.direction, atr)
            if not metrics.is_aggressive:
                continue
            return TjrMss(
                mss_id=_stable_id("mss", sweep.sequence_id, candle.timestamp),
                sequence_id=sweep.sequence_id,
                direction=sweep.direction,
                structure_price=structure.price,
                structure_timestamp=structure.timestamp,
                break_timestamp=candle.timestamp,
                impulse_extreme=(
                    candle.high
                    if sweep.direction == TradeDirection.LONG
                    else candle.low
                ),
                displacement=metrics,
                candle=candle,
            )
        return None

    def _metrics(
        self,
        candle: Candle,
        structure_price: float,
        direction: TradeDirection,
        atr: float | None,
    ) -> DisplacementMetrics:
        candle_range = max(candle.range, 0.0)
        body = candle.body_size
        body_to_range = body / candle_range if candle_range else 0.0
        body_to_atr = body / atr if atr and atr > 0 else 0.0
        close_beyond = (
            candle.close - structure_price
            if direction == TradeDirection.LONG
            else structure_price - candle.close
        )
        beyond_to_atr = close_beyond / atr if atr and atr > 0 else 0.0
        directional = (
            candle.bullish if direction == TradeDirection.LONG else candle.bearish
        )
        cfg = self.config.tjr_exact.displacement
        aggressive = (
            directional
            and body_to_range >= cfg.body_to_range_min
            and body_to_atr >= cfg.body_to_atr_min
            and beyond_to_atr >= cfg.close_beyond_structure_atr_min
        )
        return DisplacementMetrics(
            body_to_range=body_to_range,
            body_to_atr=body_to_atr,
            close_beyond_structure_atr=beyond_to_atr,
            atr=atr or 0.0,
            body_size=body,
            candle_range=candle_range,
            is_aggressive=aggressive,
        )


class TjrPoiEngine:
    def __init__(self, config: AtlasConfig) -> None:
        self.config = config

    def detect(
        self,
        *,
        sweep: TjrSweep,
        mss: TjrMss,
        candles: list[Candle],
    ) -> TjrPoi | None:
        index_by_time = {
            candle.timestamp: index for index, candle in enumerate(candles)
        }
        mss_index = index_by_time.get(mss.break_timestamp)
        sweep_index = index_by_time.get(sweep.sweep_timestamp)
        if mss_index is None or sweep_index is None:
            return None
        candidates: list[tuple[tuple[TjrPoiType, ...], float, float, int]] = []

        # Imbalance must be part of the displacement leg, not an unrelated later FVG.
        for index in range(max(sweep_index + 2, 2), min(mss_index + 3, len(candles))):
            first, third = candles[index - 2], candles[index]
            if not first.is_closed or not third.is_closed:
                continue
            if sweep.direction == TradeDirection.LONG and third.low > first.high:
                candidates.append(
                    ((TjrPoiType.FVG,), first.high, third.low, third.timestamp)
                )
            if sweep.direction == TradeDirection.SHORT and third.high < first.low:
                candidates.append(
                    ((TjrPoiType.FVG,), third.high, first.low, third.timestamp)
                )

        start = max(sweep_index, mss_index - self.config.tjr_exact.orderblock_lookback)
        for candle in reversed(candles[start:mss_index]):
            if not candle.is_closed:
                continue
            opposite = (
                candle.bearish
                if sweep.direction == TradeDirection.LONG
                else candle.bullish
            )
            if opposite:
                candidates.append(
                    (
                        (TjrPoiType.ORDERBLOCK,),
                        candle.low,
                        candle.high,
                        mss.break_timestamp,
                    )
                )
                break

        fib = (sweep.sweep_extreme + mss.impulse_extreme) / 2
        atr = mss.displacement.atr
        half_band = max(
            atr * 0.025, abs(mss.impulse_extreme - sweep.sweep_extreme) * 0.0025
        )
        candidates.append(
            (
                (TjrPoiType.FIBONACCI_50,),
                fib - half_band,
                fib + half_band,
                mss.break_timestamp,
            )
        )
        candidates.extend(self._confluences(candidates, fib, atr))
        if not candidates:
            return None
        priority = {
            TjrPoiType.FVG: 3,
            TjrPoiType.ORDERBLOCK: 2,
            TjrPoiType.FIBONACCI_50: 1,
        }
        candidates.sort(
            key=lambda item: (
                len(item[0]),
                sum(priority[kind] for kind in item[0]),
                item[3],
            ),
            reverse=True,
        )
        types, lower, upper, created_at = candidates[0]
        if lower >= upper or not all(isfinite(value) for value in (lower, upper)):
            return None
        return TjrPoi(
            poi_id=_stable_id(
                "poi", sweep.sequence_id, *(kind.value for kind in types), lower, upper
            ),
            sequence_id=sweep.sequence_id,
            poi_types=types,
            upper=upper,
            lower=lower,
            midpoint=(lower + upper) / 2,
            created_at=created_at,
            confluence_rank=len(types),
        )

    @staticmethod
    def _confluences(
        candidates: list[tuple[tuple[TjrPoiType, ...], float, float, int]],
        fib: float,
        atr: float,
    ) -> list[tuple[tuple[TjrPoiType, ...], float, float, int]]:
        combined: list[tuple[tuple[TjrPoiType, ...], float, float, int]] = []
        base = list(candidates)
        for index, first in enumerate(base):
            for second in base[index + 1 :]:
                types = tuple(dict.fromkeys(first[0] + second[0]))
                lower = max(first[1], second[1])
                upper = min(first[2], second[2])
                if lower >= upper:
                    continue
                if (
                    TjrPoiType.FIBONACCI_50 not in types
                    and lower - atr * 0.05 <= fib <= upper + atr * 0.05
                ):
                    types += (TjrPoiType.FIBONACCI_50,)
                combined.append((types, lower, upper, max(first[3], second[3])))
        return combined


class TjrReactionEngine:
    def __init__(self, config: AtlasConfig) -> None:
        self.config = config

    def detect(
        self,
        *,
        sweep: TjrSweep,
        mss: TjrMss,
        poi: TjrPoi,
        candles: list[Candle],
    ) -> tuple[TjrReaction | None, bool, bool]:
        after = [
            candle
            for candle in candles
            if candle.is_closed
            and candle.timestamp > max(mss.break_timestamp, poi.created_at)
        ][: self.config.tjr_exact.max_mss_to_retrace_bars]
        touched = False
        fully_mitigated = False
        reaction_bars = 0
        for candle in after:
            touches = candle.low <= poi.upper and candle.high >= poi.lower
            if not touched and not touches:
                continue
            if touches:
                touched = True
            if touched:
                reaction_bars += 1
            if reaction_bars > self.config.tjr_exact.max_reaction_wait_bars:
                break
            if sweep.direction == TradeDirection.LONG:
                fully_mitigated = candle.close < poi.lower
                directional = candle.bullish and candle.close >= poi.midpoint
            else:
                fully_mitigated = candle.close > poi.upper
                directional = candle.bearish and candle.close <= poi.midpoint
            ratio = candle.body_size / candle.range if candle.range > 0 else 0.0
            if fully_mitigated:
                return None, True, True
            if (
                directional
                and ratio >= self.config.tjr_exact.reaction_body_to_range_min
            ):
                return (
                    TjrReaction(
                        reaction_id=_stable_id(
                            "reaction", sweep.sequence_id, candle.timestamp
                        ),
                        sequence_id=sweep.sequence_id,
                        direction=sweep.direction,
                        timestamp=candle.timestamp,
                        body_to_range=ratio,
                        candle=candle,
                    ),
                    True,
                    False,
                )
        return None, touched, fully_mitigated


class TjrTradePlanEngine:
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

    def build(
        self,
        *,
        symbol: str,
        sweep: TjrSweep,
        mss: TjrMss,
        poi: TjrPoi,
        reaction: TjrReaction,
        levels: tuple[LiquidityLevel, ...],
        as_of: int,
    ) -> tuple[TjrTradePlan | None, TjrStatus, str]:
        entry = reaction.candle.close
        atr = mss.displacement.atr
        buffer = max(atr * 0.05, entry * 0.0001)
        minimum_distance = atr * self.config.risk.minimum_stop_atr_ratio
        if sweep.direction == TradeDirection.LONG:
            structural_stop = min(poi.lower, reaction.candle.low) - buffer
            execution_stop = min(structural_stop, entry - minimum_distance)
            invalidation = sweep.sweep_extreme - buffer
            targets = sorted(
                {
                    level.price
                    for level in levels
                    if level.price > entry
                    and level.level_id != sweep.liquidity_level_id
                    and level.available_as_target
                    and not level.swept
                    and not level.invalidated
                    and level.created_at <= reaction.timestamp
                }
            )
        else:
            structural_stop = max(poi.upper, reaction.candle.high) + buffer
            execution_stop = max(structural_stop, entry + minimum_distance)
            invalidation = sweep.sweep_extreme + buffer
            targets = sorted(
                {
                    level.price
                    for level in levels
                    if level.price < entry
                    and level.level_id != sweep.liquidity_level_id
                    and level.available_as_target
                    and not level.swept
                    and not level.invalidated
                    and level.created_at <= reaction.timestamp
                },
                reverse=True,
            )
        if len(targets) < 2:
            return (
                None,
                TjrStatus.NO_VALID_TARGETS,
                "Zwei frische externe Liquiditätsziele fehlen.",
            )
        tp1, tp2 = targets[0], targets[1]
        first = self.costs.estimate(entry=entry, stop=execution_stop, target=tp1)
        second = self.costs.estimate(entry=entry, stop=execution_stop, target=tp2)
        if first is None or second is None:
            return (
                None,
                TjrStatus.RISK_BLOCKED,
                "Entry-, Stop- oder Zielgeometrie ist ungültig.",
            )
        weighted = first.net_rr * self.config.tjr_exact.tp1_fraction + second.net_rr * (
            1 - self.config.tjr_exact.tp1_fraction
        )
        age = max(0, (as_of - reaction.timestamp) // FIVE_MINUTES_MS)
        geometry_valid = (
            execution_stop < entry < tp1 < tp2
            if sweep.direction == TradeDirection.LONG
            else execution_stop > entry > tp1 > tp2
        )
        is_valid = (
            geometry_valid
            and age <= self.config.tjr_exact.max_execution_delay_bars
            and weighted >= self.config.tjr_exact.minimum_weighted_net_rr
        )
        if not geometry_valid:
            reason = "Stop, Entry und Ziele liegen nicht in der richtigen Reihenfolge."
            status = TjrStatus.RISK_BLOCKED
        elif age > self.config.tjr_exact.max_execution_delay_bars:
            reason = "Die bestätigte Reaktion ist für eine neue Ausführung zu alt."
            status = TjrStatus.MISSED
        elif weighted < self.config.tjr_exact.minimum_weighted_net_rr:
            reason = (
                f"Gewichtetes Netto-RR {weighted:.2f} liegt unter "
                f"{self.config.tjr_exact.minimum_weighted_net_rr:.2f}."
            )
            status = TjrStatus.RISK_BLOCKED
        else:
            reason = "Reaktion bestätigt; struktureller Stop und zwei Liquiditätsziele sind gültig."
            status = TjrStatus.TRADE_READY
        plan = TjrTradePlan(
            sequence_id=sweep.sequence_id,
            symbol=symbol,
            direction=sweep.direction,
            planned_entry=entry,
            requested_entry=entry,
            confirmation_candle_time=reaction.timestamp,
            execution_stop=execution_stop,
            setup_invalidation=invalidation,
            tp1=tp1,
            tp2=tp2,
            gross_rr_tp1=first.gross_rr,
            gross_rr_tp2=second.gross_rr,
            net_rr_tp1=first.net_rr,
            net_rr_tp2=second.net_rr,
            weighted_net_rr=weighted,
            signal_age_bars=int(age),
            is_valid=is_valid,
            reason=reason,
        )
        return plan, status, reason


class TjrExactEngine:
    """Deterministic TJR_EXACT coordinator; it never submits an order."""

    STRATEGY_ID = "TJR_EXACT"

    def __init__(self, config: AtlasConfig) -> None:
        self.config = config
        self.sessions = TjrSessionEngine(config.sessions)
        self.liquidity = TjrLiquidityEngine(config)
        self.sweeps = TjrSweepEngine(self.sessions)
        self.mss = TjrMssEngine(config)
        self.poi = TjrPoiEngine(config)
        self.reaction = TjrReactionEngine(config)
        self.plans = TjrTradePlanEngine(config)
        self.consumed_level_ids: set[str] = set()
        self.last_result: TjrResult | None = None

    def mark_sequence_consumed(self, sequence: TjrSequence) -> None:
        self.consumed_level_ids.add(sequence.liquidity_level.level_id)

    def evaluate(
        self,
        *,
        symbol: str,
        market: MarketData,
        as_of: int | None = None,
        data_healthy: bool = True,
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
                "Keine neue Entscheidung, bis die Datenprüfung wieder grün ist.",
                "Gesunde, vollständige 5m-Daten",
                ("Data-Health blockiert neue Signale.",),
            )
        detected_sweeps = self.sweeps.detect_all(
            levels, candles, consumed_level_ids=self.consumed_level_ids
        )
        swept_ids = {item.liquidity_level_id for item in detected_sweeps}
        levels = tuple(
            replace(level, swept=level.level_id in swept_ids) for level in levels
        )
        levels_by_id = {level.level_id: level for level in levels}
        candidates = [
            self._build_sequence(
                symbol=symbol,
                sweep=sweep,
                level=levels_by_id[sweep.liquidity_level_id],
                levels=levels,
                candles=candles,
                as_of=effective_as_of,
            )
            for sweep in detected_sweeps
            if sweep.liquidity_level_id in levels_by_id
        ]
        active = self._select(candidates)
        if active is None:
            status = (
                TjrStatus.NO_SETUP if session.is_tradable else TjrStatus.SESSION_CLOSED
            )
            initial_missing = "Sweep eines bestätigten externen Liquiditätslevels"
            result = self._result(
                symbol,
                status,
                TradeDirection.NONE,
                session,
                levels,
                None,
                5,
                "Kein vollständiger TJR-Setup-Pfad aktiv.",
                session.reason,
                initial_missing,
            )
            self.last_result = result
            return result
        status = active.status
        warnings: tuple[str, ...] = ()
        if not session.is_tradable:
            status = TjrStatus.SESSION_CLOSED
            warnings = ("Keine neue Ausführung außerhalb London/New York.",)
        readiness, summary, detail, missing = self._describe(active)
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
        )
        self.last_result = result
        return result

    def _build_sequence(
        self,
        *,
        symbol: str,
        sweep: TjrSweep,
        level: LiquidityLevel,
        levels: tuple[LiquidityLevel, ...],
        candles: list[Candle],
        as_of: int,
    ) -> TjrSequence:
        created = sweep.sweep_timestamp
        session = self.sessions.state(sweep.sweep_timestamp).session
        mss = self.mss.detect(sweep, candles)
        if mss is None:
            elapsed = sum(
                candle.timestamp > sweep.confirmation_timestamp for candle in candles
            )
            status = (
                TjrStatus.EXPIRED
                if elapsed > self.config.tjr_exact.max_sweep_to_mss_bars
                else TjrStatus.WAITING_FOR_MSS
            )
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                status,
                level,
                sweep,
                created_at=created,
                updated_at=as_of,
            )
        poi = self.poi.detect(sweep=sweep, mss=mss, candles=candles)
        if poi is None:
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                TjrStatus.WAITING_FOR_POI,
                level,
                sweep,
                mss=mss,
                created_at=created,
                updated_at=as_of,
            )
        reaction, touched, mitigated = self.reaction.detect(
            sweep=sweep, mss=mss, poi=poi, candles=candles
        )
        poi = replace(
            poi, tested=touched, fully_mitigated=mitigated, invalidated=mitigated
        )
        if mitigated:
            return TjrSequence(
                sweep.sequence_id,
                symbol,
                sweep.direction,
                session,
                TjrStatus.INVALIDATED,
                level,
                sweep,
                mss=mss,
                poi=poi,
                created_at=created,
                updated_at=as_of,
                invalidation_reason="POI wurde ohne gültige Reaktion vollständig durchhandelt.",
            )
        if reaction is None:
            after_count = sum(
                candle.timestamp > max(mss.break_timestamp, poi.created_at)
                for candle in candles
            )
            if after_count > self.config.tjr_exact.max_mss_to_retrace_bars:
                status = TjrStatus.EXPIRED
            else:
                status = (
                    TjrStatus.WAITING_FOR_REACTION
                    if touched
                    else TjrStatus.WAITING_FOR_RETRACE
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
                created_at=created,
                updated_at=as_of,
            )
        plan, status, reason = self.plans.build(
            symbol=symbol,
            sweep=sweep,
            mss=mss,
            poi=poi,
            reaction=reaction,
            levels=levels,
            as_of=as_of,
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
            created_at=created,
            updated_at=as_of,
            invalidation_reason=reason if status == TjrStatus.INVALIDATED else None,
        )

    @staticmethod
    def _select(candidates: list[TjrSequence]) -> TjrSequence | None:
        terminal = {TjrStatus.EXPIRED, TjrStatus.INVALIDATED, TjrStatus.MISSED}
        active = [item for item in candidates if item.status not in terminal]
        if not active:
            return max(candidates, key=lambda item: item.updated_at, default=None)
        ranks = {
            TjrStatus.TRADE_READY: 9,
            TjrStatus.RISK_BLOCKED: 8,
            TjrStatus.NO_VALID_TARGETS: 8,
            TjrStatus.WAITING_FOR_REACTION: 7,
            TjrStatus.WAITING_FOR_RETRACE: 6,
            TjrStatus.WAITING_FOR_POI: 5,
            TjrStatus.WAITING_FOR_MSS: 4,
        }
        return max(
            active,
            key=lambda item: (
                ranks.get(item.status, 0),
                item.updated_at,
                item.sweep.sweep_timestamp,
            ),
        )

    @staticmethod
    def _describe(sequence: TjrSequence) -> tuple[int, str, str, str | None]:
        direction = "Long" if sequence.direction == TradeDirection.LONG else "Short"
        level = sequence.liquidity_level.level_type.value.replace("_", " ")
        if sequence.status == TjrStatus.WAITING_FOR_MSS:
            return (
                25,
                f"{direction}: Sweep bestätigt.",
                f"{level} wurde zurückerobert.",
                "Aggressiver 5m-MSS per Schlusskurs",
            )
        if sequence.status == TjrStatus.WAITING_FOR_POI:
            return (
                45,
                f"{direction}: Aggressiver MSS bestätigt.",
                "Sweep und Strukturwechsel sind zeitlich verknüpft.",
                "Passender FVG-, OB- oder Fib-POI",
            )
        if sequence.status == TjrStatus.WAITING_FOR_RETRACE:
            return (
                65,
                f"{direction}: POI liegt bereit.",
                "Kein rückwirkender Fill; Preis muss in den POI zurückkehren.",
                "Retrace in den aktiven POI",
            )
        if sequence.status == TjrStatus.WAITING_FOR_REACTION:
            return (
                78,
                f"{direction}: POI wurde erreicht.",
                "Die Berührung allein ist noch kein Entry.",
                "Richtungsbestätigende 5m-Reaktionskerze",
            )
        if sequence.status == TjrStatus.TRADE_READY:
            return (
                100,
                f"{direction}: Tradeplan ist ausführungsbereit.",
                "Reaktion, Stop, Kosten und zwei Ziele sind konsistent.",
                None,
            )
        if sequence.status == TjrStatus.NO_VALID_TARGETS:
            return (
                80,
                f"{direction}: Setup ohne zwei gültige Ziele.",
                "Der Markt bietet keine saubere TP1-/TP2-Struktur.",
                "Zwei frische externe Liquiditätsziele",
            )
        if sequence.status == TjrStatus.RISK_BLOCKED:
            return (
                82,
                f"{direction}: Setup vom Risiko blockiert.",
                (
                    sequence.trade_plan.reason
                    if sequence.trade_plan
                    else "Risikogeometrie blockiert."
                ),
                "Ausreichendes Netto-RR",
            )
        if sequence.status == TjrStatus.INVALIDATED:
            return (
                0,
                f"{direction}: Sequenz invalidiert.",
                sequence.invalidation_reason or "Struktur ungültig.",
                "Neuer unabhängiger Sweep",
            )
        if sequence.status in {TjrStatus.EXPIRED, TjrStatus.MISSED}:
            return (
                10,
                f"{direction}: Signal ist abgelaufen.",
                "Die Freshness-Grenze verhindert verspätetes Hinterherlaufen.",
                "Neuer frischer Sweep",
            )
        return (
            15,
            f"{direction}: Sequenz beobachtet.",
            "Atlas wartet auf objektive Bestätigung.",
            "Nächster Sequenzschritt",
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
    ) -> TjrResult:
        return TjrResult(
            strategy_id=TjrExactEngine.STRATEGY_ID,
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
        )
