from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from typing import TYPE_CHECKING

from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult
from engine.volatility import ATREngine

if TYPE_CHECKING:
    from engine.take_profit import TakeProfitResult


class RiskStatus(str, Enum):
    NOT_AVAILABLE = "not_available"
    PREVIEW = "preview"
    READY = "ready"
    INVALID = "invalid"


class StopMethod(str, Enum):
    SEQUENCE_SWEEP_EXTREME = "sequence_sweep_extreme"
    LOWER_TIMEFRAME_SWING_1M = "lower_timeframe_swing_1m"
    LOWER_TIMEFRAME_SWING_5M = "lower_timeframe_swing_5m"
    FVG_BOUNDARY_FALLBACK = "fvg_boundary_fallback"
    ATR_MINIMUM = "atr_minimum"
    NONE = "none"


@dataclass(frozen=True)
class StopCandidate:
    price: float
    method: StopMethod
    source: str
    timeframe: str | None
    distance_points: float


@dataclass(frozen=True)
class RiskPlan:
    status: RiskStatus
    direction: TradeDirection

    entry: float | None
    stop_loss: float | None
    take_profit: float | None

    risk_points: float | None
    reward_points: float | None
    risk_reward_ratio: float | None

    reason: str
    stop_method: StopMethod = StopMethod.NONE
    dynamic_target: float | None = None
    dynamic_reward_points: float | None = None
    dynamic_risk_reward_ratio: float | None = None
    stop_source: str | None = None
    stop_timeframe: str | None = None
    alternative_stop_candidates: tuple[StopCandidate, ...] = ()
    setup_invalidation: float | None = None
    setup_invalidation_source: str | None = None
    stop_distance_percent: float | None = None
    atr_1m: float | None = None
    atr_5m: float | None = None
    stop_atr_ratio: float | None = None
    sequence_id: str | None = None

    @property
    def minimum_target(self) -> float | None:
        """Expliziter Alias für das bisherige take_profit-Feld."""

        return self.take_profit


class RiskEngine:
    """Erstellt Preview- oder Ready-Risk-Pläne aus strukturierten Fakten."""

    def __init__(
        self,
        *,
        minimum_rr: float = 2.0,
        minimum_stop_atr_ratio: float = 0.7,
        atr_period: int = 14,
    ) -> None:
        if minimum_rr <= 0:
            raise ValueError("minimum_rr muss größer als 0 sein.")
        self.minimum_rr = minimum_rr
        if minimum_stop_atr_ratio <= 0:
            raise ValueError("minimum_stop_atr_ratio muss positiv sein.")
        self.minimum_stop_atr_ratio = minimum_stop_atr_ratio
        self.atr_engine = ATREngine(period=atr_period)

    def calculate(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None = None,
        entry_result: EntryResult | None = None,
        timeframe: str = "15m",
    ) -> RiskPlan:
        if decision is None:
            return self._empty_plan(reason="Noch keine Entscheidung vorhanden.")
        if decision.direction == TradeDirection.NONE:
            return self._empty_plan(
                reason="Keine eindeutige Handelsrichtung vorhanden."
            )
        if sequence_result is None or not sequence_result.sequence_valid:
            return self._empty_plan(
                direction=decision.direction,
                reason="Keine gültige Setup-Sequenz für den Risk-Plan vorhanden.",
            )
        if sequence_result.direction != decision.direction:
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason=("Sequenz- und Entscheidungsrichtung stimmen nicht überein."),
            )

        matching_fvg = sequence_result.fvg
        if matching_fvg is None:
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason="Die gültige Setup-Sequenz enthält kein FVG.",
            )
        if matching_fvg.is_filled:
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason="Das FVG der Setup-Sequenz ist bereits gefüllt.",
            )
        expected_fvg = (
            "bullish" if decision.direction == TradeDirection.LONG else "bearish"
        )
        if matching_fvg.fvg_type.value != expected_fvg:
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason="FVG- und Entscheidungsrichtung stimmen nicht überein.",
            )

        entry_confirmed = bool(
            entry_result is not None
            and entry_result.status == EntryStatus.READY
            and entry_result.entry_ready
        )
        if entry_result is not None and entry_result.direction not in (
            decision.direction,
            TradeDirection.NONE,
        ):
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason="Entry- und Entscheidungsrichtung stimmen nicht überein.",
            )
        if entry_result is not None and entry_result.status == EntryStatus.INVALID:
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason=f"Der Entry-Plan ist ungültig: {entry_result.reason}",
            )

        entry = self._resolve_entry(
            entry_result=entry_result,
            sequence_fvg=matching_fvg,
            entry_confirmed=entry_confirmed,
        )
        if entry is None or not isfinite(entry):
            return self._empty_plan(
                status=RiskStatus.INVALID,
                direction=decision.direction,
                reason="Kein mathematisch gültiger Entry verfügbar.",
            )

        setup_invalidation = self._sequence_sweep_extreme(
            sequence_result=sequence_result,
            direction=decision.direction,
        )

        atr_1m = self.atr_engine.calculate(
            memory.get_timeframe("1m").candles,
            timeframe="1m",
        ).value
        atr_5m = self.atr_engine.calculate(
            memory.get_timeframe("5m").candles,
            timeframe="5m",
        ).value
        stop_candidate, alternatives = self._select_stop_candidate(
            memory=memory,
            direction=decision.direction,
            entry=entry,
            sequence_result=sequence_result,
            entry_result=entry_result,
            entry_confirmed=entry_confirmed,
            atr_1m=atr_1m,
            atr_5m=atr_5m,
        )
        stop_loss = stop_candidate.price if stop_candidate is not None else None
        stop_method = (
            stop_candidate.method if stop_candidate is not None else StopMethod.NONE
        )
        if stop_loss is None or stop_method == StopMethod.NONE:
            return self._invalid_plan(
                direction=decision.direction,
                entry=entry,
                reason="Kein strukturell gültiges Stop-Level verfügbar.",
            )
        if not self._stop_is_valid(
            direction=decision.direction,
            entry=entry,
            stop_loss=stop_loss,
        ):
            return self._invalid_plan(
                direction=decision.direction,
                entry=entry,
                stop_loss=stop_loss,
                stop_method=stop_method,
                reason="Stop und Entry ergeben kein gültiges gerichtetes Risiko.",
            )

        risk_points = abs(entry - stop_loss)
        if risk_points <= 0 or not isfinite(risk_points):
            return self._invalid_plan(
                direction=decision.direction,
                entry=entry,
                stop_loss=stop_loss,
                stop_method=stop_method,
                reason="Das berechnete Risiko ist kleiner oder gleich null.",
            )

        reward_points = risk_points * self.minimum_rr
        minimum_target = (
            entry + reward_points
            if decision.direction == TradeDirection.LONG
            else entry - reward_points
        )
        if not self._target_is_valid(
            direction=decision.direction,
            entry=entry,
            target=minimum_target,
        ):
            return self._invalid_plan(
                direction=decision.direction,
                entry=entry,
                stop_loss=stop_loss,
                stop_method=stop_method,
                reason="Das Mindestziel liegt auf der falschen Seite des Entries.",
            )

        status = RiskStatus.READY if entry_confirmed else RiskStatus.PREVIEW
        reference_atr = max(
            (value for value in (atr_1m, atr_5m) if value is not None),
            default=None,
        )
        entry_kind = (
            "einem bestätigten 1m-Entry"
            if entry_confirmed
            else "einem möglichen FVG-Entry"
        )
        return RiskPlan(
            status=status,
            direction=decision.direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=minimum_target,
            risk_points=risk_points,
            reward_points=reward_points,
            risk_reward_ratio=self.minimum_rr,
            stop_method=stop_method,
            stop_source=(stop_candidate.source if stop_candidate is not None else None),
            stop_timeframe=(
                stop_candidate.timeframe if stop_candidate is not None else None
            ),
            alternative_stop_candidates=alternatives,
            setup_invalidation=setup_invalidation,
            setup_invalidation_source=(
                "sequence_sweep_low"
                if decision.direction == TradeDirection.LONG
                else "sequence_sweep_high"
            ),
            stop_distance_percent=(
                risk_points / abs(entry) * 100 if entry != 0 else None
            ),
            atr_1m=atr_1m,
            atr_5m=atr_5m,
            stop_atr_ratio=(
                risk_points / reference_atr
                if reference_atr is not None and reference_atr > 0
                else None
            ),
            sequence_id=sequence_result.resolve_sequence_id(memory.symbol),
            reason=(
                f"Risk-Plan aus {entry_kind} und strukturellem Stop "
                f"({stop_method.value}) berechnet."
            ),
        )

    def _select_stop_candidate(
        self,
        *,
        memory: MarketMemory,
        direction: TradeDirection,
        entry: float,
        sequence_result: SetupSequenceResult,
        entry_result: EntryResult | None,
        entry_confirmed: bool,
        atr_1m: float | None,
        atr_5m: float | None,
    ) -> tuple[StopCandidate | None, tuple[StopCandidate, ...]]:
        candidates: list[StopCandidate] = []

        def add(
            price: float | None,
            method: StopMethod,
            source: str,
            timeframe: str | None,
        ) -> None:
            if price is None or not self._stop_is_valid(
                direction=direction,
                entry=entry,
                stop_loss=price,
            ):
                return
            candidate = StopCandidate(
                price=price,
                method=method,
                source=source,
                timeframe=timeframe,
                distance_points=abs(entry - price),
            )
            if all(abs(item.price - price) > 1e-9 for item in candidates):
                candidates.append(candidate)

        if entry_confirmed:
            add(
                self._latest_relevant_swing(
                    memory=memory,
                    timeframe="1m",
                    direction=direction,
                    entry=entry,
                ),
                StopMethod.LOWER_TIMEFRAME_SWING_1M,
                "latest_relevant_1m_swing",
                "1m",
            )
            add(
                self._latest_relevant_swing(
                    memory=memory,
                    timeframe="5m",
                    direction=direction,
                    entry=entry,
                ),
                StopMethod.LOWER_TIMEFRAME_SWING_5M,
                "latest_relevant_5m_swing",
                "5m",
            )
        add(
            self._sequence_sweep_extreme(
                sequence_result=sequence_result,
                direction=direction,
            ),
            StopMethod.SEQUENCE_SWEEP_EXTREME,
            "setup_sequence_sweep_extreme",
            sequence_result.timeframe,
        )
        setup_invalidation = self._sequence_sweep_extreme(
            sequence_result=sequence_result,
            direction=direction,
        )
        setup_invalidation_valid = bool(
            setup_invalidation is not None
            and self._stop_is_valid(
                direction=direction,
                entry=entry,
                stop_loss=setup_invalidation,
            )
        )
        if entry_result is not None and setup_invalidation_valid:
            entry_boundary = (
                entry_result.zone_lower
                if direction == TradeDirection.LONG
                else entry_result.zone_upper
            )
            add(
                float(entry_boundary) if entry_boundary is not None else None,
                StopMethod.FVG_BOUNDARY_FALLBACK,
                "entry_fvg_boundary",
                entry_result.timeframe,
            )
        if sequence_result.fvg is not None:
            setup_boundary = (
                float(sequence_result.fvg.lower_bound)
                if direction == TradeDirection.LONG
                else float(sequence_result.fvg.upper_bound)
            )
            add(
                setup_boundary,
                StopMethod.FVG_BOUNDARY_FALLBACK,
                "setup_fvg_boundary",
                sequence_result.timeframe,
            )

        available_atr = [value for value in (atr_1m, atr_5m) if value is not None]
        minimum_distance = (
            max(available_atr) * self.minimum_stop_atr_ratio if available_atr else 0.0
        )
        if minimum_distance > 0:
            atr_price = (
                entry - minimum_distance
                if direction == TradeDirection.LONG
                else entry + minimum_distance
            )
            add(
                atr_price,
                StopMethod.ATR_MINIMUM,
                "configured_atr_minimum",
                "1m/5m",
            )

        if not candidates:
            return None, ()
        selected = next(
            (
                item
                for item in candidates
                if item.method != StopMethod.ATR_MINIMUM
                and item.distance_points >= minimum_distance
            ),
            None,
        )
        if selected is None:
            selected = next(
                (item for item in candidates if item.method == StopMethod.ATR_MINIMUM),
                max(candidates, key=lambda item: item.distance_points),
            )
        return selected, tuple(candidates)

    @staticmethod
    def attach_dynamic_target(
        risk_plan: RiskPlan,
        target_plan: TakeProfitResult | None,
    ) -> RiskPlan:
        if (
            risk_plan.status not in (RiskStatus.PREVIEW, RiskStatus.READY)
            or risk_plan.entry is None
            or risk_plan.risk_points is None
            or risk_plan.risk_points <= 0
            or target_plan is None
            or target_plan.take_profit is None
            or target_plan.direction != risk_plan.direction
        ):
            return risk_plan
        dynamic_target = float(target_plan.take_profit)
        dynamic_reward = abs(dynamic_target - risk_plan.entry)
        dynamic_rr = dynamic_reward / risk_plan.risk_points
        return replace(
            risk_plan,
            dynamic_target=dynamic_target,
            dynamic_reward_points=dynamic_reward,
            dynamic_risk_reward_ratio=dynamic_rr,
        )

    @staticmethod
    def _resolve_entry(
        *,
        entry_result: EntryResult | None,
        sequence_fvg,
        entry_confirmed: bool,
    ) -> float | None:
        if entry_confirmed:
            return (
                float(entry_result.entry_price)
                if entry_result is not None and entry_result.entry_price is not None
                else None
            )
        if entry_result is not None and entry_result.entry_price is not None:
            return float(entry_result.entry_price)
        return float(sequence_fvg.middle)

    @staticmethod
    def _sequence_sweep_extreme(
        *,
        sequence_result: SetupSequenceResult,
        direction: TradeDirection,
    ) -> float | None:
        sweep = sequence_result.sweep
        if sweep is None:
            return None
        attribute = "candle_low" if direction == TradeDirection.LONG else "candle_high"
        value = getattr(sweep, attribute, None)
        if value is None:
            return None
        value = float(value)
        return value if isfinite(value) else None

    @staticmethod
    def _latest_relevant_swing(
        *,
        memory: MarketMemory,
        timeframe: str,
        direction: TradeDirection,
        entry: float,
    ) -> float | None:
        timeframe_memory = memory.get_timeframe(timeframe)
        expected_type = "low" if direction == TradeDirection.LONG else "high"
        candidates = []
        for swing in timeframe_memory.swings:
            swing_type = str(getattr(swing, "swing_type", "")).lower()
            price = getattr(swing, "price", None)
            if expected_type not in swing_type or price is None:
                continue
            price = float(price)
            if not isfinite(price):
                continue
            if direction == TradeDirection.LONG and price >= entry:
                continue
            if direction == TradeDirection.SHORT and price <= entry:
                continue
            timestamp = SetupSequenceEngine.normalize_timestamp(
                getattr(swing, "timestamp", 0)
            )
            candidates.append((timestamp, price))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]

    @staticmethod
    def _stop_is_valid(
        *,
        direction: TradeDirection,
        entry: float,
        stop_loss: float,
    ) -> bool:
        if not isfinite(entry) or not isfinite(stop_loss):
            return False
        if direction == TradeDirection.LONG:
            return stop_loss < entry
        if direction == TradeDirection.SHORT:
            return stop_loss > entry
        return False

    @staticmethod
    def _target_is_valid(
        *,
        direction: TradeDirection,
        entry: float,
        target: float,
    ) -> bool:
        if not isfinite(entry) or not isfinite(target):
            return False
        if direction == TradeDirection.LONG:
            return target > entry
        if direction == TradeDirection.SHORT:
            return target < entry
        return False

    @staticmethod
    def _invalid_plan(
        *,
        direction: TradeDirection,
        reason: str,
        entry: float | None = None,
        stop_loss: float | None = None,
        stop_method: StopMethod = StopMethod.NONE,
    ) -> RiskPlan:
        return RiskPlan(
            status=RiskStatus.INVALID,
            direction=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=None,
            risk_points=(
                abs(entry - stop_loss)
                if entry is not None and stop_loss is not None
                else None
            ),
            reward_points=None,
            risk_reward_ratio=None,
            stop_method=stop_method,
            reason=reason,
        )

    @staticmethod
    def _empty_plan(
        *,
        reason: str,
        status: RiskStatus = RiskStatus.NOT_AVAILABLE,
        direction: TradeDirection = TradeDirection.NONE,
    ) -> RiskPlan:
        return RiskPlan(
            status=status,
            direction=direction,
            entry=None,
            stop_loss=None,
            take_profit=None,
            risk_points=None,
            reward_points=None,
            risk_reward_ratio=None,
            stop_method=StopMethod.NONE,
            reason=reason,
        )
