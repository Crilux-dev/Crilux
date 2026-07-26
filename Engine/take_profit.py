from dataclasses import dataclass
from enum import Enum
from typing import Any

from engine.decision import DecisionResult, TradeDirection
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult


class TakeProfitStatus(str, Enum):
    VALID = "valid"
    PREVIEW = "preview"
    INVALID = "invalid"
    NOT_AVAILABLE = "not_available"


class TakeProfitTargetType(str, Enum):
    SWING_LIQUIDITY = "swing_liquidity"
    MINIMUM_RR_FALLBACK = "minimum_rr_fallback"
    NONE = "none"


@dataclass(frozen=True)
class TakeProfitResult:
    status: TakeProfitStatus
    direction: TradeDirection
    timeframe: str
    target_type: TakeProfitTargetType
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    target_timestamp: int | None
    risk_points: float | None
    reward_points: float | None
    risk_reward_ratio: float | None
    candidate_count: int
    target_ready: bool
    reason: str
    sequence_id: str | None = None


class TakeProfitEngine:
    """Bestimmt ein strukturbasiertes TP-Ziel ohne Orderausführung."""

    def __init__(
        self,
        *,
        minimum_rr: float = 2.0,
        swing_confirmation_bars: int = 2,
    ) -> None:
        if minimum_rr <= 0:
            raise ValueError("minimum_rr muss größer als 0 sein.")
        if swing_confirmation_bars < 1:
            raise ValueError("swing_confirmation_bars muss mindestens 1 sein.")
        self.minimum_rr = minimum_rr
        self.swing_confirmation_bars = swing_confirmation_bars

    def calculate(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        risk_plan: RiskPlan | None,
        sequence_result: SetupSequenceResult | None,
        timeframe: str = "15m",
        as_of_timestamp: Any | None = None,
    ) -> TakeProfitResult:
        if decision is None:
            return self._empty(reason="Noch keine Marktentscheidung vorhanden.")
        if decision.direction == TradeDirection.NONE:
            return self._empty(reason="Keine eindeutige Handelsrichtung vorhanden.")
        if sequence_result is None or not sequence_result.sequence_valid:
            return self._empty(
                direction=decision.direction,
                reason="Keine gültige Setup-Sequenz für die TP-Berechnung vorhanden.",
            )
        if sequence_result.direction != decision.direction:
            return self._empty(
                status=TakeProfitStatus.INVALID,
                direction=decision.direction,
                reason="Sequenz- und Entscheidungsrichtung stimmen nicht überein.",
            )
        if risk_plan is None or risk_plan.status == RiskStatus.NOT_AVAILABLE:
            return self._empty(
                direction=decision.direction,
                reason="Kein Risk-Plan für die TP-Berechnung vorhanden.",
            )
        if risk_plan.status == RiskStatus.INVALID:
            return self._empty(
                status=TakeProfitStatus.INVALID,
                direction=decision.direction,
                reason=f"Der Risk-Plan ist ungültig: {risk_plan.reason}",
            )
        if risk_plan.direction != decision.direction:
            return self._empty(
                status=TakeProfitStatus.INVALID,
                direction=decision.direction,
                reason="Risk- und Entscheidungsrichtung stimmen nicht überein.",
            )
        if risk_plan.entry is None or risk_plan.stop_loss is None:
            return self._empty(
                status=TakeProfitStatus.INVALID,
                direction=decision.direction,
                reason="Risk-Plan enthält keinen Entry oder Stop.",
            )

        entry = float(risk_plan.entry)
        stop_loss = float(risk_plan.stop_loss)
        risk_points = abs(entry - stop_loss)
        if risk_points <= 0:
            return self._empty(
                status=TakeProfitStatus.INVALID,
                direction=decision.direction,
                reason="Das Risiko ist kleiner oder gleich null.",
            )

        timeframe_memory = memory.get_timeframe(timeframe)
        closed_candles = sorted(
            (
                candle
                for candle in timeframe_memory.candles
                if getattr(candle, "is_closed", True)
            ),
            key=lambda candle: SetupSequenceEngine.normalize_timestamp(
                candle.timestamp
            ),
        )
        cutoff = (
            SetupSequenceEngine.normalize_timestamp(as_of_timestamp)
            if as_of_timestamp is not None
            else (
                SetupSequenceEngine.normalize_timestamp(closed_candles[-1].timestamp)
                if closed_candles
                else None
            )
        )

        candidates: list[tuple[float, int]] = []
        for swing in timeframe_memory.swings:
            swing_type = str(getattr(swing, "swing_type", "")).lower()
            expected_type = (
                "high" if decision.direction == TradeDirection.LONG else "low"
            )
            if expected_type not in swing_type:
                continue
            if not self._is_confirmed_as_of(
                swing=swing,
                closed_candles=closed_candles,
                cutoff=cutoff,
            ):
                continue

            target = float(swing.price)
            if decision.direction == TradeDirection.LONG and target <= entry:
                continue
            if decision.direction == TradeDirection.SHORT and target >= entry:
                continue
            if self._was_liquidity_taken(
                swing=swing,
                direction=decision.direction,
                closed_candles=closed_candles,
                cutoff=cutoff,
            ):
                continue

            reward = abs(target - entry)
            if reward / risk_points < self.minimum_rr:
                continue
            candidates.append(
                (
                    target,
                    SetupSequenceEngine.normalize_timestamp(swing.timestamp),
                )
            )

        if candidates:
            target, target_timestamp = min(
                candidates,
                key=lambda item: abs(item[0] - entry),
            )
            return self._build_result(
                decision=decision,
                timeframe=timeframe,
                target_type=TakeProfitTargetType.SWING_LIQUIDITY,
                entry=entry,
                stop_loss=stop_loss,
                take_profit=target,
                target_timestamp=target_timestamp,
                risk_points=risk_points,
                candidate_count=len(candidates),
                risk_status=risk_plan.status,
                reason=(
                    "Nächstes unberührtes 15m-Swing-Liquiditätsziel "
                    "mit ausreichendem Chance-Risiko-Verhältnis gewählt."
                ),
                sequence_id=sequence_result.resolve_sequence_id(memory.symbol),
            )

        if risk_plan.minimum_target is None:
            return self._empty(
                direction=decision.direction,
                reason="Weder Strukturziel noch Mindest-RR-Ziel verfügbar.",
            )

        return self._build_result(
            decision=decision,
            timeframe=timeframe,
            target_type=TakeProfitTargetType.MINIMUM_RR_FALLBACK,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=float(risk_plan.minimum_target),
            target_timestamp=None,
            risk_points=risk_points,
            candidate_count=0,
            risk_status=risk_plan.status,
            reason=(
                "Kein geeignetes offenes 15m-Swing-Ziel gefunden; "
                "das Mindest-RR-Ziel des RiskPlans wird verwendet."
            ),
            sequence_id=sequence_result.resolve_sequence_id(memory.symbol),
        )

    def _is_confirmed_as_of(
        self,
        *,
        swing,
        closed_candles: list[Any],
        cutoff: int | None,
    ) -> bool:
        swing_timestamp = SetupSequenceEngine.normalize_timestamp(swing.timestamp)
        if cutoff is not None and swing_timestamp > cutoff:
            return False
        index = getattr(swing, "index", None)
        if index is None or not closed_candles:
            return True
        confirmation_index = int(index) + self.swing_confirmation_bars
        if confirmation_index >= len(closed_candles):
            return False
        confirmation_timestamp = SetupSequenceEngine.normalize_timestamp(
            closed_candles[confirmation_index].timestamp
        )
        return cutoff is None or confirmation_timestamp <= cutoff

    @staticmethod
    def _was_liquidity_taken(
        *,
        swing,
        direction: TradeDirection,
        closed_candles: list[Any],
        cutoff: int | None,
    ) -> bool:
        swing_timestamp = SetupSequenceEngine.normalize_timestamp(swing.timestamp)
        target = float(swing.price)
        for candle in closed_candles:
            candle_timestamp = SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            if candle_timestamp <= swing_timestamp:
                continue
            if cutoff is not None and candle_timestamp > cutoff:
                continue
            if direction == TradeDirection.LONG and float(candle.high) >= target:
                return True
            if direction == TradeDirection.SHORT and float(candle.low) <= target:
                return True
        return False

    @staticmethod
    def _build_result(
        *,
        decision: DecisionResult,
        timeframe: str,
        target_type: TakeProfitTargetType,
        entry: float,
        stop_loss: float,
        take_profit: float,
        target_timestamp: int | None,
        risk_points: float,
        candidate_count: int,
        risk_status: RiskStatus,
        reason: str,
        sequence_id: str | None = None,
    ) -> TakeProfitResult:
        reward_points = abs(take_profit - entry)
        return TakeProfitResult(
            status=(
                TakeProfitStatus.VALID
                if risk_status == RiskStatus.READY
                else TakeProfitStatus.PREVIEW
            ),
            direction=decision.direction,
            timeframe=timeframe,
            target_type=target_type,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            target_timestamp=target_timestamp,
            risk_points=risk_points,
            reward_points=reward_points,
            risk_reward_ratio=reward_points / risk_points,
            candidate_count=candidate_count,
            target_ready=risk_status == RiskStatus.READY,
            reason=reason,
            sequence_id=sequence_id,
        )

    @staticmethod
    def _empty(
        *,
        reason: str,
        status: TakeProfitStatus = TakeProfitStatus.NOT_AVAILABLE,
        direction: TradeDirection = TradeDirection.NONE,
        timeframe: str = "15m",
    ) -> TakeProfitResult:
        return TakeProfitResult(
            status=status,
            direction=direction,
            timeframe=timeframe,
            target_type=TakeProfitTargetType.NONE,
            entry_price=None,
            stop_loss=None,
            take_profit=None,
            target_timestamp=None,
            risk_points=None,
            reward_points=None,
            risk_reward_ratio=None,
            candidate_count=0,
            target_ready=False,
            reason=reason,
        )
