from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

from engine.memory.market_memory import MarketMemory
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult

if TYPE_CHECKING:
    from engine.scoring import AtlasScorecard


class TradeDirection(str, Enum):
    LONG = "long"
    SHORT = "short"
    NONE = "none"


class SetupGrade(str, Enum):
    A_PLUS = "A+"
    A = "A"
    B = "B"
    C = "C"
    NO_TRADE = "no_trade"


@dataclass(frozen=True)
class DecisionResult:
    direction: TradeDirection
    confidence: int
    grade: SetupGrade
    trade_allowed: bool
    reasons: tuple[str, ...]
    missing_conditions: tuple[str, ...]
    scorecard: AtlasScorecard | None = None

    @property
    def direction_evidence_score(self) -> int:
        """Richtungsevidenz; ausdrücklich keine Gewinnwahrscheinlichkeit."""

        if self.scorecard is not None:
            return self.scorecard.direction_evidence.points
        return self.confidence


class DecisionEngine:
    """
    Bewertet die Fakten aus der Atlas Market Memory.

    Punkte:

    - 4H Bias passend: 25 Punkte
    - 15m Trend passend: 20 Punkte
    - passender Liquidity Sweep: 20 Punkte
    - passender BOS: 20 Punkte
    - passendes offenes FVG: 15 Punkte

    Maximum:
    100 Punkte

    Long:
    - 4H Bias bullish
    - 15m Trend bullish
    - Sell-Side Sweep
    - Bullish BOS
    - offenes Bullish FVG

    Short:
    - 4H Bias bearish
    - 15m Trend bearish
    - Buy-Side Sweep
    - Bearish BOS
    - offenes Bearish FVG
    """

    def evaluate(
        self,
        memory: MarketMemory,
        *,
        long_sequence: SetupSequenceResult | None = None,
        short_sequence: SetupSequenceResult | None = None,
    ) -> DecisionResult:
        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")

        if long_sequence is None or short_sequence is None:
            sequence_engine = SetupSequenceEngine()
            long_sequence = long_sequence or sequence_engine.evaluate(
                memory=memory,
                direction=TradeDirection.LONG,
            )
            short_sequence = short_sequence or sequence_engine.evaluate(
                memory=memory,
                direction=TradeDirection.SHORT,
            )

        long_result = self._evaluate_long(
            memory_4h=memory_4h,
            memory_15m=memory_15m,
            sequence=long_sequence,
        )

        short_result = self._evaluate_short(
            memory_4h=memory_4h,
            memory_15m=memory_15m,
            sequence=short_sequence,
        )

        if long_result.confidence > short_result.confidence:
            result = long_result
            selected_sequence = long_sequence
        elif short_result.confidence > long_result.confidence:
            result = short_result
            selected_sequence = short_sequence
        else:
            result = DecisionResult(
                direction=TradeDirection.NONE,
                confidence=0,
                grade=SetupGrade.NO_TRADE,
                trade_allowed=False,
                reasons=("Long- und Short-Bewertung sind gleich stark.",),
                missing_conditions=("Keine eindeutige Handelsrichtung vorhanden.",),
            )
            selected_sequence = max(
                (long_sequence, short_sequence),
                key=lambda item: (item.sequence_valid, item.completed_steps),
            )

        # Der vollständige Score wird in Atlas nach Entry, Risk und Target
        # aktualisiert. Hier erhält auch die öffentliche Decision-Schnittstelle
        # bereits eine frühe, ausschließlich faktenbasierte Scorecard.
        from engine.scoring import ScoringEngine

        scorecard = ScoringEngine().evaluate(
            memory=memory,
            decision=result,
            sequence_result=selected_sequence,
        )
        return replace(
            result,
            confidence=scorecard.direction_evidence.points,
            grade=self._get_grade(scorecard.setup_quality.points),
            scorecard=scorecard,
        )

    def _evaluate_long(
        self,
        *,
        memory_4h,
        memory_15m,
        sequence: SetupSequenceResult,
    ) -> DecisionResult:
        score = 0
        reasons: list[str] = []
        missing: list[str] = []

        bias = self._get_bias(memory_4h)
        trend = self._get_trend(memory_15m)

        if bias == "bullish":
            score += 25
            reasons.append("4H Bias ist bullish.")
        else:
            missing.append("4H Bias ist nicht bullish.")

        if trend == "bullish":
            score += 20
            reasons.append("15m Trend ist bullish.")
        else:
            missing.append("15m Trend ist nicht bullish.")

        if sequence.sweep is not None:
            score += 20
            reasons.append("Sell-Side Sweep der Long-Sequenz bestätigt.")
        else:
            missing.append("Long-Sequenz: passender Sell-Side Sweep fehlt.")

        if sequence.bos is not None:
            score += 20
            reasons.append("Bullish BOS nach dem Sweep bestätigt.")
        else:
            missing.append("Long-Sequenz: bullish BOS nach dem Sweep fehlt.")

        if sequence.fvg is not None and not sequence.fvg.is_filled:
            score += 15
            reasons.append("Offenes Bullish FVG nach dem BOS bestätigt.")
        else:
            missing.append("Long-Sequenz: offenes Bullish FVG nach dem BOS fehlt.")

        return self._build_result(
            direction=TradeDirection.LONG,
            score=score,
            reasons=reasons,
            missing=missing,
            required_conditions_met=(
                bias == "bullish" and trend == "bullish" and sequence.sequence_valid
            ),
        )

    def _evaluate_short(
        self,
        *,
        memory_4h,
        memory_15m,
        sequence: SetupSequenceResult,
    ) -> DecisionResult:
        score = 0
        reasons: list[str] = []
        missing: list[str] = []

        bias = self._get_bias(memory_4h)
        trend = self._get_trend(memory_15m)

        if bias == "bearish":
            score += 25
            reasons.append("4H Bias ist bearish.")
        else:
            missing.append("4H Bias ist nicht bearish.")

        if trend == "bearish":
            score += 20
            reasons.append("15m Trend ist bearish.")
        else:
            missing.append("15m Trend ist nicht bearish.")

        if sequence.sweep is not None:
            score += 20
            reasons.append("Buy-Side Sweep der Short-Sequenz bestätigt.")
        else:
            missing.append("Short-Sequenz: passender Buy-Side Sweep fehlt.")

        if sequence.bos is not None:
            score += 20
            reasons.append("Bearish BOS nach dem Sweep bestätigt.")
        else:
            missing.append("Short-Sequenz: bearish BOS nach dem Sweep fehlt.")

        if sequence.fvg is not None and not sequence.fvg.is_filled:
            score += 15
            reasons.append("Offenes Bearish FVG nach dem BOS bestätigt.")
        else:
            missing.append("Short-Sequenz: offenes Bearish FVG nach dem BOS fehlt.")

        return self._build_result(
            direction=TradeDirection.SHORT,
            score=score,
            reasons=reasons,
            missing=missing,
            required_conditions_met=(
                bias == "bearish" and trend == "bearish" and sequence.sequence_valid
            ),
        )

    def _build_result(
        self,
        *,
        direction: TradeDirection,
        score: int,
        reasons: list[str],
        missing: list[str],
        required_conditions_met: bool,
    ) -> DecisionResult:
        return DecisionResult(
            direction=direction,
            confidence=score,
            grade=self._get_grade(score),
            trade_allowed=required_conditions_met,
            reasons=tuple(reasons),
            missing_conditions=tuple(missing),
        )

    @staticmethod
    def _get_grade(score: int) -> SetupGrade:
        if score >= 95:
            return SetupGrade.A_PLUS

        if score >= 80:
            return SetupGrade.A

        if score >= 65:
            return SetupGrade.B

        if score >= 50:
            return SetupGrade.C

        return SetupGrade.NO_TRADE

    @staticmethod
    def _get_bias(memory_4h) -> str | None:
        if memory_4h.bias is None:
            return None

        return memory_4h.bias.bias.value

    @staticmethod
    def _get_trend(memory_15m) -> str | None:
        if memory_15m.structure is None:
            return None

        return memory_15m.structure.trend.value

    @staticmethod
    def _get_latest_sweep(memory_15m) -> str | None:
        sweep = memory_15m.latest_sweep

        if sweep is None:
            return None

        return sweep.sweep_type.value

    @staticmethod
    def _get_latest_bos(memory_15m) -> str | None:
        bos = memory_15m.latest_bos

        if bos is None:
            return None

        return bos.bos_type.value

    @staticmethod
    def _has_open_fvg(
        *,
        memory_15m,
        expected_type: str,
    ) -> bool:
        for fvg in reversed(memory_15m.fair_value_gaps):
            if fvg.is_filled:
                continue

            if fvg.fvg_type.value == expected_type:
                return True

        return False
