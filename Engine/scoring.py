from __future__ import annotations

from dataclasses import dataclass

from engine.data.health import DataHealthResult, DataHealthStatus
from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.trade_plan_validation import ValidationResult


@dataclass(frozen=True)
class ScoreDimension:
    """Nachvollziehbare Bewertung einer einzelnen Atlas-Dimension."""

    points: int
    positive_factors: tuple[str, ...]
    negative_factors: tuple[str, ...]
    explanation: str

    def __post_init__(self) -> None:
        if not 0 <= self.points <= 100:
            raise ValueError("Score-Punkte müssen zwischen 0 und 100 liegen.")


@dataclass(frozen=True)
class DirectionEvidenceScore(ScoreDimension):
    """Stärke der Evidenz für die bevorzugte Long-/Short-Richtung."""


@dataclass(frozen=True)
class SetupQualityScore(ScoreDimension):
    """Qualität von Bias, Struktur und geordneter Setup-Sequenz."""


@dataclass(frozen=True)
class TradeReadinessScore(ScoreDimension):
    """Vollständigkeit von Entry, Invalidation, Risk, Ziel und RR."""


@dataclass(frozen=True)
class ConflictPenalty(ScoreDimension):
    """Abzug für echte Widersprüche zwischen strukturierten Modulergebnissen."""


DirectionConfidence = DirectionEvidenceScore
SetupQuality = SetupQualityScore
TradeReadiness = TradeReadinessScore


@dataclass(frozen=True)
class AtlasScorecard:
    direction_evidence: DirectionEvidenceScore
    setup_quality: SetupQualityScore
    trade_readiness: TradeReadinessScore
    conflict_penalty: ConflictPenalty

    @property
    def direction_confidence(self) -> DirectionEvidenceScore:
        """Kompatibilitätsalias; der Wert ist keine Gewinnwahrscheinlichkeit."""

        return self.direction_evidence


class ScoringEngine:
    """Bewertet vorhandene Atlas-Ergebnisse, ohne Marktdaten neu zu berechnen."""

    def __init__(self, *, minimum_rr: float = 2.0) -> None:
        if minimum_rr <= 0:
            raise ValueError("minimum_rr muss größer als 0 sein.")
        self.minimum_rr = minimum_rr

    def evaluate(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None = None,
        entry_result: EntryResult | None = None,
        risk_plan: RiskPlan | None = None,
        take_profit_result: TakeProfitResult | None = None,
        validation_result: ValidationResult | None = None,
        data_health: DataHealthResult | None = None,
    ) -> AtlasScorecard:
        penalty = self._conflict_penalty(
            decision=decision,
            sequence_result=sequence_result,
            setup_state=setup_state,
            entry_result=entry_result,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
            validation_result=validation_result,
        )
        return AtlasScorecard(
            direction_evidence=self._direction_confidence(
                decision=decision,
                penalty=penalty.points,
            ),
            setup_quality=self._setup_quality(
                memory=memory,
                decision=decision,
                sequence_result=sequence_result,
                penalty=penalty.points,
            ),
            trade_readiness=self._trade_readiness(
                decision=decision,
                sequence_result=sequence_result,
                setup_state=setup_state,
                entry_result=entry_result,
                risk_plan=risk_plan,
                take_profit_result=take_profit_result,
                validation_result=validation_result,
                data_health=data_health,
                penalty=penalty.points,
            ),
            conflict_penalty=penalty,
        )

    @staticmethod
    def _direction_confidence(
        *,
        decision: DecisionResult | None,
        penalty: int,
    ) -> DirectionEvidenceScore:
        positive: list[str] = []
        negative: list[str] = []

        if decision is None:
            base_score = 0
            negative.append("Keine Decision-Auswertung vorhanden.")
        elif decision.direction == TradeDirection.NONE:
            base_score = 0
            negative.extend(decision.missing_conditions)
            negative.append("Long und Short werden nicht eindeutig unterschieden.")
        else:
            # Eine bereits finalisierte Decision kann erneut bewertet werden.
            # Dafür wird ein früherer Konfliktabzug zuerst neutralisiert, damit
            # dieselbe Scorecard nicht bei jedem Aufruf erneut Punkte verliert.
            base_score = decision.confidence
            if decision.scorecard is not None:
                base_score = ScoringEngine._clamp(
                    decision.scorecard.direction_confidence.points
                    + decision.scorecard.conflict_penalty.points
                )
            positive.extend(decision.reasons)
            negative.extend(decision.missing_conditions)

        if penalty:
            negative.append(f"ConflictPenalty: -{penalty} Punkte.")
        points = ScoringEngine._clamp(base_score - penalty)
        direction = decision.direction.value.upper() if decision is not None else "NONE"
        return DirectionEvidenceScore(
            points=points,
            positive_factors=tuple(dict.fromkeys(positive)),
            negative_factors=tuple(dict.fromkeys(negative)),
            explanation=(
                f"{points}% Richtungsevidenz für {direction}. Ein fehlender "
                "1m-Entry wird hier bewusst nicht bewertet. Dieser Evidence "
                "Score ist ausdrücklich keine Gewinnwahrscheinlichkeit."
            ),
        )

    def _setup_quality(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        penalty: int,
    ) -> SetupQualityScore:
        positive: list[str] = []
        negative: list[str] = []
        score = 0
        direction = decision.direction if decision is not None else TradeDirection.NONE
        if direction == TradeDirection.NONE:
            negative.append("Keine eindeutige Setup-Richtung (-5).")
        else:
            score += 5
            positive.append("Eindeutige Setup-Richtung (+5).")

        expected_structure = self._expected_structure(direction)
        expected_sweep = self._expected_sweep(direction)
        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")
        bias = self._nested_value(memory_4h.bias, "bias")
        trend = self._nested_value(memory_15m.structure, "trend")

        if expected_structure is not None and bias == expected_structure:
            score += 15
            positive.append("4H-Bias passt zur Richtung (+15).")
        else:
            negative.append("4H-Bias passt nicht eindeutig zur Richtung (-15).")

        if expected_structure is not None and trend == expected_structure:
            score += 10
            positive.append("15m-Trend passt zur Richtung (+10).")
        elif trend == "neutral":
            negative.append("Neutraler 15m-Trend reduziert SetupQuality (-10).")
        else:
            negative.append("15m-Trend passt nicht zur Richtung (-10).")

        sweep_matches = bool(
            sequence_result is not None
            and sequence_result.sweep is not None
            and self._event_value(sequence_result.sweep, "sweep_type") == expected_sweep
        )
        if sweep_matches:
            score += 10
            positive.append("Richtungspassender Liquidity Sweep (+10).")
        else:
            negative.append("Richtungspassender Liquidity Sweep fehlt (-10).")

        bos_matches = bool(
            sequence_result is not None
            and sequence_result.bos is not None
            and self._event_value(sequence_result.bos, "bos_type") == expected_structure
        )
        if bos_matches:
            score += 10
            positive.append("Richtungspassender BOS (+10).")
        else:
            negative.append("Richtungspassender BOS fehlt (-10).")

        fvg_matches = bool(
            sequence_result is not None
            and sequence_result.fvg is not None
            and self._event_value(sequence_result.fvg, "fvg_type") == expected_structure
            and not getattr(sequence_result.fvg, "is_filled", True)
        )
        if fvg_matches:
            score += 10
            positive.append("Richtungspassendes offenes FVG (+10).")
        else:
            negative.append("Richtungspassendes offenes FVG fehlt (-10).")

        order_valid = self._order_valid(sequence_result)
        if order_valid:
            score += 30
            positive.append("Reihenfolge Sweep → BOS → FVG ist gültig (+30).")
        else:
            negative.append(
                "Reihenfolge Sweep → BOS → FVG ist ungültig oder unvollständig (-30)."
            )

        if sequence_result is not None and sequence_result.sequence_valid:
            score += 10
            positive.append("SetupSequence ist vollständig gültig (+10).")
        else:
            negative.append("SetupSequence ist nicht vollständig gültig (-10).")

        if penalty:
            negative.append(f"ConflictPenalty: -{penalty} Punkte.")
        points = self._clamp(score - penalty)
        return SetupQualityScore(
            points=points,
            positive_factors=tuple(dict.fromkeys(positive)),
            negative_factors=tuple(dict.fromkeys(negative)),
            explanation=(
                f"{points}% Setup-Qualität aus Bias, 15m-Struktur, Sweep, "
                "BOS, FVG und ihrer zeitlichen Reihenfolge. Dieser Quality "
                "Score ist keine Gewinnwahrscheinlichkeit."
            ),
        )

    def _trade_readiness(
        self,
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        validation_result: ValidationResult | None,
        data_health: DataHealthResult | None,
        penalty: int,
    ) -> TradeReadinessScore:
        positive: list[str] = []
        negative: list[str] = []
        score = 0

        if decision is not None and decision.direction != TradeDirection.NONE:
            score += 5
            positive.append("Richtung eindeutig (+5).")
        else:
            negative.append("Richtung nicht eindeutig (-5).")

        if sequence_result is not None and sequence_result.sequence_valid:
            score += 10
            positive.append("Setup-Sequenz gültig (+10).")
        else:
            negative.append("Setup-Sequenz nicht gültig (-10).")

        entry_confirmed = bool(
            entry_result is not None
            and entry_result.status == EntryStatus.READY
            and entry_result.entry_ready
        )
        if entry_confirmed:
            score += 25
            positive.append("Finaler Entry-Trigger bestätigt (+25).")
        else:
            negative.append("Finaler 1m-Entry-Trigger fehlt (-25).")

        invalidation_available = bool(
            risk_plan is not None
            and risk_plan.status in (RiskStatus.PREVIEW, RiskStatus.READY)
            and risk_plan.stop_loss is not None
        )
        if invalidation_available:
            score += 10
            positive.append("Strukturelles Invalidationslevel vorhanden (+10).")
        else:
            negative.append("Strukturelles Invalidationslevel fehlt (-10).")

        risk_ready = bool(
            risk_plan is not None and risk_plan.status == RiskStatus.READY
        )
        if risk_ready:
            score += 15
            positive.append("Risk-Plan READY (+15).")
        elif risk_plan is not None and risk_plan.status == RiskStatus.PREVIEW:
            negative.append("Risk-Plan ist nur PREVIEW (-15).")
        else:
            negative.append("Risk-Plan ist nicht READY (-15).")

        target_ready = bool(
            take_profit_result is not None
            and take_profit_result.status == TakeProfitStatus.VALID
            and take_profit_result.target_ready
            and take_profit_result.take_profit is not None
        )
        if target_ready:
            score += 15
            positive.append("Target-Plan vollständig gültig (+15).")
        else:
            negative.append("Target-Plan ist nicht vollständig gültig (-15).")

        effective_rr = self._effective_rr(
            setup_state=setup_state,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
        )
        minimum_rr_met = bool(
            entry_confirmed
            and risk_ready
            and target_ready
            and effective_rr is not None
            and effective_rr >= self.minimum_rr
        )
        if minimum_rr_met:
            score += 10
            positive.append(f"Mindest-RR von {self.minimum_rr:.2f}R erfüllt (+10).")
        elif entry_confirmed and risk_ready and target_ready:
            negative.append(
                f"Mindest-RR von {self.minimum_rr:.2f}R nicht erfüllt (-10); "
                "TRADE_READY ist gesperrt."
            )
        else:
            negative.append(
                "Mindest-RR ist vor vollständigem Entry-, Risk- und Target-Plan "
                "noch nicht freigegeben (-10)."
            )

        validation_valid = bool(
            validation_result is not None and validation_result.is_valid
        )
        if validation_valid:
            score += 10
            positive.append("Tradeplan-Validierung vollständig bestanden (+10).")
        elif validation_result is None:
            negative.append("Tradeplan-Validierung fehlt (-10).")
        else:
            negative.append(
                f"Tradeplan-Validierung ist {validation_result.status.name} (-10)."
            )

        if data_health is None:
            negative.append(
                "Data Health wurde in diesem Auswertungskontext nicht übergeben."
            )
        elif data_health.status == DataHealthStatus.HEALTHY:
            positive.append("Data Health vollständig bestanden.")
        elif data_health.status == DataHealthStatus.WARNING:
            negative.append("Data Health enthält Warnungen.")
        else:
            score = 0
            negative.append("Data Health ist fehlerhaft und sperrt Trade Readiness.")

        invalidated = bool(
            setup_state is not None
            and (
                setup_state.status == SetupState.INVALIDATED
                or setup_state.invalidation_active
            )
        )
        if invalidated:
            score = 0
            negative.append("Aktive Invalidation setzt Trade Readiness auf 0.")

        if penalty:
            negative.append(f"ConflictPenalty: -{penalty} Punkte.")
        points = self._clamp(score - penalty)
        state_name = setup_state.status.name if setup_state is not None else "UNBEKANNT"
        return TradeReadinessScore(
            points=points,
            positive_factors=tuple(dict.fromkeys(positive)),
            negative_factors=tuple(dict.fromkeys(negative)),
            explanation=(
                f"{points}% Trade-Bereitschaft bei Setup-Status {state_name}; "
                "Entry, Invalidation, Risk, Ziel, Netto-RR und die vollständige "
                "Tradeplan-Validierung werden bewertet. Keine Gewinnwahrscheinlichkeit."
            ),
        )

    def _conflict_penalty(
        self,
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        validation_result: ValidationResult | None,
    ) -> ConflictPenalty:
        conflicts: list[str] = []
        penalty = 0
        directions: list[tuple[str, TradeDirection]] = []

        def add_direction(name: str, direction: TradeDirection) -> None:
            if direction != TradeDirection.NONE:
                directions.append((name, direction))

        if decision is not None:
            add_direction("DecisionResult", decision.direction)
            if decision.trade_allowed and decision.direction == TradeDirection.NONE:
                penalty += 30
                conflicts.append("Tradefreigabe ohne eindeutige Richtung (+30).")
        if sequence_result is not None and (
            sequence_result.sequence_valid or sequence_result.completed_steps > 0
        ):
            add_direction("SetupSequence", sequence_result.direction)
        if setup_state is not None and setup_state.status != SetupState.NO_SETUP:
            add_direction("SetupState", setup_state.direction)
        if (
            entry_result is not None
            and entry_result.status != EntryStatus.NOT_AVAILABLE
        ):
            add_direction("EntryPlan", entry_result.direction)
        if risk_plan is not None and risk_plan.status != RiskStatus.NOT_AVAILABLE:
            add_direction("RiskPlan", risk_plan.direction)
        if (
            take_profit_result is not None
            and take_profit_result.status != TakeProfitStatus.NOT_AVAILABLE
        ):
            add_direction("TargetPlan", take_profit_result.direction)

        distinct_directions = {direction for _, direction in directions}
        if len(distinct_directions) > 1:
            penalty += 40
            details = ", ".join(
                f"{name}={direction.value.upper()}" for name, direction in directions
            )
            conflicts.append(f"Richtungswiderspruch: {details} (+40).")

        if sequence_result is not None and sequence_result.sequence_valid:
            if not all(
                item is not None
                for item in (
                    sequence_result.sweep,
                    sequence_result.bos,
                    sequence_result.fvg,
                )
            ):
                penalty += 30
                conflicts.append(
                    "Gültig markierte Sequenz enthält nicht alle Ereignisse (+30)."
                )
            if not self._order_valid(sequence_result):
                penalty += 35
                conflicts.append(
                    "Gültig markierte Sequenz verletzt Sweep → BOS → FVG (+35)."
                )
            expected_sweep = self._expected_sweep(sequence_result.direction)
            expected_structure = self._expected_structure(sequence_result.direction)
            if (
                sequence_result.sweep is not None
                and self._event_value(sequence_result.sweep, "sweep_type")
                != expected_sweep
            ):
                penalty += 20
                conflicts.append("Sweep widerspricht der Setup-Richtung (+20).")
            if (
                sequence_result.bos is not None
                and self._event_value(sequence_result.bos, "bos_type")
                != expected_structure
            ):
                penalty += 20
                conflicts.append("BOS widerspricht der Setup-Richtung (+20).")
            if sequence_result.fvg is not None and (
                self._event_value(sequence_result.fvg, "fvg_type") != expected_structure
                or getattr(sequence_result.fvg, "is_filled", True)
            ):
                penalty += 20
                conflicts.append("FVG widerspricht der gültigen Sequenz (+20).")

        entry_confirmed = bool(
            entry_result is not None
            and entry_result.status == EntryStatus.READY
            and entry_result.entry_ready
        )
        risk_ready = bool(
            risk_plan is not None and risk_plan.status == RiskStatus.READY
        )
        target_ready = bool(
            take_profit_result is not None
            and take_profit_result.status == TakeProfitStatus.VALID
            and take_profit_result.target_ready
        )
        if risk_ready and not entry_confirmed:
            penalty += 25
            conflicts.append("RiskPlan READY ohne bestätigten Entry (+25).")
        if target_ready and not risk_ready:
            penalty += 20
            conflicts.append("TargetPlan VALID ohne RiskPlan READY (+20).")

        if setup_state is not None:
            if setup_state.entry_confirmed != entry_confirmed:
                penalty += 15
                conflicts.append("SetupState und EntryPlan widersprechen sich (+15).")
            if setup_state.risk_plan_valid != risk_ready:
                penalty += 15
                conflicts.append("SetupState und RiskPlan widersprechen sich (+15).")
            if setup_state.take_profit_valid != target_ready:
                penalty += 15
                conflicts.append("SetupState und TargetPlan widersprechen sich (+15).")
            rr = self._effective_rr(
                setup_state=setup_state,
                risk_plan=risk_plan,
                take_profit_result=take_profit_result,
            )
            if setup_state.status == SetupState.TRADE_READY and (
                rr is None or rr < self.minimum_rr
            ):
                penalty += 35
                conflicts.append("TRADE_READY trotz zu niedrigem Mindest-RR (+35).")
            if setup_state.status == SetupState.TRADE_READY and (
                validation_result is None or not validation_result.is_valid
            ):
                penalty += 40
                conflicts.append(
                    "TRADE_READY ohne gültige Tradeplan-Validierung (+40)."
                )

        points = self._clamp(penalty)
        positives = (
            ("Keine widersprüchlichen Modulergebnisse erkannt.",) if points == 0 else ()
        )
        return ConflictPenalty(
            points=points,
            positive_factors=positives,
            negative_factors=tuple(dict.fromkeys(conflicts)),
            explanation=(
                "Kein Konfliktabzug."
                if points == 0
                else f"{points} Punkte Konfliktabzug auf alle drei Scores."
            ),
        )

    @staticmethod
    def _effective_rr(
        *,
        setup_state: SetupStateResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
    ) -> float | None:
        if setup_state is not None and setup_state.effective_rr is not None:
            return setup_state.effective_rr
        if (
            take_profit_result is not None
            and take_profit_result.risk_reward_ratio is not None
        ):
            return take_profit_result.risk_reward_ratio
        if risk_plan is not None:
            if risk_plan.dynamic_risk_reward_ratio is not None:
                return risk_plan.dynamic_risk_reward_ratio
            return risk_plan.risk_reward_ratio
        return None

    @staticmethod
    def _order_valid(sequence_result: SetupSequenceResult | None) -> bool:
        if sequence_result is None:
            return False
        timestamps = (
            sequence_result.sweep_timestamp,
            sequence_result.bos_timestamp,
            sequence_result.fvg_timestamp,
        )
        if any(value is None for value in timestamps):
            return False
        try:
            normalized = tuple(
                SetupSequenceEngine.normalize_timestamp(value) for value in timestamps
            )
            return normalized[0] < normalized[1] < normalized[2]
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _nested_value(container, field: str) -> str | None:
        if container is None:
            return None
        return ScoringEngine._enum_value(getattr(container, field, None))

    @staticmethod
    def _event_value(event, field: str) -> str | None:
        return ScoringEngine._enum_value(getattr(event, field, None))

    @staticmethod
    def _enum_value(value) -> str | None:
        if value is None:
            return None
        return str(getattr(value, "value", value)).lower()

    @staticmethod
    def _expected_structure(direction: TradeDirection) -> str | None:
        if direction == TradeDirection.LONG:
            return "bullish"
        if direction == TradeDirection.SHORT:
            return "bearish"
        return None

    @staticmethod
    def _expected_sweep(direction: TradeDirection) -> str | None:
        if direction == TradeDirection.LONG:
            return "sell_side"
        if direction == TradeDirection.SHORT:
            return "buy_side"
        return None

    @staticmethod
    def _clamp(value: int | float) -> int:
        return max(0, min(100, int(round(value))))
