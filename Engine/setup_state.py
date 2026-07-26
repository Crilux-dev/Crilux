from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryPhase, EntryResult, EntryStatus
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SetupSequenceResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus

if TYPE_CHECKING:
    from engine.scoring import AtlasScorecard
    from engine.trade_plan_validation import ValidationResult


class SetupState(str, Enum):
    NO_SETUP = "no_setup"
    OBSERVING = "observing"
    SEQUENCE_FORMING = "sequence_forming"
    ARMED = "armed"
    ENTRY_READY = "entry_ready"
    TRADE_READY = "trade_ready"
    ACTIVE = "active"
    EXPIRED = "expired"
    MISSED = "missed"
    INVALIDATED = "invalidated"
    STOPPED = "stopped"
    TARGET_HIT = "target_hit"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class SetupStateResult:
    status: SetupState
    direction: TradeDirection
    reasons: tuple[str, ...]
    missing_conditions: tuple[str, ...]
    next_required_condition: str | None
    meaning: str
    sequence_valid: bool
    entry_confirmed: bool
    risk_plan_valid: bool
    take_profit_valid: bool
    minimum_rr_met: bool
    effective_rr: float | None
    invalidation_active: bool
    validation_valid: bool = False
    scorecard: AtlasScorecard | None = None

    @property
    def direction_confidence(self) -> int | None:
        """Kompatibilitätsalias für direction_evidence_score."""

        return self.direction_evidence_score

    @property
    def direction_evidence_score(self) -> int | None:
        if self.scorecard is None:
            return None
        return self.scorecard.direction_evidence.points

    @property
    def setup_quality(self) -> int | None:
        if self.scorecard is None:
            return None
        return self.scorecard.setup_quality.points

    @property
    def trade_readiness(self) -> int | None:
        if self.scorecard is None:
            return None
        return self.scorecard.trade_readiness.points


class SetupStateEngine:
    """Verdichtet vorhandene Atlas-Ergebnisse zu einem zentralen Setup-State."""

    def __init__(self, *, minimum_rr: float = 2.0) -> None:
        if minimum_rr <= 0:
            raise ValueError("minimum_rr muss größer als 0 sein.")
        self.minimum_rr = minimum_rr

    @staticmethod
    def attach_scorecard(
        result: SetupStateResult,
        scorecard: AtlasScorecard,
    ) -> SetupStateResult:
        """Verknüpft den finalen zentralen State mit derselben Scorecard."""

        return replace(result, scorecard=scorecard)

    def evaluate(
        self,
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        validation_result: ValidationResult | None = None,
        invalidation_reason: str | None = None,
    ) -> SetupStateResult:
        direction = self._resolve_direction(
            decision=decision,
            sequence_result=sequence_result,
        )
        sequence_valid = bool(
            sequence_result is not None and sequence_result.sequence_valid
        )
        completed_sequence_steps = (
            sequence_result.completed_steps if sequence_result is not None else 0
        )

        validation_invalidated = bool(
            validation_result is not None
            and getattr(validation_result.status, "value", None) == "invalidated"
        )
        if invalidation_reason or validation_invalidated:
            validation_reason = (
                next(
                    (
                        item
                        for item in validation_result.failed_checks
                        if item.startswith("Invalidation:")
                    ),
                    validation_result.failed_checks[0],
                )
                if validation_invalidated
                and validation_result is not None
                and validation_result.failed_checks
                else invalidation_reason
                or "Die Tradeplan-Validierung meldet eine Setup-Invalidation."
            )
            return self._result(
                status=SetupState.INVALIDATED,
                direction=direction,
                reasons=(validation_reason,),
                missing_conditions=("Neue gültige Setup-Sequenz erforderlich.",),
                next_required_condition="Neue gültige Setup-Sequenz abwarten.",
                meaning=(
                    "Das zuvor beobachtete Setup wurde durch ein "
                    "Invalidationsereignis ungültig."
                ),
                sequence_valid=sequence_valid,
                invalidation_active=True,
            )

        validation_expired = bool(
            validation_result is not None
            and getattr(validation_result.status, "value", None) == "expired"
        )
        if validation_expired:
            return self._result(
                status=SetupState.EXPIRED,
                direction=direction,
                reasons=(
                    "Die Tradeplan-Validierung bewertet das Signal als abgelaufen.",
                ),
                missing_conditions=("Neue frische Setup-Sequenz erforderlich.",),
                next_required_condition="Neue frische Setup-Sequenz abwarten.",
                meaning="Das Zeitfenster dieses Setups ist abgelaufen.",
                sequence_valid=sequence_valid,
            )

        if entry_result is not None and entry_result.status == EntryStatus.MISSED:
            return self._result(
                status=SetupState.MISSED,
                direction=direction,
                reasons=(entry_result.reason,),
                missing_conditions=("Neues unverpasstes Entry-Signal erforderlich.",),
                next_required_condition="Nächsten regelkonformen Entry abwarten.",
                meaning="Der zulässige Entry wurde verpasst und darf nicht verfolgt werden.",
                sequence_valid=sequence_valid,
            )

        has_observation = bool(
            decision is not None
            and (
                decision.direction != TradeDirection.NONE
                or decision.confidence > 0
                or decision.reasons
            )
        )

        if not has_observation and completed_sequence_steps == 0:
            return self._result(
                status=SetupState.NO_SETUP,
                direction=TradeDirection.NONE,
                reasons=("Keine klare Richtung oder relevante Sequenz vorhanden.",),
                missing_conditions=("Eindeutige Handelsrichtung",),
                next_required_condition="Eindeutige Long- oder Short-Richtung.",
                meaning="Atlas erkennt aktuell kein aktives Setup.",
            )

        if completed_sequence_steps == 0 and not sequence_valid:
            sequence_missing = self._sequence_missing_conditions(sequence_result)
            return self._result(
                status=SetupState.OBSERVING,
                direction=direction,
                reasons=self._decision_reasons(decision),
                missing_conditions=sequence_missing,
                next_required_condition=(
                    sequence_missing[0]
                    if sequence_missing
                    else "Passender Liquidity Sweep für die Richtung."
                ),
                meaning=(
                    "Eine Richtung oder erste Marktbedingungen sind vorhanden, "
                    "aber noch keine relevante Setup-Sequenz."
                ),
            )

        if not sequence_valid:
            sequence_missing = self._sequence_missing_conditions(sequence_result)
            return self._result(
                status=SetupState.SEQUENCE_FORMING,
                direction=direction,
                reasons=(
                    (
                        sequence_result.reason
                        if sequence_result is not None
                        else "Die Setup-Sequenz ist noch unvollständig."
                    ),
                ),
                missing_conditions=sequence_missing,
                next_required_condition=(
                    sequence_missing[0]
                    if sequence_missing
                    else "Nächsten Sequenzschritt bestätigen."
                ),
                meaning=(
                    "Mindestens ein passender Sequenzschritt wurde erkannt, "
                    "aber Sweep, BOS und offenes FVG sind noch nicht vollständig."
                ),
            )

        assert sequence_result is not None

        entry_confirmed = bool(
            entry_result is not None
            and entry_result.status == EntryStatus.READY
            and entry_result.entry_ready
        )
        risk_valid = bool(
            risk_plan is not None
            and risk_plan.status == RiskStatus.READY
            and risk_plan.stop_loss is not None
        )
        take_profit_valid = bool(
            take_profit_result is not None
            and take_profit_result.status == TakeProfitStatus.VALID
            and take_profit_result.target_ready
            and take_profit_result.take_profit is not None
        )

        if not entry_confirmed:
            entry_condition = self._next_entry_condition(
                direction=direction,
                decision=decision,
                entry_result=entry_result,
            )
            entry_missing = [entry_condition]
            entry_missing.extend(
                decision.missing_conditions
                if decision is not None and not decision.trade_allowed
                else ()
            )
            reasons = [
                sequence_result.reason,
            ]
            if risk_valid:
                reasons.append("Ein bestätigter Risk-Plan ist vorhanden.")
            elif risk_plan is not None and risk_plan.status == RiskStatus.PREVIEW:
                reasons.append(
                    "Der Risk-Plan ist nur eine Vorschau ohne Entry-Trigger."
                )
            if entry_result is not None:
                reasons.append(entry_result.reason)
            return self._result(
                status=SetupState.ARMED,
                direction=direction,
                reasons=tuple(dict.fromkeys(reasons)),
                missing_conditions=tuple(dict.fromkeys(entry_missing)),
                next_required_condition=entry_missing[0],
                meaning=(
                    f"Die {direction.value.upper()}-Sequenz ist gültig, "
                    "aber der finale 1m-Entry fehlt."
                ),
                sequence_valid=True,
                risk_plan_valid=risk_valid,
                take_profit_valid=take_profit_valid,
            )

        assert entry_result is not None

        effective_rr = self._effective_rr(
            direction=direction,
            entry_result=entry_result,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
        )
        if validation_result is not None and validation_result.net_rr is not None:
            effective_rr = validation_result.net_rr
        minimum_rr_met = bool(
            effective_rr is not None and effective_rr >= self.minimum_rr
        )
        directions_consistent = self._directions_consistent(
            direction=direction,
            sequence_result=sequence_result,
            entry_result=entry_result,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
        )
        mandatory_conditions_met = bool(decision is not None and decision.trade_allowed)
        direction_clear = direction in (
            TradeDirection.LONG,
            TradeDirection.SHORT,
        )
        validation_valid = bool(
            validation_result is not None and validation_result.is_valid
        )

        trade_missing: list[str] = []
        if not direction_clear:
            trade_missing.append("Eindeutige Long- oder Short-Richtung")
        if not mandatory_conditions_met:
            trade_missing.extend(
                decision.missing_conditions
                if decision is not None
                else ("Vollständige Marktentscheidung",)
            )
        if not risk_valid:
            trade_missing.append("Gültiger Risk-Plan mit Stop-Loss")
        if not take_profit_valid:
            trade_missing.append("Gültiges dynamisches Take-Profit-Ziel")
        if not minimum_rr_met:
            trade_missing.append(f"Effektives Mindest-RR von {self.minimum_rr:.2f}R")
        if not directions_consistent:
            trade_missing.append("Übereinstimmende Richtung aller Teilpläne")
        if not validation_valid:
            trade_missing.append("Gültige Tradeplan-Validierung")
            if validation_result is not None:
                trade_missing.extend(validation_result.failed_checks)

        if (
            direction_clear
            and mandatory_conditions_met
            and risk_valid
            and take_profit_valid
            and minimum_rr_met
            and directions_consistent
            and validation_valid
        ):
            return self._result(
                status=SetupState.TRADE_READY,
                direction=direction,
                reasons=(
                    "Richtung, Sequenz, Entry, Stop, TP, Netto-RR und "
                    "Tradeplan-Validierung sind vollständig bestätigt.",
                ),
                missing_conditions=(),
                next_required_condition=None,
                meaning=(
                    "Der analytische Tradeplan ist vollständig freigegeben. "
                    "Atlas führt weiterhin keine Order aus."
                ),
                sequence_valid=True,
                entry_confirmed=True,
                risk_plan_valid=True,
                take_profit_valid=True,
                minimum_rr_met=True,
                effective_rr=effective_rr,
                validation_valid=True,
            )

        return self._result(
            status=SetupState.ENTRY_READY,
            direction=direction,
            reasons=(
                "Der 1m-Entry ist bestätigt, der vollständige Tradeplan "
                "erfüllt aber noch nicht alle Freigabebedingungen.",
            ),
            missing_conditions=tuple(dict.fromkeys(trade_missing)),
            next_required_condition=(
                trade_missing[0]
                if trade_missing
                else "Vollständigen Tradeplan bestätigen."
            ),
            meaning=(
                "Ein passender 1m-Entry liegt vor; Risk, TP, Netto-RR, "
                "Tradeplan-Validierung oder eine andere Pflichtbedingung fehlt noch."
            ),
            sequence_valid=True,
            entry_confirmed=True,
            risk_plan_valid=risk_valid,
            take_profit_valid=take_profit_valid,
            minimum_rr_met=minimum_rr_met,
            effective_rr=effective_rr,
            validation_valid=validation_valid,
        )

    @staticmethod
    def _resolve_direction(
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
    ) -> TradeDirection:
        if decision is not None and decision.direction != TradeDirection.NONE:
            return decision.direction
        if sequence_result is not None and (
            sequence_result.sequence_valid or sequence_result.completed_steps > 0
        ):
            return sequence_result.direction
        return TradeDirection.NONE

    @staticmethod
    def _decision_reasons(
        decision: DecisionResult | None,
    ) -> tuple[str, ...]:
        if decision is None or not decision.reasons:
            return ("Atlas beobachtet erste Marktbedingungen.",)
        return decision.reasons

    @staticmethod
    def _sequence_missing_conditions(
        sequence_result: SetupSequenceResult | None,
    ) -> tuple[str, ...]:
        if sequence_result is None or not sequence_result.missing_steps:
            return ("Passende Sweep-BOS-FVG-Sequenz",)
        return sequence_result.missing_steps

    @staticmethod
    def _next_entry_condition(
        *,
        direction: TradeDirection,
        decision: DecisionResult | None,
        entry_result: EntryResult | None,
    ) -> str:
        if entry_result is not None and entry_result.phase in {
            EntryPhase.WAITING_FOR_SWEEP,
            EntryPhase.WAITING_FOR_STRUCTURE_BREAK,
            EntryPhase.WAITING_FOR_FVG,
        }:
            return entry_result.reason
        if entry_result is not None and entry_result.entry_price is not None:
            if (
                entry_result.confirmation_required
                and decision is not None
                and decision.missing_conditions
            ):
                return decision.missing_conditions[0]
            if not entry_result.price_inside_zone:
                return "Der Preis muss die passende 1m-Entry-Zone erreichen."
            return entry_result.reason

        if direction == TradeDirection.LONG:
            return "Passendes offenes bullish 1m-FVG nach der 15m-Sequenz"
        if direction == TradeDirection.SHORT:
            return "Passendes offenes bearish 1m-FVG nach der 15m-Sequenz"
        return "Eindeutiger bestätigter 1m-Entry"

    @staticmethod
    def _effective_rr(
        *,
        direction: TradeDirection,
        entry_result: EntryResult,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
    ) -> float | None:
        if (
            entry_result.entry_price is None
            or risk_plan is None
            or risk_plan.stop_loss is None
            or take_profit_result is None
            or take_profit_result.take_profit is None
        ):
            return None
        entry = float(entry_result.entry_price)
        stop = float(risk_plan.stop_loss)
        target = float(take_profit_result.take_profit)
        if direction == TradeDirection.LONG:
            if not stop < entry < target:
                return None
        elif direction == TradeDirection.SHORT:
            if not target < entry < stop:
                return None
        else:
            return None
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        return abs(target - entry) / risk

    @staticmethod
    def _directions_consistent(
        *,
        direction: TradeDirection,
        sequence_result: SetupSequenceResult,
        entry_result: EntryResult,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
    ) -> bool:
        directions = [
            sequence_result.direction,
            entry_result.direction,
        ]
        if risk_plan is not None:
            directions.append(risk_plan.direction)
        if take_profit_result is not None:
            directions.append(take_profit_result.direction)
        return all(item == direction for item in directions)

    @staticmethod
    def _result(
        *,
        status: SetupState,
        direction: TradeDirection,
        reasons: tuple[str, ...],
        missing_conditions: tuple[str, ...],
        next_required_condition: str | None,
        meaning: str,
        sequence_valid: bool = False,
        entry_confirmed: bool = False,
        risk_plan_valid: bool = False,
        take_profit_valid: bool = False,
        minimum_rr_met: bool = False,
        effective_rr: float | None = None,
        invalidation_active: bool = False,
        validation_valid: bool = False,
    ) -> SetupStateResult:
        return SetupStateResult(
            status=status,
            direction=direction,
            reasons=reasons,
            missing_conditions=missing_conditions,
            next_required_condition=next_required_condition,
            meaning=meaning,
            sequence_valid=sequence_valid,
            entry_confirmed=entry_confirmed,
            risk_plan_valid=risk_plan_valid,
            take_profit_valid=take_profit_valid,
            minimum_rr_met=minimum_rr_met,
            effective_rr=effective_rr,
            invalidation_active=invalidation_active,
            validation_valid=validation_valid,
        )
