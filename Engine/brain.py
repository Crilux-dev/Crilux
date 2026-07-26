from dataclasses import dataclass

from engine.data.health import DataHealthResult, DataHealthStatus
from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.scoring import AtlasScorecard
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import ValidationResult


@dataclass(frozen=True)
class BrainResult:
    direction: TradeDirection
    trade_allowed: bool
    confidence: int

    market_summary: tuple[str, ...]
    confirmations: tuple[str, ...]
    warnings: tuple[str, ...]
    next_steps: tuple[str, ...]

    conclusion: str
    entry_result: EntryResult | None = None
    sequence_result: SetupSequenceResult | None = None
    take_profit_result: TakeProfitResult | None = None
    setup_state: SetupStateResult | None = None
    scorecard: AtlasScorecard | None = None
    validation_result: ValidationResult | None = None

    @property
    def direction_evidence_score(self) -> int:
        if self.scorecard is not None:
            return self.scorecard.direction_evidence.points
        return self.confidence


class AtlasBrain:
    """
    Zentrale Denkinstanz von Atlas.

    Der Brain berechnet keine Marktstruktur selbst.
    Er liest die Ergebnisse der Analyse-Module und verbindet sie
    zu einer verständlichen Gesamtbewertung.

    Später können hier weitere Module angeschlossen werden:

    - Entry Engine
    - TP Engine
    - Backtesting
    - Statistik
    - AI Coach
    - Trading Journal
    - Alerts
    - Dashboard
    """

    def think(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        risk_plan: RiskPlan | None,
        entry_result: EntryResult | None = None,
        sequence_result: SetupSequenceResult | None = None,
        take_profit_result: TakeProfitResult | None = None,
        setup_state: SetupStateResult | None = None,
        validation_result: ValidationResult | None = None,
        data_health: DataHealthResult | None = None,
    ) -> BrainResult:
        if decision is None:
            return BrainResult(
                direction=TradeDirection.NONE,
                trade_allowed=False,
                confidence=0,
                market_summary=("Es wurde noch keine Marktentscheidung berechnet.",),
                confirmations=(),
                warnings=("Atlas benötigt zuerst eine vollständige Analyse.",),
                next_steps=("Marktdaten laden und Analyse ausführen.",),
                conclusion="Keine Bewertung möglich.",
                entry_result=entry_result,
                sequence_result=sequence_result,
                take_profit_result=take_profit_result,
                setup_state=setup_state,
                scorecard=(setup_state.scorecard if setup_state is not None else None),
                validation_result=validation_result,
            )

        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")

        market_summary = self._build_market_summary(
            memory_4h=memory_4h,
            memory_15m=memory_15m,
            sequence_result=sequence_result,
            take_profit_result=take_profit_result,
        )
        if setup_state is not None:
            market_summary = (
                *market_summary,
                f"Zentraler Setup-Status: {setup_state.status.name}. "
                f"{setup_state.meaning}",
            )
        scorecard = (
            setup_state.scorecard
            if setup_state is not None and setup_state.scorecard is not None
            else decision.scorecard
        )
        if scorecard is not None:
            market_summary = (
                *market_summary,
                "Mehrdimensionale Bewertung: "
                f"Direction Evidence {scorecard.direction_evidence.points}%, "
                f"Setup Quality {scorecard.setup_quality.points}%, "
                f"Trade Readiness {scorecard.trade_readiness.points}%. "
                "Diese Scores sind keine Gewinnwahrscheinlichkeiten.",
            )
        if validation_result is not None:
            rr_label = (
                "Vorschau-Netto-RR"
                if validation_result.status.value == "not_available"
                else "Netto-RR"
            )
            market_summary = (
                *market_summary,
                (
                    f"Tradeplan-Validierung: {validation_result.status.name}; "
                    f"{rr_label}: "
                    f"{validation_result.net_rr:.2f}R."
                    if validation_result.net_rr is not None
                    else f"Tradeplan-Validierung: {validation_result.status.name}; "
                    "Netto-RR nicht verfügbar."
                ),
            )

        confirmations = tuple(decision.reasons)

        warnings = self._build_warnings(
            decision=decision,
            risk_plan=risk_plan,
            entry_result=entry_result,
            sequence_result=sequence_result,
            take_profit_result=take_profit_result,
            setup_state=setup_state,
        )
        if validation_result is not None and not validation_result.is_valid:
            warnings = tuple(
                dict.fromkeys((*warnings, *validation_result.failed_checks))
            )
        if validation_result is not None:
            actionable_validation_warnings = tuple(
                item
                for item in validation_result.warnings
                if item.startswith(("Frische:", "Vorschau-Netto-RR"))
            )
            warnings = tuple(
                dict.fromkeys((*warnings, *actionable_validation_warnings))
            )
        if data_health is not None and data_health.status != DataHealthStatus.HEALTHY:
            warnings = tuple(
                dict.fromkeys((*warnings, *data_health.warnings, *data_health.errors))
            )

        next_steps = self._build_next_steps(
            decision=decision,
            risk_plan=risk_plan,
            entry_result=entry_result,
            sequence_result=sequence_result,
            take_profit_result=take_profit_result,
            setup_state=setup_state,
        )

        conclusion = self._build_conclusion(
            decision=decision,
            risk_plan=risk_plan,
            entry_result=entry_result,
            sequence_result=sequence_result,
            take_profit_result=take_profit_result,
            setup_state=setup_state,
        )

        return BrainResult(
            direction=decision.direction,
            trade_allowed=decision.trade_allowed,
            confidence=decision.confidence,
            market_summary=market_summary,
            confirmations=confirmations,
            warnings=warnings,
            next_steps=next_steps,
            conclusion=conclusion,
            entry_result=entry_result,
            sequence_result=sequence_result,
            take_profit_result=take_profit_result,
            setup_state=setup_state,
            scorecard=scorecard,
            validation_result=validation_result,
        )

    @staticmethod
    def _build_market_summary(
        *,
        memory_4h,
        memory_15m,
        sequence_result: SetupSequenceResult | None,
        take_profit_result: TakeProfitResult | None,
    ) -> tuple[str, ...]:
        summary: list[str] = []

        if memory_4h.bias is not None:
            bias = memory_4h.bias.bias.value

            if bias == "bullish":
                summary.append("Der 4H-Bias ist bullish.")

            elif bias == "bearish":
                summary.append("Der 4H-Bias ist bearish.")

            else:
                summary.append("Der 4H-Bias ist neutral.")

        else:
            summary.append("Für 4H ist kein Bias verfügbar.")

        if memory_15m.structure is not None:
            trend = memory_15m.structure.trend.value

            if trend == "bullish":
                summary.append("Der 15m-Trend ist bullish.")

            elif trend == "bearish":
                summary.append("Der 15m-Trend ist bearish.")

            else:
                summary.append("Der 15m-Trend ist neutral.")

        else:
            summary.append("Für 15m ist keine Struktur verfügbar.")

        if sequence_result is None:
            summary.append("Die 15m-Setup-Sequenz wurde noch nicht geprüft.")
        elif sequence_result.sequence_valid:
            summary.append(
                f"Die {sequence_result.direction.value.upper()}-Sequenz aus "
                "Sweep, anschließendem BOS und offenem FVG ist gültig."
            )
        else:
            expected_bos = (
                "bullish"
                if sequence_result.direction == TradeDirection.LONG
                else "bearish"
            )
            raw_bos_exists = any(
                bos.bos_type.value == expected_bos
                for bos in memory_15m.structure_breaks
            )
            if raw_bos_exists and sequence_result.bos is None:
                summary.append(
                    f"Ein {expected_bos} BOS wurde erkannt, gehört aber zu "
                    f"keiner gültigen {sequence_result.direction.value.upper()}-"
                    f"Sequenz: {sequence_result.reason}"
                )
            else:
                summary.append(sequence_result.reason)

        if (
            take_profit_result is not None
            and take_profit_result.take_profit is not None
        ):
            target_name = (
                "15m-Swing-Liquiditätsziel"
                if take_profit_result.target_type
                == TakeProfitTargetType.SWING_LIQUIDITY
                else "Mindest-RR-Ziel"
            )
            summary.append(
                f"Das aktuelle {target_name} liegt bei "
                f"{take_profit_result.take_profit:.2f} "
                f"({take_profit_result.risk_reward_ratio:.2f}R brutto)."
            )

        return tuple(summary)

    @staticmethod
    def _build_warnings(
        *,
        decision: DecisionResult,
        risk_plan: RiskPlan | None,
        entry_result: EntryResult | None,
        sequence_result: SetupSequenceResult | None,
        take_profit_result: TakeProfitResult | None,
        setup_state: SetupStateResult | None,
    ) -> tuple[str, ...]:
        warnings: list[str] = []

        warnings.extend(
            AtlasBrain._humanize_condition(item) for item in decision.missing_conditions
        )

        if setup_state is not None and setup_state.status == SetupState.INVALIDATED:
            warnings.extend(setup_state.reasons)

        if sequence_result is None:
            warnings.append("Die Setup-Sequenz wurde noch nicht geprüft.")
        elif not sequence_result.sequence_valid:
            warnings.append(sequence_result.reason)

        if take_profit_result is None:
            warnings.append("Die dynamische TP Engine wurde noch nicht ausgeführt.")
        elif take_profit_result.status in (
            TakeProfitStatus.INVALID,
            TakeProfitStatus.NOT_AVAILABLE,
        ):
            warnings.append(take_profit_result.reason)

        if risk_plan is None:
            warnings.append("Es wurde noch kein Risikoplan berechnet.")

        elif risk_plan.status in (
            RiskStatus.INVALID,
            RiskStatus.NOT_AVAILABLE,
        ):
            warnings.append(risk_plan.reason)
        elif risk_plan.status == RiskStatus.PREVIEW:
            warnings.append(
                "Der Risk-Plan ist nur eine Vorschau; der Entry-Trigger fehlt."
            )

        if (
            risk_plan is not None
            and risk_plan.status == RiskStatus.READY
            and not decision.trade_allowed
        ):
            warnings.append(
                "Ein Risikoplan existiert, aber das Setup ist "
                "noch nicht für einen Trade freigegeben."
            )

        if entry_result is None:
            warnings.append("Es wurde noch kein 1m-Entry geprüft.")
        elif entry_result.status in (
            EntryStatus.INVALID,
            EntryStatus.MISSED,
            EntryStatus.EXPIRED,
        ):
            warnings.append(entry_result.reason)

        return tuple(warnings)

    @staticmethod
    def _build_next_steps(
        *,
        decision: DecisionResult,
        risk_plan: RiskPlan | None,
        entry_result: EntryResult | None,
        sequence_result: SetupSequenceResult | None,
        take_profit_result: TakeProfitResult | None,
        setup_state: SetupStateResult | None,
    ) -> tuple[str, ...]:
        steps: list[str] = []

        if setup_state is not None and setup_state.next_required_condition is not None:
            steps.append(setup_state.next_required_condition)

        if sequence_result is not None and not sequence_result.sequence_valid:
            if sequence_result.missing_steps:
                steps.append(
                    f"Als Nächstes erforderlich: {sequence_result.missing_steps[0]}."
                )

        if decision.trade_allowed:
            if entry_result is not None and entry_result.entry_ready:
                steps.append("Der 1m-Einstieg ist bereit; keine Order auslösen.")
            elif entry_result is not None:
                if setup_state is None or setup_state.next_required_condition is None:
                    steps.append(entry_result.reason)
            else:
                steps.append("Auf die Prüfung der 1m-Entry Engine warten.")

            if risk_plan is not None and risk_plan.status == RiskStatus.READY:
                steps.append("Entry, Stop-Loss und Take-Profit überwachen.")

            if take_profit_result is not None and take_profit_result.target_ready:
                steps.append(
                    f"Dynamisches TP-Ziel bei "
                    f"{take_profit_result.take_profit:.2f} überwachen."
                )

            return tuple(dict.fromkeys(steps))

        for condition in decision.missing_conditions:
            if "Trend" in condition:
                steps.append("Auf einen bestätigten Trend-Shift warten.")

            elif "Sweep" in condition:
                steps.append("Auf einen passenden Liquidity Sweep warten.")

            elif "BOS" in condition:
                steps.append("Auf einen bestätigten Break of Structure warten.")

            elif "FVG" in condition:
                steps.append("Auf ein passendes offenes FVG warten.")

            elif "Bias" in condition:
                steps.append("Auf einen passenden 4H-Bias warten.")

        if not steps:
            steps.append("Keine Position eröffnen und Markt weiter beobachten.")

        return tuple(dict.fromkeys(steps))

    @staticmethod
    def _build_conclusion(
        *,
        decision: DecisionResult,
        risk_plan: RiskPlan | None,
        entry_result: EntryResult | None,
        sequence_result: SetupSequenceResult | None,
        take_profit_result: TakeProfitResult | None,
        setup_state: SetupStateResult | None,
    ) -> str:
        if setup_state is not None and setup_state.status == SetupState.INVALIDATED:
            return (
                "Das Setup wurde invalidiert. Atlas wartet auf eine neue "
                "vollständige Sequenz."
            )

        if setup_state is not None and setup_state.status == SetupState.TRADE_READY:
            return (
                "Der analytische Tradeplan ist vollständig bereit. "
                "Atlas sendet keine Order."
            )

        if setup_state is not None and setup_state.status == SetupState.ARMED:
            direction = setup_state.direction.value.upper()
            return (
                f"Eine gültige {direction}-Idee ist ARMED, aber noch nicht "
                "tradebereit. Atlas wartet auf den bestätigten 1m-Entry."
            )

        if setup_state is not None and setup_state.status == SetupState.ENTRY_READY:
            return (
                "Der Entry ist bestätigt, der Tradeplan erfüllt aber noch nicht "
                "alle Freigabebedingungen. Atlas wartet."
            )

        if entry_result is not None and entry_result.entry_ready:
            return (
                "Das höhere Setup ist bestätigt und die passende "
                "1m-Entry-Zone wurde erreicht. Es wird keine Order gesendet."
            )

        if sequence_result is None or not sequence_result.sequence_valid:
            return (
                "Keine gültige zeitliche Setup-Sequenz. " "Atlas empfiehlt zu warten."
            )

        if decision.trade_allowed:
            if decision.direction == TradeDirection.LONG:
                return (
                    "Das Long-Setup ist bestätigt. "
                    "Der genaue Einstieg muss noch geprüft werden."
                )

            if decision.direction == TradeDirection.SHORT:
                return (
                    "Das Short-Setup ist bestätigt. "
                    "Der genaue Einstieg muss noch geprüft werden."
                )

        if risk_plan is not None and risk_plan.status == RiskStatus.READY:
            return (
                "Ein möglicher Tradeplan wurde berechnet, "
                "aber Atlas wartet noch auf die fehlende Bestätigung."
            )

        return "Aktuell besteht kein vollständiges Setup. " "Atlas empfiehlt zu warten."

    @staticmethod
    def _humanize_condition(condition: str) -> str:
        translations = {
            "15m Trend ist nicht bullish.": (
                "Der 15m-Trend bestätigt die Long-Richtung noch nicht."
            ),
            "15m Trend ist nicht bearish.": (
                "Der 15m-Trend bestätigt die Short-Richtung noch nicht."
            ),
            "4H Bias ist nicht bullish.": (
                "Der 4H-Bias bestätigt die Long-Richtung noch nicht."
            ),
            "4H Bias ist nicht bearish.": (
                "Der 4H-Bias bestätigt die Short-Richtung noch nicht."
            ),
        }
        return translations.get(condition, condition)
