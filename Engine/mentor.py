from dataclasses import dataclass

from engine.data.health import DataHealthResult, DataHealthStatus
from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.scoring import AtlasScorecard, ScoreDimension
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.trade_plan_validation import ValidationResult


@dataclass(frozen=True)
class MentorResult:
    setup_status: str
    direction_confidence: str
    setup_quality: str
    trade_readiness: str
    observations: tuple[str, ...]
    importance: tuple[str, ...]
    missing_conditions: tuple[str, ...]
    next_conditions: tuple[str, ...]
    invalidation: tuple[str, ...]
    user_actions: tuple[str, ...]
    avoid_actions: tuple[str, ...]
    learning_point: str
    conclusion: str
    warnings: tuple[str, ...] = ()

    def render(self) -> str:
        lines = [
            "",
            "══════════════════════════════",
            "ATLAS MENTOR",
            "══════════════════════════════",
            "",
            "Aktueller Setup-Status:",
            self.setup_status,
            f"Direction Evidence Score: {self.direction_confidence}",
            f"Setup Quality Score: {self.setup_quality}",
            f"Trade Readiness Score: {self.trade_readiness}",
            "Hinweis: Diese Scores sind keine Gewinnwahrscheinlichkeiten.",
        ]

        if self.warnings:
            lines.extend(("", "Warnungen:"))
            lines.extend(f"- {item}" for item in self.warnings)

        self._append_section(lines, "Was Atlas gerade sieht:", self.observations)
        self._append_section(lines, "Warum das wichtig ist:", self.importance)
        self._append_section(lines, "Was noch fehlt:", self.missing_conditions)
        self._append_section(
            lines,
            "Was als Nächstes passieren muss:",
            self.next_conditions,
        )
        self._append_section(lines, "Invalidation:", self.invalidation)
        self._append_section(
            lines,
            "Was der Nutzer jetzt tun sollte:",
            self.user_actions,
        )
        self._append_section(
            lines,
            "Was der Nutzer vermeiden sollte:",
            self.avoid_actions,
        )
        lines.extend(
            (
                "",
                "Lernpunkt des Setups:",
                self.learning_point,
                "",
                "Kurzes Fazit:",
                self.conclusion,
            )
        )
        return "\n".join(lines)

    @staticmethod
    def _append_section(
        lines: list[str],
        heading: str,
        items: tuple[str, ...],
    ) -> None:
        lines.extend(("", heading))
        lines.extend(f"- {item}" for item in items)


class MentorEngine:
    """Erklärt ausschließlich bereits strukturierte Atlas-Ergebnisse."""

    _STATE_ICONS = {
        SetupState.NO_SETUP: "⚪",
        SetupState.OBSERVING: "🔵",
        SetupState.SEQUENCE_FORMING: "🟠",
        SetupState.ARMED: "🟡",
        SetupState.ENTRY_READY: "🟣",
        SetupState.TRADE_READY: "🟢",
        SetupState.ACTIVE: "🔷",
        SetupState.EXPIRED: "⚫",
        SetupState.MISSED: "🟤",
        SetupState.INVALIDATED: "🔴",
        SetupState.STOPPED: "🛑",
        SetupState.TARGET_HIT: "🏁",
        SetupState.CANCELLED: "⚫",
    }

    def explain(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None,
        entry_plan: EntryResult | None,
        risk_plan: RiskPlan | None,
        target_plan: TakeProfitResult | None,
        scorecard: AtlasScorecard | None = None,
        validation_result: ValidationResult | None = None,
        data_health: DataHealthResult | None = None,
    ) -> MentorResult:
        resolved_scorecard = (
            scorecard
            or (setup_state.scorecard if setup_state is not None else None)
            or (decision.scorecard if decision is not None else None)
        )
        contradiction_warnings = list(
            self._find_contradictions(
                decision=decision,
                sequence_result=sequence_result,
                setup_state=setup_state,
                entry_plan=entry_plan,
                risk_plan=risk_plan,
                target_plan=target_plan,
            )
        )
        warnings = list(contradiction_warnings)
        if resolved_scorecard is not None:
            score_conflicts = resolved_scorecard.conflict_penalty.negative_factors
            warnings.extend(score_conflicts)
            contradiction_warnings.extend(score_conflicts)
        validation_blockers = bool(
            validation_result is not None and not validation_result.is_valid
        )
        if validation_result is not None and not validation_result.is_valid:
            warnings.extend(validation_result.failed_checks)
        if validation_result is not None:
            warnings.extend(
                item
                for item in validation_result.warnings
                if item.startswith(("Frische:", "Vorschau-Netto-RR"))
            )
        if data_health is not None and data_health.status != DataHealthStatus.HEALTHY:
            warnings.extend(data_health.warnings)
            warnings.extend(data_health.errors)
        warnings_tuple = tuple(dict.fromkeys(warnings))
        return MentorResult(
            setup_status=self._setup_status(setup_state),
            direction_confidence=self._direction_confidence(
                decision,
                resolved_scorecard,
            ),
            setup_quality=self._setup_quality(decision, resolved_scorecard),
            trade_readiness=self._trade_readiness(
                setup_state,
                resolved_scorecard,
            ),
            observations=self._observations(
                memory=memory,
                sequence_result=sequence_result,
                entry_plan=entry_plan,
                risk_plan=risk_plan,
                target_plan=target_plan,
                validation_result=validation_result,
            ),
            importance=self._importance(
                memory=memory,
                decision=decision,
                sequence_result=sequence_result,
                setup_state=setup_state,
                scorecard=resolved_scorecard,
            ),
            missing_conditions=self._missing_conditions(setup_state),
            next_conditions=self._next_conditions(setup_state),
            invalidation=self._invalidation(
                setup_state=setup_state,
                risk_plan=risk_plan,
            ),
            user_actions=self._user_actions(setup_state),
            avoid_actions=self._avoid_actions(
                has_conflicts=bool(contradiction_warnings)
            ),
            learning_point=self._learning_point(
                setup_state=setup_state,
                has_conflicts=bool(contradiction_warnings),
                has_validation_blockers=validation_blockers,
            ),
            conclusion=self._conclusion(
                decision=decision,
                setup_state=setup_state,
                has_conflicts=bool(contradiction_warnings),
                has_validation_blockers=validation_blockers,
            ),
            warnings=warnings_tuple,
        )

    def _setup_status(
        self,
        setup_state: SetupStateResult | None,
    ) -> str:
        if setup_state is None:
            return "⚪ NO_SETUP – Der zentrale Setup-State fehlt."

        direction = self._direction_label(setup_state.direction)
        descriptions = {
            SetupState.NO_SETUP: "Keine klare Setup-Idee vorhanden.",
            SetupState.OBSERVING: (
                "Erste Marktbedingungen sind sichtbar, aber keine Sequenz."
            ),
            SetupState.SEQUENCE_FORMING: (
                "Die Setup-Sequenz entsteht, ist aber noch unvollständig."
            ),
            SetupState.ARMED: (f"{direction}-Idee vorhanden, Entry-Bestätigung fehlt."),
            SetupState.ENTRY_READY: (
                "Entry bestätigt, vollständiger Tradeplan noch nicht bereit."
            ),
            SetupState.TRADE_READY: (
                "Alle analytischen Pflichtbedingungen sind erfüllt."
            ),
            SetupState.ACTIVE: "Der Paper-Trade wird simuliert überwacht.",
            SetupState.EXPIRED: "Das zulässige Zeitfenster ist abgelaufen.",
            SetupState.MISSED: "Der regelkonforme Entry wurde verpasst.",
            SetupState.INVALIDATED: "Die beobachtete Idee ist ungültig.",
            SetupState.STOPPED: "Der Paper-Trade wurde am Stop beendet.",
            SetupState.TARGET_HIT: "Das Paper-Ziel wurde erreicht.",
            SetupState.CANCELLED: "Das Setup wurde regelkonform abgebrochen.",
        }
        return (
            f"{self._STATE_ICONS[setup_state.status]} "
            f"{setup_state.status.name} – {descriptions[setup_state.status]}"
        )

    @staticmethod
    def _direction_confidence(
        decision: DecisionResult | None,
        scorecard: AtlasScorecard | None = None,
    ) -> str:
        if decision is None:
            return "Keine Direction-Bewertung verfügbar."
        direction = MentorEngine._direction_label(decision.direction)
        if scorecard is not None:
            return MentorEngine._score_text(
                scorecard.direction_confidence,
                prefix=f"{direction}",
            )
        return (
            f"{direction}, {decision.confidence}%. Dieser Wert bewertet die "
            "Richtungsevidenz, ist keine Tradefreigabe und keine "
            "Gewinnwahrscheinlichkeit."
        )

    @staticmethod
    def _setup_quality(
        decision: DecisionResult | None,
        scorecard: AtlasScorecard | None = None,
    ) -> str:
        if scorecard is not None:
            return MentorEngine._score_text(scorecard.setup_quality)
        if decision is None:
            return "Noch nicht bewertet."
        return (
            f"{decision.grade.value}. Die Qualitätsstufe fasst die erfüllten "
            "Decision-Kriterien zusammen."
        )

    @staticmethod
    def _trade_readiness(
        setup_state: SetupStateResult | None,
        scorecard: AtlasScorecard | None = None,
    ) -> str:
        if scorecard is not None:
            return MentorEngine._score_text(scorecard.trade_readiness)
        if setup_state is None:
            return "Nicht verfügbar."
        return (
            f"{setup_state.status.name}. Nur dieser State beschreibt, wie weit "
            "das Setup tatsächlich bis zu einem vollständigen Plan ist."
        )

    @staticmethod
    def _score_text(
        dimension: ScoreDimension,
        *,
        prefix: str | None = None,
    ) -> str:
        lead = f"{prefix}, " if prefix else ""
        positive = (
            dimension.positive_factors[0]
            if dimension.positive_factors
            else "kein positiver Faktor"
        )
        negative = (
            dimension.negative_factors[0]
            if dimension.negative_factors
            else "kein negativer Faktor"
        )
        return (
            f"{lead}{dimension.points}%. Hauptplus: {positive} "
            f"Haupthindernis: {negative}"
        )

    def _observations(
        self,
        *,
        memory: MarketMemory,
        sequence_result: SetupSequenceResult | None,
        entry_plan: EntryResult | None,
        risk_plan: RiskPlan | None,
        target_plan: TakeProfitResult | None,
        validation_result: ValidationResult | None = None,
    ) -> tuple[str, ...]:
        observations: list[str] = []
        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")

        if memory_4h.bias is None:
            observations.append("Für 4H liegt kein strukturierter Bias vor.")
        else:
            observations.append(f"Der 4H-Bias ist {memory_4h.bias.bias.value}.")

        if memory_15m.structure is None:
            observations.append("Für 15m liegt keine Struktur-Auswertung vor.")
        else:
            observations.append(
                f"Der 15m-Trend ist {memory_15m.structure.trend.value}."
            )

        observations.append(self._sequence_observation(sequence_result))

        if entry_plan is not None:
            if entry_plan.entry_ready:
                observations.append("Der 1m-Entry ist bestätigt und verknüpft.")
            else:
                observations.append("Der 1m-Entry ist noch nicht bestätigt.")
        if risk_plan is not None:
            risk_label = (
                "freigegeben"
                if risk_plan.status == RiskStatus.READY
                else "nur als Vorschau berechnet"
            )
            observations.append(f"Der Risk-Plan ist {risk_label}.")
        if target_plan is not None:
            target_label = (
                "freigegeben"
                if target_plan.status == TakeProfitStatus.VALID
                else "nur als Vorschau berechnet"
            )
            observations.append(f"Der Target-Plan ist {target_label}.")
        if validation_result is not None:
            rr_label = (
                "Vorschau-Netto-RR"
                if validation_result.status.value == "not_available"
                else "Netto-RR"
            )
            observations.append(
                f"Die Tradeplan-Validierung steht auf "
                f"{validation_result.status.name}; {rr_label}: "
                f"{validation_result.net_rr:.2f}R."
                if validation_result.net_rr is not None
                else f"Die Tradeplan-Validierung steht auf "
                f"{validation_result.status.name}; Netto-RR nicht verfügbar."
            )
        return tuple(observations)

    @staticmethod
    def _sequence_observation(
        sequence_result: SetupSequenceResult | None,
    ) -> str:
        if sequence_result is None:
            return "Es liegt kein strukturiertes SetupSequence-Ergebnis vor."
        if not sequence_result.sequence_valid:
            return sequence_result.reason

        events: list[str] = []
        if sequence_result.sweep is not None:
            sweep_name = (
                "Buy-Side Sweep"
                if sequence_result.sweep.sweep_type.value == "buy_side"
                else "Sell-Side Sweep"
            )
            events.append(sweep_name)
        if sequence_result.bos is not None:
            events.append(f"{sequence_result.bos.bos_type.value} BOS")
        if sequence_result.fvg is not None:
            fvg_state = "offenes" if not sequence_result.fvg.is_filled else "gefülltes"
            events.append(f"{fvg_state} {sequence_result.fvg.fvg_type.value} FVG")
        direction = MentorEngine._direction_label(sequence_result.direction)
        return f"Gültige {direction}-Sequenz: {' → '.join(events)}."

    def _importance(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None,
        scorecard: AtlasScorecard | None = None,
    ) -> tuple[str, ...]:
        importance: list[str] = []
        if sequence_result is not None and sequence_result.sequence_valid:
            direction = self._direction_label(sequence_result.direction)
            importance.append(
                f"Die geordnete Sequenz liefert Evidenz für {direction}; "
                "sie ist keine Garantie für den weiteren Marktverlauf."
            )
        else:
            importance.append(
                "Ohne vollständige Sweep-BOS-FVG-Sequenz fehlt die kausale "
                "Bestätigung der Marktidee."
            )

        if decision is not None and decision.direction != TradeDirection.NONE:
            aligned, available = self._timeframes_aligned(
                memory=memory,
                direction=decision.direction,
            )
            if available and aligned:
                importance.append(
                    "4H-Bias und 15m-Trend unterstützen die bevorzugte Richtung."
                )
            elif available:
                importance.append(
                    "4H-Bias und 15m-Trend bestätigen die bevorzugte Richtung "
                    "noch nicht gemeinsam."
                )

        if scorecard is not None and setup_state is not None:
            importance.append(
                f"Direction Evidence {scorecard.direction_evidence.points}%, "
                f"Setup Quality {scorecard.setup_quality.points}% und Trade "
                f"Readiness {scorecard.trade_readiness.points}% bewerten "
                "unterschiedliche Ebenen desselben Setups und keine "
                "Gewinnwahrscheinlichkeit."
            )
        elif decision is not None and setup_state is not None:
            importance.append(
                f"{decision.confidence}% Direction Evidence und Setup-Qualität "
                f"{decision.grade.value} ändern die Trade Readiness "
                f"{setup_state.status.name} nicht."
            )
        return tuple(importance)

    @staticmethod
    def _missing_conditions(
        setup_state: SetupStateResult | None,
    ) -> tuple[str, ...]:
        if setup_state is None:
            return ("Zentralen Setup-State berechnen.",)
        if setup_state.missing_conditions:
            return tuple(
                MentorEngine._humanize_missing_condition(condition)
                for condition in setup_state.missing_conditions
            )
        return ("Keine offene Pflichtbedingung im Setup-State.",)

    @staticmethod
    def _next_conditions(
        setup_state: SetupStateResult | None,
    ) -> tuple[str, ...]:
        if setup_state is None:
            return ("Atlas-Analyse und Setup-State ausführen.",)
        if setup_state.next_required_condition is not None:
            return (
                MentorEngine._humanize_condition(setup_state.next_required_condition),
            )
        if setup_state.status == SetupState.TRADE_READY:
            return (
                "Keine weitere analytische Bedingung; vor einer manuellen "
                "Entscheidung die vollständige Checkliste erneut prüfen.",
            )
        return ("Auf neue strukturierte Marktevidenz warten.",)

    @staticmethod
    def _invalidation(
        *,
        setup_state: SetupStateResult | None,
        risk_plan: RiskPlan | None,
    ) -> tuple[str, ...]:
        if setup_state is not None and setup_state.invalidation_active:
            if setup_state.reasons:
                return setup_state.reasons
            return ("Der Setup-State meldet eine aktive Invalidation.",)
        if (
            risk_plan is not None
            and risk_plan.status in (RiskStatus.PREVIEW, RiskStatus.READY)
            and risk_plan.stop_loss is not None
        ):
            details = ["Keine aktive Setup-Invalidation gemeldet."]
            if risk_plan.setup_invalidation is not None:
                invalidation_source = {
                    "sequence_sweep_high": "Hoch des Setup-Sweeps",
                    "sequence_sweep_low": "Tief des Setup-Sweeps",
                }.get(
                    risk_plan.setup_invalidation_source or "",
                    "Sequenzstruktur",
                )
                details.append(
                    "Setup-Invalidation: "
                    f"{risk_plan.setup_invalidation:.2f} "
                    f"({invalidation_source})."
                )
            stop_source = {
                "sequence_sweep_extreme": "Extrem des Setup-Sweeps",
                "lower_timeframe_swing_1m": "relevanter 1m-Swing",
                "lower_timeframe_swing_5m": "relevanter 5m-Swing",
                "fvg_boundary_fallback": "FVG-Grenze",
                "atr_minimum": "ATR-Mindestabstand",
            }.get(risk_plan.stop_method.value, risk_plan.stop_method.value)
            details.append(
                f"Execution-Stop: {risk_plan.stop_loss:.2f} " f"({stop_source})."
            )
            return tuple(details)
        return (
            "Keine aktive Invalidation und kein strukturiertes "
            "Invalidationslevel verfügbar; der Mentor ergänzt keines.",
        )

    @staticmethod
    def _user_actions(
        setup_state: SetupStateResult | None,
    ) -> tuple[str, ...]:
        if setup_state is None or setup_state.status == SetupState.NO_SETUP:
            return (
                "Markt beobachten und erst bei einer klaren Richtung neu bewerten.",
                "Kapital schützen, solange kein strukturiertes Setup vorliegt.",
            )
        if setup_state.status == SetupState.OBSERVING:
            return (
                "Beobachtung fortsetzen und auf den ersten passenden "
                "Sequenzschritt warten.",
            )
        if setup_state.status == SetupState.SEQUENCE_FORMING:
            return (
                "Die begonnene Sequenz nur beobachten und ihre zeitliche "
                "Vervollständigung abwarten.",
            )
        if setup_state.status == SetupState.ARMED:
            return (
                "Den Plan vorbereitet lassen und die nächste angegebene "
                "Bedingung abwarten.",
                "Den vorhandenen Risk-Plan nur als Planung, nicht als Entry-Signal, "
                "behandeln.",
            )
        if setup_state.status == SetupState.ENTRY_READY:
            return (
                "Entry-Bestätigung festhalten und die noch offenen Risk-, TP- "
                "oder RR-Bedingungen prüfen.",
            )
        if setup_state.status == SetupState.TRADE_READY:
            return (
                "Den vollständigen Plan und alle Werte nochmals gegen die eigene "
                "Checkliste prüfen; Atlas führt keine Order aus.",
            )
        return (
            "Die invalidierte Idee verwerfen und auf eine neue vollständige "
            "Sequenz warten.",
        )

    @staticmethod
    def _avoid_actions(*, has_conflicts: bool) -> tuple[str, ...]:
        actions = [
            "Keinen Market-Entry und keinen vorzeitigen Trade aus Angst, den "
            "Move zu verpassen.",
            "Direction Evidence oder Setup Quality nicht mit Trade Readiness "
            "verwechseln.",
            "Stop, Ziel oder Pflichtbedingungen nicht nachträglich passend machen.",
        ]
        if has_conflicts:
            actions.append(
                "Widersprüchliche Modulergebnisse nicht nach persönlicher "
                "Präferenz auflösen; zuerst die Datenkonsistenz klären."
            )
        return tuple(actions)

    @staticmethod
    def _learning_point(
        *,
        setup_state: SetupStateResult | None,
        has_conflicts: bool,
        has_validation_blockers: bool,
    ) -> str:
        if has_conflicts:
            return (
                "Eine plausible Idee ist unbrauchbar, solange ihre strukturierten "
                "Quellen einander widersprechen."
            )
        if has_validation_blockers:
            return (
                "Eine vollständige Marktidee ist erst nach Frische-, Preis-, "
                "Stop-, Kosten- und Invalidationsprüfung ein freigegebener Plan."
            )
        if setup_state is None or setup_state.status == SetupState.NO_SETUP:
            return "Nicht zu handeln ist eine aktive Risikoentscheidung."
        lessons = {
            SetupState.OBSERVING: (
                "Ein Bias ist ein Beobachtungsrahmen, noch kein Setup."
            ),
            SetupState.SEQUENCE_FORMING: (
                "Ein einzelner Sweep oder BOS ersetzt keine vollständige Sequenz."
            ),
            SetupState.ARMED: (
                "Eine gute Marktidee ist noch kein vollständiger Trade."
            ),
            SetupState.ENTRY_READY: (
                "Ein Entry-Signal ist ohne gültigen Risk- und Target-Plan unvollständig."
            ),
            SetupState.TRADE_READY: (
                "Disziplin bedeutet, auch einen vollständigen Plan nochmals zu prüfen."
            ),
            SetupState.INVALIDATED: (
                "Eine klare Invalidation schützt davor, an einer alten Idee festzuhalten."
            ),
            SetupState.ACTIVE: "Ein aktiver Paper-Trade wird nicht mehr neu interpretiert.",
            SetupState.EXPIRED: "Frische ist eine Pflichtbedingung, kein Detail.",
            SetupState.MISSED: "Ein verpasster Entry wird nicht verfolgt.",
            SetupState.STOPPED: "Ein regelkonformer Verlust bleibt ein korrekter Prozess.",
            SetupState.TARGET_HIT: "Ein Zieltreffer rechtfertigt keine Regelabweichung.",
            SetupState.CANCELLED: "Kapitalschutz darf ein Setup jederzeit beenden.",
        }
        return lessons[setup_state.status]

    def _conclusion(
        self,
        *,
        decision: DecisionResult | None,
        setup_state: SetupStateResult | None,
        has_conflicts: bool,
        has_validation_blockers: bool,
    ) -> str:
        if has_conflicts:
            return (
                "Die Module sind nicht konsistent. Keine Trade-Bereitschaft "
                "ableiten, bis die Warnungen geklärt sind."
            )
        if has_validation_blockers:
            if setup_state is not None and setup_state.status == SetupState.ARMED:
                direction = self._direction_label(setup_state.direction)
                return (
                    f"Die {direction}-Idee ist gültig, aber noch nicht "
                    "tradebereit. Entry und finale Validierung fehlen; keine "
                    "Orderausführung."
                )
            return (
                "Die Richtungsevidenz kann bestehen, aber die Tradeplan-"
                "Validierung erteilt noch keine Freigabe. Keine Orderausführung."
            )
        if setup_state is None or setup_state.status == SetupState.NO_SETUP:
            return "Aktuell liegt kein belastbares Setup vor. Beobachten und warten."
        if setup_state.status == SetupState.INVALIDATED:
            return "Die Idee ist invalidiert. Auf eine neue unabhängige Sequenz warten."

        evidence = "Die aktuelle Evidenz ist noch richtungsoffen"
        if decision is not None and decision.direction != TradeDirection.NONE:
            direction = self._direction_label(decision.direction)
            evidence = f"Die aktuelle Evidenz bevorzugt {direction}"
        return (
            f"{evidence}; der maßgebliche Status ist "
            f"{setup_state.status.name}. Keine Prognose und keine Orderausführung."
        )

    @staticmethod
    def _find_contradictions(
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        setup_state: SetupStateResult | None,
        entry_plan: EntryResult | None,
        risk_plan: RiskPlan | None,
        target_plan: TakeProfitResult | None,
    ) -> tuple[str, ...]:
        warnings: list[str] = []
        directions: list[tuple[str, TradeDirection]] = []

        def add_direction(name: str, direction: TradeDirection) -> None:
            if direction != TradeDirection.NONE:
                directions.append((name, direction))

        if decision is not None:
            add_direction("DecisionResult", decision.direction)
            if decision.trade_allowed and decision.direction == TradeDirection.NONE:
                warnings.append(
                    "DecisionResult erlaubt einen Trade ohne eindeutige Richtung."
                )
        if sequence_result is not None:
            add_direction("SetupSequence", sequence_result.direction)
            sequence_complete = all(
                item is not None
                for item in (
                    sequence_result.sweep,
                    sequence_result.bos,
                    sequence_result.fvg,
                )
            )
            if sequence_result.sequence_valid and not sequence_complete:
                warnings.append(
                    "SetupSequence ist gültig markiert, enthält aber nicht alle "
                    "Sweep-, BOS- und FVG-Ereignisse."
                )
            if sequence_result.sequence_valid and sequence_complete:
                sweep = sequence_result.sweep
                bos = sequence_result.bos
                fvg = sequence_result.fvg
                assert sweep is not None
                assert bos is not None
                assert fvg is not None
                expected_sweep = (
                    "sell_side"
                    if sequence_result.direction == TradeDirection.LONG
                    else "buy_side"
                )
                expected_structure = (
                    "bullish"
                    if sequence_result.direction == TradeDirection.LONG
                    else "bearish"
                )
                if sweep.sweep_type.value != expected_sweep:
                    warnings.append(
                        "SetupSequence-Richtung und Liquidity Sweep passen nicht "
                        "zusammen."
                    )
                if bos.bos_type.value != expected_structure:
                    warnings.append(
                        "SetupSequence-Richtung und BOS passen nicht zusammen."
                    )
                if fvg.fvg_type.value != expected_structure:
                    warnings.append(
                        "SetupSequence-Richtung und FVG passen nicht zusammen."
                    )
                if fvg.is_filled:
                    warnings.append(
                        "SetupSequence ist gültig markiert, ihr FVG ist aber gefüllt."
                    )
            timestamps = (
                sequence_result.sweep_timestamp,
                sequence_result.bos_timestamp,
                sequence_result.fvg_timestamp,
            )
            if sequence_result.sequence_valid and all(
                value is not None for value in timestamps
            ):
                sweep_timestamp, bos_timestamp, fvg_timestamp = timestamps
                assert sweep_timestamp is not None
                assert bos_timestamp is not None
                assert fvg_timestamp is not None
                if not sweep_timestamp < bos_timestamp < fvg_timestamp:
                    warnings.append(
                        "SetupSequence verletzt die Reihenfolge Sweep → BOS → FVG."
                    )
        if setup_state is not None:
            add_direction("SetupState", setup_state.direction)
            if (
                setup_state.status == SetupState.INVALIDATED
                and not setup_state.invalidation_active
            ):
                warnings.append(
                    "SetupState ist INVALIDATED, meldet aber keine aktive Invalidation."
                )
            if (
                setup_state.status != SetupState.INVALIDATED
                and setup_state.invalidation_active
            ):
                warnings.append(
                    "SetupState meldet eine aktive Invalidation, ist aber nicht "
                    "INVALIDATED."
                )
        if entry_plan is not None:
            add_direction("EntryPlan", entry_plan.direction)
            if entry_plan.status == EntryStatus.READY and not entry_plan.entry_ready:
                warnings.append(
                    "EntryPlan steht auf READY, ist intern aber nicht entry_ready."
                )
        if risk_plan is not None:
            add_direction("RiskPlan", risk_plan.direction)
            if risk_plan.status in (RiskStatus.PREVIEW, RiskStatus.READY) and (
                risk_plan.entry is None or risk_plan.stop_loss is None
            ):
                warnings.append(
                    "RiskPlan ist gültig markiert, enthält aber keinen vollständigen "
                    "Entry und Stop-Loss."
                )
            if risk_plan.status == RiskStatus.READY and (
                entry_plan is None
                or entry_plan.status != EntryStatus.READY
                or not entry_plan.entry_ready
            ):
                warnings.append(
                    "RiskPlan steht auf READY, obwohl kein bestätigter Entry "
                    "vorliegt."
                )
            if (
                risk_plan.status == RiskStatus.PREVIEW
                and entry_plan is not None
                and entry_plan.status == EntryStatus.READY
                and entry_plan.entry_ready
            ):
                warnings.append(
                    "RiskPlan steht trotz bestätigtem Entry nur auf PREVIEW."
                )
        if target_plan is not None:
            add_direction("TargetPlan", target_plan.direction)
            if target_plan.status == TakeProfitStatus.VALID and (
                not target_plan.target_ready or target_plan.take_profit is None
            ):
                warnings.append(
                    "TargetPlan ist gültig markiert, enthält aber kein freigegebenes "
                    "Ziel."
                )
            if target_plan.status == TakeProfitStatus.VALID and (
                risk_plan is None or risk_plan.status != RiskStatus.READY
            ):
                warnings.append(
                    "TargetPlan steht auf VALID, obwohl der RiskPlan nicht READY ist."
                )

        if setup_state is not None and setup_state.status != SetupState.INVALIDATED:
            sequence_valid = bool(
                sequence_result is not None and sequence_result.sequence_valid
            )
            entry_confirmed = bool(
                entry_plan is not None
                and entry_plan.status == EntryStatus.READY
                and entry_plan.entry_ready
            )
            risk_valid = bool(
                risk_plan is not None
                and risk_plan.status == RiskStatus.READY
                and risk_plan.stop_loss is not None
            )
            target_valid = bool(
                target_plan is not None
                and target_plan.status == TakeProfitStatus.VALID
                and target_plan.target_ready
                and target_plan.take_profit is not None
            )
            state_checks = (
                ("Sequence-Gültigkeit", setup_state.sequence_valid, sequence_valid),
                ("Entry-Bestätigung", setup_state.entry_confirmed, entry_confirmed),
                ("Risk-Plan-Gültigkeit", setup_state.risk_plan_valid, risk_valid),
                ("Target-Plan-Gültigkeit", setup_state.take_profit_valid, target_valid),
            )
            for label, state_value, module_value in state_checks:
                if state_value != module_value:
                    warnings.append(
                        f"SetupState und Pflichtmodul widersprechen sich bei "
                        f"{label}."
                    )

        if setup_state is None and any(
            item is not None
            for item in (
                decision,
                sequence_result,
                entry_plan,
                risk_plan,
                target_plan,
            )
        ):
            warnings.append(
                "Analyseergebnisse liegen vor, aber der zentrale SetupState fehlt."
            )

        distinct_directions = {direction for _, direction in directions}
        if len(distinct_directions) > 1:
            details = ", ".join(
                f"{name}={direction.value.upper()}" for name, direction in directions
            )
            warnings.append(f"Richtungswiderspruch zwischen Modulen: {details}.")

        if setup_state is not None and setup_state.status == SetupState.TRADE_READY:
            blockers: list[str] = []
            if setup_state.direction == TradeDirection.NONE:
                blockers.append("Richtung nicht eindeutig")
            if decision is None or not decision.trade_allowed:
                blockers.append("DecisionResult nicht freigegeben")
            if sequence_result is None or not sequence_result.sequence_valid:
                blockers.append("SetupSequence ungültig")
            if entry_plan is None or not entry_plan.entry_ready:
                blockers.append("EntryPlan nicht bereit")
            if risk_plan is None or risk_plan.status != RiskStatus.READY:
                blockers.append("RiskPlan ungültig")
            if (
                target_plan is None
                or target_plan.status != TakeProfitStatus.VALID
                or not target_plan.target_ready
            ):
                blockers.append("TargetPlan ungültig")
            if not setup_state.minimum_rr_met:
                blockers.append("Mindest-RR nicht erfüllt")
            if setup_state.invalidation_active:
                blockers.append("Invalidation aktiv")
            if blockers:
                warnings.append(
                    "TRADE_READY widerspricht Pflichtmodulen: "
                    + ", ".join(blockers)
                    + "."
                )

        return tuple(dict.fromkeys(warnings))

    @staticmethod
    def _humanize_condition(condition: str) -> str:
        translations = {
            "4H Bias ist nicht bullish.": (
                "Der 4H-Bias muss die Long-Richtung bullish bestätigen."
            ),
            "4H Bias ist nicht bearish.": (
                "Der 4H-Bias muss die Short-Richtung bearish bestätigen."
            ),
            "15m Trend ist nicht bullish.": (
                "Der 15m-Trend muss die Long-Richtung bullish bestätigen."
            ),
            "15m Trend ist nicht bearish.": (
                "Der 15m-Trend muss die Short-Richtung bearish bestätigen."
            ),
            "Eindeutige Handelsrichtung": (
                "Eine eindeutige Long- oder Short-Richtung muss entstehen."
            ),
            "Bestätigung fehlt.": (
                "Die noch fehlende höhere Bestätigung muss vor dem Entry vorliegen."
            ),
        }
        return translations.get(condition, condition)

    @staticmethod
    def _humanize_missing_condition(condition: str) -> str:
        entry_prefix = (
            "Auf folgende mit der aktiven Sequenz verknüpfte 1m-Folge warten: "
        )
        if condition.startswith(entry_prefix):
            return (
                "Die erforderliche verknüpfte 1m-Folge fehlt noch: "
                f"{condition.removeprefix(entry_prefix)}"
            )
        return MentorEngine._humanize_condition(condition)

    @staticmethod
    def _timeframes_aligned(
        *,
        memory: MarketMemory,
        direction: TradeDirection,
    ) -> tuple[bool, bool]:
        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")
        if memory_4h.bias is None or memory_15m.structure is None:
            return False, False
        expected = "bullish" if direction == TradeDirection.LONG else "bearish"
        return (
            memory_4h.bias.bias.value == expected
            and memory_15m.structure.trend.value == expected,
            True,
        )

    @staticmethod
    def _direction_label(direction: TradeDirection) -> str:
        if direction == TradeDirection.LONG:
            return "Long"
        if direction == TradeDirection.SHORT:
            return "Short"
        return "keine eindeutige Richtung"
