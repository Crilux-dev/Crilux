from datetime import datetime, timezone

from engine.data.health import DataHealthResult, DataHealthStatus
from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus, StopMethod
from engine.scoring import AtlasScorecard, ScoreDimension
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import (
    ValidationResult,
    ValidationStatus,
)


class ReportEngine:
    """
    Baut einen verständlichen Atlas AI Report
    aus Market Memory, DecisionResult und RiskPlan.
    """

    def build(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        risk_plan: RiskPlan | None,
        entry_result: EntryResult | None = None,
        sequence_result: SetupSequenceResult | None = None,
        take_profit_result: TakeProfitResult | None = None,
        setup_state: SetupStateResult | None = None,
        scorecard: AtlasScorecard | None = None,
        validation_result: ValidationResult | None = None,
        data_health: DataHealthResult | None = None,
    ) -> str:
        memory_4h = memory.get_timeframe("4H")
        memory_15m = memory.get_timeframe("15m")

        bias_text = self._format_bias(memory_4h)
        trend_text = self._format_trend(memory_15m)
        liquidity_text = self._format_liquidity(
            memory_15m,
            sequence_result=sequence_result,
        )
        bos_text = self._format_bos(
            memory_15m,
            sequence_result=sequence_result,
        )
        fvg_text = self._format_fvg(
            memory_15m,
            sequence_result=sequence_result,
        )
        risk_text = self._format_risk(risk_plan)
        entry_text = self._format_entry(entry_result)
        sequence_text = self._format_sequence(sequence_result)
        take_profit_text = self._format_take_profit(take_profit_result)
        setup_state_text = self._format_setup_state(setup_state)
        validation_text = self._format_validation(validation_result)
        data_health_text = self._format_data_health(data_health)

        scorecard_text = self._format_scorecard(
            scorecard
            or (setup_state.scorecard if setup_state is not None else None)
            or (decision.scorecard if decision is not None else None),
            decision=decision,
        )
        recommendation = self._format_recommendation(
            decision,
            risk_plan=risk_plan,
            setup_state=setup_state,
            validation_result=validation_result,
        )
        reason = self._format_reason(
            decision,
            risk_plan=risk_plan,
            setup_state=setup_state,
            validation_result=validation_result,
        )

        lines = [
            "",
            "══════════════════════════════",
            "ATLAS AI REPORT",
            "══════════════════════════════",
            "",
            "Market:",
            memory.symbol,
            "",
            "Data Health:",
            data_health_text,
            "",
            "Bias:",
            bias_text,
            "",
            "Trend:",
            trend_text,
            "",
            "Liquidity:",
            liquidity_text,
            "",
            "BOS:",
            bos_text,
            "",
            "FVG:",
            fvg_text,
            "",
            "Setup-Sequenz:",
            sequence_text,
            "",
            "Setup-Status:",
            setup_state_text,
            "",
            "Tradeplan-Validierung:",
            validation_text,
            "",
            "Risk:",
            risk_text,
            "",
            "Dynamischer Take-Profit:",
            take_profit_text,
            "",
            "Entry:",
            entry_text,
            "",
            "Mehrdimensionale Bewertung:",
            scorecard_text,
            "",
            "Empfehlung:",
            recommendation,
            "",
            "Grund:",
            reason,
        ]

        return "\n".join(lines)

    @staticmethod
    def _format_bias(memory_4h) -> str:
        if memory_4h.bias is None:
            return "❓ Nicht verfügbar"

        bias = memory_4h.bias.bias.value

        if bias == "bullish":
            return "✅ Bullish"

        if bias == "bearish":
            return "✅ Bearish"

        return "⚠ Neutral"

    @staticmethod
    def _format_trend(memory_15m) -> str:
        if memory_15m.structure is None:
            return "❓ Nicht verfügbar"

        trend = memory_15m.structure.trend.value

        if trend == "bullish":
            return "✅ Bullish"

        if trend == "bearish":
            return "✅ Bearish"

        return "⚠ Neutral"

    @staticmethod
    def _format_liquidity(
        memory_15m,
        sequence_result: SetupSequenceResult | None = None,
    ) -> str:
        general_sweep = ReportEngine._sweep_label(memory_15m.latest_sweep)
        setup_sweep = ReportEngine._sweep_label(
            sequence_result.sweep if sequence_result is not None else None
        )

        lines = [
            f"Allgemein letzter Sweep: {general_sweep}\n"
            f"Setup-relevanter Sweep: {setup_sweep}"
        ]
        if general_sweep != setup_sweep and "nicht verfügbar" not in (
            general_sweep,
            setup_sweep,
        ):
            lines.append(
                "Hinweis: Kein Datenkonflikt – der Setup-Sweep gehört zur aktiven "
                "Sequenz; der allgemeine Sweep ist lediglich das jüngste Rohsignal."
            )
        return "\n".join(lines)

    @staticmethod
    def _format_bos(
        memory_15m,
        sequence_result: SetupSequenceResult | None = None,
    ) -> str:
        general_bos = ReportEngine._bos_label(memory_15m.latest_bos)
        setup_bos = ReportEngine._bos_label(
            sequence_result.bos if sequence_result is not None else None
        )

        lines = [
            f"Allgemein letzter BOS: {general_bos}\n"
            f"Setup-relevanter BOS: {setup_bos}"
        ]
        if general_bos != setup_bos and "nicht verfügbar" not in (
            general_bos,
            setup_bos,
        ):
            lines.append(
                "Hinweis: Kein Datenkonflikt – der Setup-BOS gehört zur aktiven "
                "Sequenz; der allgemeine BOS ist lediglich das jüngste Rohsignal."
            )
        return "\n".join(lines)

    @staticmethod
    def _sweep_label(sweep) -> str:
        if sweep is None:
            return "nicht verfügbar"
        if sweep.sweep_type.value == "buy_side":
            return "Buy-Side Sweep"
        if sweep.sweep_type.value == "sell_side":
            return "Sell-Side Sweep"
        return "unbekannter Sweep"

    @staticmethod
    def _bos_label(bos) -> str:
        if bos is None:
            return "nicht verfügbar"
        if bos.bos_type.value == "bullish":
            return "Bullish BOS"
        if bos.bos_type.value == "bearish":
            return "Bearish BOS"
        return "unbekannter BOS"

    @staticmethod
    def _format_fvg(
        memory_15m,
        sequence_result: SetupSequenceResult | None = None,
    ) -> str:
        if (
            sequence_result is not None
            and sequence_result.sequence_valid
            and sequence_result.fvg is not None
        ):
            sequence_fvg = sequence_result.fvg
            fvg_type = sequence_fvg.fvg_type.value.capitalize()
            direction = sequence_result.direction.value.upper()
            return (
                f"✅ {fvg_type} FVG der {direction}-Sequenz offen\n"
                f"Zone: {sequence_fvg.lower_bound:.2f} "
                f"bis {sequence_fvg.upper_bound:.2f}\n"
                f"50%-Level: {sequence_fvg.middle:.2f}"
            )

        open_fvg = memory_15m.latest_unfilled_fvg

        if open_fvg is not None:
            fvg_type = open_fvg.fvg_type.value

            if fvg_type == "bullish":
                return (
                    "⚠ Bullish FVG als Rohsignal offen\n"
                    f"Zone: {open_fvg.lower_bound:.2f} "
                    f"bis {open_fvg.upper_bound:.2f}\n"
                    f"50%-Level: {open_fvg.middle:.2f}"
                )

            if fvg_type == "bearish":
                return (
                    "⚠ Bearish FVG als Rohsignal offen\n"
                    f"Zone: {open_fvg.lower_bound:.2f} "
                    f"bis {open_fvg.upper_bound:.2f}\n"
                    f"50%-Level: {open_fvg.middle:.2f}"
                )

            return "⚠ Offenes FVG mit unbekanntem Typ"

        latest_fvg = memory_15m.latest_fvg

        if latest_fvg is None:
            return "❌ Kein FVG erkannt"

        fvg_type = latest_fvg.fvg_type.value

        if fvg_type == "bullish":
            return (
                "⚠ Letztes Bullish FVG bereits gefüllt\n"
                f"Zone: {latest_fvg.lower_bound:.2f} "
                f"bis {latest_fvg.upper_bound:.2f}"
            )

        if fvg_type == "bearish":
            return (
                "⚠ Letztes Bearish FVG bereits gefüllt\n"
                f"Zone: {latest_fvg.lower_bound:.2f} "
                f"bis {latest_fvg.upper_bound:.2f}"
            )

        return "⚠ Letztes FVG bereits gefüllt"

    @staticmethod
    def _format_risk(
        risk_plan: RiskPlan | None,
    ) -> str:
        if risk_plan is None:
            return "❓ Noch nicht berechnet"

        if risk_plan.status == RiskStatus.NOT_AVAILABLE:
            return "❓ Status: NOT_AVAILABLE\n" f"Begründung: {risk_plan.reason}"

        if risk_plan.status == RiskStatus.INVALID:
            details = [
                "❌ Status: INVALID",
                f"Begründung: {risk_plan.reason}",
            ]
            if risk_plan.entry is not None:
                details.insert(1, f"Entry: {risk_plan.entry:.2f}")
            if risk_plan.stop_loss is not None:
                details.insert(2, f"Stop-Loss: {risk_plan.stop_loss:.2f}")
            return "\n".join(details)

        direction = risk_plan.direction.value.upper()
        status_line = (
            "✅ Status: READY – Risk-Plan vollständig berechnet"
            if risk_plan.status == RiskStatus.READY
            else "➡ Status: PREVIEW – finaler Entry-Trigger fehlt"
        )
        stop_labels = {
            StopMethod.SEQUENCE_SWEEP_EXTREME: ("Sequenz-Invalidation am Sweep-Extrem"),
            StopMethod.LOWER_TIMEFRAME_SWING_1M: "letzter relevanter 1m-Swing",
            StopMethod.LOWER_TIMEFRAME_SWING_5M: "letzter relevanter 5m-Swing",
            StopMethod.FVG_BOUNDARY_FALLBACK: "FVG-Grenze als Fallback",
            StopMethod.ATR_MINIMUM: "konfigurierter ATR-Mindestabstand",
            StopMethod.NONE: "nicht verfügbar",
        }
        dynamic_target = (
            f"{risk_plan.dynamic_target:.2f}"
            if risk_plan.dynamic_target is not None
            else "nicht verfügbar"
        )
        dynamic_rr = (
            f"{risk_plan.dynamic_risk_reward_ratio:.2f}R"
            if risk_plan.dynamic_risk_reward_ratio is not None
            else "nicht verfügbar"
        )
        entry_label = (
            "Geplanter Entry (Vorschau)"
            if risk_plan.status == RiskStatus.PREVIEW
            else "Entry"
        )
        reason = ReportEngine._humanize_source_tokens(risk_plan.reason)

        return (
            f"{status_line}\n"
            f"Richtung: {direction}\n"
            f"{entry_label}: {risk_plan.entry:.2f}\n"
            f"Stop-Loss: {risk_plan.stop_loss:.2f}\n"
            f"Stop-Methode: {stop_labels[risk_plan.stop_method]}\n"
            f"Stop-Quelle: {ReportEngine._source_label(risk_plan.stop_source)}\n"
            f"Stop-Timeframe: {risk_plan.stop_timeframe or 'nicht verfügbar'}\n"
            f"Setup-Invalidation: {ReportEngine._optional_price(risk_plan.setup_invalidation)}\n"
            f"ATR 1m: {ReportEngine._optional_number(risk_plan.atr_1m)}\n"
            f"ATR 5m: {ReportEngine._optional_number(risk_plan.atr_5m)}\n"
            f"Stop/ATR: {ReportEngine._optional_number(risk_plan.stop_atr_ratio)}\n"
            f"Mindestziel: {risk_plan.minimum_target:.2f}\n"
            f"Dynamisches Ziel: {dynamic_target}\n"
            f"Risiko: {risk_plan.risk_points:.2f} Punkte\n"
            f"Mindest-RR (brutto): {risk_plan.risk_reward_ratio:.2f}R\n"
            f"Dynamisches RR (brutto): {dynamic_rr}\n"
            f"Begründung: {reason}"
        )

    @staticmethod
    def _format_scorecard(
        scorecard: AtlasScorecard | None,
        *,
        decision: DecisionResult | None,
    ) -> str:
        if scorecard is None:
            legacy_value = decision.confidence if decision is not None else 0
            return (
                f"Direction Evidence Score: {legacy_value} %\n"
                "Setup Quality Score: noch nicht vollständig bewertet\n"
                "Trade Readiness Score: noch nicht vollständig bewertet\n"
                "Conflict Penalty: noch nicht geprüft"
            )

        sections = (
            ("Direction Evidence Score", scorecard.direction_evidence),
            ("Setup Quality Score", scorecard.setup_quality),
            ("Trade Readiness Score", scorecard.trade_readiness),
        )
        lines: list[str] = []
        for label, dimension in sections:
            if lines:
                lines.append("")
            lines.extend(ReportEngine._format_score_dimension(label, dimension))
        lines.extend(
            (
                "",
                f"Conflict Penalty: {scorecard.conflict_penalty.points} Punkte",
                f"Erklärung: {scorecard.conflict_penalty.explanation}",
            )
        )
        for factor in scorecard.conflict_penalty.negative_factors:
            lines.append(f"- {factor}")
        return "\n".join(lines)

    @staticmethod
    def _format_data_health(data_health: DataHealthResult | None) -> str:
        if data_health is None:
            return "❓ Nicht geprüft"
        icon = {
            DataHealthStatus.HEALTHY: "✅",
            DataHealthStatus.WARNING: "⚠",
            DataHealthStatus.ERROR: "❌",
        }[data_health.status]
        relevant_ages = []
        for timeframe in ("1m", "15m", "4H"):
            item = data_health.for_timeframe(timeframe)
            if item is not None and item.data_age_seconds is not None:
                relevant_ages.append(
                    f"{timeframe} {ReportEngine._format_duration(item.data_age_seconds)}"
                )
        age = (
            " | ".join(relevant_ages)
            if relevant_ages
            else ReportEngine._format_duration(data_health.data_age_seconds)
        )
        lines = [
            f"{icon} {data_health.status.name}",
            (
                f"Kerzen: {data_health.closed_candle_count}/"
                f"{data_health.candle_count} abgeschlossen"
            ),
            (
                f"Duplikate: {data_health.duplicates} | "
                f"Fehlende Intervalle: {data_health.missing_intervals} | "
                f"Ungültig: {data_health.invalid_candles}"
            ),
            f"Datenalter: {age}",
        ]
        if data_health.errors:
            lines.append("Fehler: " + " | ".join(data_health.errors))
        elif data_health.warnings:
            lines.append("Warnungen: " + " | ".join(data_health.warnings))
        return "\n".join(lines)

    @staticmethod
    def _format_validation(
        validation_result: ValidationResult | None,
    ) -> str:
        if validation_result is None:
            return "⚪ Status: NOT_AVAILABLE – noch nicht ausgeführt"

        icons = {
            ValidationStatus.NOT_AVAILABLE: "⚪",
            ValidationStatus.VALID: "✅",
            ValidationStatus.INVALID: "❌",
            ValidationStatus.EXPIRED: "⌛",
            ValidationStatus.INVALIDATED: "🔴",
        }
        entry_model = (
            "noch nicht vorhanden"
            if validation_result.entry_model.value == "none"
            else validation_result.entry_model.value.upper()
        )
        gross_rr = ReportEngine._optional_rr(validation_result.gross_rr)
        net_rr = ReportEngine._optional_rr(validation_result.net_rr)
        execution_stop = ReportEngine._optional_price(validation_result.execution_stop)
        setup_invalidation = ReportEngine._optional_price(
            validation_result.setup_invalidation
        )
        status_suffix = (
            " – wartet auf Pflichtbedingungen"
            if validation_result.status == ValidationStatus.NOT_AVAILABLE
            else ""
        )
        rr_prefix = (
            "Vorschau-"
            if validation_result.status == ValidationStatus.NOT_AVAILABLE
            else ""
        )
        lines = [
            f"{icons[validation_result.status]} Status: "
            f"{validation_result.status.name}{status_suffix}",
            f"Sequence-ID: {validation_result.sequence_id or 'nicht verfügbar'}",
            f"Entry-Modell: {entry_model}",
            "Signal-Alter:",
        ]
        lines.extend(ReportEngine._format_signal_age(validation_result.signal_age))
        lines.extend(
            (
                f"{rr_prefix}Brutto-RR: {gross_rr}",
                f"{rr_prefix}Netto-RR nach Kosten: {net_rr}",
                f"Execution-Stop: {execution_stop} "
                f"({ReportEngine._source_label(validation_result.execution_stop_source)})",
                f"Setup-Invalidation: {setup_invalidation} "
                f"({ReportEngine._source_label(validation_result.setup_invalidation_source)})",
            )
        )
        if validation_result.stop_distance_points is not None:
            lines.append(
                "Stop-Abstand: "
                f"{validation_result.stop_distance_points:.2f} Punkte / "
                f"{validation_result.stop_distance_percent:.3f}%"
            )
        if validation_result.atr_1m is not None or validation_result.atr_5m is not None:
            lines.append(
                f"ATR: 1m {ReportEngine._optional_price(validation_result.atr_1m)}, "
                f"5m {ReportEngine._optional_price(validation_result.atr_5m)}"
            )
        lines.append("Bestandene Prüfungen:")
        lines.extend(f"- {item}" for item in validation_result.passed_checks)
        if not validation_result.passed_checks:
            lines.append("- keine")
        if validation_result.pending_checks:
            lines.append("Ausstehende Prüfungen:")
            lines.extend(
                f"- {ReportEngine._format_pending_check(item)}"
                for item in validation_result.pending_checks
            )
        if validation_result.warnings:
            lines.append("Warnungen:")
            lines.extend(f"- {item}" for item in validation_result.warnings)
        if validation_result.failed_checks:
            lines.append("Fehlgeschlagene Prüfungen:")
            lines.extend(f"- {item}" for item in validation_result.failed_checks)
        return "\n".join(lines)

    @staticmethod
    def _format_signal_age(signal_age) -> list[str]:
        if signal_age is None:
            return ["- nicht verfügbar"]
        lines = [
            "- Sweep: "
            f"{ReportEngine._format_timestamp(signal_age.sweep_timestamp)} "
            f"({ReportEngine._format_age(signal_age.sweep_age_bars_15m, '15m')})",
            "- BOS: "
            f"{ReportEngine._format_timestamp(signal_age.bos_timestamp)} "
            f"({ReportEngine._format_age(signal_age.bos_age_bars_15m, '15m')})",
            "- 15m-FVG: "
            f"{ReportEngine._format_timestamp(signal_age.fvg_15m_timestamp)} "
            f"({ReportEngine._format_age(signal_age.fvg_age_bars_15m, '15m')})",
        ]
        if (
            signal_age.entry_fvg_timestamp is None
            and signal_age.entry_timestamp is None
        ):
            lines.append("- 1m-Entry: noch nicht vorhanden")
            return lines
        lines.extend(
            (
                "- 1m-Entry-FVG: "
                f"{ReportEngine._format_timestamp(signal_age.entry_fvg_timestamp)} "
                f"({ReportEngine._format_age(signal_age.entry_fvg_age_bars_1m, '1m')})",
                "- 1m-Entry: "
                f"{ReportEngine._format_timestamp(signal_age.entry_timestamp)} "
                f"({ReportEngine._format_age(signal_age.entry_age_bars_1m, '1m')})",
            )
        )
        return lines

    @staticmethod
    def _format_age(value: int | None, timeframe: str) -> str:
        if value is None:
            return "Alter nicht bestimmbar"
        return f"{value} {timeframe}-Kerzen alt"

    @staticmethod
    def _format_timestamp(timestamp: int | None) -> str:
        if timestamp is None:
            return "nicht verfügbar"
        return datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).strftime(
            "%d.%m.%Y %H:%M UTC"
        )

    @staticmethod
    def _optional_rr(value: float | None) -> str:
        return f"{value:.2f}R" if value is not None else "nicht verfügbar"

    @staticmethod
    def _optional_price(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "nicht verfügbar"

    @staticmethod
    def _optional_number(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "nicht verfügbar"

    @staticmethod
    def _format_duration(value: float | None) -> str:
        if value is None:
            return "nicht verfügbar"
        seconds = max(0, round(value))
        if seconds < 60:
            return f"{seconds} s"
        minutes, remaining_seconds = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes} min {remaining_seconds:02d} s"
        hours, remaining_minutes = divmod(minutes, 60)
        return f"{hours} h {remaining_minutes:02d} min"

    @staticmethod
    def _source_label(source: str | None) -> str:
        labels = {
            "sequence_sweep_extreme": "Extrem des Setup-Sweeps",
            "setup_sequence_sweep_extreme": "Extrem des Setup-Sweeps",
            "sequence_sweep_high": "Hoch des Setup-Sweeps",
            "sequence_sweep_low": "Tief des Setup-Sweeps",
            "lower_timeframe_swing_1m": "relevanter 1m-Swing",
            "lower_timeframe_swing_5m": "relevanter 5m-Swing",
            "fvg_boundary_fallback": "FVG-Grenze",
            "atr_minimum": "ATR-Mindestabstand",
        }
        if source is None:
            return "Quelle unbekannt"
        return labels.get(source, source)

    @staticmethod
    def _humanize_source_tokens(reason: str) -> str:
        replacements = {
            "setup_sequence_sweep_extreme": "Extrem des Setup-Sweeps",
            "sequence_sweep_extreme": "Extrem des Setup-Sweeps",
            "lower_timeframe_swing_1m": "relevanter 1m-Swing",
            "lower_timeframe_swing_5m": "relevanter 5m-Swing",
            "fvg_boundary_fallback": "FVG-Grenze",
            "atr_minimum": "ATR-Mindestabstand",
        }
        for token, label in replacements.items():
            reason = reason.replace(token, label)
        return reason

    @staticmethod
    def _format_pending_check(item: str) -> str:
        decision_prefix = "Decision-Bedingung: "
        if item.startswith(decision_prefix):
            return ReportEngine._humanize_missing_condition(
                item.removeprefix(decision_prefix)
            )
        condition_prefix = "Pflichtbedingung: "
        if item.startswith(condition_prefix):
            condition = item.removeprefix(condition_prefix)
            return condition[:1].upper() + condition[1:]
        return item

    @staticmethod
    def _format_score_dimension(
        label: str,
        dimension: ScoreDimension,
    ) -> list[str]:
        positives = (
            " | ".join(dimension.positive_factors)
            if dimension.positive_factors
            else "keine"
        )
        negatives = (
            " | ".join(dimension.negative_factors)
            if dimension.negative_factors
            else "keine"
        )
        return [
            f"{label}: {dimension.points} %",
            f"Positive Faktoren: {positives}",
            f"Negative Faktoren: {negatives}",
            f"Erklärung: {dimension.explanation}",
        ]

    @staticmethod
    def _format_confidence(
        decision: DecisionResult | None,
    ) -> str:
        """Kompatibilitätshelfer für ältere Aufrufer."""

        if decision is None:
            return "0%"
        if decision.scorecard is not None:
            return f"{decision.scorecard.direction_confidence.points}%"
        return f"{decision.confidence}%"

    @staticmethod
    def _format_setup_state(
        setup_state: SetupStateResult | None,
    ) -> str:
        if setup_state is None:
            return "⚪ Noch nicht berechnet"

        icons = {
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
        next_condition = (
            setup_state.next_required_condition
            or "Keine weitere Bedingung – Tradeplan vollständig."
        )
        direction = setup_state.direction.value.upper()
        effective_rr = (
            f"\nEffektives RR: {setup_state.effective_rr:.2f}R"
            if setup_state.effective_rr is not None
            else ""
        )
        return (
            f"{icons[setup_state.status]} {setup_state.status.name}\n"
            f"Richtung: {direction}\n"
            f"Bedeutung: {setup_state.meaning}\n"
            f"Nächste Bedingung: {next_condition}"
            f"{effective_rr}"
        )

    @staticmethod
    def _format_take_profit(
        take_profit_result: TakeProfitResult | None,
    ) -> str:
        if take_profit_result is None:
            return "❓ Noch nicht berechnet"
        if take_profit_result.take_profit is None:
            return f"❌ {take_profit_result.reason}"

        status = (
            "✅ Ziel gültig"
            if take_profit_result.status == TakeProfitStatus.VALID
            else "➡ Ziel als Vorschau"
        )
        target_type = (
            "15m Swing-Liquidität"
            if take_profit_result.target_type == TakeProfitTargetType.SWING_LIQUIDITY
            else "Mindest-RR-Fallback"
        )
        return (
            f"{status}\n"
            f"Typ: {target_type}\n"
            f"Ziel: {take_profit_result.take_profit:.2f}\n"
            f"Chance: {take_profit_result.reward_points:.2f} Punkte\n"
            f"RR (brutto): {take_profit_result.risk_reward_ratio:.2f}R\n"
            f"Geeignete Strukturziele: {take_profit_result.candidate_count}\n"
            f"Grund: {take_profit_result.reason}"
        )

    @staticmethod
    def _format_sequence(
        sequence_result: SetupSequenceResult | None,
    ) -> str:
        if sequence_result is None:
            return "❓ Noch nicht geprüft"

        direction = sequence_result.direction.value.upper()
        icon = "✅" if sequence_result.status == SequenceStatus.VALID else "❌"
        status = "gültig" if sequence_result.sequence_valid else "unvollständig"
        long_setup = sequence_result.direction == TradeDirection.LONG
        sweep_name = "Sell-Side Sweep" if long_setup else "Buy-Side Sweep"
        bos_name = "Bullish BOS danach" if long_setup else "Bearish BOS danach"
        fvg_name = "Bullish FVG danach" if long_setup else "Bearish FVG danach"
        sweep_state = "bestätigt" if sequence_result.sweep is not None else "fehlt"
        bos_state = (
            "bestätigt" if sequence_result.bos is not None else "nicht bestätigt"
        )
        fvg_state = (
            "offen"
            if sequence_result.fvg is not None and not sequence_result.fvg.is_filled
            else "nicht bestätigt"
        )
        order_state = "gültig" if sequence_result.sequence_valid else "nicht gültig"

        return (
            f"{icon} {direction}-Sequenz {status}\n"
            f"{sweep_name}: {sweep_state}\n"
            f"{bos_name}: {bos_state}\n"
            f"{fvg_name}: {fvg_state}\n"
            f"Reihenfolge: {order_state}\n"
            f"Grund: {sequence_result.reason}"
        )

    @staticmethod
    def _format_entry(entry_result: EntryResult | None) -> str:
        if entry_result is None:
            return "❓ Noch nicht geprüft"

        if entry_result.entry_price is None:
            icon = (
                "❌"
                if entry_result.status
                in {EntryStatus.INVALID, EntryStatus.MISSED, EntryStatus.EXPIRED}
                else "➡"
            )
            return f"{icon} {entry_result.reason}"

        labels = {
            EntryStatus.READY: "✅ READY",
            EntryStatus.WAITING: "➡ WAITING",
            EntryStatus.INVALID: "❌ INVALID",
            EntryStatus.NOT_AVAILABLE: "❓ NOT AVAILABLE",
            EntryStatus.MISSED: "❌ MISSED",
            EntryStatus.EXPIRED: "⌛ EXPIRED",
        }
        direction = entry_result.direction.value.upper()
        inside = "Ja" if entry_result.price_inside_zone else "Nein"

        return (
            f"{labels[entry_result.status]} ({direction}, "
            f"{entry_result.timeframe})\n"
            f"Parent Sequence-ID: "
            f"{entry_result.parent_sequence_id or 'nicht verfügbar'}\n"
            f"Entry-Modell: {entry_result.entry_model.value.upper()}\n"
            f"Ziel: {entry_result.entry_price:.2f}\n"
            f"Zone: {entry_result.zone_lower:.2f} "
            f"bis {entry_result.zone_upper:.2f}\n"
            f"Aktueller Schlusskurs: {entry_result.current_price:.2f}\n"
            f"Preis in Zone: {inside}\n"
            f"Grund: {entry_result.reason}"
        )

    @staticmethod
    def _format_recommendation(
        decision: DecisionResult | None,
        risk_plan: RiskPlan | None = None,
        setup_state: SetupStateResult | None = None,
        validation_result: ValidationResult | None = None,
    ) -> str:
        if decision is None:
            return "➡ Keine Entscheidung"

        if setup_state is not None and setup_state.status == SetupState.INVALIDATED:
            return "➡ Setup invalidiert – neue Sequenz abwarten"

        if decision.trade_allowed:
            if risk_plan is None or risk_plan.status != RiskStatus.READY:
                direction = decision.direction.value.upper()
                return f"➡ {direction}-Setup bestätigt – Entry abwarten"

            if validation_result is None or not validation_result.is_valid:
                return (
                    "➡ Tradeplan nicht freigegeben – Validierung offen/fehlgeschlagen"
                )

            if decision.direction == TradeDirection.LONG:
                return "➡ LONG-Tradeplan validiert und TRADE_READY"

            if decision.direction == TradeDirection.SHORT:
                return "➡ SHORT-Tradeplan validiert und TRADE_READY"

        if decision.direction == TradeDirection.NONE:
            return "➡ Kein Trade"

        return "➡ Warten"

    @staticmethod
    def _format_reason(
        decision: DecisionResult | None,
        risk_plan: RiskPlan | None = None,
        setup_state: SetupStateResult | None = None,
        validation_result: ValidationResult | None = None,
    ) -> str:
        if decision is None:
            return "Atlas hat noch keine Entscheidung berechnet."

        if setup_state is not None and setup_state.status == SetupState.INVALIDATED:
            return (
                setup_state.reasons[0]
                if setup_state.reasons
                else ("Die Setup-Invalidation wurde verletzt.")
            )

        if decision.trade_allowed:
            if risk_plan is None or risk_plan.status != RiskStatus.READY:
                return (
                    "Das Richtungssetup ist bestätigt; der finale Entry-Trigger "
                    "und damit Risk READY fehlen noch."
                )
            if validation_result is None:
                return "Der vollständige Tradeplan wurde noch nicht validiert."
            if not validation_result.is_valid:
                return (
                    validation_result.failed_checks[0]
                    if validation_result.failed_checks
                    else "Die Tradeplan-Validierung ist nicht gültig."
                )
            return (
                f"Alle wichtigen Bedingungen für ein "
                f"{decision.grade.value}-Setup sind erfüllt."
            )

        if decision.missing_conditions:
            return ReportEngine._humanize_missing_condition(
                decision.missing_conditions[0]
            )

        if decision.direction == TradeDirection.NONE:
            return "Long und Short sind aktuell nicht eindeutig."

        return "Das Setup ist noch nicht stark genug."

    @staticmethod
    def _humanize_missing_condition(condition: str) -> str:
        translations = {
            "4H Bias ist nicht bullish.": "Der 4H Bias bestätigt Long noch nicht.",
            "4H Bias ist nicht bearish.": "Der 4H Bias bestätigt Short noch nicht.",
            "15m Trend ist nicht bullish.": "Der Trend bestätigt den bullishen BOS noch nicht.",
            "15m Trend ist nicht bearish.": "Der Trend bestätigt den bearishen BOS noch nicht.",
            "Kein passender Sell-Side Sweep.": "Für Long fehlt noch ein Sell-Side Liquidity Sweep.",
            "Kein passender Buy-Side Sweep.": "Für Short fehlt noch ein Buy-Side Liquidity Sweep.",
            "Kein bullish BOS bestätigt.": "Für Long fehlt noch ein bestätigter bullish BOS.",
            "Kein bearish BOS bestätigt.": "Für Short fehlt noch ein bestätigter bearish BOS.",
            "Keine eindeutige Handelsrichtung vorhanden.": "Long und Short sind aktuell gleich stark.",
        }

        return translations.get(
            condition,
            condition,
        )
