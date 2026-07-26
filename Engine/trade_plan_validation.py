from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Any

from engine.costs import TradingCostConfig, TradingCostEngine
from engine.data.health import DataHealthResult, DataHealthStatus
from engine.decision import DecisionResult, TradeDirection
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.volatility import ATREngine


class ValidationStatus(str, Enum):
    NOT_AVAILABLE = "not_available"
    VALID = "valid"
    INVALID = "invalid"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"


@dataclass(frozen=True)
class ValidationConfig:
    max_sweep_to_bos_bars_15m: int = 12
    max_bos_to_fvg_bars_15m: int = 12
    max_sequence_age_bars_15m: int = 32
    max_sequence_to_entry_bars_1m: int = 90
    max_entry_fvg_age_bars_1m: int = 30
    max_entry_age_bars_1m: int = 2
    atr_period: int = 14
    min_stop_atr_multiplier: float = 0.50
    fee_rate_per_side: float = 0.0005
    spread_rate: float = 0.0001
    slippage_rate_per_side: float = 0.0002
    minimum_net_rr: float = 2.0

    def __post_init__(self) -> None:
        integer_values = (
            self.max_sweep_to_bos_bars_15m,
            self.max_bos_to_fvg_bars_15m,
            self.max_sequence_age_bars_15m,
            self.max_sequence_to_entry_bars_1m,
            self.max_entry_fvg_age_bars_1m,
            self.max_entry_age_bars_1m,
            self.atr_period,
        )
        if any(value < 1 for value in integer_values):
            raise ValueError("Kerzenabstände und ATR-Periode müssen positiv sein.")
        if self.min_stop_atr_multiplier <= 0 or self.minimum_net_rr <= 0:
            raise ValueError("ATR-Mindestwert und Mindest-RR müssen positiv sein.")
        if any(
            value < 0
            for value in (
                self.fee_rate_per_side,
                self.spread_rate,
                self.slippage_rate_per_side,
            )
        ):
            raise ValueError("Handelskosten dürfen nicht negativ sein.")


@dataclass(frozen=True)
class SignalAge:
    as_of_timestamp: int | None
    sweep_timestamp: int | None
    bos_timestamp: int | None
    fvg_15m_timestamp: int | None
    entry_fvg_timestamp: int | None
    entry_timestamp: int | None
    sweep_age_bars_15m: int | None
    bos_age_bars_15m: int | None
    fvg_age_bars_15m: int | None
    entry_fvg_age_bars_1m: int | None
    entry_age_bars_1m: int | None
    sweep_to_bos_bars_15m: int | None
    bos_to_fvg_bars_15m: int | None
    sequence_to_entry_bars_1m: int | None


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    status: ValidationStatus
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]
    warnings: tuple[str, ...]
    sequence_id: str | None
    entry_model: EntryModel
    signal_age: SignalAge | None
    gross_rr: float | None
    net_rr: float | None
    execution_stop: float | None
    setup_invalidation: float | None
    execution_stop_source: str | None = None
    setup_invalidation_source: str | None = None
    stop_distance_points: float | None = None
    stop_distance_percent: float | None = None
    atr_1m: float | None = None
    atr_5m: float | None = None
    estimated_cost_points: float | None = None
    current_price: float | None = None
    pending_checks: tuple[str, ...] = ()


class TradePlanValidationEngine:
    """Prüft einen fertigen Plan, ohne Signale oder Orders zu erzeugen."""

    def __init__(self, config: ValidationConfig | None = None) -> None:
        self.config = config or ValidationConfig()
        self.atr_engine = ATREngine(period=self.config.atr_period)
        self.cost_engine = TradingCostEngine(
            TradingCostConfig(
                fee_rate_per_side=self.config.fee_rate_per_side,
                spread_rate=self.config.spread_rate,
                slippage_rate_per_side=self.config.slippage_rate_per_side,
            )
        )

    def validate(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        data_health: DataHealthResult | None = None,
    ) -> ValidationResult:
        passed: list[str] = []
        failed: list[str] = []
        warnings: list[str] = []
        pending: list[str] = []

        if data_health is None:
            warnings.append("Data Health wurde für diese Validierung nicht übergeben.")
        elif data_health.status == DataHealthStatus.ERROR or not data_health.is_usable:
            failed.append("Data Health: Marktdaten sind nicht vollständig verwendbar.")
        elif data_health.status == DataHealthStatus.WARNING:
            warnings.append("Data Health enthält Warnungen; Kerzen bleiben verwendbar.")
            passed.append("Data Health enthält keine sperrenden Fehler.")
        else:
            passed.append("Data Health vollständig bestanden.")

        sequence_id = (
            sequence_result.resolve_sequence_id(memory.symbol)
            if sequence_result is not None
            else None
        )
        entry_model = (
            entry_result.entry_model if entry_result is not None else EntryModel.NONE
        )
        closed_15m = self._closed_candles(memory, "15m")
        closed_5m = self._closed_candles(memory, "5m")
        closed_1m = self._closed_candles(memory, "1m")
        current_candle = closed_1m[-1] if closed_1m else None
        current_price = (
            float(current_candle.close) if current_candle is not None else None
        )

        signal_age = self._signal_age(
            sequence_result=sequence_result,
            entry_result=entry_result,
            closed_15m=closed_15m,
            closed_1m=closed_1m,
        )
        execution_stop = (
            float(risk_plan.stop_loss)
            if risk_plan is not None and risk_plan.stop_loss is not None
            else None
        )
        setup_invalidation = self._setup_invalidation(sequence_result)
        execution_stop_source = (
            risk_plan.stop_method.value if risk_plan is not None else None
        )
        setup_invalidation_source = (
            "sequence_sweep_low"
            if sequence_result is not None
            and sequence_result.direction == TradeDirection.LONG
            and setup_invalidation is not None
            else (
                "sequence_sweep_high"
                if sequence_result is not None
                and sequence_result.direction == TradeDirection.SHORT
                and setup_invalidation is not None
                else None
            )
        )

        failures_before_required = len(failed)
        pending_before_required = len(pending)
        direction = self._validate_required_results(
            decision=decision,
            sequence_result=sequence_result,
            entry_result=entry_result,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
            failed=failed,
            pending=pending,
        )
        required_complete = (
            direction is not None
            and len(failed) == failures_before_required
            and len(pending) == pending_before_required
        )
        if required_complete:
            passed.append("Alle Pflichtmodule liefern einen vollständigen Plan.")

        self._validate_closed_event_candles(
            sequence_result=sequence_result,
            entry_result=entry_result,
            closed_15m=closed_15m,
            closed_1m=closed_1m,
            passed=passed,
            failed=failed,
            pending=pending,
        )
        self._validate_entry_link(
            memory=memory,
            sequence_result=sequence_result,
            entry_result=entry_result,
            sequence_id=sequence_id,
            passed=passed,
            failed=failed,
            pending=pending,
        )
        self._validate_event_chain(
            sequence_result=sequence_result,
            entry_result=entry_result,
            risk_plan=risk_plan,
            take_profit_result=take_profit_result,
            sequence_id=sequence_id,
            passed=passed,
            failed=failed,
            warnings=warnings,
        )
        expired = self._validate_freshness(
            signal_age=signal_age,
            passed=passed,
            failed=failed,
            pending=pending,
            warnings=warnings,
        )

        entry_price = (
            float(risk_plan.entry)
            if risk_plan is not None and risk_plan.entry is not None
            else None
        )
        target = (
            float(take_profit_result.take_profit)
            if take_profit_result is not None
            and take_profit_result.take_profit is not None
            else None
        )
        self._validate_current_price(
            direction=direction,
            current_price=current_price,
            entry_result=entry_result,
            entry_timestamp=(
                entry_result.entry_timestamp if entry_result is not None else None
            ),
            execution_stop=execution_stop,
            target=target,
            closed_1m=closed_1m,
            passed=passed,
            failed=failed,
            pending=pending,
        )
        self._validate_plan_geometry(
            direction=direction,
            entry=entry_price,
            execution_stop=execution_stop,
            setup_invalidation=setup_invalidation,
            target=target,
            passed=passed,
            failed=failed,
        )

        stop_distance_points, stop_distance_percent = self._stop_distance(
            entry=entry_price,
            stop=execution_stop,
        )
        atr_1m = self.atr_engine.calculate(
            closed_1m,
            timeframe="1m",
        ).value
        atr_5m = self.atr_engine.calculate(
            closed_5m,
            timeframe="5m",
        ).value
        self._validate_stop_quality(
            stop_distance=stop_distance_points,
            atr_1m=atr_1m,
            atr_5m=atr_5m,
            passed=passed,
            failed=failed,
        )

        gross_rr, net_rr, estimated_cost_points = self._rr_after_costs(
            entry=entry_price,
            stop=execution_stop,
            target=target,
        )
        self._validate_rr(
            gross_rr=gross_rr,
            net_rr=net_rr,
            passed=passed,
            failed=failed,
            warnings=warnings,
            pending=pending,
            final_plan_ready=required_complete,
        )

        invalidated = self._validate_setup_invalidation(
            direction=direction,
            setup_invalidation=setup_invalidation,
            sequence_timestamp=(
                sequence_result.fvg_timestamp if sequence_result is not None else None
            ),
            closed_1m=closed_1m,
            passed=passed,
            failed=failed,
        )

        if invalidated:
            status = ValidationStatus.INVALIDATED
        elif not required_complete:
            status = ValidationStatus.NOT_AVAILABLE
        elif expired:
            status = ValidationStatus.EXPIRED
        elif failed:
            status = ValidationStatus.INVALID
        else:
            status = ValidationStatus.VALID

        return ValidationResult(
            is_valid=status == ValidationStatus.VALID,
            status=status,
            passed_checks=tuple(dict.fromkeys(passed)),
            failed_checks=tuple(dict.fromkeys(failed)),
            warnings=tuple(dict.fromkeys(warnings)),
            sequence_id=sequence_id,
            entry_model=entry_model,
            signal_age=signal_age,
            gross_rr=gross_rr,
            net_rr=net_rr,
            execution_stop=execution_stop,
            setup_invalidation=setup_invalidation,
            execution_stop_source=execution_stop_source,
            setup_invalidation_source=setup_invalidation_source,
            stop_distance_points=stop_distance_points,
            stop_distance_percent=stop_distance_percent,
            atr_1m=atr_1m,
            atr_5m=atr_5m,
            estimated_cost_points=estimated_cost_points,
            current_price=current_price,
            pending_checks=self._consolidate_pending_checks(pending),
        )

    @staticmethod
    def not_available(
        reason: str = "Tradeplan noch nicht validiert.",
    ) -> ValidationResult:
        return ValidationResult(
            is_valid=False,
            status=ValidationStatus.NOT_AVAILABLE,
            passed_checks=(),
            failed_checks=(),
            warnings=(),
            sequence_id=None,
            entry_model=EntryModel.NONE,
            signal_age=None,
            gross_rr=None,
            net_rr=None,
            execution_stop=None,
            setup_invalidation=None,
            pending_checks=(reason,),
        )

    @staticmethod
    def _consolidate_pending_checks(items: list[str]) -> tuple[str, ...]:
        """Verdichtet abhängige Folgeprüfungen für eine klare Ausgabe."""

        dependent_prefixes = (
            "Pflichtbedingung: Risk-Plan",
            "Pflichtbedingung: vollständigen Target-Plan",
            "1m-Kerzenprüfung",
            "Entry-Verknüpfung",
            "Entry-Frische",
            "Preisprüfung",
            "Kostenprüfung",
        )
        direct = [item for item in items if not item.startswith(dependent_prefixes)]
        if any(item.startswith(dependent_prefixes) for item in items):
            direct.append(
                "Nach dem bestätigten 1m-Entry folgen automatisch Risk-/Target-"
                "Freigabe sowie Kerzen-, Verknüpfungs-, Frische-, Preis- und "
                "Netto-RR-Prüfung."
            )
        return tuple(dict.fromkeys(direct))

    @staticmethod
    def _validate_required_results(
        *,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        failed: list[str],
        pending: list[str],
    ) -> TradeDirection | None:
        if decision is None or decision.direction == TradeDirection.NONE:
            pending.append("Pflichtbedingung: eindeutige Handelsrichtung abwarten.")
            return None
        direction = decision.direction
        if not decision.trade_allowed:
            if decision.missing_conditions:
                pending.extend(
                    f"Decision-Bedingung: {condition}"
                    for condition in decision.missing_conditions
                )
            else:
                pending.append(
                    "Pflichtbedingung: offene Decision-Bedingungen bestätigen."
                )
        if sequence_result is None or not sequence_result.sequence_valid:
            if (
                sequence_result is not None
                and getattr(sequence_result.status, "value", None) == "invalid"
            ):
                failed.append("Pflichtprüfung: aktive Setup-Sequenz ist ungültig.")
            else:
                pending.append(
                    "Pflichtbedingung: gültige aktive Setup-Sequenz abwarten."
                )
        if (
            entry_result is None
            or entry_result.status != EntryStatus.READY
            or not entry_result.entry_ready
        ):
            if entry_result is not None and entry_result.status in {
                EntryStatus.INVALID,
                EntryStatus.MISSED,
                EntryStatus.EXPIRED,
            }:
                failed.append("Pflichtprüfung: 1m-Entry ist nicht mehr gültig.")
            else:
                pending.append("Pflichtbedingung: bestätigten 1m-Entry abwarten.")
        if risk_plan is None or risk_plan.status != RiskStatus.READY:
            if risk_plan is not None and risk_plan.status == RiskStatus.INVALID:
                failed.append("Pflichtprüfung: Risk-Plan ist ungültig.")
            else:
                pending.append("Pflichtbedingung: Risk-Plan READY abwarten.")
        if (
            take_profit_result is None
            or take_profit_result.status != TakeProfitStatus.VALID
            or not take_profit_result.target_ready
        ):
            if (
                take_profit_result is not None
                and take_profit_result.status == TakeProfitStatus.INVALID
            ):
                failed.append("Pflichtprüfung: Target-Plan ist ungültig.")
            else:
                pending.append("Pflichtbedingung: vollständigen Target-Plan abwarten.")
        module_directions = [
            item.direction
            for item in (
                sequence_result,
                entry_result,
                risk_plan,
                take_profit_result,
            )
            if item is not None
        ]
        if any(item != direction for item in module_directions):
            failed.append("Pflichtprüfung: Modulrichtungen widersprechen sich.")
        return direction

    @staticmethod
    def _validate_closed_event_candles(
        *,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        closed_15m: tuple[Any, ...],
        closed_1m: tuple[Any, ...],
        passed: list[str],
        failed: list[str],
        pending: list[str],
    ) -> None:
        timestamps_15m = {
            SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            for candle in closed_15m
        }
        timestamps_1m = {
            SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            for candle in closed_1m
        }
        sequence_timestamps = (
            (
                sequence_result.sweep_timestamp,
                sequence_result.bos_timestamp,
                sequence_result.fvg_timestamp,
            )
            if sequence_result is not None
            else ()
        )
        if sequence_timestamps and all(
            timestamp is not None
            and TradePlanValidationEngine._stored_timestamp(timestamp) in timestamps_15m
            for timestamp in sequence_timestamps
        ):
            passed.append("Sweep, BOS und 15m-FVG stammen aus abgeschlossenen Kerzen.")
        elif sequence_result is not None and sequence_result.sequence_valid:
            failed.append(
                "Kerzenprüfung: Sweep, BOS oder 15m-FVG ist keiner "
                "abgeschlossenen 15m-Kerze zugeordnet."
            )
        else:
            pending.append(
                "15m-Kerzenprüfung wartet auf eine vollständige Setup-Sequenz."
            )
        entry_timestamps = (
            entry_result.entry_fvg_timestamp if entry_result is not None else None,
            entry_result.entry_timestamp if entry_result is not None else None,
        )
        if all(
            timestamp is not None
            and TradePlanValidationEngine._stored_timestamp(timestamp) in timestamps_1m
            for timestamp in entry_timestamps
        ):
            passed.append(
                "1m-Entry-FVG und Entry-Trigger stammen aus abgeschlossenen Kerzen."
            )
        elif entry_result is not None and entry_result.entry_ready:
            failed.append(
                "Kerzenprüfung: 1m-FVG oder Entry-Trigger ist keiner "
                "abgeschlossenen 1m-Kerze zugeordnet."
            )
        else:
            pending.append("1m-Kerzenprüfung wartet auf Entry-FVG und Entry-Trigger.")

    def _validate_entry_link(
        self,
        *,
        memory: MarketMemory,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        sequence_id: str | None,
        passed: list[str],
        failed: list[str],
        pending: list[str],
    ) -> None:
        if sequence_id is None:
            pending.append("Entry-Verknüpfung wartet auf eine aktive Sequence-ID.")
            return
        if entry_result is None:
            pending.append(
                "Entry-Verknüpfung wird nach Erkennung eines 1m-Entries geprüft."
            )
            return
        if (
            entry_result.parent_sequence_id is None
            and entry_result.entry_model == EntryModel.NONE
            and entry_result.entry_fvg_timestamp is None
            and not entry_result.entry_ready
        ):
            pending.append(
                "Entry-Verknüpfung wird nach Erkennung eines 1m-Entry-FVGs geprüft."
            )
            return
        if entry_result.parent_sequence_id != sequence_id:
            failed.append(
                "Entry-Verknüpfung: Das 1m-FVG gehört nicht zur aktiven Sequence-ID."
            )
            return
        if entry_result.entry_model == EntryModel.NONE:
            failed.append("Entry-Verknüpfung: Entry-Modell ist nicht klassifiziert.")
            return
        if entry_result.entry_fvg_timestamp is None or sequence_result is None:
            failed.append("Entry-Verknüpfung: Zeitstempel des Entry-FVG fehlt.")
            return

        entry_fvg = self._find_entry_fvg(memory, entry_result)
        if entry_fvg is None:
            failed.append(
                "Entry-Verknüpfung: Referenziertes 1m-FVG existiert nicht im MarketMemory."
            )
            return
        sequence_timestamp = sequence_result.confirmation_timestamp
        if sequence_timestamp is None or self._stored_timestamp(
            entry_result.entry_fvg_timestamp
        ) <= self._stored_timestamp(sequence_timestamp):
            failed.append(
                "Entry-Verknüpfung: Entry-FVG liegt nicht nach dem 15m-Setup-FVG."
            )
            return

        if entry_result.entry_model == EntryModel.MITIGATION:
            if sequence_result.fvg is None or not self._zones_overlap(
                entry_fvg,
                sequence_result.fvg,
            ):
                failed.append(
                    "Entry-Verknüpfung: Mitigation Entry überlappt die "
                    "15m-Setup-Zone nicht."
                )
                return
        elif entry_result.entry_model == EntryModel.CONTINUATION:
            expected_bos = (
                "bullish"
                if sequence_result.direction == TradeDirection.LONG
                else "bearish"
            )
            entry_timestamp = self._stored_timestamp(entry_result.entry_fvg_timestamp)
            sequence_timestamp = self._stored_timestamp(sequence_timestamp)
            matching_bos = any(
                getattr(getattr(bos, "bos_type", None), "value", None) == expected_bos
                and sequence_timestamp
                < SetupSequenceEngine.normalize_timestamp(bos.timestamp)
                < entry_timestamp
                for bos in memory.get_timeframe("1m").structure_breaks
            )
            if not matching_bos:
                failed.append(
                    "Entry-Verknüpfung: Continuation Entry besitzt keinen "
                    "passenden vorherigen 1m-BOS."
                )
                return
        passed.append(
            f"1m-{entry_result.entry_model.value.title()} Entry ist eindeutig "
            "mit der aktiven Sequence-ID verknüpft."
        )

    def _validate_freshness(
        self,
        *,
        signal_age: SignalAge | None,
        passed: list[str],
        failed: list[str],
        pending: list[str],
        warnings: list[str],
    ) -> bool:
        if signal_age is None:
            pending.append("Frischeprüfung wartet auf eine aktive Setup-Sequenz.")
            return False
        sequence_limits = (
            (
                "Sweep → BOS",
                signal_age.sweep_to_bos_bars_15m,
                self.config.max_sweep_to_bos_bars_15m,
            ),
            (
                "BOS → 15m-FVG",
                signal_age.bos_to_fvg_bars_15m,
                self.config.max_bos_to_fvg_bars_15m,
            ),
            (
                "Alter des 15m-Setups",
                signal_age.fvg_age_bars_15m,
                self.config.max_sequence_age_bars_15m,
            ),
        )
        expired = False
        for label, age, maximum in sequence_limits:
            if age is None:
                pending.append(f"Frische: {label} ist noch nicht bestimmbar.")
            elif age > maximum:
                failed.append(
                    f"Frische: {label} ist mit {age} Kerzen älter als "
                    f"erlaubt ({maximum})."
                )
                expired = True
            else:
                passed.append(f"Frische: {label} liegt bei {age}/{maximum} Kerzen.")
                if label == "Alter des 15m-Setups" and age * 4 >= maximum * 3:
                    remaining_bars = maximum - age
                    remaining_minutes = remaining_bars * 15
                    hours, minutes = divmod(remaining_minutes, 60)
                    remaining_time = (
                        f"ca. {hours} h {minutes:02d} min"
                        if hours
                        else f"ca. {minutes} min"
                    )
                    warnings.append(
                        "Frische: Das 15m-Setup nähert sich dem Ablauf "
                        f"({age}/{maximum}); es bleiben {remaining_bars} "
                        f"15m-Kerzen ({remaining_time})."
                    )

        entry_limits = (
            (
                "15m-Sequenz → 1m-Entry-FVG",
                signal_age.sequence_to_entry_bars_1m,
                self.config.max_sequence_to_entry_bars_1m,
            ),
            (
                "Alter des 1m-Entry-FVG",
                signal_age.entry_fvg_age_bars_1m,
                self.config.max_entry_fvg_age_bars_1m,
            ),
            (
                "Alter des 1m-Entry-Signals",
                signal_age.entry_age_bars_1m,
                self.config.max_entry_age_bars_1m,
            ),
        )
        missing_entry_age = False
        for label, age, maximum in entry_limits:
            if age is None:
                missing_entry_age = True
            elif age > maximum:
                failed.append(
                    f"Frische: {label} ist mit {age} Kerzen älter als "
                    f"erlaubt ({maximum})."
                )
                expired = True
            else:
                passed.append(f"Frische: {label} liegt bei {age}/{maximum} Kerzen.")
        if missing_entry_age:
            pending.append(
                "Entry-Frische wird nach einem bestätigten 1m-Entry geprüft."
            )
        return expired

    @staticmethod
    def _validate_event_chain(
        *,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        sequence_id: str | None,
        passed: list[str],
        failed: list[str],
        warnings: list[str],
    ) -> None:
        if sequence_result is None or sequence_id is None:
            failed.append("Event-Kette: aktive Sequence-ID fehlt.")
            return
        if sequence_result.events:
            if not sequence_result.event_sequence_consistent:
                failed.append(
                    "Event-Kette: Sweep, BOS und Setup-FVG besitzen nicht "
                    "dieselbe Sequence-ID."
                )
            elif [event.timestamp for event in sequence_result.events] != sorted(
                event.timestamp for event in sequence_result.events
            ) or len({event.timestamp for event in sequence_result.events}) != 3:
                failed.append(
                    "Event-Kette: Sweep, BOS und Setup-FVG sind nicht streng "
                    "chronologisch verknüpft."
                )
            else:
                passed.append(
                    "Domain-Events für Sweep, BOS und Setup-FVG sind kausal "
                    "mit derselben Sequence-ID verknüpft."
                )
        else:
            warnings.append(
                "Event-Kette: Legacy-Sequenz besitzt noch keine Domain-Event-Adapter."
            )

        linked_events = (
            entry_result.entry_fvg_event if entry_result is not None else None,
            entry_result.entry_trigger_event if entry_result is not None else None,
        )
        present_events = tuple(event for event in linked_events if event is not None)
        if present_events:
            if any(event.sequence_id != sequence_id for event in present_events):
                failed.append(
                    "Event-Kette: Entry-FVG oder Entry-Trigger gehört zu einer "
                    "anderen Sequence-ID."
                )
            elif len(present_events) == 2 and not (
                present_events[0].timestamp <= present_events[1].timestamp
                and present_events[1].parent_event_id == present_events[0].event_id
            ):
                failed.append("Event-Kette: Entry-Trigger ist nicht kausal verknüpft.")
            else:
                passed.append("Entry-Domain-Events gehören zur aktiven Sequence-ID.")

        plan_ids = (
            risk_plan.sequence_id if risk_plan is not None else None,
            take_profit_result.sequence_id if take_profit_result is not None else None,
        )
        populated_ids = tuple(item for item in plan_ids if item is not None)
        if populated_ids and any(item != sequence_id for item in populated_ids):
            failed.append(
                "Event-Kette: RiskPlan oder TargetPlan referenziert eine andere "
                "Sequence-ID."
            )
        elif populated_ids:
            passed.append(
                "RiskPlan und TargetPlan referenzieren die aktive Sequence-ID."
            )

    @staticmethod
    def _validate_current_price(
        *,
        direction: TradeDirection | None,
        current_price: float | None,
        entry_result: EntryResult | None,
        entry_timestamp: int | None,
        execution_stop: float | None,
        target: float | None,
        closed_1m: tuple[Any, ...],
        passed: list[str],
        failed: list[str],
        pending: list[str],
    ) -> None:
        if entry_result is None or (
            entry_result.zone_lower is None or entry_result.zone_upper is None
        ):
            result_bucket = (
                failed
                if entry_result is not None and entry_result.entry_ready
                else pending
            )
            result_bucket.append(
                "Preisprüfung wartet auf eine bestätigte 1m-Entry-Zone."
            )
            return
        if current_price is None:
            failed.append("Preisprüfung: aktueller Preis ist nicht verfügbar.")
            return
        if (
            float(entry_result.zone_lower)
            <= current_price
            <= float(entry_result.zone_upper)
        ):
            passed.append("Aktueller Preis liegt weiterhin in der Entry-Zone.")
        else:
            failed.append(
                "Preisprüfung: aktueller Preis liegt nicht mehr in der Entry-Zone."
            )

        if direction is None or entry_timestamp is None:
            result_bucket = failed if entry_result.entry_ready else pending
            result_bucket.append(
                "Preisprüfung wartet auf Richtung und Entry-Zeitstempel."
            )
            return
        trigger_timestamp = TradePlanValidationEngine._stored_timestamp(entry_timestamp)
        relevant = tuple(
            candle
            for candle in closed_1m
            if SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            >= trigger_timestamp
        )
        if execution_stop is None:
            failed.append("Preisprüfung: Execution-Stop fehlt.")
        else:
            stop_touched = any(
                (
                    float(candle.low) <= execution_stop
                    if direction == TradeDirection.LONG
                    else float(candle.high) >= execution_stop
                )
                for candle in relevant
            )
            if stop_touched:
                failed.append("Preisprüfung: Execution-Stop wurde bereits berührt.")
            else:
                passed.append("Execution-Stop wurde seit dem Entry nicht berührt.")
        if target is None:
            failed.append("Preisprüfung: Ziel fehlt.")
        else:
            target_touched = any(
                (
                    float(candle.high) >= target
                    if direction == TradeDirection.LONG
                    else float(candle.low) <= target
                )
                for candle in relevant
            )
            if target_touched:
                failed.append("Preisprüfung: Das Ziel wurde bereits erreicht.")
            else:
                passed.append("Ziel wurde seit dem Entry noch nicht erreicht.")

    def _validate_stop_quality(
        self,
        *,
        stop_distance: float | None,
        atr_1m: float | None,
        atr_5m: float | None,
        passed: list[str],
        failed: list[str],
    ) -> None:
        if stop_distance is None or stop_distance <= 0:
            failed.append("Stop-Qualität: Stop-Abstand ist nicht gültig.")
            return
        if atr_1m is None or atr_5m is None:
            failed.append("Stop-Qualität: 1m- oder 5m-ATR ist nicht verfügbar.")
            return
        minimum_distance = max(atr_1m, atr_5m) * self.config.min_stop_atr_multiplier
        if stop_distance < minimum_distance:
            failed.append(
                f"Stop-Qualität: {stop_distance:.2f} Punkte liegen unter "
                f"{self.config.min_stop_atr_multiplier:.2f} ATR "
                f"({minimum_distance:.2f} Punkte)."
            )
        else:
            passed.append(
                f"Stop-Abstand {stop_distance:.2f} erfüllt den ATR-Mindestwert "
                f"von {minimum_distance:.2f} Punkten."
            )

    @staticmethod
    def _validate_plan_geometry(
        *,
        direction: TradeDirection | None,
        entry: float | None,
        execution_stop: float | None,
        setup_invalidation: float | None,
        target: float | None,
        passed: list[str],
        failed: list[str],
    ) -> None:
        if (
            direction is None
            or entry is None
            or execution_stop is None
            or setup_invalidation is None
            or target is None
        ):
            failed.append("Strukturprüfung: Plan-Geometrie ist unvollständig.")
            return
        if direction == TradeDirection.LONG:
            geometry_valid = setup_invalidation <= execution_stop < entry < target
        else:
            geometry_valid = target < entry < execution_stop <= setup_invalidation
        if geometry_valid:
            passed.append(
                "Entry, Execution-Stop, Setup-Invalidation und Ziel sind "
                "strukturell korrekt angeordnet."
            )
        else:
            failed.append(
                "Strukturprüfung: Entry, Stops, Invalidation und Ziel sind "
                "nicht richtungskonsistent angeordnet."
            )

    def _validate_rr(
        self,
        *,
        gross_rr: float | None,
        net_rr: float | None,
        passed: list[str],
        failed: list[str],
        warnings: list[str],
        pending: list[str],
        final_plan_ready: bool,
    ) -> None:
        if gross_rr is None or net_rr is None:
            target = failed if final_plan_ready else pending
            target.append(
                "Kostenprüfung wartet auf vollständig berechenbares Brutto- und Netto-RR."
            )
            return
        warnings.append(
            "Netto-RR ist eine Schätzung aus konfigurierten Gebühren, Spread "
            "und Slippage."
        )
        if not final_plan_ready:
            if net_rr < self.config.minimum_net_rr:
                warnings.append(
                    f"Vorschau-Netto-RR {net_rr:.2f}R liegt aktuell unter dem "
                    f"Mindestwert {self.config.minimum_net_rr:.2f}R; die finale "
                    "Bewertung erfolgt erst nach dem Entry."
                )
            pending.append(
                f"Kostenprüfung: Netto-RR wird nach bestätigtem Entry final geprüft "
                f"(Vorschau {net_rr:.2f}R, Mindestwert "
                f"{self.config.minimum_net_rr:.2f}R)."
            )
            return
        passed.append(f"Brutto-RR beträgt {gross_rr:.2f}R.")
        if net_rr < self.config.minimum_net_rr:
            failed.append(
                f"Kostenprüfung: Netto-RR {net_rr:.2f}R liegt unter dem "
                f"Mindestwert {self.config.minimum_net_rr:.2f}R."
            )
        else:
            passed.append(
                f"Netto-RR {net_rr:.2f}R erfüllt den Mindestwert "
                f"{self.config.minimum_net_rr:.2f}R."
            )

    @staticmethod
    def _validate_setup_invalidation(
        *,
        direction: TradeDirection | None,
        setup_invalidation: float | None,
        sequence_timestamp: int | None,
        closed_1m: tuple[Any, ...],
        passed: list[str],
        failed: list[str],
    ) -> bool:
        if (
            direction is None
            or setup_invalidation is None
            or sequence_timestamp is None
        ):
            failed.append("Invalidation: Setup-Invalidationslevel ist nicht verfügbar.")
            return False
        start = TradePlanValidationEngine._stored_timestamp(sequence_timestamp)
        candles = (
            candle
            for candle in closed_1m
            if SetupSequenceEngine.normalize_timestamp(candle.timestamp) > start
        )
        violated = any(
            (
                float(candle.low) <= setup_invalidation
                if direction == TradeDirection.LONG
                else float(candle.high) >= setup_invalidation
            )
            for candle in candles
        )
        if violated:
            failed.append(
                "Invalidation: Setup-Invalidationslevel wurde verletzt; "
                "die Setup-Idee ist vollständig ungültig."
            )
            return True
        passed.append("Setup-Invalidationslevel wurde nicht verletzt.")
        return False

    @classmethod
    def _signal_age(
        cls,
        *,
        sequence_result: SetupSequenceResult | None,
        entry_result: EntryResult | None,
        closed_15m: tuple[Any, ...],
        closed_1m: tuple[Any, ...],
    ) -> SignalAge | None:
        if sequence_result is None:
            return None
        as_of_timestamp = (
            SetupSequenceEngine.normalize_timestamp(closed_1m[-1].timestamp)
            if closed_1m
            else (
                SetupSequenceEngine.normalize_timestamp(closed_15m[-1].timestamp)
                if closed_15m
                else None
            )
        )
        sweep = sequence_result.sweep_timestamp
        bos = sequence_result.bos_timestamp
        fvg = sequence_result.fvg_timestamp
        entry_fvg = (
            entry_result.entry_fvg_timestamp if entry_result is not None else None
        )
        entry = entry_result.entry_timestamp if entry_result is not None else None
        as_of_15m = (
            SetupSequenceEngine.normalize_timestamp(closed_15m[-1].timestamp)
            if closed_15m
            else None
        )
        as_of_1m = (
            SetupSequenceEngine.normalize_timestamp(closed_1m[-1].timestamp)
            if closed_1m
            else None
        )
        return SignalAge(
            as_of_timestamp=as_of_timestamp,
            sweep_timestamp=cls._normalize_optional(sweep),
            bos_timestamp=cls._normalize_optional(bos),
            fvg_15m_timestamp=cls._normalize_optional(fvg),
            entry_fvg_timestamp=cls._normalize_optional(entry_fvg),
            entry_timestamp=cls._normalize_optional(entry),
            sweep_age_bars_15m=cls._bar_distance(sweep, as_of_15m, closed_15m, 15),
            bos_age_bars_15m=cls._bar_distance(bos, as_of_15m, closed_15m, 15),
            fvg_age_bars_15m=cls._bar_distance(fvg, as_of_15m, closed_15m, 15),
            entry_fvg_age_bars_1m=cls._bar_distance(entry_fvg, as_of_1m, closed_1m, 1),
            entry_age_bars_1m=cls._bar_distance(entry, as_of_1m, closed_1m, 1),
            sweep_to_bos_bars_15m=cls._bar_distance(sweep, bos, closed_15m, 15),
            bos_to_fvg_bars_15m=cls._bar_distance(bos, fvg, closed_15m, 15),
            sequence_to_entry_bars_1m=cls._bar_distance(fvg, entry_fvg, closed_1m, 1),
        )

    @staticmethod
    def _bar_distance(
        start: Any | None,
        end: Any | None,
        candles: tuple[Any, ...],
        timeframe_minutes: int,
    ) -> int | None:
        if start is None or end is None:
            return None
        start_timestamp = TradePlanValidationEngine._stored_timestamp(start)
        end_timestamp = TradePlanValidationEngine._stored_timestamp(end)
        if end_timestamp < start_timestamp:
            return None
        timestamps = [
            SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            for candle in candles
        ]
        if start_timestamp in timestamps and end_timestamp in timestamps:
            return timestamps.index(end_timestamp) - timestamps.index(start_timestamp)
        duration = timeframe_minutes * 60_000
        return int((end_timestamp - start_timestamp + duration - 1) // duration)

    @staticmethod
    def _normalize_optional(value: Any | None) -> int | None:
        if value is None:
            return None
        return TradePlanValidationEngine._stored_timestamp(value)

    @staticmethod
    def _closed_candles(memory: MarketMemory, timeframe: str) -> tuple[Any, ...]:
        return tuple(
            sorted(
                (
                    candle
                    for candle in memory.get_timeframe(timeframe).candles
                    if getattr(candle, "is_closed", True)
                ),
                key=lambda candle: SetupSequenceEngine.normalize_timestamp(
                    candle.timestamp
                ),
            )
        )

    @staticmethod
    def _find_entry_fvg(memory: MarketMemory, entry_result: EntryResult):
        if entry_result.entry_fvg_timestamp is None:
            return None
        target_timestamp = TradePlanValidationEngine._stored_timestamp(
            entry_result.entry_fvg_timestamp
        )
        for fvg in memory.get_timeframe("1m").fair_value_gaps:
            if (
                SetupSequenceEngine.normalize_timestamp(fvg.confirmation_timestamp)
                == target_timestamp
                and entry_result.zone_lower is not None
                and entry_result.zone_upper is not None
                and abs(float(fvg.lower_bound) - float(entry_result.zone_lower)) < 1e-9
                and abs(float(fvg.upper_bound) - float(entry_result.zone_upper)) < 1e-9
            ):
                return fvg
        return None

    @staticmethod
    def _zones_overlap(first, second) -> bool:
        return max(float(first.lower_bound), float(second.lower_bound)) <= min(
            float(first.upper_bound),
            float(second.upper_bound),
        )

    @staticmethod
    def _stored_timestamp(value: Any) -> int:
        if isinstance(value, (int, float)):
            return int(value)
        return SetupSequenceEngine.normalize_timestamp(value)

    @staticmethod
    def _setup_invalidation(
        sequence_result: SetupSequenceResult | None,
    ) -> float | None:
        if sequence_result is None or sequence_result.sweep is None:
            return None
        attribute = (
            "candle_low"
            if sequence_result.direction == TradeDirection.LONG
            else "candle_high"
        )
        value = getattr(sequence_result.sweep, attribute, None)
        if value is None:
            return None
        numeric = float(value)
        return numeric if isfinite(numeric) else None

    @staticmethod
    def _stop_distance(
        *,
        entry: float | None,
        stop: float | None,
    ) -> tuple[float | None, float | None]:
        if entry is None or stop is None or entry == 0:
            return None, None
        distance = abs(entry - stop)
        return distance, distance / abs(entry) * 100

    def _rr_after_costs(
        self,
        *,
        entry: float | None,
        stop: float | None,
        target: float | None,
    ) -> tuple[float | None, float | None, float | None]:
        if entry is None or stop is None or target is None:
            return None, None, None
        estimate = self.cost_engine.estimate(
            entry=entry,
            stop=stop,
            target=target,
        )
        if estimate is None:
            return None, None, None
        return (
            estimate.gross_rr,
            estimate.net_rr,
            estimate.estimated_total_cost_points,
        )
