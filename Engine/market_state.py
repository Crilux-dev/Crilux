from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Mapping

from engine.decision import TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.risk import RiskPlan, RiskStatus
from engine.scoring import AtlasScorecard
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupStateResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.tjr_models import TjrResult, TjrStatus
from engine.trade_plan_validation import ValidationResult, ValidationStatus

if TYPE_CHECKING:
    from engine.data.health import DataHealthResult


APPLICATION_VERSION = "0.2.0"
RUNTIME_STATE_SCHEMA_VERSION = 1
TJR_STRATEGY_VERSION = "1.0"


def _as_int(value: object) -> int:
    if not isinstance(value, (str, bytes, bytearray, int, float)):
        raise TypeError("Ganzzahliger Persistenzwert erwartet.")
    return int(value)


class SnapshotSource(str, Enum):
    RESTORED = "RESTORED"
    LIVE_SCAN = "LIVE_SCAN"
    POSITION_UPDATE = "POSITION_UPDATE"


class TransitionReasonCode(str, Enum):
    INVALIDATION_LEVEL_BROKEN = "INVALIDATION_LEVEL_BROKEN"
    SETUP_EXPIRED = "SETUP_EXPIRED"
    OPPOSITE_SWEEP_DETECTED = "OPPOSITE_SWEEP_DETECTED"
    STRUCTURE_FLIPPED = "STRUCTURE_FLIPPED"
    TARGET_REACHED_BEFORE_ENTRY = "TARGET_REACHED_BEFORE_ENTRY"
    ENTRY_ZONE_MISSED = "ENTRY_ZONE_MISSED"
    RESTORED_STATE_REPLACED = "RESTORED_STATE_REPLACED"
    MANUAL_RESET = "MANUAL_RESET"
    DATA_RESET = "DATA_RESET"
    NEW_SEQUENCE_STARTED = "NEW_SEQUENCE_STARTED"
    STATE_ADVANCED = "STATE_ADVANCED"


@dataclass(frozen=True, slots=True)
class ReadinessBreakdown:
    bias: bool = False
    liquidity_sweep: bool = False
    mss: bool = False
    fvg: bool = False
    retrace: bool = False
    risk_valid: bool = False
    target_valid: bool = False

    def as_dict(self) -> dict[str, bool]:
        return {
            "bias": self.bias,
            "liquidity_sweep": self.liquidity_sweep,
            "mss": self.mss,
            "fvg": self.fvg,
            "retrace": self.retrace,
            "risk_valid": self.risk_valid,
            "target_valid": self.target_valid,
        }


@dataclass(frozen=True, slots=True)
class ReadinessResult:
    points: int
    breakdown: ReadinessBreakdown


class ReadinessCalculator:
    """Single source of truth for runtime readiness display values."""

    _WEIGHTS: Mapping[str, int] = {
        "bias": 5,
        "liquidity_sweep": 20,
        "mss": 20,
        "fvg": 20,
        "retrace": 13,
        "risk_valid": 11,
        "target_valid": 11,
    }
    _TERMINAL_TJR = frozenset(
        {
            TjrStatus.INVALIDATED,
            TjrStatus.EXPIRED,
            TjrStatus.MISSED,
            TjrStatus.STOPPED,
            TjrStatus.CLOSED_TP2,
            TjrStatus.BREAK_EVEN_EXIT,
            TjrStatus.ERROR,
            TjrStatus.DATA_UNHEALTHY,
            TjrStatus.STARTUP_BLOCKED,
            TjrStatus.SETUP_INVALIDATED,
            TjrStatus.SETUP_EXPIRED,
            TjrStatus.STOPPED_OUT,
            TjrStatus.TP2_FILLED,
            TjrStatus.POSITION_CLOSED,
        }
    )

    def for_tjr(self, result: TjrResult) -> ReadinessResult:
        sequence = result.sequence
        if result.status in self._TERMINAL_TJR:
            return ReadinessResult(0, ReadinessBreakdown())
        breakdown = ReadinessBreakdown(
            bias=(
                result.direction != TradeDirection.NONE or result.session.is_tradable
            ),
            liquidity_sweep=sequence is not None,
            mss=sequence is not None and sequence.mss is not None,
            fvg=sequence is not None and sequence.poi is not None,
            retrace=sequence is not None and sequence.reaction is not None,
            risk_valid=(
                sequence is not None
                and sequence.trade_plan is not None
                and sequence.trade_plan.is_valid
            ),
            target_valid=(
                sequence is not None
                and sequence.trade_plan is not None
                and sequence.trade_plan.is_valid
                and sequence.trade_plan.tp1 != sequence.trade_plan.tp2
            ),
        )
        return ReadinessResult(self._points(breakdown), breakdown)

    def for_legacy(
        self,
        *,
        sequence: SetupSequenceResult | None,
        state: SetupStateResult | None,
        entry: EntryResult | None,
        risk: RiskPlan | None,
        target: TakeProfitResult | None,
        validation: ValidationResult | None,
    ) -> ReadinessResult:
        valid_sequence = bool(sequence is not None and sequence.sequence_valid)
        events = sequence.events if sequence is not None else ()
        event_names = {event.event_type.value for event in events}
        breakdown = ReadinessBreakdown(
            bias=state is not None and state.direction != TradeDirection.NONE,
            liquidity_sweep=valid_sequence and "liquidity_sweep" in event_names,
            mss=valid_sequence and bool({"bos", "mss"} & event_names),
            fvg=valid_sequence and "fvg" in event_names,
            retrace=(
                entry is not None
                and entry.status == EntryStatus.READY
                and entry.entry_ready
            ),
            risk_valid=risk is not None and risk.status == RiskStatus.READY,
            target_valid=(
                target is not None
                and target.status == TakeProfitStatus.VALID
                and target.target_ready
                and validation is not None
                and validation.status == ValidationStatus.VALID
                and validation.is_valid
            ),
        )
        return ReadinessResult(self._points(breakdown), breakdown)

    def _points(self, breakdown: ReadinessBreakdown) -> int:
        return sum(
            weight for name, weight in self._WEIGHTS.items() if getattr(breakdown, name)
        )


@dataclass(frozen=True, slots=True)
class SetupTransitionEvent:
    market: str
    old_direction: TradeDirection
    new_direction: TradeDirection
    old_state: str
    new_state: str
    old_sequence_id: str | None
    new_sequence_id: str | None
    reason_code: TransitionReasonCode
    human_readable_reason: str
    timestamp: int


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    market: str
    direction: TradeDirection
    setup_status: str
    previous_setup_status: str | None
    sequence_id: str | None
    readiness: int
    readiness_breakdown: ReadinessBreakdown
    state_version: int
    updated_at: int
    source: SnapshotSource
    last_closed_candle_times: tuple[tuple[str, int], ...] = ()
    transition: SetupTransitionEvent | None = None
    invalidation_reason: str | None = None
    persistence_status: str = "PENDING"
    active_paper_trade_ids: tuple[str, ...] = ()
    last_message: str | None = None
    data_health: DataHealthResult | None = None
    setup_sequence: SetupSequenceResult | None = None
    setup_state: SetupStateResult | None = None
    entry_plan: EntryResult | None = None
    risk_plan: RiskPlan | None = None
    target_plan: TakeProfitResult | None = None
    validation_result: ValidationResult | None = None
    scorecard: AtlasScorecard | None = None
    tjr_result: TjrResult | None = None
    freshness: FreshnessResult = field(
        default_factory=lambda: FreshnessResult.invalid(
            timestamp=0,
            maximum_age_ms=900_000,
            reason="Freshness wurde noch nicht validiert.",
        )
    )
    direction_confidence: int = 0
    setup_quality: int = 0
    blockers: tuple[str, ...] = ()
    session_status: str = "UNKNOWN"

    @property
    def is_live(self) -> bool:
        return self.source in {SnapshotSource.LIVE_SCAN, SnapshotSource.POSITION_UPDATE}

    def candle_times_dict(self) -> dict[str, int]:
        return dict(self.last_closed_candle_times)

    def freshness_at(self, now_ms: int) -> FreshnessResult:
        return self.freshness.at(now_ms)

    def is_tradeable_at(self, now_ms: int) -> bool:
        return self.freshness_at(now_ms).status == FreshnessStatus.FRESH

    def to_runtime_payload(
        self,
        *,
        strategy_id: str,
        strategy_version: str = TJR_STRATEGY_VERSION,
    ) -> dict[str, object]:
        transition = self.transition
        return {
            "schema_version": RUNTIME_STATE_SCHEMA_VERSION,
            "application_version": APPLICATION_VERSION,
            "strategy_id": strategy_id,
            "strategy_version": strategy_version,
            "market": self.market,
            "saved_at": self.updated_at,
            "state_version": self.state_version,
            "source": self.source.value,
            "setup_status": self.setup_status,
            "previous_setup_status": self.previous_setup_status,
            "direction": self.direction.value.upper(),
            "sequence_id": self.sequence_id,
            "trade_readiness": self.readiness,
            "readiness_breakdown": self.readiness_breakdown.as_dict(),
            "last_closed_candle_times": self.candle_times_dict(),
            "newest_closed_timestamp": self.candle_times_dict(),
            "invalidation_reason": self.invalidation_reason,
            "persistence_status": "SAVED",
            "active_paper_trade_ids": list(self.active_paper_trade_ids),
            "last_message": self.last_message,
            "transition_reason": (
                transition.human_readable_reason if transition is not None else None
            ),
            "transition_reason_code": (
                transition.reason_code.value if transition is not None else None
            ),
            "health": (
                self.data_health.status.name if self.data_health is not None else "WAIT"
            ),
            "last_scan": self.updated_at,
            "freshness_status": self.freshness.status.value,
            "analysis_timestamp": self.freshness.analysis_timestamp,
            "last_candle_timestamp": self.freshness.last_candle_timestamp,
            "data_age_ms": self.freshness.data_age_ms,
            "data_source": self.freshness.source,
            "maximum_fresh_age_ms": self.freshness.maximum_age_ms,
            "freshness_reason": self.freshness.reason,
            "direction_confidence": self.direction_confidence,
            "setup_quality": self.setup_quality,
            "blockers": list(self.blockers),
            "session_status": self.session_status,
        }


@dataclass(frozen=True, slots=True)
class RestoreValidation:
    accepted: bool
    reason: str
    snapshot: MarketSnapshot | None = None


class RestoreValidator:
    _TERMINAL = frozenset(
        {
            "INVALIDATED",
            "EXPIRED",
            "MISSED",
            "STOPPED",
            "CLOSED_TP2",
            "BREAK_EVEN_EXIT",
            "SETUP_INVALIDATED",
            "SETUP_EXPIRED",
            "STOPPED_OUT",
            "TP2_FILLED",
            "POSITION_CLOSED",
        }
    )

    def validate(
        self,
        payload: Mapping[str, object],
        *,
        market: str,
        strategy_id: str,
        now_ms: int,
        maximum_age_ms: int,
    ) -> RestoreValidation:
        try:
            if (
                _as_int(payload.get("schema_version", -1))
                != RUNTIME_STATE_SCHEMA_VERSION
            ):
                return RestoreValidation(False, "Inkompatible Runtime-Schema-Version.")
            if payload.get("market") != market:
                return RestoreValidation(
                    False, "Gespeicherter Markt stimmt nicht überein."
                )
            if payload.get("strategy_id") != strategy_id:
                return RestoreValidation(
                    False, "Gespeicherte Strategie stimmt nicht überein."
                )
            if payload.get("application_version") != APPLICATION_VERSION:
                return RestoreValidation(
                    False, "Gespeicherte Anwendungsversion ist inkompatibel."
                )
            if payload.get("strategy_version") != TJR_STRATEGY_VERSION:
                return RestoreValidation(
                    False, "Gespeicherte Strategieversion ist inkompatibel."
                )
            saved_at = _as_int(payload["saved_at"])
            if saved_at <= 0 or saved_at > now_ms or now_ms - saved_at > maximum_age_ms:
                return RestoreValidation(
                    False, "Gespeicherter Setup-Zustand ist abgelaufen."
                )
            status = str(payload["setup_status"]).upper()
            if status in self._TERMINAL:
                return RestoreValidation(
                    False, "Terminaler Setup-Zustand wird nicht reaktiviert."
                )
            direction = TradeDirection(str(payload["direction"]).lower())
            sequence_id_value = payload.get("sequence_id")
            sequence_id = str(sequence_id_value) if sequence_id_value else None
            if direction != TradeDirection.NONE and not sequence_id:
                return RestoreValidation(
                    False, "Sequence-ID fehlt beim gerichteten Setup."
                )
            candle_values = payload.get("last_closed_candle_times")
            if not isinstance(candle_values, dict) or not candle_values:
                return RestoreValidation(
                    False, "Zeitstempel geschlossener Kerzen fehlen."
                )
            candle_times = tuple(
                sorted(
                    (str(key), _as_int(value)) for key, value in candle_values.items()
                )
            )
            required_timeframes = {"1m", "5m", "15m", "1H", "4H"}
            if not required_timeframes.issubset(dict(candle_times)):
                return RestoreValidation(False, "Kerzenzeitstempel sind unvollständig.")
            if any(value <= 0 or value > now_ms for _, value in candle_times):
                return RestoreValidation(False, "Kerzenzeitstempel ist ungültig.")
            breakdown_values = payload.get("readiness_breakdown", {})
            if not isinstance(breakdown_values, dict):
                return RestoreValidation(
                    False, "Readiness-Breakdown ist widersprüchlich."
                )
            breakdown = ReadinessBreakdown(
                **{
                    name: bool(breakdown_values.get(name, False))
                    for name in ReadinessBreakdown.__dataclass_fields__
                }
            )
            calculated = ReadinessCalculator()._points(breakdown)
            if _as_int(payload.get("trade_readiness", -1)) != calculated:
                return RestoreValidation(False, "Readiness passt nicht zum Breakdown.")
            snapshot = MarketSnapshot(
                market=market,
                direction=direction,
                setup_status=status,
                previous_setup_status=(
                    str(payload["previous_setup_status"])
                    if payload.get("previous_setup_status")
                    else None
                ),
                sequence_id=sequence_id,
                readiness=calculated,
                readiness_breakdown=breakdown,
                state_version=_as_int(payload["state_version"]),
                updated_at=saved_at,
                source=SnapshotSource.RESTORED,
                last_closed_candle_times=candle_times,
                invalidation_reason=(
                    str(payload["invalidation_reason"])
                    if payload.get("invalidation_reason")
                    else None
                ),
                persistence_status="RESTORED",
                active_paper_trade_ids=self._trade_ids(
                    payload.get("active_paper_trade_ids", ())
                ),
                last_message=(
                    str(payload["last_message"])
                    if payload.get("last_message")
                    else None
                ),
                freshness=FreshnessResult.restored(
                    analysis_timestamp=saved_at,
                    last_candle_timestamp=max(value for _, value in candle_times),
                    now_ms=now_ms,
                    maximum_age_ms=(
                        _as_int(payload.get("maximum_fresh_age_ms", maximum_age_ms))
                    ),
                ),
                direction_confidence=_as_int(payload.get("direction_confidence", 0)),
                setup_quality=_as_int(payload.get("setup_quality", 0)),
                blockers=(
                    "RESTORED_STALE",
                    "Ein RESTORED-Zustand ist keine aktuelle Tradefreigabe.",
                ),
                session_status=str(payload.get("session_status", "UNKNOWN")),
            )
            if snapshot.state_version < 1:
                return RestoreValidation(False, "State-Version ist ungültig.")
            return RestoreValidation(
                True, "Restore-Zustand wartet auf Live-Prüfung.", snapshot
            )
        except (KeyError, TypeError, ValueError):
            return RestoreValidation(
                False, "Gespeicherter Zustand enthält ungültige Felder."
            )

    @staticmethod
    def _trade_ids(value: object) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)):
            raise TypeError("Liste aktiver Paper-Trades erwartet.")
        return tuple(str(item) for item in value)
