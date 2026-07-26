from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from hashlib import sha256
from threading import RLock
from typing import TYPE_CHECKING

from engine.data.health import DataHealthResult
from engine.decision import TradeDirection
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.market.candle import Candle
from engine.market_state import (
    MarketSnapshot,
    SetupTransitionEvent,
    SnapshotSource,
)
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.scoring import AtlasScorecard
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.tjr_models import TjrResult, TjrStatus
from engine.trade_plan_validation import ValidationResult, ValidationStatus

if TYPE_CHECKING:
    from engine.atlas_engine import AtlasEngine
    from engine.tjr_strategy import TjrExactEngine
    from engine.tjr_video_strategy import TjrVideoExactEngine


class RuntimeSignalStatus(str, Enum):
    NEW = "new"
    QUEUED = "queued"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"
    TRADED = "traded"


@dataclass(frozen=True, slots=True)
class TradeSignal:
    signal_id: str
    sequence_id: str
    entry_event_id: str
    symbol: str
    direction: TradeDirection
    created_at: int
    entry_model: EntryModel
    validation_hash: str
    status: RuntimeSignalStatus
    entry_timestamp: int
    requested_entry: float
    zone_lower: float
    zone_upper: float
    execution_stop: float
    setup_invalidation: float
    minimum_target: float
    dynamic_target: float
    gross_rr: float
    net_rr: float
    direction_evidence: int
    setup_quality: int
    trade_readiness: int
    signal_age_bars: int
    strategy_id: str = "LEGACY_ATLAS"
    planned_entry: float | None = None
    confirmation_candle_time: int | None = None
    tp1: float | None = None
    tp2: float | None = None
    move_stop_to_break_even: bool = True

    @classmethod
    def from_context(cls, context: MarketContext, created_at: int) -> TradeSignal:
        state = context.setup_state
        validation = context.validation_result
        entry = context.entry_plan
        risk = context.risk_plan
        target = context.target_plan
        scorecard = context.scorecard
        if state is None or state.status != SetupState.TRADE_READY:
            raise ValueError("Signal benötigt Setup-State TRADE_READY.")
        if validation is None or not validation.is_valid:
            raise ValueError("Signal benötigt eine gültige Tradeplan-Validierung.")
        if entry is None or entry.status != EntryStatus.READY or not entry.entry_ready:
            raise ValueError("Signal benötigt einen bestätigten EntryPlan.")
        if risk is None or risk.status != RiskStatus.READY:
            raise ValueError("Signal benötigt einen READY-RiskPlan.")
        if (
            target is None
            or target.status != TakeProfitStatus.VALID
            or not target.target_ready
        ):
            raise ValueError("Signal benötigt einen gültigen TargetPlan.")
        if validation.status != ValidationStatus.VALID:
            raise ValueError("Abgelaufene oder ungültige Signale sind nicht zulässig.")
        sequence_id = validation.sequence_id
        entry_timestamp = entry.entry_timestamp
        values = (
            entry.entry_price,
            entry.zone_lower,
            entry.zone_upper,
            risk.stop_loss,
            validation.setup_invalidation,
            target.take_profit,
            validation.gross_rr,
            validation.net_rr,
        )
        if (
            sequence_id is None
            or entry_timestamp is None
            or any(value is None for value in values)
        ):
            raise ValueError("Signal enthält unvollständige Planwerte.")
        entry_event_id = (
            entry.entry_trigger_event.event_id
            if entry.entry_trigger_event is not None
            else f"entry:{entry_timestamp}"
        )
        validation_basis = "|".join(
            str(value)
            for value in (
                sequence_id,
                entry_event_id,
                validation.net_rr,
                validation.execution_stop,
                validation.setup_invalidation,
                validation.status.value,
            )
        )
        validation_hash = sha256(validation_basis.encode("utf-8")).hexdigest()
        signal_id = sha256(
            f"{sequence_id}|{entry_event_id}|{validation_hash}".encode("utf-8")
        ).hexdigest()
        dynamic_target = (
            risk.dynamic_target
            if risk.dynamic_target is not None
            else target.take_profit
        )
        assert entry.entry_price is not None
        assert entry.zone_lower is not None
        assert entry.zone_upper is not None
        assert risk.stop_loss is not None
        assert validation.setup_invalidation is not None
        assert target.take_profit is not None
        assert dynamic_target is not None
        assert validation.gross_rr is not None
        assert validation.net_rr is not None
        signal_age = (
            validation.signal_age.entry_age_bars_1m
            if validation.signal_age is not None
            and validation.signal_age.entry_age_bars_1m is not None
            else 0
        )
        return cls(
            signal_id=signal_id,
            sequence_id=sequence_id,
            entry_event_id=entry_event_id,
            symbol=context.symbol,
            direction=state.direction,
            created_at=created_at,
            entry_model=entry.entry_model,
            validation_hash=validation_hash,
            status=RuntimeSignalStatus.NEW,
            entry_timestamp=entry_timestamp,
            requested_entry=float(entry.entry_price),
            zone_lower=float(entry.zone_lower),
            zone_upper=float(entry.zone_upper),
            execution_stop=float(risk.stop_loss),
            setup_invalidation=float(validation.setup_invalidation),
            minimum_target=float(target.take_profit),
            dynamic_target=float(dynamic_target),
            gross_rr=float(validation.gross_rr),
            net_rr=float(validation.net_rr),
            direction_evidence=(
                scorecard.direction_evidence.points if scorecard is not None else 0
            ),
            setup_quality=(
                scorecard.setup_quality.points if scorecard is not None else 0
            ),
            trade_readiness=(
                scorecard.trade_readiness.points if scorecard is not None else 0
            ),
            signal_age_bars=signal_age,
        )

    @classmethod
    def from_tjr_context(cls, context: MarketContext, created_at: int) -> TradeSignal:
        result = context.tjr_result
        if result is None or not result.is_trade_ready or result.sequence is None:
            raise ValueError("TJR-Signal benötigt einen ausführungsbereiten Tradeplan.")
        sequence = result.sequence
        plan = sequence.trade_plan
        poi = sequence.poi
        reaction = sequence.reaction
        if plan is None or poi is None or reaction is None:
            raise ValueError("TJR-Signal enthält keine vollständige Sequenz.")
        validation_basis = "|".join(
            str(value)
            for value in (
                result.strategy_id,
                sequence.sequence_id,
                reaction.reaction_id,
                plan.weighted_net_rr,
                plan.execution_stop,
                plan.setup_invalidation,
            )
        )
        validation_hash = sha256(validation_basis.encode("utf-8")).hexdigest()
        signal_id = sha256(
            f"{sequence.sequence_id}|{reaction.reaction_id}|{validation_hash}".encode(
                "utf-8"
            )
        ).hexdigest()
        weighted_gross = (plan.gross_rr_tp1 + plan.gross_rr_tp2) / 2
        return cls(
            signal_id=signal_id,
            sequence_id=sequence.sequence_id,
            entry_event_id=reaction.reaction_id,
            symbol=context.symbol,
            direction=sequence.direction,
            created_at=created_at,
            entry_model=EntryModel.MITIGATION,
            validation_hash=validation_hash,
            status=RuntimeSignalStatus.NEW,
            entry_timestamp=reaction.timestamp,
            requested_entry=plan.requested_entry,
            zone_lower=poi.lower,
            zone_upper=poi.upper,
            execution_stop=plan.execution_stop,
            setup_invalidation=plan.setup_invalidation,
            minimum_target=plan.tp1,
            dynamic_target=plan.tp2,
            gross_rr=weighted_gross,
            net_rr=plan.weighted_net_rr,
            direction_evidence=85,
            setup_quality=100,
            trade_readiness=result.readiness,
            signal_age_bars=plan.signal_age_bars,
            strategy_id=result.strategy_id,
            planned_entry=plan.planned_entry,
            confirmation_candle_time=plan.confirmation_candle_time,
            tp1=plan.tp1,
            tp2=plan.tp2,
            move_stop_to_break_even=(
                context.atlas.config.tjr_exact.move_stop_to_break_even
                if context.atlas.config is not None
                else True
            ),
        )


@dataclass(slots=True)
class MarketContext:
    symbol: str
    atlas: AtlasEngine
    memory: MarketMemory
    data_health: DataHealthResult | None = None
    setup_sequence: SetupSequenceResult | None = None
    setup_state: SetupStateResult | None = None
    entry_plan: EntryResult | None = None
    risk_plan: RiskPlan | None = None
    target_plan: TakeProfitResult | None = None
    validation_result: ValidationResult | None = None
    scorecard: AtlasScorecard | None = None
    last_scan: int | None = None
    last_error: str | None = None
    active_sequence_ids: set[str] = field(default_factory=set)
    open_paper_position_ids: set[str] = field(default_factory=set)
    last_processed_timestamp: dict[str, int] = field(default_factory=dict)
    newest_closed_timestamp: dict[str, int] = field(default_factory=dict)
    consecutive_errors: int = 0
    paused_until: int | None = None
    scan_count: int = 0
    previous_state: SetupState | None = None
    persisted_summary: dict[str, object] = field(default_factory=dict)
    strategy_id: str = "LEGACY_ATLAS"
    tjr_engine: TjrExactEngine | TjrVideoExactEngine | None = None
    tjr_result: TjrResult | None = None
    previous_tjr_status: TjrStatus | None = None
    snapshot: MarketSnapshot | None = None
    restore_rejected_reason: str | None = None
    last_successful_scan: int | None = None
    retry_after: int | None = None
    backoff_state: str = "READY"
    transition_history: tuple[SetupTransitionEvent, ...] = ()
    pending_analysis_timeframes: set[str] = field(default_factory=set)
    requires_public_refresh: bool = False
    freshness: FreshnessResult = field(
        default_factory=lambda: FreshnessResult.invalid(
            timestamp=0,
            maximum_age_ms=900_000,
            reason="Noch keine öffentliche Marktanalyse validiert.",
        )
    )
    execution_blockers: tuple[str, ...] = ("MARKET_DATA_NOT_FRESH",)
    _snapshot_lock: RLock = field(default_factory=RLock, repr=False)

    def snapshot_view(self) -> MarketSnapshot | None:
        """Return one complete immutable snapshot under the market lock."""

        with self._snapshot_lock:
            return self.snapshot

    def commit_snapshot(self, snapshot: MarketSnapshot) -> None:
        """Publish an already validated snapshot as one atomic reference swap."""

        if snapshot.market != self.symbol:
            raise ValueError("Snapshot gehört nicht zum MarketContext.")
        with self._snapshot_lock:
            current = self.snapshot
            if current is not None and snapshot.state_version <= current.state_version:
                raise ValueError("Snapshot-State-Version muss streng ansteigen.")
            self.snapshot = snapshot
            self.data_health = snapshot.data_health
            self.setup_sequence = snapshot.setup_sequence
            self.setup_state = snapshot.setup_state
            self.entry_plan = snapshot.entry_plan
            self.risk_plan = snapshot.risk_plan
            self.target_plan = snapshot.target_plan
            self.validation_result = snapshot.validation_result
            self.scorecard = snapshot.scorecard
            self.tjr_result = snapshot.tjr_result
            self.freshness = snapshot.freshness
            self.execution_blockers = snapshot.blockers
            self.last_scan = snapshot.updated_at
            if snapshot.source != SnapshotSource.RESTORED:
                self.last_successful_scan = snapshot.updated_at
            self.last_error = None
            self.consecutive_errors = 0
            self.paused_until = None
            self.retry_after = None
            self.backoff_state = "READY"
            self.last_processed_timestamp = snapshot.candle_times_dict()
            self.newest_closed_timestamp = snapshot.candle_times_dict()
            self.open_paper_position_ids = set(snapshot.active_paper_trade_ids)
            self.pending_analysis_timeframes.clear()
            if snapshot.transition is not None:
                self.transition_history = (
                    *self.transition_history[-49:],
                    snapshot.transition,
                )
            if snapshot.sequence_id is not None:
                self.active_sequence_ids.add(snapshot.sequence_id)

    def publish_analysis_snapshot(self, candidate: MarketSnapshot) -> MarketSnapshot:
        """Rebase a completed analysis over concurrent position-only updates."""

        with self._snapshot_lock:
            current = self.snapshot
            version = (
                current.state_version + 1
                if current is not None
                else candidate.state_version
            )
            rebased = replace(
                candidate,
                state_version=version,
                active_paper_trade_ids=tuple(sorted(self.open_paper_position_ids)),
            )
            self.commit_snapshot(rebased)
            return rebased

    def mark_refreshing(self, *, timestamp: int, maximum_age_ms: int) -> None:
        with self._snapshot_lock:
            previous = self.freshness
            self.freshness = FreshnessResult.refreshing(
                previous=previous,
                timestamp=timestamp,
                maximum_age_ms=maximum_age_ms,
            )
            self.execution_blockers = ("MARKET_DATA_REFRESHING",)
            if self.snapshot is not None:
                self.snapshot = replace(
                    self.snapshot,
                    state_version=self.snapshot.state_version + 1,
                    freshness=self.freshness,
                    blockers=self.execution_blockers,
                )

    def freshness_at(self, timestamp: int) -> FreshnessResult:
        with self._snapshot_lock:
            effective = self.freshness.at(timestamp)
            if effective.status == FreshnessStatus.EXPIRED:
                self.freshness = effective
                self.execution_blockers = ("MARKET_DATA_EXPIRED",)
                if self.snapshot is not None:
                    self.snapshot = replace(
                        self.snapshot,
                        state_version=self.snapshot.state_version + 1,
                        freshness=effective,
                        blockers=self.execution_blockers,
                    )
            return effective

    def set_freshness(
        self,
        freshness: FreshnessResult,
        *,
        blockers: tuple[str, ...],
    ) -> None:
        with self._snapshot_lock:
            self.freshness = freshness
            self.execution_blockers = blockers
            if self.snapshot is not None:
                self.snapshot = replace(
                    self.snapshot,
                    state_version=self.snapshot.state_version + 1,
                    freshness=freshness,
                    blockers=blockers,
                )

    def mark_scan_error(
        self,
        *,
        message: str,
        timestamp: int,
        retry_after: int,
    ) -> None:
        with self._snapshot_lock:
            self.last_scan = timestamp
            self.last_error = message
            self.consecutive_errors += 1
            self.retry_after = retry_after
            self.paused_until = retry_after
            self.backoff_state = f"BACKOFF_{self.consecutive_errors}"
            self.requires_public_refresh = True
            maximum_age_ms = self.freshness.maximum_age_ms
            self.freshness = FreshnessResult.invalid(
                timestamp=timestamp,
                maximum_age_ms=maximum_age_ms,
                reason=message,
            )
            self.execution_blockers = ("MARKET_DATA_INVALID", message)
            if self.snapshot is not None:
                self.snapshot = replace(
                    self.snapshot,
                    state_version=self.snapshot.state_version + 1,
                    freshness=self.freshness,
                    blockers=self.execution_blockers,
                )

    def publish_position_state(
        self,
        *,
        open_trade_ids: tuple[str, ...],
        timestamp: int,
    ) -> MarketSnapshot | None:
        with self._snapshot_lock:
            self.open_paper_position_ids = set(open_trade_ids)
            current = self.snapshot
            if current is None:
                return None
            updated = replace(
                current,
                state_version=current.state_version + 1,
                updated_at=timestamp,
                source=SnapshotSource.POSITION_UPDATE,
                active_paper_trade_ids=tuple(sorted(open_trade_ids)),
                persistence_status="SAVED",
            )
            self.snapshot = updated
            self.last_scan = timestamp
            return updated

    def attach_restored_trade(self, trade_id: str) -> None:
        """Attach an already persisted trade without relabeling analysis as live."""

        with self._snapshot_lock:
            self.open_paper_position_ids.add(trade_id)
            if self.snapshot is not None:
                self.snapshot = replace(
                    self.snapshot,
                    active_paper_trade_ids=tuple(sorted(self.open_paper_position_ids)),
                )

    def sync_from_atlas(self, timestamp: int) -> None:
        self.memory = self.atlas.memory
        self.data_health = self.atlas.last_data_health
        self.setup_sequence = self.atlas.last_sequence_result
        self.setup_state = self.atlas.last_setup_state
        self.entry_plan = self.atlas.last_entry_result
        self.risk_plan = self.atlas.last_risk_plan
        self.target_plan = self.atlas.last_take_profit_result
        self.validation_result = self.atlas.last_validation_result
        self.scorecard = self.atlas.last_scorecard
        self.last_scan = timestamp
        self.last_error = None
        self.consecutive_errors = 0
        self.scan_count += 1
        if self.setup_sequence is not None:
            sequence_id = self.setup_sequence.resolve_sequence_id(self.symbol)
            if sequence_id is not None:
                self.active_sequence_ids.add(sequence_id)

    def sync_tjr(self, result: TjrResult, timestamp: int) -> None:
        self.memory = self.atlas.memory
        self.data_health = self.atlas.last_data_health
        self.tjr_result = result
        self.last_scan = timestamp
        self.last_error = None
        self.consecutive_errors = 0
        self.scan_count += 1
        if result.sequence_id is not None:
            self.active_sequence_ids.add(result.sequence_id)


@dataclass(frozen=True, slots=True)
class ScanResult:
    symbol: str
    analyzed: bool
    changed_timeframes: tuple[str, ...]
    new_closed_1m_candles: tuple[Candle, ...]
    state_changed: bool
    signal: TradeSignal | None
    error: str | None = None
