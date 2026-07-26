from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from hashlib import sha256
from time import monotonic

from engine.atlas_engine import AtlasEngine
from engine.configuration import AtlasConfig
from engine.data.health import TIMEFRAME_MILLISECONDS
from engine.decision import TradeDirection
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.market_state import (
    MarketSnapshot,
    ReadinessCalculator,
    ReadinessResult,
    RestoreValidator,
    SetupTransitionEvent,
    SnapshotSource,
    TransitionReasonCode,
)
from engine.monitoring import utc_now_ms
from engine.notifications import Notification, Notifier, NullNotifier
from engine.paper_coordinator import PaperTradingCoordinator
from engine.paper_manager import PaperTradeManager
from engine.persistence import AtlasRepository
from engine.runtime_models import MarketContext, ScanResult, TradeSignal
from engine.tjr_models import TjrResult, TjrStatus
from engine.tjr_strategy import TjrExactEngine
from engine.tjr_video_strategy import TjrVideoExactEngine

LOGGER = logging.getLogger("engine.scanner")


class AnalysisCoordinator:
    """Owns isolated Atlas engines and applies closed-candle increments."""

    def __init__(
        self,
        *,
        config: AtlasConfig,
        repository: AtlasRepository,
        engine_factory: Callable[[str, AtlasConfig], AtlasEngine] | None = None,
    ) -> None:
        self.config = config
        self.repository = repository
        self.engine_factory = engine_factory or (
            lambda symbol, engine_config: AtlasEngine(symbol, config=engine_config)
        )
        self.readiness = ReadinessCalculator()
        self.restore_validator = RestoreValidator()

    def create_context(self, symbol: str) -> MarketContext:
        data_config = replace(
            self.config.data,
            candle_limit=self.config.scanner.initial_candle_limit,
        )
        engine_config = replace(self.config, data=data_config)
        atlas = self.engine_factory(symbol, engine_config)
        video_active = self.config.strategy.active == TjrVideoExactEngine.STRATEGY_ID
        legacy_tjr_active = self.config.strategy.active == TjrExactEngine.STRATEGY_ID
        context = MarketContext(
            symbol=symbol,
            atlas=atlas,
            memory=atlas.memory,
            strategy_id=self.config.strategy.active,
            tjr_engine=(
                TjrVideoExactEngine(engine_config)
                if video_active
                else TjrExactEngine(engine_config) if legacy_tjr_active else None
            ),
            freshness=FreshnessResult.invalid(
                timestamp=utc_now_ms(),
                maximum_age_ms=(
                    self.config.freshness.max_market_data_age_seconds * 1000
                ),
                reason="Noch keine öffentliche Marktanalyse validiert.",
            ),
        )
        context.active_sequence_ids.update(self.repository.load_sequence_ids(symbol))
        if context.tjr_engine is not None:
            context.tjr_engine.consumed_level_ids.update(
                self.repository.load_consumed_liquidity_level_ids(symbol)
            )
        persisted = self.repository.load_runtime_state(f"market:{symbol}") or {}
        context.persisted_summary = persisted
        market = MarketData()
        complete = True
        for timeframe in atlas.loader.TIMEFRAMES:
            candles = self.repository.load_candles(
                symbol=symbol,
                timeframe=timeframe,
                limit=self.config.scanner.initial_candle_limit,
            )
            if len(candles) < self.config.scanner.initial_candle_limit:
                complete = False
                break
            market.add_timeframe(timeframe, list(candles))
        if complete:
            atlas.market = market
            context.requires_public_refresh = True
            atlas.last_data_health = atlas.data_health_engine.evaluate_market(
                market,
                server_time_offset_ms=atlas.loader.server_time_offset_ms,
            )
            for timeframe in atlas.loader.TIMEFRAMES:
                stored_candles = market.get(timeframe)
                newest = max(int(item.timestamp) for item in stored_candles)
                context.last_processed_timestamp[timeframe] = newest
                context.newest_closed_timestamp[timeframe] = newest
        if persisted:
            context.requires_public_refresh = True
            persisted_strategy = persisted.get("strategy_id")
            if (
                self.config.strategy.active == TjrVideoExactEngine.STRATEGY_ID
                and persisted_strategy == TjrExactEngine.STRATEGY_ID
            ):
                # Old snapshots may be shown as RESTORED_STALE, but can never
                # authorize the new strategy. The next public scan replaces them.
                persisted = dict(persisted)
                persisted["strategy_id"] = TjrVideoExactEngine.STRATEGY_ID
                context.persisted_summary = persisted
            analysis_timestamp = persisted.get(
                "analysis_timestamp",
                persisted.get("saved_at"),
            )
            last_candle_timestamp = persisted.get("last_candle_timestamp")
            if not isinstance(last_candle_timestamp, (int, float)):
                last_candle_timestamp = max(
                    context.newest_closed_timestamp.values(),
                    default=0,
                )
            context.set_freshness(
                FreshnessResult.restored(
                    analysis_timestamp=(
                        int(analysis_timestamp)
                        if isinstance(analysis_timestamp, (int, float))
                        else None
                    ),
                    last_candle_timestamp=(
                        int(last_candle_timestamp)
                        if isinstance(last_candle_timestamp, (int, float))
                        and last_candle_timestamp > 0
                        else None
                    ),
                    now_ms=utc_now_ms(),
                    maximum_age_ms=(
                        self.config.freshness.max_market_data_age_seconds * 1000
                    ),
                ),
                blockers=(
                    "RESTORED_STALE",
                    "Ein RESTORED-Zustand ist keine aktuelle Tradefreigabe.",
                ),
            )
            validation = self.restore_validator.validate(
                persisted,
                market=symbol,
                strategy_id=self.config.strategy.active,
                now_ms=utc_now_ms(),
                maximum_age_ms=self.config.freshness.max_setup_age_minutes * 60_000,
            )
            if validation.accepted and validation.snapshot is not None:
                context.commit_snapshot(validation.snapshot)
            else:
                context.restore_rejected_reason = validation.reason
                LOGGER.warning(
                    "Restore rejected | market=%s | reason_code=RESTORE_REJECTED | %s",
                    symbol,
                    validation.reason,
                )
        return context

    async def scan(
        self,
        context: MarketContext,
        *,
        timestamp: int | None = None,
    ) -> ScanResult:
        started_at = timestamp or utc_now_ms()
        run_id = sha256(
            f"{context.symbol}|{started_at}|{context.scan_count}".encode("utf-8")
        ).hexdigest()
        changed: tuple[str, ...] = ()
        performed_analysis = False
        previous_snapshot: MarketSnapshot | None = None
        previous_status: str | None = None
        try:
            previous_snapshot = context.snapshot_view()
            previous_freshness = context.freshness
            previous_status = (
                previous_snapshot.setup_status
                if previous_snapshot is not None
                else None
            )
            context.mark_refreshing(
                timestamp=started_at,
                maximum_age_ms=(
                    self.config.freshness.max_market_data_age_seconds * 1000
                ),
            )
            self.repository.append_live_audit_event(
                event_type="MARKET_ANALYSIS_STARTED",
                payload={
                    "market": context.symbol,
                    "previous_state": previous_freshness.status.value,
                    "new_state": FreshnessStatus.REFRESHING.value,
                    "reason_code": "PUBLIC_CLOSED_CANDLE_REFRESH",
                },
            )
            if context.atlas.market is None:
                if context.tjr_engine is not None:
                    await asyncio.to_thread(context.atlas.load_market)
                else:
                    await asyncio.to_thread(context.atlas.analyze)
                performed_analysis = True
                assert context.atlas.market is not None
                changed = tuple(context.atlas.loader.TIMEFRAMES)
                for timeframe in changed:
                    candles = context.atlas.market.get(timeframe)
                    if candles:
                        newest = max(int(item.timestamp) for item in candles)
                        context.last_processed_timestamp[timeframe] = newest
                        context.newest_closed_timestamp[timeframe] = newest
                    self.repository.save_candles(
                        symbol=context.symbol,
                        timeframe=timeframe,
                        candles=candles,
                    )
                new_1m: tuple[Candle, ...] = ()
            else:
                changed, new_1m = await self._incremental_update(
                    context,
                    started_at,
                )
                if changed or context.scan_count == 0:
                    if context.tjr_engine is None:
                        await asyncio.to_thread(context.atlas.analyze)
                    performed_analysis = True

            if not performed_analysis:
                effective = previous_freshness.at(started_at)
                blockers = (
                    ()
                    if effective.status == FreshnessStatus.FRESH
                    else (f"MARKET_DATA_{effective.status.value}",)
                )
                context.set_freshness(effective, blockers=blockers)
                self.repository.record_scanner_run(
                    run_id=run_id,
                    symbol=context.symbol,
                    started_at=started_at,
                    completed_at=utc_now_ms(),
                    status="unchanged",
                    changed_timeframes=changed,
                    error=None,
                )
                return ScanResult(
                    symbol=context.symbol,
                    analyzed=False,
                    changed_timeframes=changed,
                    new_closed_1m_candles=new_1m,
                    state_changed=False,
                    signal=None,
                )

            latest_candle_timestamp = (
                max(context.newest_closed_timestamp.values())
                if context.newest_closed_timestamp
                else None
            )
            analysis_freshness = FreshnessResult.fresh(
                analysis_timestamp=started_at,
                last_candle_timestamp=latest_candle_timestamp,
                maximum_age_ms=(
                    self.config.freshness.max_market_data_age_seconds * 1000
                ),
            )

            if context.tjr_engine is not None:
                result = self._evaluate_tjr(context)
                readiness = self.readiness.for_tjr(result)
                transition = self._transition_for(
                    context=context,
                    previous=previous_snapshot,
                    new_status=result.status.name,
                    new_direction=result.direction,
                    new_sequence_id=result.sequence_id,
                    timestamp=started_at,
                    invalidation_reason=(
                        result.sequence.invalidation_reason
                        if result.sequence is not None
                        else None
                    ),
                )
                snapshot = self._build_tjr_snapshot(
                    context=context,
                    result=result,
                    previous=previous_snapshot,
                    readiness=readiness,
                    transition=transition,
                    timestamp=started_at,
                    freshness=analysis_freshness,
                )
                snapshot = context.publish_analysis_snapshot(snapshot)
                self.repository.save_tjr_result(result)
                current_status = result.status.name
                context.previous_tjr_status = result.status
            else:
                readiness = self.readiness.for_legacy(
                    sequence=context.atlas.last_sequence_result,
                    state=context.atlas.last_setup_state,
                    entry=context.atlas.last_entry_result,
                    risk=context.atlas.last_risk_plan,
                    target=context.atlas.last_take_profit_result,
                    validation=context.atlas.last_validation_result,
                )
                state = context.atlas.last_setup_state
                new_status = state.status.name if state is not None else "NO_SETUP"
                direction = (
                    state.direction if state is not None else TradeDirection.NONE
                )
                sequence = context.atlas.last_sequence_result
                sequence_id = (
                    sequence.resolve_sequence_id(context.symbol)
                    if sequence is not None
                    else None
                )
                transition = self._transition_for(
                    context=context,
                    previous=previous_snapshot,
                    new_status=new_status,
                    new_direction=direction,
                    new_sequence_id=sequence_id,
                    timestamp=started_at,
                    invalidation_reason=(
                        state.reasons[0]
                        if state is not None
                        and state.invalidation_active
                        and state.reasons
                        else None
                    ),
                )
                snapshot = self._build_legacy_snapshot(
                    context=context,
                    previous=previous_snapshot,
                    readiness=readiness,
                    transition=transition,
                    timestamp=started_at,
                    freshness=analysis_freshness,
                )
                snapshot = context.publish_analysis_snapshot(snapshot)
                current_status = new_status
                context.previous_state = (
                    context.setup_state.status
                    if context.setup_state is not None
                    else None
                )
            context.memory = context.atlas.memory
            context.requires_public_refresh = False
            context.scan_count += 1
            state_changed = bool(
                previous_snapshot is None
                or previous_status != current_status
                or previous_snapshot.direction != snapshot.direction
                or previous_snapshot.sequence_id != snapshot.sequence_id
            )
            signal: TradeSignal | None = None
            if (
                snapshot.is_tradeable_at(started_at)
                and context.tjr_result is not None
                and context.tjr_result.is_trade_ready
                and context.tjr_result.session.is_tradable
            ):
                signal = TradeSignal.from_tjr_context(context, started_at)
            elif (
                snapshot.is_tradeable_at(started_at)
                and context.setup_state is not None
                and context.setup_state.status.value == "trade_ready"
            ):
                signal = TradeSignal.from_context(context, started_at)
            self._save_context_summary(context)
            if snapshot.transition is not None:
                self.repository.record_setup_transition(snapshot.transition)
                self.repository.append_live_audit_event(
                    event_type="SETUP_STATE_CHANGED",
                    payload={
                        "market": context.symbol,
                        "sequence_id": snapshot.sequence_id,
                        "previous_state": snapshot.transition.old_state,
                        "new_state": snapshot.transition.new_state,
                        "reason_code": snapshot.transition.reason_code.value,
                    },
                )
                LOGGER.info(
                    snapshot.transition.human_readable_reason,
                    extra={
                        "market": context.symbol,
                        "sequence_id": snapshot.sequence_id or "-",
                        "old_state": snapshot.transition.old_state,
                        "new_state": snapshot.transition.new_state,
                        "reason_code": snapshot.transition.reason_code.value,
                    },
                )
            self.repository.record_scanner_run(
                run_id=run_id,
                symbol=context.symbol,
                started_at=started_at,
                completed_at=utc_now_ms(),
                status="ok",
                changed_timeframes=changed,
                error=None,
            )
            self.repository.append_live_audit_event(
                event_type="MARKET_ANALYSIS_SUCCEEDED",
                payload={
                    "market": context.symbol,
                    "sequence_id": snapshot.sequence_id,
                    "previous_state": previous_freshness.status.value,
                    "new_state": snapshot.freshness.status.value,
                    "reason_code": "PUBLIC_ANALYSIS_COMPLETE",
                    "analysis_timestamp": snapshot.freshness.analysis_timestamp,
                    "last_candle_timestamp": (snapshot.freshness.last_candle_timestamp),
                    "data_age_ms": snapshot.freshness.data_age_ms,
                },
            )
            self.repository.append_live_audit_event(
                event_type="FRESHNESS_CHANGED",
                payload={
                    "market": context.symbol,
                    "sequence_id": snapshot.sequence_id,
                    "previous_state": previous_freshness.status.value,
                    "new_state": snapshot.freshness.status.value,
                    "reason_code": "PUBLIC_ANALYSIS_COMPLETE",
                },
            )
            return ScanResult(
                symbol=context.symbol,
                analyzed=performed_analysis,
                changed_timeframes=changed,
                new_closed_1m_candles=new_1m,
                state_changed=state_changed,
                signal=signal,
            )
        except Exception as error:
            retry_after = started_at + self._backoff_delay_ms(
                context.consecutive_errors + 1
            )
            context.mark_scan_error(
                message=str(error),
                timestamp=started_at,
                retry_after=retry_after,
            )
            self.repository.save_runtime_state(
                f"market-health:{context.symbol}",
                {
                    "market": context.symbol,
                    "last_error": str(error),
                    "error_count": context.consecutive_errors,
                    "retry_after": retry_after,
                    "last_successful_scan": context.last_successful_scan,
                    "backoff_state": context.backoff_state,
                },
            )
            self.repository.record_scanner_run(
                run_id=run_id,
                symbol=context.symbol,
                started_at=started_at,
                completed_at=utc_now_ms(),
                status="error",
                changed_timeframes=changed,
                error=str(error),
            )
            self.repository.append_live_audit_event(
                event_type="MARKET_ANALYSIS_FAILED",
                payload={
                    "market": context.symbol,
                    "previous_state": (
                        previous_snapshot.freshness.status.value
                        if previous_snapshot is not None
                        else "INVALID"
                    ),
                    "new_state": FreshnessStatus.INVALID.value,
                    "reason_code": "MARKET_DATA_ERROR",
                    "error": str(error),
                },
            )
            LOGGER.error(
                "Marktscan fehlgeschlagen: %s",
                error,
                extra={
                    "market": context.symbol,
                    "sequence_id": (
                        previous_snapshot.sequence_id
                        if previous_snapshot is not None
                        and previous_snapshot.sequence_id is not None
                        else "-"
                    ),
                    "old_state": previous_status or "-",
                    "reason_code": "MARKET_DATA_ERROR",
                },
            )
            return ScanResult(
                symbol=context.symbol,
                analyzed=False,
                changed_timeframes=changed,
                new_closed_1m_candles=(),
                state_changed=False,
                signal=None,
                error=str(error),
            )

    def _backoff_delay_ms(self, error_count: int) -> int:
        base = max(0.1, self.config.scanner.polling_seconds)
        maximum = max(base, self.config.scanner.failure_cooldown_seconds)
        exponent = min(max(0, error_count - 1), 10)
        return int(min(maximum, base * (2**exponent)) * 1000)

    def _build_tjr_snapshot(
        self,
        *,
        context: MarketContext,
        result: TjrResult,
        previous: MarketSnapshot | None,
        readiness: ReadinessResult,
        transition: SetupTransitionEvent | None,
        timestamp: int,
        freshness: FreshnessResult,
    ) -> MarketSnapshot:
        sequence = result.sequence
        blockers = self._tjr_blockers(result, freshness, context)
        return MarketSnapshot(
            market=context.symbol,
            direction=result.direction,
            setup_status=result.status.name,
            previous_setup_status=(
                previous.setup_status if previous is not None else None
            ),
            sequence_id=result.sequence_id,
            readiness=readiness.points,
            readiness_breakdown=readiness.breakdown,
            state_version=self._next_state_version(context, previous),
            updated_at=timestamp,
            source=SnapshotSource.LIVE_SCAN,
            last_closed_candle_times=tuple(
                sorted(context.newest_closed_timestamp.items())
            ),
            transition=transition,
            invalidation_reason=(
                sequence.invalidation_reason if sequence is not None else None
            ),
            persistence_status="SAVED",
            active_paper_trade_ids=tuple(sorted(context.open_paper_position_ids)),
            last_message=result.summary_line,
            data_health=context.atlas.last_data_health,
            tjr_result=result,
            freshness=freshness,
            direction_confidence=(85 if result.direction != TradeDirection.NONE else 0),
            setup_quality=(100 if result.is_trade_ready else readiness.points),
            blockers=blockers,
            session_status=(
                result.session.session.value.upper()
                if result.session.is_tradable
                else "SESSION_CLOSED"
            ),
        )

    def _build_legacy_snapshot(
        self,
        *,
        context: MarketContext,
        previous: MarketSnapshot | None,
        readiness: ReadinessResult,
        transition: SetupTransitionEvent | None,
        timestamp: int,
        freshness: FreshnessResult,
    ) -> MarketSnapshot:
        atlas = context.atlas
        state = atlas.last_setup_state
        sequence = atlas.last_sequence_result
        sequence_id = (
            sequence.resolve_sequence_id(context.symbol)
            if sequence is not None
            else None
        )
        invalidation_reason = (
            state.reasons[0]
            if state is not None and state.invalidation_active and state.reasons
            else None
        )
        return MarketSnapshot(
            market=context.symbol,
            direction=state.direction if state is not None else TradeDirection.NONE,
            setup_status=state.status.name if state is not None else "NO_SETUP",
            previous_setup_status=(
                previous.setup_status if previous is not None else None
            ),
            sequence_id=sequence_id,
            readiness=readiness.points,
            readiness_breakdown=readiness.breakdown,
            state_version=self._next_state_version(context, previous),
            updated_at=timestamp,
            source=SnapshotSource.LIVE_SCAN,
            last_closed_candle_times=tuple(
                sorted(context.newest_closed_timestamp.items())
            ),
            transition=transition,
            invalidation_reason=invalidation_reason,
            persistence_status="SAVED",
            active_paper_trade_ids=tuple(sorted(context.open_paper_position_ids)),
            last_message=state.meaning if state is not None else None,
            data_health=atlas.last_data_health,
            setup_sequence=sequence,
            setup_state=state,
            entry_plan=atlas.last_entry_result,
            risk_plan=atlas.last_risk_plan,
            target_plan=atlas.last_take_profit_result,
            validation_result=atlas.last_validation_result,
            scorecard=atlas.last_scorecard,
            freshness=freshness,
            direction_confidence=(
                atlas.last_scorecard.direction_confidence.points
                if atlas.last_scorecard is not None
                else 0
            ),
            setup_quality=(
                atlas.last_scorecard.setup_quality.points
                if atlas.last_scorecard is not None
                else readiness.points
            ),
            blockers=self._legacy_blockers(context, freshness),
            session_status="UNKNOWN",
        )

    @staticmethod
    def _tjr_blockers(
        result: TjrResult,
        freshness: FreshnessResult,
        context: MarketContext,
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        if freshness.status != FreshnessStatus.FRESH:
            blockers.append(f"MARKET_DATA_{freshness.status.value}")
        if not result.session.is_tradable:
            blockers.append("SESSION_CLOSED")
        if result.missing_condition:
            blockers.append(result.missing_condition)
        blockers.extend(result.warnings)
        health = context.atlas.last_data_health
        if health is not None:
            blockers.extend(getattr(health, "errors", ()))
            blockers.extend(getattr(health, "warnings", ()))
        return tuple(dict.fromkeys(blockers))

    @staticmethod
    def _legacy_blockers(
        context: MarketContext,
        freshness: FreshnessResult,
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        if freshness.status != FreshnessStatus.FRESH:
            blockers.append(f"MARKET_DATA_{freshness.status.value}")
        state = context.atlas.last_setup_state
        if state is not None:
            blockers.extend(state.missing_conditions)
        health = context.atlas.last_data_health
        if health is not None:
            blockers.extend(getattr(health, "errors", ()))
            blockers.extend(getattr(health, "warnings", ()))
        return tuple(dict.fromkeys(blockers))

    @staticmethod
    def _next_state_version(
        context: MarketContext,
        previous: MarketSnapshot | None,
    ) -> int:
        if previous is not None:
            return previous.state_version + 1
        try:
            raw_version = context.persisted_summary.get("state_version", 0)
            if not isinstance(raw_version, (str, bytes, int, float)):
                raise TypeError
            persisted_version = int(raw_version)
        except (TypeError, ValueError):
            persisted_version = 0
        return max(0, persisted_version) + 1

    @staticmethod
    def _transition_for(
        *,
        context: MarketContext,
        previous: MarketSnapshot | None,
        new_status: str,
        new_direction: TradeDirection,
        new_sequence_id: str | None,
        timestamp: int,
        invalidation_reason: str | None,
    ) -> SetupTransitionEvent | None:
        if previous is None:
            return None
        changed = (
            previous.setup_status != new_status
            or previous.direction != new_direction
            or previous.sequence_id != new_sequence_id
            or previous.source == SnapshotSource.RESTORED
        )
        if not changed:
            return None
        if (
            previous.direction not in {TradeDirection.NONE, new_direction}
            and new_direction != TradeDirection.NONE
            and previous.sequence_id == new_sequence_id
        ):
            raise RuntimeError(
                "Richtungswechsel darf eine Sequence-ID nicht wiederverwenden."
            )
        if previous.source == SnapshotSource.RESTORED:
            reason_code = TransitionReasonCode.RESTORED_STATE_REPLACED
            reason = (
                "Wiederhergestellter Analysezustand wurde durch Live-Daten ersetzt."
            )
        elif new_status in {
            TjrStatus.INVALIDATED.name,
            TjrStatus.SETUP_INVALIDATED.name,
        }:
            reason_code = TransitionReasonCode.INVALIDATION_LEVEL_BROKEN
            reason = invalidation_reason or "Setup-Invalidation wurde bestätigt."
        elif new_status in {
            TjrStatus.EXPIRED.name,
            TjrStatus.SETUP_EXPIRED.name,
        }:
            reason_code = TransitionReasonCode.SETUP_EXPIRED
            reason = "Setup überschritt seine maximale Frische."
        elif new_status == TjrStatus.MISSED.name:
            reason_code = TransitionReasonCode.ENTRY_ZONE_MISSED
            reason = "Entry-Zone wurde verpasst; kein verspäteter Entry."
        elif (
            previous.direction not in {TradeDirection.NONE, new_direction}
            and new_direction != TradeDirection.NONE
        ):
            reason_code = TransitionReasonCode.STRUCTURE_FLIPPED
            reason = (
                f"{previous.direction.value.upper()}-Setup wurde beendet; "
                f"neue {new_direction.value.upper()}-Sequenz erkannt."
            )
        elif previous.sequence_id != new_sequence_id:
            reason_code = TransitionReasonCode.NEW_SEQUENCE_STARTED
            reason = "Neue unabhängige Setup-Sequenz wurde erkannt."
        else:
            reason_code = TransitionReasonCode.STATE_ADVANCED
            reason = "Setup hat den nächsten bestätigten Zustand erreicht."
        return SetupTransitionEvent(
            market=context.symbol,
            old_direction=previous.direction,
            new_direction=new_direction,
            old_state=previous.setup_status,
            new_state=new_status,
            old_sequence_id=previous.sequence_id,
            new_sequence_id=new_sequence_id,
            reason_code=reason_code,
            human_readable_reason=reason,
            timestamp=timestamp,
        )

    @staticmethod
    def _evaluate_tjr(context: MarketContext):
        if context.tjr_engine is None or context.atlas.market is None:
            raise RuntimeError(
                "TJR-Strategie wurde ohne Engine oder Marktdaten aufgerufen."
            )
        candles = [
            candle for candle in context.atlas.market.get("5m") if candle.is_closed
        ]
        if not candles:
            raise RuntimeError("TJR-Strategie benötigt abgeschlossene 5m-Kerzen.")
        health = context.atlas.last_data_health
        return context.tjr_engine.evaluate(
            symbol=context.symbol,
            market=context.atlas.market,
            as_of=max(candle.timestamp for candle in candles),
            data_healthy=health is not None and health.is_usable,
        )

    @staticmethod
    def _status_name(context: MarketContext) -> str | None:
        if context.tjr_result is not None:
            return context.tjr_result.status.value
        if context.setup_state is not None:
            return context.setup_state.status.value
        return None

    async def _incremental_update(
        self,
        context: MarketContext,
        now_ms: int,
    ) -> tuple[tuple[str, ...], tuple[Candle, ...]]:
        market = context.atlas.market
        assert market is not None
        changed: list[str] = []
        new_1m: tuple[Candle, ...] = ()
        force_public_refresh = getattr(context, "requires_public_refresh", False)
        if force_public_refresh:
            synchronize = getattr(
                context.atlas.loader,
                "synchronize_server_time",
                None,
            )
            if callable(synchronize):
                await asyncio.to_thread(synchronize)
        for timeframe in context.atlas.loader.TIMEFRAMES:
            existing = market.get(timeframe)
            newest = max((int(item.timestamp) for item in existing), default=0)
            interval = TIMEFRAME_MILLISECONDS[timeframe]
            effective_now = now_ms + context.atlas.loader.server_time_offset_ms
            expected_newest = effective_now // interval * interval - interval
            if newest and newest >= expected_newest and not force_public_refresh:
                context.newest_closed_timestamp[timeframe] = newest
                pending: set[str] = getattr(
                    context, "pending_analysis_timeframes", set()
                )
                if timeframe in pending:
                    changed.append(timeframe)
                    if timeframe == "1m":
                        new_1m = tuple(
                            candle
                            for candle in existing
                            if candle.is_closed
                            and int(candle.timestamp)
                            > context.last_processed_timestamp.get(timeframe, 0)
                        )
                continue
            missing_bars = max(1, (expected_newest - newest) // interval)
            if missing_bars > self.config.scanner.maximum_backfill_bars:
                raise RuntimeError(
                    f"{timeframe}: {missing_bars} geschlossene Kerzen fehlen; "
                    "sicheres automatisches Backfill-Limit überschritten."
                )
            if force_public_refresh:
                candles = await asyncio.to_thread(
                    context.atlas.loader.load_timeframe,
                    context.symbol,
                    timeframe,
                    limit=self.config.scanner.incremental_candle_limit,
                )
            elif missing_bars > 298:
                candles = await asyncio.to_thread(
                    context.atlas.loader.load_since,
                    context.symbol,
                    timeframe,
                    since_timestamp=newest,
                    max_bars=self.config.scanner.maximum_backfill_bars,
                )
            else:
                request_limit = min(
                    299,
                    max(
                        self.config.scanner.incremental_candle_limit,
                        missing_bars + 1,
                    ),
                )
                candles = await asyncio.to_thread(
                    context.atlas.loader.load_timeframe,
                    context.symbol,
                    timeframe,
                    limit=request_limit,
                )
            closed = tuple(candle for candle in candles if candle.is_closed)
            if force_public_refresh and not closed:
                raise RuntimeError(
                    f"{timeframe}: öffentliche Aktualisierung lieferte keine "
                    "abgeschlossene Kerze."
                )
            incoming = tuple(
                candle for candle in closed if int(candle.timestamp) > newest
            )
            if not incoming and not force_public_refresh:
                continue
            merged = {int(candle.timestamp): candle for candle in existing}
            merged.update({int(candle.timestamp): candle for candle in closed})
            ordered = sorted(merged.values(), key=lambda item: item.timestamp)
            market.add_timeframe(
                timeframe,
                ordered[-self.config.scanner.initial_candle_limit :],
            )
            latest = int(ordered[-1].timestamp)
            context.newest_closed_timestamp[timeframe] = latest
            if hasattr(context, "pending_analysis_timeframes"):
                context.pending_analysis_timeframes.add(timeframe)
            changed.append(timeframe)
            if timeframe == "1m":
                new_1m = incoming
            self.repository.save_candles(
                symbol=context.symbol,
                timeframe=timeframe,
                candles=market.get(timeframe),
            )
        if changed:
            context.atlas.last_data_health = (
                context.atlas.data_health_engine.evaluate_market(
                    market,
                    now_timestamp_ms=(
                        now_ms + context.atlas.loader.server_time_offset_ms
                    ),
                    server_time_offset_ms=(context.atlas.loader.server_time_offset_ms),
                )
            )
            if not context.atlas.last_data_health.is_usable:
                details = "; ".join(context.atlas.last_data_health.errors)
                raise RuntimeError(
                    f"Inkrementelle Datenprüfung fehlgeschlagen: {details}"
                )
            context.atlas.last_successful_data_fetch = now_ms
        return tuple(changed), new_1m

    def _save_context_summary(self, context: MarketContext) -> None:
        snapshot = context.snapshot_view()
        if snapshot is None:
            return
        summary = snapshot.to_runtime_payload(strategy_id=context.strategy_id)
        summary["scan_count"] = context.scan_count
        summary["entry_status"] = (
            snapshot.entry_plan.status.name if snapshot.entry_plan is not None else "-"
        )
        summary["risk_status"] = (
            snapshot.risk_plan.status.name if snapshot.risk_plan is not None else "-"
        )
        summary["validation_status"] = (
            snapshot.validation_result.status.name
            if snapshot.validation_result is not None
            else "-"
        )
        if snapshot.tjr_result is not None:
            summary["session"] = snapshot.tjr_result.session.session.value
        context.persisted_summary = summary
        saved = self.repository.save_market_runtime_state(
            market=context.symbol,
            state_version=snapshot.state_version,
            payload=summary,
        )
        if not saved:
            raise RuntimeError(
                "Ein gleich alter oder neuerer Markt-Snapshot ist bereits gespeichert."
            )


UpdateCallback = Callable[[ScanResult], Awaitable[None] | None]


class ScannerService:
    """Runs market loops concurrently and isolates failures per symbol."""

    def __init__(
        self,
        *,
        contexts: dict[str, MarketContext],
        coordinator: AnalysisCoordinator,
        paper_manager: PaperTradeManager | PaperTradingCoordinator,
        config: AtlasConfig,
        repository: AtlasRepository,
        notifier: Notifier | None = None,
        on_update: UpdateCallback | None = None,
    ) -> None:
        self.contexts = contexts
        self.coordinator = coordinator
        self.paper_manager = paper_manager
        self.config = config
        self.repository = repository
        self.notifier = notifier or NullNotifier()
        self.on_update = on_update
        queue_size = config.scanner.maximum_queue_size
        self.signal_queue: asyncio.Queue[tuple[TradeSignal, MarketContext]] = (
            asyncio.Queue(maxsize=queue_size)
        )
        self.candle_queue: asyncio.Queue[tuple[str, Candle]] = asyncio.Queue(
            maxsize=queue_size
        )
        self._semaphore = asyncio.Semaphore(config.scanner.max_parallel_markets)
        self._stop = asyncio.Event()
        self.started_at: int | None = None
        self.is_running = False
        self.scanner_heartbeat: int | None = None
        self.position_monitor_heartbeat: int | None = None
        self.completed_cycles: dict[str, int] = {symbol: 0 for symbol in contexts}
        self._stalled_markets: set[str] = set()
        self._stop_requested = False

    def stop(self) -> None:
        if self._stop_requested:
            return
        self._stop_requested = True
        self._stop.set()

    async def run(self, *, max_cycles: int | None = None) -> None:
        if max_cycles is not None and max_cycles < 1:
            raise ValueError("max_cycles muss positiv sein.")
        self.started_at = utc_now_ms()
        self.is_running = True
        signal_worker = asyncio.create_task(self._signal_worker())
        candle_worker = asyncio.create_task(self._candle_worker())
        health_worker = asyncio.create_task(self._health_worker())
        try:
            async with asyncio.TaskGroup() as group:
                for context in self.contexts.values():
                    group.create_task(self._market_loop(context, max_cycles=max_cycles))
            await self.signal_queue.join()
            await self.candle_queue.join()
        except asyncio.CancelledError:
            self._stop.set()
            try:
                await asyncio.shield(
                    asyncio.wait_for(self._drain_queues(), timeout=5.0)
                )
            except (TimeoutError, asyncio.CancelledError):
                pass
            raise
        finally:
            self._stop.set()
            self.is_running = False
            for worker in (signal_worker, candle_worker, health_worker):
                worker.cancel()
            await asyncio.gather(
                signal_worker,
                candle_worker,
                health_worker,
                return_exceptions=True,
            )
            self.repository.save_runtime_state(
                "scanner",
                {
                    "started_at": self.started_at,
                    "stopped_at": utc_now_ms(),
                    "completed_cycles": self.completed_cycles,
                    "scanner_heartbeat": self.scanner_heartbeat,
                    "position_monitor_heartbeat": self.position_monitor_heartbeat,
                },
            )
            LOGGER.info("Scanner kontrolliert beendet.")

    async def _drain_queues(self) -> None:
        await self.signal_queue.join()
        await self.candle_queue.join()

    async def _market_loop(
        self,
        context: MarketContext,
        *,
        max_cycles: int | None,
    ) -> None:
        cycles = 0
        if not self.config.scanner.scan_on_start:
            await self._wait_for_next_cycle()
        while not self._stop.is_set() and (max_cycles is None or cycles < max_cycles):
            now = utc_now_ms()
            if context.paused_until is not None and now < context.paused_until:
                cycles += 1
                self.completed_cycles[context.symbol] = cycles
                if max_cycles is not None and cycles >= max_cycles:
                    break
                await self._wait_for_next_cycle()
                continue
            if context.paused_until is not None:
                context.paused_until = None
            started = monotonic()
            try:
                async with self._semaphore:
                    result = await self.coordinator.scan(context, timestamp=now)
            except Exception as error:
                self._mark_market_error(context, str(error), now)
                result = ScanResult(
                    symbol=context.symbol,
                    analyzed=False,
                    changed_timeframes=(),
                    new_closed_1m_candles=(),
                    state_changed=False,
                    signal=None,
                    error=str(error),
                )
            cycles += 1
            self.scanner_heartbeat = utc_now_ms()
            self.completed_cycles[context.symbol] = cycles
            if result.error:
                retry_after = getattr(context, "retry_after", None)
                suffix = f" Nächster Versuch: {retry_after}." if retry_after else ""
                self.notifier.notify(
                    Notification(
                        "MARKET_ERROR",
                        result.error + suffix,
                        context.symbol,
                        now,
                        reason_code="MARKET_DATA_ERROR",
                    )
                )
            else:
                context.last_error = None
                context.consecutive_errors = 0
                context.paused_until = None
                if hasattr(context, "retry_after"):
                    context.retry_after = None
                if hasattr(context, "backoff_state"):
                    context.backoff_state = "READY"
                if hasattr(context, "last_successful_scan"):
                    context.last_successful_scan = now
                for candle in result.new_closed_1m_candles:
                    await self.candle_queue.put((context.symbol, candle))
                if result.signal is not None:
                    await self.signal_queue.put((result.signal, context))
                if result.analyzed:
                    snapshot = (
                        context.snapshot_view()
                        if hasattr(context, "snapshot_view")
                        else None
                    )
                    tjr_result = getattr(context, "tjr_result", None)
                    status_name = (
                        snapshot.setup_status
                        if snapshot is not None
                        else (
                            tjr_result.status.name
                            if tjr_result is not None
                            else (
                                context.setup_state.status.name
                                if context.setup_state is not None
                                else "UNKNOWN"
                            )
                        )
                    )
                    transition = snapshot.transition if snapshot is not None else None
                    zone = self._relevant_zone(snapshot)
                    self.notifier.notify(
                        Notification(
                            "SETUP_STATE",
                            status_name,
                            context.symbol,
                            now,
                            sequence_id=(
                                snapshot.sequence_id if snapshot is not None else None
                            ),
                            state=status_name,
                            direction=(
                                snapshot.direction.value
                                if snapshot is not None
                                else None
                            ),
                            reason_code=(
                                transition.reason_code.value
                                if transition is not None
                                else "STATE_OBSERVED"
                            ),
                            relevant_zone=zone,
                            candle_close_timestamp=max(
                                (
                                    timestamp
                                    for _, timestamp in (
                                        snapshot.last_closed_candle_times
                                        if snapshot is not None
                                        else ()
                                    )
                                ),
                                default=None,
                            ),
                        )
                    )
            if self.on_update is not None:
                callback_result = self.on_update(result)
                if inspect.isawaitable(callback_result):
                    await callback_result
            if max_cycles is not None and cycles >= max_cycles:
                break
            elapsed = monotonic() - started
            await self._wait_for_next_cycle(
                max(0.0, self.config.scanner.polling_seconds - elapsed)
            )

    async def _wait_for_next_cycle(self, timeout: float | None = None) -> None:
        delay = self.config.scanner.polling_seconds if timeout is None else timeout
        if delay <= 0:
            await asyncio.sleep(0)
            return
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=delay)
        except TimeoutError:
            pass

    async def _signal_worker(self) -> None:
        while True:
            item = await self.signal_queue.get()
            batch = [item]
            await asyncio.sleep(self.config.scanner.signal_batch_window_seconds)
            while True:
                try:
                    batch.append(self.signal_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                opened = await self.paper_manager.submit_batch(
                    tuple(batch),
                    timestamp=utc_now_ms(),
                )
                for trade in opened:
                    context = self.contexts.get(trade.symbol)
                    if context is not None:
                        self._persist_position_state(context, trade.updated_at)
            except Exception as error:
                self.notifier.notify(
                    Notification(
                        "SIGNAL_WORKER_ERROR",
                        str(error),
                        timestamp=utc_now_ms(),
                    )
                )
            finally:
                for _ in batch:
                    self.signal_queue.task_done()

    async def _candle_worker(self) -> None:
        while True:
            symbol, candle = await self.candle_queue.get()
            try:
                updates = await self.paper_manager.process_candle(symbol, candle)
                if updates:
                    context = self.contexts.get(symbol)
                    if context is not None:
                        self._persist_position_state(
                            context,
                            max(item.updated_at for item in updates),
                        )
                self.position_monitor_heartbeat = utc_now_ms()
            except Exception as error:
                self.notifier.notify(
                    Notification(
                        "POSITION_MONITOR_ERROR",
                        str(error),
                        symbol,
                        utc_now_ms(),
                    )
                )
            finally:
                self.candle_queue.task_done()

    async def _health_worker(self) -> None:
        interval = min(30.0, max(1.0, self.config.scanner.polling_seconds))
        stall_after_ms = int(max(60.0, self.config.scanner.polling_seconds * 5) * 1000)
        while True:
            now = utc_now_ms()
            self.position_monitor_heartbeat = now
            stalled: list[str] = []
            for symbol, context in self.contexts.items():
                reference = context.last_scan or self.started_at
                if reference is not None and now - reference > stall_after_ms:
                    stalled.append(symbol)
                    if symbol not in self._stalled_markets:
                        self.notifier.notify(
                            Notification(
                                "SCANNER_STALLED",
                                "Scanner-Heartbeat ist überfällig.",
                                symbol,
                                now,
                            )
                        )
                        self._stalled_markets.add(symbol)
                else:
                    self._stalled_markets.discard(symbol)
            database = self.repository.status()
            try:
                self.repository.save_runtime_state(
                    "heartbeat",
                    {
                        "timestamp": now,
                        "scanner_heartbeat": self.scanner_heartbeat,
                        "position_monitor_heartbeat": (self.position_monitor_heartbeat),
                        "database_available": database.available,
                        "stalled_markets": stalled,
                        "signal_queue_size": self.signal_queue.qsize(),
                        "candle_queue_size": self.candle_queue.qsize(),
                    },
                )
            except Exception as error:
                self.notifier.notify(
                    Notification(
                        "DATABASE_HEALTH_ERROR",
                        str(error),
                        timestamp=now,
                    )
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except TimeoutError:
                continue
            return

    def _mark_market_error(
        self,
        context: MarketContext,
        message: str,
        timestamp: int,
    ) -> None:
        error_count = int(getattr(context, "consecutive_errors", 0)) + 1
        base = max(0.1, self.config.scanner.polling_seconds)
        maximum = max(base, self.config.scanner.failure_cooldown_seconds)
        delay_ms = int(min(maximum, base * (2 ** min(error_count - 1, 10))) * 1000)
        retry_after = timestamp + delay_ms
        if hasattr(context, "mark_scan_error"):
            context.mark_scan_error(
                message=message,
                timestamp=timestamp,
                retry_after=retry_after,
            )
            return
        context.last_scan = timestamp
        context.last_error = message
        context.consecutive_errors = error_count
        context.paused_until = retry_after
        context.retry_after = retry_after

    @staticmethod
    def _relevant_zone(snapshot: MarketSnapshot | None) -> str | None:
        if snapshot is None or snapshot.tjr_result is None:
            return None
        sequence = snapshot.tjr_result.sequence
        if sequence is None or sequence.poi is None:
            return None
        return f"{sequence.poi.lower:.8f}:{sequence.poi.upper:.8f}"

    def _persist_position_state(
        self,
        context: MarketContext,
        timestamp: int,
    ) -> None:
        if not hasattr(context, "publish_position_state"):
            return
        open_ids = tuple(
            sorted(
                trade.trade_id
                for trade in self.paper_manager.open_trades()
                if trade.symbol == context.symbol
            )
        )
        snapshot = context.publish_position_state(
            open_trade_ids=open_ids,
            timestamp=timestamp,
        )
        if snapshot is None:
            return
        payload = snapshot.to_runtime_payload(strategy_id=context.strategy_id)
        context.persisted_summary = payload
        self.repository.save_market_runtime_state(
            market=context.symbol,
            state_version=snapshot.state_version,
            payload=payload,
        )
