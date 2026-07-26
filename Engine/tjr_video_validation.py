from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VideoValidationInput:
    closed_5m_data: bool
    session_allowed: bool
    liquidity_preexisting: bool
    liquidity_source_allowed: bool
    sweep_detected: bool
    sweep_direction_valid: bool
    sweep_unambiguous: bool
    mss_after_sweep: bool
    mss_is_first_counter_break: bool
    mss_close_break: bool
    poi_available: bool
    poi_linked_to_sequence: bool
    poi_after_sweep: bool
    poi_active: bool
    reaction_closed: bool
    reaction_after_poi: bool
    reaction_direction_valid: bool
    event_order_valid: bool
    volume_not_used_as_gate: bool
    higher_timeframe_not_used_as_bias: bool
    two_targets_available: bool
    targets_preexisting: bool
    targets_untouched: bool
    price_geometry_valid: bool
    tick_buffer_valid: bool
    costs_included: bool
    net_rr_sufficient: bool
    split_exactly_half: bool
    sizing_instrument_valid: bool
    no_invalidation: bool
    signal_fresh: bool
    no_duplicate_sequence: bool
    symbol_slot_available: bool
    daily_limits_clear: bool
    data_healthy: bool
    runtime_mode_allowed: bool
    demo_preflight_ready: bool = True
    reconciliation_clear: bool = True


@dataclass(frozen=True, slots=True)
class StrategyMatchResult:
    is_match: bool
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExecutionPermissionResult:
    is_permitted: bool
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VideoValidationResult:
    strategy_match: StrategyMatchResult
    execution_permission: ExecutionPermissionResult

    @property
    def is_valid(self) -> bool:
        return self.strategy_match.is_match and self.execution_permission.is_permitted

    @property
    def passed_checks(self) -> tuple[str, ...]:
        return (
            self.strategy_match.passed_checks + self.execution_permission.passed_checks
        )

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return (
            self.strategy_match.failed_checks + self.execution_permission.failed_checks
        )


class TjrVideoValidationEngine:
    """Auditable video-rule checklist; it calculates no market facts."""

    STRATEGY_CHECKS = (
        ("closed_5m_data", "5M_CANDLES_CLOSED"),
        ("session_allowed", "ENTRY_SESSION_LONDON_OR_NEW_YORK"),
        ("liquidity_preexisting", "LIQUIDITY_PREEXISTED_SWEEP"),
        ("liquidity_source_allowed", "LIQUIDITY_SOURCE_ALLOWED"),
        ("sweep_detected", "SWEEP_DETECTED"),
        ("sweep_direction_valid", "SWEEP_DIRECTION_MATCHES_TRADE"),
        ("sweep_unambiguous", "SWEEP_NOT_DOUBLE_SIDED"),
        ("mss_after_sweep", "MSS_AFTER_SWEEP"),
        ("mss_is_first_counter_break", "MSS_FIRST_COUNTER_BREAK"),
        ("mss_close_break", "MSS_CONFIRMED_BY_CLOSE"),
        ("poi_available", "AT_LEAST_ONE_POI_AVAILABLE"),
        ("poi_linked_to_sequence", "POI_LINKED_TO_SEQUENCE"),
        ("poi_after_sweep", "POI_IN_SWEEP_MSS_IMPULSE"),
        ("poi_active", "POI_NOT_FULLY_MITIGATED"),
        ("reaction_closed", "REACTION_CANDLE_CLOSED"),
        ("reaction_after_poi", "REACTION_AFTER_POI"),
        ("reaction_direction_valid", "REACTION_DIRECTION_MATCHES"),
        ("event_order_valid", "EVENT_ORDER_SWEEP_MSS_POI_REACTION"),
        ("volume_not_used_as_gate", "VOLUME_INFORMATIONAL_ONLY"),
        ("higher_timeframe_not_used_as_bias", "HTF_LIQUIDITY_ONLY"),
    )
    EXECUTION_CHECKS = (
        ("two_targets_available", "TWO_LIQUIDITY_TARGETS_AVAILABLE"),
        ("targets_preexisting", "TARGETS_PREEXIST_REACTION"),
        ("targets_untouched", "TARGETS_UNTOUCHED"),
        ("price_geometry_valid", "STOP_ENTRY_TP_GEOMETRY_VALID"),
        ("tick_buffer_valid", "STOP_BUFFER_USES_TICK_SIZE"),
        ("costs_included", "TRADING_COSTS_INCLUDED"),
        ("net_rr_sufficient", "WEIGHTED_NET_RR_SUFFICIENT"),
        ("split_exactly_half", "POSITION_SPLIT_50_50"),
        ("sizing_instrument_valid", "LOT_MIN_CONTRACT_RULES_VALID"),
        ("no_invalidation", "SETUP_NOT_INVALIDATED"),
        ("signal_fresh", "SIGNAL_FRESH"),
        ("no_duplicate_sequence", "SEQUENCE_NOT_ALREADY_RESERVED"),
        ("symbol_slot_available", "SYMBOL_SLOT_AVAILABLE"),
        ("daily_limits_clear", "DAILY_LIMITS_CLEAR"),
        ("data_healthy", "DATA_HEALTHY"),
        ("runtime_mode_allowed", "RUNTIME_MODE_ALLOWED"),
        ("demo_preflight_ready", "DEMO_PREFLIGHT_READY_IF_REQUIRED"),
        ("reconciliation_clear", "REMOTE_RECONCILIATION_CLEAR"),
    )

    def validate(self, facts: VideoValidationInput) -> VideoValidationResult:
        strategy = self._evaluate(facts, self.STRATEGY_CHECKS)
        execution = self._evaluate(facts, self.EXECUTION_CHECKS)
        return VideoValidationResult(
            strategy_match=StrategyMatchResult(*strategy),
            execution_permission=ExecutionPermissionResult(*execution),
        )

    @staticmethod
    def _evaluate(
        facts: VideoValidationInput,
        checks: tuple[tuple[str, str], ...],
    ) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
        passed = tuple(label for field, label in checks if getattr(facts, field))
        failed = tuple(label for field, label in checks if not getattr(facts, field))
        return not failed, passed, failed
