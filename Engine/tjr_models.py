from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine.decision import TradeDirection
from engine.market.candle import Candle


class TjrStatus(str, Enum):
    NO_SETUP = "no_setup"
    AMBIGUOUS = "ambiguous"
    WAITING_SESSION = "waiting_session"
    WAITING_SWEEP = "waiting_sweep"
    SWEEP_DETECTED = "sweep_detected"
    WAITING_MSS = "waiting_mss"
    WAITING_POI = "waiting_poi"
    POI_AVAILABLE = "poi_available"
    WAITING_REACTION = "waiting_reaction"
    ENTRY_READY = "entry_ready"
    SESSION_CLOSED = "session_closed"
    SWEEP_FOUND = "sweep_found"
    WAITING_FOR_MSS = "waiting_for_mss"
    MSS_CONFIRMED = "mss_confirmed"
    WAITING_FOR_POI = "waiting_for_poi"
    WAITING_FOR_RETRACE = "waiting_for_retrace"
    WAITING_FOR_REACTION = "waiting_for_reaction"
    TRADE_READY = "trade_ready"
    ENTRY_SUBMITTING = "entry_submitting"
    ENTRY_PENDING = "entry_pending"
    PARTIALLY_FILLED = "partially_filled"
    POSITION_ACTIVE = "position_active"
    TP1_PENDING = "tp1_pending"
    TP1_PARTIALLY_FILLED = "tp1_partially_filled"
    TP1_FILLED = "tp1_filled"
    BREAK_EVEN_PENDING = "break_even_pending"
    BREAK_EVEN_ACTIVE = "break_even_active"
    TP2_PENDING = "tp2_pending"
    STOPPED_OUT = "stopped_out"
    TP2_FILLED = "tp2_filled"
    POSITION_CLOSED = "position_closed"
    SETUP_EXPIRED = "setup_expired"
    SETUP_INVALIDATED = "setup_invalidated"
    BLOCKED_BY_RISK = "blocked_by_risk"
    BLOCKED_BY_POSITION = "blocked_by_position"
    BLOCKED_BY_DAILY_LIMIT = "blocked_by_daily_limit"
    BLOCKED_BY_SESSION = "blocked_by_session"
    RECONCILIATION_REQUIRED = "reconciliation_required"
    PENDING_ORDER = "pending_order"
    ACTIVE = "active"
    TP1_HIT = "tp1_hit"
    CLOSED_TP2 = "closed_tp2"
    STOPPED = "stopped"
    BREAK_EVEN_EXIT = "break_even_exit"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"
    MISSED = "missed"
    NO_VALID_TARGETS = "no_valid_targets"
    RISK_BLOCKED = "risk_blocked"
    DATA_UNHEALTHY = "data_unhealthy"
    STARTUP_BLOCKED = "startup_blocked"
    ERROR = "error"


class SessionName(str, Enum):
    ASIA = "asia"
    LONDON = "london"
    NEW_YORK = "new_york"
    CLOSED = "closed"


class LiquidityDirection(str, Enum):
    BUY_SIDE = "buy_side"
    SELL_SIDE = "sell_side"


class LiquidityLevelType(str, Enum):
    ONE_HOUR_HIGH = "one_hour_high"
    ONE_HOUR_LOW = "one_hour_low"
    FOUR_HOUR_HIGH = "four_hour_high"
    FOUR_HOUR_LOW = "four_hour_low"
    ASIA_HIGH = "asia_high"
    ASIA_LOW = "asia_low"
    LONDON_HIGH = "london_high"
    LONDON_LOW = "london_low"
    NEW_YORK_HIGH = "new_york_high"
    NEW_YORK_LOW = "new_york_low"
    PREVIOUS_LONDON_HIGH = "previous_london_high"
    PREVIOUS_LONDON_LOW = "previous_london_low"
    PREVIOUS_NEW_YORK_HIGH = "previous_new_york_high"
    PREVIOUS_NEW_YORK_LOW = "previous_new_york_low"
    PREVIOUS_DAY_HIGH = "previous_day_high"
    PREVIOUS_DAY_LOW = "previous_day_low"
    SWING_1H_HIGH = "swing_1h_high"
    SWING_1H_LOW = "swing_1h_low"
    SWING_4H_HIGH = "swing_4h_high"
    SWING_4H_LOW = "swing_4h_low"
    EQUAL_HIGHS = "equal_highs"
    EQUAL_LOWS = "equal_lows"
    OLD_HIGH = "old_high"
    OLD_LOW = "old_low"


class TjrPoiType(str, Enum):
    FVG = "fvg"
    ORDERBLOCK = "orderblock"
    FIBONACCI_50 = "fibonacci_50"


@dataclass(frozen=True, slots=True)
class SessionState:
    session: SessionName
    is_tradable: bool
    new_york_time: str
    local_time: str
    timestamp: int
    anchor_date: str
    reason: str


@dataclass(frozen=True, slots=True)
class LiquidityLevel:
    level_id: str
    symbol: str
    price: float
    direction: LiquidityDirection
    level_type: LiquidityLevelType
    timeframe: str
    created_at: int
    session: SessionName | None
    touched: bool = False
    swept: bool = False
    invalidated: bool = False
    available_as_target: bool = True
    origin_reference_time: int | None = None
    confirmation_timestamp: int | None = None
    status: str = "UNTOUCHED"
    source: str = "STRUCTURED_MARKET_DATA"
    confirmed_at: int | None = None
    first_available_at: int | None = None
    touched_at: int | None = None
    swept_at: int | None = None
    invalidated_at: int | None = None
    source_event_id: str | None = None

    def __post_init__(self) -> None:
        confirmed_at = self.confirmed_at or self.confirmation_timestamp
        object.__setattr__(self, "confirmed_at", confirmed_at)
        object.__setattr__(
            self,
            "first_available_at",
            self.first_available_at or confirmed_at or self.created_at,
        )
        object.__setattr__(
            self,
            "source_event_id",
            self.source_event_id or self.level_id,
        )

    @property
    def available_for_sweep(self) -> bool:
        return not self.swept and not self.invalidated


@dataclass(frozen=True, slots=True)
class TjrSweep:
    sweep_id: str
    liquidity_level_id: str
    sweep_price: float
    sweep_extreme: float
    sweep_timestamp: int
    confirmation_timestamp: int
    direction: TradeDirection
    sequence_id: str
    candle: Candle
    body_sweep: bool
    swept_level_ids: tuple[str, ...] = ()
    primary_sweep_level_id: str | None = None
    sweep_kind: str = "WICK"
    ambiguous: bool = False
    volume: float | None = None
    symbol: str = ""
    liquidity_type: LiquidityLevelType | None = None
    penetration_points: float = 0.0
    penetration_percent: float = 0.0
    close_relation: str = "UNKNOWN"
    session: SessionName = SessionName.CLOSED
    timeframe: str = "5m"
    status: str = "CONFIRMED"
    wick_break: bool = True
    body_break: bool = False
    close_outside: bool = False
    close_returned_inside: bool = False

    @property
    def event_id(self) -> str:
        return self.sweep_id

    @property
    def sweep_candle_timestamp(self) -> int:
        return self.candle.timestamp

    @property
    def wick_or_body(self) -> str:
        return self.sweep_kind


@dataclass(frozen=True, slots=True)
class DisplacementMetrics:
    body_to_range: float
    body_to_atr: float
    close_beyond_structure_atr: float
    atr: float
    body_size: float
    candle_range: float
    is_aggressive: bool


@dataclass(frozen=True, slots=True)
class TjrMss:
    mss_id: str
    sequence_id: str
    direction: TradeDirection
    structure_price: float
    structure_timestamp: int
    break_timestamp: int
    impulse_extreme: float
    displacement: DisplacementMetrics
    candle: Candle
    structure_mode: str = "AGGRESSIVE_VIDEO"
    event_type: str = "MSS"
    volume: float | None = None
    broken_swing_id: str | None = None
    wick_broken: bool = True
    close_broken: bool = True
    structure_before: str = "COUNTER_DIRECTIONAL"
    structure_after: str = "DIRECTION_ESTABLISHED"
    classification: str = "MSS_CONFIRMED"
    status: str = "CONFIRMED"

    @property
    def event_id(self) -> str:
        return self.mss_id

    @property
    def break_type(self) -> str:
        return self.event_type

    @property
    def broken_level(self) -> float:
        return self.structure_price

    @property
    def candle_timestamp(self) -> int:
        return self.candle.timestamp


@dataclass(frozen=True, slots=True)
class TjrBos:
    bos_id: str
    sequence_id: str
    direction: TradeDirection
    structure_price: float
    structure_timestamp: int
    break_timestamp: int
    candle: Candle
    structure_mode: str = "AGGRESSIVE_VIDEO"
    event_type: str = "BOS"
    volume: float | None = None
    broken_swing_id: str | None = None
    wick_broken: bool = True
    close_broken: bool = True
    structure_before: str = "DIRECTION_ESTABLISHED"
    structure_after: str = "DIRECTION_CONTINUED"
    classification: str = "BOS_CONFIRMED"
    status: str = "CONFIRMED"

    @property
    def event_id(self) -> str:
        return self.bos_id

    @property
    def break_type(self) -> str:
        return self.event_type

    @property
    def broken_level(self) -> float:
        return self.structure_price

    @property
    def candle_timestamp(self) -> int:
        return self.candle.timestamp


@dataclass(frozen=True, slots=True)
class TjrPoi:
    poi_id: str
    sequence_id: str
    poi_types: tuple[TjrPoiType, ...]
    upper: float
    lower: float
    midpoint: float
    created_at: int
    confluence_rank: int
    tested: bool = False
    fully_mitigated: bool = False
    invalidated: bool = False
    anchor_start_timestamp: int | None = None
    anchor_end_timestamp: int | None = None
    full_candle_lower: float | None = None
    full_candle_upper: float | None = None
    body_lower: float | None = None
    body_upper: float | None = None
    volume: float | None = None
    first_touch_at: int | None = None
    partially_mitigated_at: int | None = None
    fully_mitigated_at: int | None = None
    invalidated_at: int | None = None
    mitigation_percent: float = 0.0
    status: str = "ACTIVE"

    @property
    def primary_type(self) -> TjrPoiType:
        return self.poi_types[0]


@dataclass(frozen=True, slots=True)
class TjrReaction:
    reaction_id: str
    sequence_id: str
    direction: TradeDirection
    timestamp: int
    body_to_range: float
    candle: Candle
    poi_type: TjrPoiType | None = None
    volume: float | None = None


@dataclass(frozen=True, slots=True)
class TjrTradePlan:
    sequence_id: str
    symbol: str
    direction: TradeDirection
    planned_entry: float
    requested_entry: float
    confirmation_candle_time: int
    execution_stop: float
    setup_invalidation: float
    tp1: float
    tp2: float
    gross_rr_tp1: float
    gross_rr_tp2: float
    net_rr_tp1: float
    net_rr_tp2: float
    weighted_net_rr: float
    signal_age_bars: int
    is_valid: bool
    reason: str
    tick_size: float | None = None
    stop_buffer_ticks: int = 0
    stop_source: str = "STRUCTURAL"
    tp1_level_id: str | None = None
    tp2_level_id: str | None = None
    tp1_fraction: float = 0.5
    tp2_fraction: float = 0.5
    strategy_match: bool = False
    execution_permission: bool = False
    validation_checks: tuple[str, ...] = ()
    validation_failures: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TjrSequence:
    sequence_id: str
    symbol: str
    direction: TradeDirection
    session: SessionName
    status: TjrStatus
    liquidity_level: LiquidityLevel
    sweep: TjrSweep
    mss: TjrMss | None = None
    poi: TjrPoi | None = None
    reaction: TjrReaction | None = None
    trade_plan: TjrTradePlan | None = None
    created_at: int = 0
    updated_at: int = 0
    invalidation_reason: str | None = None
    bos_events: tuple[TjrBos, ...] = ()
    setup_session: SessionName | None = None
    entry_session: SessionName | None = None
    selected_poi_reason: str | None = None
    validation_checks: tuple[str, ...] = ()
    validation_failures: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TjrResult:
    strategy_id: str
    symbol: str
    status: TjrStatus
    direction: TradeDirection
    session: SessionState
    liquidity_levels: tuple[LiquidityLevel, ...]
    sequence: TjrSequence | None
    readiness: int
    summary_line: str
    detail_line: str
    missing_condition: str | None
    warnings: tuple[str, ...] = ()
    strategy_match: bool = False
    execution_permission: bool = False
    validation_checks: tuple[str, ...] = ()
    validation_failures: tuple[str, ...] = ()

    @property
    def sequence_id(self) -> str | None:
        return self.sequence.sequence_id if self.sequence is not None else None

    @property
    def trade_plan(self) -> TjrTradePlan | None:
        return self.sequence.trade_plan if self.sequence is not None else None

    @property
    def is_trade_ready(self) -> bool:
        return (
            self.status == TjrStatus.TRADE_READY
            and self.trade_plan is not None
            and self.trade_plan.is_valid
        )
