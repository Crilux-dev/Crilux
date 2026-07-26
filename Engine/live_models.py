from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class LiveStatus(str, Enum):
    LOCKED = "LOCKED"
    PREFLIGHT_FAILED = "PREFLIGHT_FAILED"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    SESSION_AUTHORIZED = "SESSION_AUTHORIZED"
    KILLED = "KILLED"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"


class OrderStatus(str, Enum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"
    CLOSED = "CLOSED"


class OrderRole(str, Enum):
    ENTRY = "ENTRY"
    STOP = "STOP"
    TAKE_PROFIT = "TAKE_PROFIT"
    EMERGENCY_CLOSE = "EMERGENCY_CLOSE"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    CONDITIONAL = "conditional"


@dataclass(frozen=True, slots=True)
class OrderProposal:
    strategy_id: str
    market: str
    sequence_id: str
    trade_id: str
    role: OrderRole
    attempt: int
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float | None
    execution_stop: float | None
    setup_invalidation: float | None
    target: float | None
    reduce_only: bool = False
    signal_timestamp: int | None = None
    candle_closed: bool = True
    entry_zone_low: float | None = None
    entry_zone_high: float | None = None
    expected_price: float | None = None


@dataclass(frozen=True, slots=True)
class LiveOrder:
    client_order_id: str
    sequence_id: str
    trade_id: str
    market: str
    role: OrderRole
    side: OrderSide
    order_type: OrderType
    status: OrderStatus
    requested_quantity: float
    filled_quantity: float = 0.0
    average_fill_price: float | None = None
    fee_paid: float = 0.0
    exchange_order_id: str | None = None
    reduce_only: bool = False
    created_at: int = 0
    updated_at: int = 0
    last_error_code: str | None = None
    reconciliation_required: bool = False
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RemoteOrder:
    client_order_id: str
    exchange_order_id: str | None
    market: str
    status: OrderStatus
    requested_quantity: float
    filled_quantity: float
    average_fill_price: float | None = None
    fee_paid: float = 0.0


@dataclass(frozen=True, slots=True)
class RemotePosition:
    market: str
    side: str
    quantity: float
    average_price: float | None = None


@dataclass(frozen=True, slots=True)
class ExchangePreflightSnapshot:
    connected: bool
    server_time_ms: int | None
    local_time_ms: int
    permissions: tuple[str, ...]
    withdrawal_permission: bool
    account_mode_ok: bool
    position_mode_ok: bool
    margin_mode_ok: bool
    leverage_ok: bool
    instrument_rules_ok: bool
    instrument_tradeable: bool
    balance: float | None
    balance_currency: str
    open_orders: tuple[RemoteOrder, ...] = ()
    open_positions: tuple[RemotePosition, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PreflightCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class LivePreflightResult:
    is_valid: bool
    status: LiveStatus
    checks: tuple[PreflightCheck, ...]
    blockers: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LiveRiskSnapshot:
    account_balance: float
    open_positions: int
    trades_for_market_today: int
    total_trades_today: int
    consecutive_losses: int
    realized_loss_today: float
    requested_risk: float
    net_rr: float
    account_currency: str = "USDT"


@dataclass(frozen=True, slots=True)
class RiskDecision:
    approved: bool
    risk_budget: float
    daily_loss_limit: float
    blockers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MarketExecutionSnapshot:
    current_price: float
    bid: float
    ask: float
    atr_1m: float
    atr_5m: float
    timestamp_ms: int
    tick_size: float | None = None
    lot_size: float | None = None
    minimum_quantity: float | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    is_consistent: bool
    status: LiveStatus
    matched_order_ids: tuple[str, ...]
    unknown_local_order_ids: tuple[str, ...]
    unknown_remote_order_ids: tuple[str, ...]
    unknown_positions: tuple[str, ...]
    blockers: tuple[str, ...]
