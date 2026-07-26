from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from typing import Any

from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryModel, EntryResult
from engine.market.candle import Candle
from engine.persistence import AtlasRepository
from engine.risk import RiskPlan
from engine.setup_sequence import SetupSequenceEngine
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import TakeProfitResult
from engine.trade_plan_validation import ValidationResult


class PaperTradeStatus(str, Enum):
    PENDING_ENTRY = "pending_entry"
    PENDING_ORDER = "pending_order"
    ACTIVE = "active"
    PARTIAL_TP = "partial_tp"
    BREAK_EVEN = "break_even"
    TRAILING = "trailing"
    STOPPED = "stopped"
    TARGET_HIT = "target_hit"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    CLOSED = "closed"
    TP1_HIT = "tp1_hit"
    CLOSED_TP2 = "closed_tp2"
    BREAK_EVEN_EXIT = "break_even_exit"


class PaperEntryMode(str, Enum):
    MARKET_SIMULATION = "MARKET_SIMULATION"
    LIMIT_AT_PREFERRED_ENTRY = "LIMIT_AT_PREFERRED_ENTRY"
    LIMIT_AT_FVG_MIDDLE = "LIMIT_AT_FVG_MIDDLE"
    LIMIT_AT_ZONE_EDGE = "LIMIT_AT_ZONE_EDGE"


OPEN_PAPER_STATUSES = frozenset(
    {
        PaperTradeStatus.PENDING_ENTRY,
        PaperTradeStatus.PENDING_ORDER,
        PaperTradeStatus.ACTIVE,
        PaperTradeStatus.PARTIAL_TP,
        PaperTradeStatus.BREAK_EVEN,
        PaperTradeStatus.TRAILING,
        PaperTradeStatus.TP1_HIT,
    }
)


@dataclass(frozen=True, slots=True)
class PartialTarget:
    price: float
    close_percent: float
    r_multiple: float
    hit: bool = False
    hit_at: int | None = None


@dataclass(frozen=True, slots=True)
class PaperTrade:
    trade_id: str
    sequence_id: str
    symbol: str
    direction: TradeDirection
    status: PaperTradeStatus
    opened_at: int
    updated_at: int
    entry: float
    execution_stop: float
    setup_invalidation: float
    target: float
    quantity: float
    estimated_cost_points_per_unit: float
    signal_id: str = ""
    entry_model: EntryModel = EntryModel.NONE
    entry_mode: PaperEntryMode = PaperEntryMode.LIMIT_AT_PREFERRED_ENTRY
    requested_entry: float | None = None
    simulated_fill_price: float | None = None
    entry_timestamp: int | None = None
    notional_value: float = 0.0
    margin: float = 0.0
    leverage: float = 1.0
    minimum_target: float | None = None
    dynamic_target: float | None = None
    partial_targets: tuple[PartialTarget, ...] = ()
    gross_rr: float | None = None
    net_rr: float | None = None
    estimated_costs: float = 0.0
    risk_percent: float = 0.0
    remaining_quantity: float | None = None
    realized_pnl: float = 0.0
    realized_gross_pnl: float = 0.0
    realized_r: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0
    closed_at: int | None = None
    close_reason: str | None = None
    intrabar_ambiguity: bool = False
    original_execution_stop: float | None = None
    break_even_activated: bool = False
    trailing_activated: bool = False
    expires_at: int | None = None
    last_processed_candle_timestamp: int | None = None
    exit_price: float | None = None
    exit_timestamp: int | None = None
    gross_pnl_points: float | None = None
    net_pnl_points: float | None = None
    r_multiple: float | None = None
    reason: str = ""
    recent_candle_points: tuple[tuple[int, float, float], ...] = ()
    strategy_id: str = "LEGACY_ATLAS"
    planned_entry: float | None = None
    confirmation_candle_time: int | None = None
    tp1: float | None = None
    tp2: float | None = None
    execution_mode: str = "LOCAL_PAPER"
    actual_fill: float | None = None
    move_stop_to_break_even: bool = True

    def __post_init__(self) -> None:
        if self.remaining_quantity is None:
            object.__setattr__(self, "remaining_quantity", self.quantity)
        if self.requested_entry is None:
            object.__setattr__(self, "requested_entry", self.entry)
        if self.original_execution_stop is None:
            object.__setattr__(
                self,
                "original_execution_stop",
                self.execution_stop,
            )

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_PAPER_STATUSES

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PaperTrade:
        values = dict(payload)
        values["direction"] = TradeDirection(str(values["direction"]))
        values["status"] = PaperTradeStatus(str(values["status"]))
        values["entry_model"] = EntryModel(str(values.get("entry_model", "none")))
        values["entry_mode"] = PaperEntryMode(
            str(values.get("entry_mode", "LIMIT_AT_PREFERRED_ENTRY"))
        )
        values["partial_targets"] = tuple(
            PartialTarget(**item) if isinstance(item, dict) else item
            for item in values.get("partial_targets", ())
        )
        values["recent_candle_points"] = tuple(
            tuple(item) for item in values.get("recent_candle_points", ())
        )
        allowed = cls.__dataclass_fields__
        return cls(**{key: value for key, value in values.items() if key in allowed})


class PaperTradingEngine:
    """Rückwärtskompatible lokale Sofortausführung ohne Börsen-Order-Methode."""

    def __init__(
        self,
        *,
        cost_engine: TradingCostEngine,
        repository: AtlasRepository | None = None,
        enabled: bool = True,
    ) -> None:
        self.cost_engine = cost_engine
        self.repository = repository
        self.enabled = enabled

    def open_trade(
        self,
        *,
        symbol: str,
        setup_state: SetupStateResult,
        validation: ValidationResult,
        entry_plan: EntryResult,
        risk_plan: RiskPlan,
        target_plan: TakeProfitResult,
        quantity: float,
        timestamp: int | None = None,
    ) -> PaperTrade:
        if not self.enabled:
            raise RuntimeError("Paper-Trading ist in der Konfiguration deaktiviert.")
        if setup_state.status != SetupState.TRADE_READY or not validation.is_valid:
            raise ValueError(
                "Ein Paper-Trade darf nur aus einem validierten TRADE_READY-Plan entstehen."
            )
        sequence_id = validation.sequence_id
        if sequence_id is None:
            raise ValueError("Sequence-ID fehlt im validierten Tradeplan.")
        if self.repository is not None and self.repository.has_paper_trade(sequence_id):
            raise ValueError("Für diese Sequence-ID existiert bereits ein Paper-Trade.")
        if quantity <= 0:
            raise ValueError("Paper-Quantity muss positiv sein.")
        entry = entry_plan.entry_price
        stop = risk_plan.stop_loss
        invalidation = validation.setup_invalidation
        target = target_plan.take_profit
        if any(value is None for value in (entry, stop, invalidation, target)):
            raise ValueError("Entry, Stops oder Ziel fehlen im Paper-Plan.")
        assert entry is not None
        assert stop is not None
        assert invalidation is not None
        assert target is not None
        estimate = self.cost_engine.estimate(
            entry=float(entry),
            stop=float(stop),
            target=float(target),
        )
        if estimate is None:
            raise ValueError("Handelskosten konnten nicht geschätzt werden.")
        opened_at = timestamp or self._now_ms()
        trade_id = sha256(
            f"paper|{sequence_id}|{opened_at}".encode("utf-8")
        ).hexdigest()
        trade = PaperTrade(
            trade_id=trade_id,
            sequence_id=sequence_id,
            symbol=symbol,
            direction=entry_plan.direction,
            status=PaperTradeStatus.ACTIVE,
            opened_at=opened_at,
            updated_at=opened_at,
            entry=float(entry),
            execution_stop=float(stop),
            setup_invalidation=float(invalidation),
            target=float(target),
            quantity=quantity,
            estimated_cost_points_per_unit=estimate.estimated_total_cost_points,
            simulated_fill_price=float(entry),
            entry_timestamp=opened_at,
            minimum_target=float(target),
            dynamic_target=(
                float(risk_plan.dynamic_target)
                if risk_plan.dynamic_target is not None
                else float(target)
            ),
            gross_rr=validation.gross_rr,
            net_rr=validation.net_rr,
            estimated_costs=estimate.estimated_total_cost_points * quantity,
            reason="Lokaler Paper-Trade aus vollständig validiertem Atlas-Plan.",
        )
        self._save(trade)
        return trade

    def update(self, trade: PaperTrade, candle: Candle) -> PaperTrade:
        if trade.status not in OPEN_PAPER_STATUSES - {PaperTradeStatus.PENDING_ENTRY}:
            return trade
        if not candle.is_closed:
            return trade
        timestamp = SetupSequenceEngine.normalize_timestamp(candle.timestamp)
        reference = trade.last_processed_candle_timestamp or trade.opened_at
        if timestamp <= reference:
            return trade
        stop_hit, target_hit = self._hits(trade, candle)
        if not stop_hit and not target_hit:
            return replace(
                trade,
                updated_at=timestamp,
                last_processed_candle_timestamp=timestamp,
            )
        ambiguity = stop_hit and target_hit
        if stop_hit:
            updated = self._close(
                trade,
                status=PaperTradeStatus.STOPPED,
                exit_price=trade.execution_stop,
                timestamp=timestamp,
                reason="Execution-Stop im Paper-Modus erreicht.",
                intrabar_ambiguity=ambiguity,
            )
        else:
            updated = self._close(
                trade,
                status=PaperTradeStatus.TARGET_HIT,
                exit_price=trade.target,
                timestamp=timestamp,
                reason="Ziel im Paper-Modus erreicht.",
            )
        self._save(updated)
        return updated

    @staticmethod
    def _hits(trade: PaperTrade, candle: Candle) -> tuple[bool, bool]:
        if trade.direction == TradeDirection.LONG:
            return (
                float(candle.low) <= trade.execution_stop,
                float(candle.high) >= trade.target,
            )
        return (
            float(candle.high) >= trade.execution_stop,
            float(candle.low) <= trade.target,
        )

    @staticmethod
    def _close(
        trade: PaperTrade,
        *,
        status: PaperTradeStatus,
        exit_price: float,
        timestamp: int,
        reason: str,
        intrabar_ambiguity: bool = False,
    ) -> PaperTrade:
        direction_factor = 1 if trade.direction == TradeDirection.LONG else -1
        gross_per_unit = (exit_price - trade.entry) * direction_factor
        net_per_unit = gross_per_unit - trade.estimated_cost_points_per_unit
        original_stop = trade.original_execution_stop or trade.execution_stop
        risk_per_unit = abs(trade.entry - original_stop)
        realized_pnl = net_per_unit * trade.quantity
        realized_r = net_per_unit / risk_per_unit if risk_per_unit > 0 else 0.0
        return replace(
            trade,
            status=status,
            updated_at=timestamp,
            closed_at=timestamp,
            close_reason=reason,
            exit_price=exit_price,
            exit_timestamp=timestamp,
            gross_pnl_points=gross_per_unit * trade.quantity,
            net_pnl_points=realized_pnl,
            r_multiple=realized_r,
            realized_pnl=realized_pnl,
            realized_r=realized_r,
            remaining_quantity=0.0,
            intrabar_ambiguity=intrabar_ambiguity,
            last_processed_candle_timestamp=timestamp,
            reason=reason,
        )

    def _save(self, trade: PaperTrade) -> None:
        if self.repository is not None:
            self.repository.save_paper_trade(
                trade_id=trade.trade_id,
                sequence_id=trade.sequence_id,
                status=trade.status.value,
                payload=trade,
            )

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(timezone.utc).timestamp() * 1000)
