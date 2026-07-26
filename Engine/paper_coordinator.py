from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256

from engine.configuration import ExecutionMode, PortfolioConfig
from engine.decision import TradeDirection
from engine.freshness import FreshnessStatus
from engine.market.candle import Candle
from engine.paper_manager import PaperTradeManager
from engine.paper_trading import OPEN_PAPER_STATUSES, PaperTrade, PaperTradeStatus
from engine.persistence import AtlasRepository
from engine.portfolio import DailyRiskState, PortfolioRiskManager
from engine.position_sizing import PositionSizingResult
from engine.runtime_models import MarketContext, RuntimeSignalStatus, TradeSignal
from engine.statistics import StatisticsEngine
from engine.tjr_models import TjrStatus
from engine.tjr_video_strategy import TJR_STRATEGY_IDS
from engine.trade_recap import TradeRecapEngine


@dataclass(frozen=True, slots=True)
class PaperAccountSnapshot:
    starting_balance: float
    available_balance: float
    realized_pnl: float
    unrealized_pnl: float
    daily_pnl: float
    open_risk: float
    remaining_daily_risk: float
    fees: float
    slippage: float
    open_positions: int
    closed_trades: int
    trades_today: int
    consecutive_losses: int


class ShadowStatus(str, Enum):
    REJECTED = "REJECTED"
    OBSERVING = "OBSERVING"
    ENTRY_ZONE_TOUCHED = "ENTRY_ZONE_TOUCHED"
    STOP_LEVEL_TOUCHED = "STOP_LEVEL_TOUCHED"
    TARGET_LEVEL_TOUCHED = "TARGET_LEVEL_TOUCHED"


@dataclass(frozen=True, slots=True)
class ShadowOrder:
    shadow_id: str
    sequence_id: str
    signal_id: str
    symbol: str
    direction: TradeDirection
    status: ShadowStatus
    created_at: int
    updated_at: int
    entry: float
    zone_lower: float
    zone_upper: float
    stop: float
    target: float
    quantity: float | None
    blockers: tuple[str, ...]
    last_candle_timestamp: int | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, object]) -> ShadowOrder:
        values = dict(payload)
        values["direction"] = TradeDirection(str(values["direction"]))
        values["status"] = ShadowStatus(str(values["status"]))
        raw_blockers = values.get("blockers", ())
        if not isinstance(raw_blockers, (list, tuple)):
            raise TypeError("Shadow-Blocker müssen eine Liste sein.")
        values["blockers"] = tuple(str(item) for item in raw_blockers)
        return cls(**values)  # type: ignore[arg-type]


class PaperLedger:
    def __init__(
        self,
        *,
        starting_balance: float,
        portfolio_config: PortfolioConfig,
        repository: AtlasRepository,
    ) -> None:
        self.starting_balance = starting_balance
        self.portfolio_config = portfolio_config
        self.repository = repository
        self.mark_prices: dict[str, float] = {}

    def update_mark(self, symbol: str, price: float) -> None:
        if price > 0:
            self.mark_prices[symbol] = price

    def snapshot(
        self,
        trades: tuple[PaperTrade, ...],
        daily_state: DailyRiskState,
    ) -> PaperAccountSnapshot:
        open_trades = tuple(trade for trade in trades if trade.is_open)
        realized = sum(trade.realized_pnl for trade in trades)
        unrealized = sum(self._unrealized(trade) for trade in open_trades)
        reserved_margin = sum(trade.margin for trade in open_trades)
        open_risk = sum(
            abs((trade.simulated_fill_price or trade.entry) - trade.execution_stop)
            * float(trade.remaining_quantity or 0.0)
            for trade in open_trades
        )
        daily_pnl = daily_state.realized_amount + unrealized
        daily_limit = min(
            self.starting_balance
            * self.portfolio_config.daily_loss_limit_percent
            / 100,
            self.portfolio_config.daily_loss_limit_amount,
        )
        remaining_daily_risk = max(
            0.0,
            daily_limit + min(0.0, daily_pnl) - open_risk,
        )
        snapshot = PaperAccountSnapshot(
            starting_balance=self.starting_balance,
            available_balance=self.starting_balance + realized - reserved_margin,
            realized_pnl=realized,
            unrealized_pnl=unrealized,
            daily_pnl=daily_pnl,
            open_risk=open_risk,
            remaining_daily_risk=remaining_daily_risk,
            fees=sum(
                (
                    trade.fees
                    if trade.fees > 0
                    else (
                        trade.estimated_costs
                        if trade.status != PaperTradeStatus.PENDING_ENTRY
                        else 0.0
                    )
                )
                for trade in trades
            ),
            slippage=sum(trade.slippage for trade in trades),
            open_positions=len(open_trades),
            closed_trades=sum(not trade.is_open for trade in trades),
            trades_today=daily_state.new_trades,
            consecutive_losses=daily_state.consecutive_losses,
        )
        self.repository.save_paper_account_snapshot(snapshot)
        return snapshot

    def _unrealized(self, trade: PaperTrade) -> float:
        if trade.status == PaperTradeStatus.PENDING_ENTRY:
            return 0.0
        price = self.mark_prices.get(
            trade.symbol,
            trade.simulated_fill_price or trade.entry,
        )
        fill = trade.simulated_fill_price or trade.entry
        factor = 1 if trade.direction == TradeDirection.LONG else -1
        quantity = float(trade.remaining_quantity or 0.0)
        return (price - fill) * factor * quantity


class PaperTradingCoordinator:
    """Shared PAPER/SHADOW/OKX_DEMO validation and reservation gate."""

    def __init__(
        self,
        *,
        mode: ExecutionMode,
        manager: PaperTradeManager,
        portfolio: PortfolioRiskManager,
        repository: AtlasRepository,
        starting_balance: float,
        portfolio_config: PortfolioConfig,
    ) -> None:
        if mode not in {
            ExecutionMode.PAPER,
            ExecutionMode.SHADOW,
            ExecutionMode.OKX_DEMO,
        }:
            raise ValueError(
                "PaperTradingCoordinator unterstützt PAPER, SHADOW oder OKX_DEMO."
            )
        self.mode = mode
        self.manager = manager
        self.portfolio = portfolio
        self.repository = repository
        self.recap_engine = TradeRecapEngine()
        self.statistics_engine = StatisticsEngine()
        self.ledger = PaperLedger(
            starting_balance=starting_balance,
            portfolio_config=portfolio_config,
            repository=repository,
        )
        self._shadow_orders = {
            item.shadow_id: item
            for payload in repository.load_shadow_order_payloads()
            if (item := self._restore_shadow(payload)) is not None
        }

    @property
    def enabled(self) -> bool:
        return self.mode == ExecutionMode.SHADOW or self.manager.enabled

    @property
    def broker(self):
        return self.manager.broker

    @property
    def monitor(self):
        return self.manager.monitor

    def open_trades(self) -> tuple[PaperTrade, ...]:
        return self.manager.open_trades() if self.mode != ExecutionMode.SHADOW else ()

    def all_trades(self) -> tuple[PaperTrade, ...]:
        return self.manager.all_trades()

    def shadow_orders(self) -> tuple[ShadowOrder, ...]:
        return tuple(
            sorted(
                self._shadow_orders.values(),
                key=lambda item: (item.created_at, item.shadow_id),
            )
        )

    def account_snapshot(self) -> PaperAccountSnapshot:
        return self.ledger.snapshot(
            self.manager.all_trades(),
            self.portfolio.daily_state,
        )

    async def submit_batch(
        self,
        items: tuple[tuple[TradeSignal, MarketContext], ...],
        timestamp: int,
    ) -> tuple[PaperTrade, ...]:
        contexts = {signal.signal_id: context for signal, context in items}
        ranked = self.portfolio.rank_signals(tuple(signal for signal, _ in items))
        opened: list[PaperTrade] = []
        for item in ranked:
            trade = await self.submit(
                item.signal,
                contexts[item.signal.signal_id],
                timestamp=timestamp,
            )
            if trade is not None:
                opened.append(trade)
        return tuple(opened)

    async def submit(
        self,
        signal: TradeSignal,
        context: MarketContext,
        *,
        timestamp: int,
    ) -> PaperTrade | None:
        blockers = self._blockers(signal, context, timestamp)
        context.execution_blockers = blockers
        if blockers:
            self._audit_decision(signal, timestamp, False, blockers)
            if self.mode == ExecutionMode.SHADOW:
                self._save_shadow(signal, timestamp, blockers)
            return None
        if self.mode == ExecutionMode.SHADOW:
            sizing = self._position_sizing(signal, context)
            self._save_shadow(signal, timestamp, (), quantity=sizing.quantity)
            self._audit_decision(signal, timestamp, True, ())
            return None
        reservation_id = self._reservation_id(signal.signal_id)
        if not self.repository.reserve_execution(
            reservation_id=reservation_id,
            sequence_id=signal.sequence_id,
            symbol=signal.symbol,
            mode=self.mode.value,
            payload={
                "signal_id": signal.signal_id,
                "sequence_id": signal.sequence_id,
                "symbol": signal.symbol,
            },
        ):
            blockers = ("PERSISTENT_SYMBOL_OR_SEQUENCE_RESERVATION_EXISTS",)
            context.execution_blockers = blockers
            self._audit_decision(signal, timestamp, False, blockers)
            return None
        trade = await self.manager.submit(signal, context, timestamp=timestamp)
        if trade is None:
            self.repository.update_execution_reservation(
                reservation_id,
                status="ERROR",
                payload={"reason": "PAPER_MANAGER_REJECTED"},
            )
            blockers = ("PAPER_MANAGER_REJECTED",)
            context.execution_blockers = blockers
            self._audit_decision(signal, timestamp, False, blockers)
            return None
        self.repository.update_execution_reservation(
            reservation_id,
            status="ACTIVE",
            payload=trade,
        )
        context.execution_blockers = ()
        self._audit_decision(signal, timestamp, True, ())
        self.repository.append_live_audit_event(
            event_type="PAPER_TRADE_ACCEPTED",
            payload={
                "market": signal.symbol,
                "sequence_id": signal.sequence_id,
                "trade_id": trade.trade_id,
                "new_state": trade.status.value,
                "reason_code": "FRESH_TRADE_READY_LOCAL_SIMULATION",
            },
        )
        if trade.status == PaperTradeStatus.ACTIVE:
            self.repository.append_live_audit_event(
                event_type="PAPER_SIMULATED_FILL",
                payload={
                    "market": signal.symbol,
                    "sequence_id": signal.sequence_id,
                    "trade_id": trade.trade_id,
                    "new_state": trade.status.value,
                    "reason_code": "LOCAL_MARKET_SIMULATION",
                },
            )
        self.account_snapshot()
        return trade

    async def process_candle(
        self,
        symbol: str,
        candle: Candle,
    ) -> tuple[PaperTrade, ...]:
        if not candle.is_closed:
            return ()
        self.ledger.update_mark(symbol, float(candle.close))
        if self.mode == ExecutionMode.SHADOW:
            self._update_shadow(symbol, candle)
            return ()
        before = {trade.trade_id: trade for trade in self.manager.open_trades()}
        updates = await self.manager.process_candle(symbol, candle)
        for trade in updates:
            previous = before.get(trade.trade_id)
            self.repository.append_live_audit_event(
                event_type=self._paper_event_type(trade),
                payload={
                    "market": trade.symbol,
                    "sequence_id": trade.sequence_id,
                    "trade_id": trade.trade_id,
                    "previous_state": (
                        previous.status.value if previous is not None else None
                    ),
                    "new_state": trade.status.value,
                    "reason_code": trade.close_reason or trade.reason,
                },
            )
            if trade.status not in OPEN_PAPER_STATUSES:
                self.repository.update_execution_reservation(
                    self._reservation_id(trade.signal_id),
                    status="CLOSED",
                    payload=trade,
                )
                self._persist_recap(trade)
        self.account_snapshot()
        return updates

    async def close(
        self,
        trade_id: str,
        *,
        timestamp: int,
        exit_price: float | None = None,
    ) -> PaperTrade:
        if self.mode == ExecutionMode.SHADOW:
            raise RuntimeError(
                "SHADOW besitzt keine Position, die geschlossen werden kann."
            )
        trade = await self.manager.close(
            trade_id,
            timestamp=timestamp,
            exit_price=exit_price,
        )
        self.repository.append_live_audit_event(
            event_type="PAPER_MANUAL_CLOSE",
            payload={
                "market": trade.symbol,
                "sequence_id": trade.sequence_id,
                "trade_id": trade.trade_id,
                "new_state": trade.status.value,
                "reason_code": trade.close_reason or trade.reason,
            },
        )
        self.repository.update_execution_reservation(
            self._reservation_id(trade.signal_id),
            status="CLOSED",
            payload=trade,
        )
        self._persist_recap(trade)
        self.account_snapshot()
        return trade

    def _reservation_id(self, signal_id: str) -> str:
        return sha256(
            f"execution|{self.mode.value}|{signal_id}".encode("utf-8")
        ).hexdigest()

    def _persist_recap(self, trade: PaperTrade) -> None:
        sequences = self.repository.load_tjr_sequence_payloads(trade.symbol)
        sequence_payload = next(
            (
                item
                for item in reversed(sequences)
                if item.get("sequence_id") == trade.sequence_id
            ),
            None,
        )
        recap = self.recap_engine.create(
            trade,
            sequence_payload=sequence_payload,
        )
        inserted = self.repository.save_trade_recap(
            recap_id=recap.recap_id,
            trade_id=recap.trade_id,
            sequence_id=recap.sequence_id,
            symbol=recap.symbol,
            closed_at=recap.closed_at,
            payload=recap,
        )
        if inserted:
            rows = self.repository.load_trade_recaps()
            aggregate = self.statistics_engine.calculate(rows)
            grouped: dict[str, list[dict[str, object]]] = {}
            for row in rows:
                closed_at = row.get("closed_at")
                if not isinstance(closed_at, (int, float)):
                    continue
                day = (
                    datetime.fromtimestamp(int(closed_at) / 1000, timezone.utc)
                    .date()
                    .isoformat()
                )
                grouped.setdefault(day, []).append(row)
            daily = {
                day: self.statistics_engine.calculate(items)
                for day, items in grouped.items()
            }
            self.repository.save_statistics(
                aggregate_id="ALL_CLOSED_TRADES",
                aggregate_payload=aggregate,
                daily_payloads=daily,
            )

    def _blockers(
        self,
        signal: TradeSignal,
        context: MarketContext,
        timestamp: int,
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        previous_freshness_status = context.freshness.status
        freshness = context.freshness_at(timestamp)
        if freshness.status != previous_freshness_status:
            self.repository.append_live_audit_event(
                event_type="FRESHNESS_CHANGED",
                payload={
                    "market": signal.symbol,
                    "sequence_id": signal.sequence_id,
                    "previous_state": previous_freshness_status.value,
                    "new_state": freshness.status.value,
                    "reason_code": freshness.reason,
                },
            )
        if freshness.status != FreshnessStatus.FRESH:
            blockers.append(freshness.status.value)
            if freshness.status == FreshnessStatus.RESTORED_STALE:
                blockers.append("RESTORED_STATE_IS_NOT_A_TRADE_APPROVAL")
        snapshot = context.snapshot_view()
        if snapshot is not None:
            blockers.extend(snapshot.blockers)
        result = snapshot.tjr_result if snapshot is not None else context.tjr_result
        if signal.strategy_id in TJR_STRATEGY_IDS:
            if result is None or result.status != TjrStatus.TRADE_READY:
                blockers.append("SETUP_NOT_TRADE_READY")
            if result is None or not result.session.is_tradable:
                blockers.append("SESSION_CLOSED")
        structured_ready = PaperTradeManager._context_is_trade_ready(
            signal,
            context,
            timestamp,
        )
        if not structured_ready:
            blockers.append("STRUCTURED_TRADE_PLAN_NOT_READY")
        else:
            sizing = self._position_sizing(signal, context)
            if not sizing.is_valid:
                blockers.append("POSITION_SIZING_INVALID")
            if (
                sizing.risk_percent
                > self.portfolio.config.max_risk_per_trade_percent + 1e-9
            ):
                blockers.append("POSITION_RISK_LIMIT_EXCEEDED")
        if self.repository.signal_exists(signal.signal_id):
            blockers.append("DUPLICATE_SIGNAL")
        if self.repository.has_paper_trade(signal.sequence_id):
            blockers.append("SEQUENCE_ALREADY_TRADED")
        portfolio = self.portfolio.evaluate(signal, self.manager.open_trades())
        blockers.extend(portfolio.reasons)
        return tuple(dict.fromkeys(blockers))

    def _save_shadow(
        self,
        signal: TradeSignal,
        timestamp: int,
        blockers: tuple[str, ...],
        *,
        quantity: float | None = None,
    ) -> None:
        status = ShadowStatus.REJECTED if blockers else ShadowStatus.OBSERVING
        shadow_id = sha256(
            f"shadow|{signal.sequence_id}|{signal.entry_event_id}".encode("utf-8")
        ).hexdigest()
        order = ShadowOrder(
            shadow_id=shadow_id,
            sequence_id=signal.sequence_id,
            signal_id=signal.signal_id,
            symbol=signal.symbol,
            direction=signal.direction,
            status=status,
            created_at=timestamp,
            updated_at=timestamp,
            entry=signal.requested_entry,
            zone_lower=signal.zone_lower,
            zone_upper=signal.zone_upper,
            stop=signal.execution_stop,
            target=signal.dynamic_target,
            quantity=quantity,
            blockers=blockers,
        )
        inserted = self.repository.save_shadow_order(
            shadow_id=shadow_id,
            sequence_id=signal.sequence_id,
            symbol=signal.symbol,
            status=status.value,
            payload=order,
        )
        if inserted:
            self._shadow_orders[shadow_id] = order
        self.repository.register_signal(
            signal_id=signal.signal_id,
            sequence_id=signal.sequence_id,
            entry_event_id=signal.entry_event_id,
            symbol=signal.symbol,
            direction=signal.direction.value,
            status=(
                RuntimeSignalStatus.REJECTED.value
                if blockers
                else RuntimeSignalStatus.ACCEPTED.value
            ),
            validation_hash=signal.validation_hash,
            payload=signal,
        )

    @staticmethod
    def _position_sizing(
        signal: TradeSignal,
        context: MarketContext,
    ) -> PositionSizingResult:
        if signal.strategy_id in TJR_STRATEGY_IDS:
            atlas_config = context.atlas.config
            if atlas_config is None:
                raise RuntimeError("TJR-Strategie benötigt eine Atlas-Konfiguration.")
            cost_rate = (
                2 * atlas_config.costs.taker_fee_rate
                + atlas_config.costs.spread_rate
                + 2 * atlas_config.costs.slippage_rate
            )
            return context.atlas.position_sizing_engine.calculate(
                entry=signal.requested_entry,
                stop=signal.execution_stop,
                estimated_cost_rate=cost_rate,
            )
        return context.atlas.position_size()

    def _update_shadow(self, symbol: str, candle: Candle) -> None:
        timestamp = int(candle.timestamp)
        for shadow_id, order in tuple(self._shadow_orders.items()):
            if (
                order.symbol != symbol
                or order.status == ShadowStatus.REJECTED
                or order.last_candle_timestamp is not None
                and timestamp <= order.last_candle_timestamp
            ):
                continue
            event_status = self._shadow_touch(order, candle)
            updated = replace(
                order,
                status=event_status or order.status,
                updated_at=timestamp,
                last_candle_timestamp=timestamp,
            )
            self._shadow_orders[shadow_id] = updated
            self.repository.update_shadow_order(
                shadow_id,
                status=updated.status.value,
                payload=updated,
            )
            event_type = (
                event_status.value if event_status is not None else "MARKET_OBSERVED"
            )
            event_id = sha256(
                f"{shadow_id}|{event_type}|{timestamp}".encode("utf-8")
            ).hexdigest()
            self.repository.record_shadow_event(
                event_id=event_id,
                shadow_id=shadow_id,
                event_type=event_type,
                timestamp=timestamp,
                payload={
                    "close": float(candle.close),
                    "high": float(candle.high),
                    "low": float(candle.low),
                },
            )
            self.repository.append_live_audit_event(
                event_type=f"SHADOW_{event_type}",
                payload={
                    "market": order.symbol,
                    "sequence_id": order.sequence_id,
                    "previous_state": order.status.value,
                    "new_state": updated.status.value,
                    "reason_code": "HYPOTHETICAL_MARKET_DEVELOPMENT",
                },
            )

    @staticmethod
    def _shadow_touch(order: ShadowOrder, candle: Candle) -> ShadowStatus | None:
        if (
            order.zone_lower <= float(candle.high)
            and float(candle.low) <= order.zone_upper
        ):
            return ShadowStatus.ENTRY_ZONE_TOUCHED
        if order.direction == TradeDirection.LONG:
            if float(candle.low) <= order.stop:
                return ShadowStatus.STOP_LEVEL_TOUCHED
            if float(candle.high) >= order.target:
                return ShadowStatus.TARGET_LEVEL_TOUCHED
        else:
            if float(candle.high) >= order.stop:
                return ShadowStatus.STOP_LEVEL_TOUCHED
            if float(candle.low) <= order.target:
                return ShadowStatus.TARGET_LEVEL_TOUCHED
        return None

    def _audit_decision(
        self,
        signal: TradeSignal,
        timestamp: int,
        accepted: bool,
        blockers: tuple[str, ...],
    ) -> None:
        self.repository.append_live_audit_event(
            event_type=(
                "PAPER_TRADE_VALIDATED"
                if accepted and self.mode == ExecutionMode.PAPER
                else (
                    "SHADOW_ORDER_ACCEPTED"
                    if accepted
                    else f"{self.mode.value}_TRADE_REJECTED"
                )
            ),
            payload={
                "market": signal.symbol,
                "sequence_id": signal.sequence_id,
                "reason_code": ",".join(blockers) if blockers else "VALIDATED",
                "timestamp": timestamp,
                "blockers": blockers,
            },
        )
        if accepted:
            return
        blocker_text = " | ".join(blockers).lower()
        event_types: list[str] = []
        if "restored_stale" in blocker_text:
            event_types.append("RESTORED_STATE_BLOCKED")
        if "session_closed" in blocker_text:
            event_types.append("SESSION_CLOSED_BLOCKED")
        if "täglich" in blocker_text or "tag" in blocker_text:
            event_types.append("DAILY_LIMIT_BLOCKED")
        for event_type in event_types:
            self.repository.append_live_audit_event(
                event_type=event_type,
                payload={
                    "market": signal.symbol,
                    "sequence_id": signal.sequence_id,
                    "reason_code": ",".join(blockers),
                    "timestamp": timestamp,
                },
            )

    @staticmethod
    def _paper_event_type(trade: PaperTrade) -> str:
        if trade.status in {PaperTradeStatus.STOPPED, PaperTradeStatus.INVALIDATED}:
            return "PAPER_STOP"
        if trade.status in {PaperTradeStatus.TARGET_HIT, PaperTradeStatus.CLOSED_TP2}:
            return "PAPER_TARGET"
        if trade.status in {PaperTradeStatus.PARTIAL_TP, PaperTradeStatus.TP1_HIT}:
            return "PAPER_PARTIAL_FILL"
        if trade.status == PaperTradeStatus.ACTIVE:
            return "PAPER_SIMULATED_FILL"
        return "PAPER_TRADE_UPDATED"

    @staticmethod
    def _restore_shadow(payload: dict[str, object]) -> ShadowOrder | None:
        try:
            return ShadowOrder.from_mapping(payload)
        except (KeyError, TypeError, ValueError):
            return None
