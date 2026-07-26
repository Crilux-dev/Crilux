from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Protocol

from engine.configuration import ManagementConfig, PaperConfig
from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryStatus
from engine.freshness import FreshnessStatus
from engine.market.candle import Candle
from engine.notifications import Notification, Notifier, NullNotifier
from engine.paper_trading import (
    OPEN_PAPER_STATUSES,
    PaperEntryMode,
    PaperTrade,
    PaperTradeStatus,
    PartialTarget,
)
from engine.persistence import AtlasRepository
from engine.portfolio import PortfolioRiskManager
from engine.position_sizing import PositionSizingResult
from engine.risk import RiskStatus
from engine.runtime_models import MarketContext, RuntimeSignalStatus, TradeSignal
from engine.setup_sequence import SetupSequenceEngine
from engine.setup_state import SetupState
from engine.take_profit import TakeProfitStatus
from engine.tjr_video_strategy import TJR_STRATEGY_IDS
from engine.trade_plan_validation import ValidationStatus


class BrokerProtocol(Protocol):
    def create_trade(
        self,
        signal: TradeSignal,
        sizing: PositionSizingResult,
        timestamp: int,
    ) -> PaperTrade: ...


class PositionMonitorProtocol(Protocol):
    def update(
        self, trade: PaperTrade, candle: Candle
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]: ...

    def manual_close(
        self,
        trade: PaperTrade,
        *,
        timestamp: int,
        exit_price: float | None = None,
    ) -> tuple[PaperTrade, PaperTradeEvent]: ...


class DisabledLiveBroker:
    """Nicht verwendbarer Platzhalter; jede Ausführung ist hart gesperrt."""

    def create_trade(
        self,
        signal: TradeSignal,
        sizing: PositionSizingResult,
        timestamp: int,
    ) -> PaperTrade:
        del signal, sizing, timestamp
        raise RuntimeError("Live-Orderausführung ist in Atlas fest deaktiviert.")


@dataclass(frozen=True, slots=True)
class PaperTradeEvent:
    event_id: str
    trade_id: str
    event_type: str
    timestamp: int
    message: str
    intrabar_ambiguity: bool = False
    fill_price: float | None = None
    fill_quantity: float | None = None


class PaperBroker:
    """Erzeugt ausschließlich lokale Paper-Positionen."""

    def __init__(
        self,
        *,
        config: PaperConfig,
        management: ManagementConfig,
        cost_engine: TradingCostEngine,
        slippage_rate: float,
    ) -> None:
        self.config = config
        self.management = management
        self.cost_engine = cost_engine
        self.slippage_rate = max(0.0, slippage_rate)

    def create_trade(
        self,
        signal: TradeSignal,
        sizing: PositionSizingResult,
        timestamp: int,
    ) -> PaperTrade:
        if (
            not sizing.is_valid
            or sizing.quantity is None
            or sizing.nominal_position_value is None
            or sizing.margin is None
            or sizing.leverage is None
        ):
            raise ValueError("PaperBroker benötigt eine gültige Positionsgröße.")
        is_tjr = signal.strategy_id in TJR_STRATEGY_IDS
        mode = (
            PaperEntryMode.MARKET_SIMULATION
            if is_tjr
            else PaperEntryMode(self.config.entry_mode)
        )
        requested_entry = self._requested_entry(signal, mode)
        market_fill = mode == PaperEntryMode.MARKET_SIMULATION
        fill_price = (
            self._with_slippage(requested_entry, signal.direction)
            if market_fill
            else None
        )
        status = (
            PaperTradeStatus.ACTIVE if market_fill else PaperTradeStatus.PENDING_ENTRY
        )
        effective_entry = fill_price or requested_entry
        estimate = self.cost_engine.estimate(
            entry=effective_entry,
            stop=signal.execution_stop,
            target=signal.dynamic_target,
        )
        if estimate is None:
            raise ValueError("Paper-Handelskosten konnten nicht geschätzt werden.")
        partial_targets = self._partial_targets(signal, effective_entry)
        trade_id = sha256(
            f"paper|{signal.signal_id}|{timestamp}".encode("utf-8")
        ).hexdigest()
        slippage = (
            abs(fill_price - requested_entry) * sizing.quantity
            if fill_price is not None
            else 0.0
        )
        return PaperTrade(
            trade_id=trade_id,
            signal_id=signal.signal_id,
            sequence_id=signal.sequence_id,
            symbol=signal.symbol,
            direction=signal.direction,
            status=status,
            opened_at=timestamp,
            updated_at=timestamp,
            entry=effective_entry,
            requested_entry=requested_entry,
            simulated_fill_price=fill_price,
            actual_fill=fill_price,
            entry_timestamp=timestamp if market_fill else None,
            entry_model=signal.entry_model,
            entry_mode=mode,
            execution_stop=signal.execution_stop,
            setup_invalidation=signal.setup_invalidation,
            target=signal.dynamic_target,
            minimum_target=signal.minimum_target,
            dynamic_target=signal.dynamic_target,
            partial_targets=partial_targets,
            quantity=sizing.quantity,
            remaining_quantity=sizing.quantity,
            notional_value=sizing.nominal_position_value,
            margin=sizing.margin,
            leverage=sizing.leverage,
            gross_rr=signal.gross_rr,
            net_rr=signal.net_rr,
            estimated_cost_points_per_unit=estimate.estimated_total_cost_points,
            estimated_costs=(estimate.estimated_total_cost_points * sizing.quantity),
            risk_percent=sizing.risk_percent,
            slippage=slippage,
            expires_at=(
                timestamp + self.config.pending_entry_expiry_minutes * 60_000
                if not market_fill
                else None
            ),
            reason=(
                "TJR-Reaktionsschluss mit lokaler Slippage-Simulation ausgeführt."
                if is_tjr
                else (
                    "Paper-Market-Simulation lokal ausgeführt."
                    if market_fill
                    else "Paper-Limit wartet auf eine zukünftige abgeschlossene Kerze."
                )
            ),
            strategy_id=signal.strategy_id,
            planned_entry=signal.planned_entry,
            confirmation_candle_time=signal.confirmation_candle_time,
            tp1=signal.tp1,
            tp2=signal.tp2,
            execution_mode="LOCAL_PAPER",
            move_stop_to_break_even=signal.move_stop_to_break_even,
        )

    def fill_price(self, trade: PaperTrade, candle: Candle) -> float | None:
        requested = float(trade.requested_entry or trade.entry)
        candidate = self._with_slippage(requested, trade.direction)
        if not float(candle.low) <= candidate <= float(candle.high):
            return None
        return candidate

    def _requested_entry(
        self,
        signal: TradeSignal,
        mode: PaperEntryMode,
    ) -> float:
        if mode == PaperEntryMode.LIMIT_AT_FVG_MIDDLE:
            return (signal.zone_lower + signal.zone_upper) / 2
        if mode == PaperEntryMode.LIMIT_AT_ZONE_EDGE:
            return (
                signal.zone_lower
                if signal.direction == TradeDirection.LONG
                else signal.zone_upper
            )
        return signal.requested_entry

    def _with_slippage(
        self,
        price: float,
        direction: TradeDirection,
    ) -> float:
        if not self.config.use_slippage:
            return price
        factor = (
            1 + self.slippage_rate
            if direction == TradeDirection.LONG
            else 1 - self.slippage_rate
        )
        return price * factor

    def _partial_targets(
        self,
        signal: TradeSignal,
        entry: float,
    ) -> tuple[PartialTarget, ...]:
        if signal.strategy_id in TJR_STRATEGY_IDS:
            if signal.tp1 is None:
                return ()
            risk = abs(entry - signal.execution_stop)
            r_multiple = abs(signal.tp1 - entry) / risk if risk > 0 else 0.0
            return (
                PartialTarget(
                    price=signal.tp1,
                    close_percent=50.0,
                    r_multiple=r_multiple,
                ),
            )
        if not self.management.partial_take_profits_enabled:
            return ()
        risk = abs(entry - signal.execution_stop)
        factor = 1 if signal.direction == TradeDirection.LONG else -1
        candidates = (
            (
                entry + factor * risk * self.management.tp1_r,
                self.management.tp1_close_percent,
                self.management.tp1_r,
            ),
            (
                entry + factor * risk * self.management.tp2_r,
                self.management.tp2_close_percent,
                self.management.tp2_r,
            ),
        )
        valid: list[PartialTarget] = []
        for price, close_percent, r_multiple in candidates:
            before_main = (
                price < signal.dynamic_target
                if signal.direction == TradeDirection.LONG
                else price > signal.dynamic_target
            )
            if before_main:
                valid.append(
                    PartialTarget(
                        price=price,
                        close_percent=close_percent,
                        r_multiple=r_multiple,
                    )
                )
        return tuple(valid)


class PositionMonitor:
    """Verarbeitet jeden Trade ausschließlich mit neuen abgeschlossenen 1m-Kerzen."""

    def __init__(
        self,
        *,
        broker: PaperBroker,
        management: ManagementConfig,
    ) -> None:
        self.broker = broker
        self.management = management

    def update(
        self,
        trade: PaperTrade,
        candle: Candle,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        if not trade.is_open or not candle.is_closed:
            return trade, ()
        timestamp = SetupSequenceEngine.normalize_timestamp(candle.timestamp)
        reference = trade.last_processed_candle_timestamp or trade.opened_at
        if timestamp <= reference:
            return trade, ()
        if trade.status == PaperTradeStatus.PENDING_ENTRY:
            return self._update_pending(trade, candle, timestamp)
        if trade.strategy_id in TJR_STRATEGY_IDS:
            return self._update_tjr_active(trade, candle, timestamp)
        return self._update_active(trade, candle, timestamp)

    def _update_tjr_active(
        self,
        trade: PaperTrade,
        candle: Candle,
        timestamp: int,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        stop_hit = self._level_hit(
            trade.direction, candle, trade.execution_stop, adverse=True
        )
        tp2 = trade.tp2 or trade.target
        tp2_hit = self._level_hit(trade.direction, candle, tp2, adverse=False)
        if stop_hit:
            status = (
                PaperTradeStatus.BREAK_EVEN_EXIT
                if trade.break_even_activated
                else PaperTradeStatus.STOPPED
            )
            reason = (
                "TJR-Restposition am Break-even beendet."
                if trade.break_even_activated
                else "TJR-Execution-Stop erreicht."
            )
            closed = self._close(
                trade,
                status=status,
                exit_price=trade.execution_stop,
                timestamp=timestamp,
                reason=reason,
                intrabar_ambiguity=tp2_hit,
            )
            return closed, (
                self._event(
                    closed,
                    status.name,
                    timestamp,
                    reason,
                    intrabar_ambiguity=tp2_hit,
                ),
            )
        if self._level_hit(
            trade.direction, candle, trade.setup_invalidation, adverse=True
        ):
            closed = self._close(
                trade,
                status=PaperTradeStatus.INVALIDATED,
                exit_price=trade.setup_invalidation,
                timestamp=timestamp,
                reason="TJR-Setup-Invalidation erreicht.",
            )
            return closed, (
                self._event(closed, "INVALIDATED", timestamp, closed.reason),
            )

        updated = trade
        events: tuple[PaperTradeEvent, ...] = ()
        partial = next((item for item in trade.partial_targets if not item.hit), None)
        if partial is not None and self._level_hit(
            trade.direction, candle, partial.price, adverse=False
        ):
            close_quantity = min(
                float(trade.remaining_quantity or 0.0),
                trade.quantity * partial.close_percent / 100,
            )
            pnl = self._net_pnl(trade, partial.price, close_quantity)
            fill = trade.simulated_fill_price or trade.entry
            factor = 1 if trade.direction == TradeDirection.LONG else -1
            gross = (partial.price - fill) * factor * close_quantity
            hit = replace(partial, hit=True, hit_at=timestamp)
            updated = replace(
                trade,
                status=PaperTradeStatus.TP1_HIT,
                partial_targets=tuple(
                    hit if item is partial else item for item in trade.partial_targets
                ),
                remaining_quantity=float(trade.remaining_quantity or 0.0)
                - close_quantity,
                realized_pnl=trade.realized_pnl + pnl,
                realized_gross_pnl=trade.realized_gross_pnl + gross,
                execution_stop=(
                    fill
                    + (
                        trade.estimated_cost_points_per_unit
                        if trade.direction == TradeDirection.LONG
                        else -trade.estimated_cost_points_per_unit
                    )
                    if trade.move_stop_to_break_even
                    else trade.execution_stop
                ),
                break_even_activated=trade.move_stop_to_break_even,
                updated_at=timestamp,
                reason="TP1 erreicht; 50 % geschlossen und Stop auf Break-even.",
            )
            updated = replace(
                updated,
                realized_r=self._realized_r(updated, updated.realized_pnl),
            )
            events = (
                self._event(
                    updated,
                    "TP1_HIT",
                    timestamp,
                    updated.reason,
                    fill_price=partial.price,
                    fill_quantity=close_quantity,
                ),
            )
        if tp2_hit:
            closed = self._close(
                updated,
                status=PaperTradeStatus.CLOSED_TP2,
                exit_price=tp2,
                timestamp=timestamp,
                reason="TJR-TP2 erreicht; Restposition geschlossen.",
            )
            return closed, (
                *events,
                self._event(closed, "CLOSED_TP2", timestamp, closed.reason),
            )
        if (
            self.management.time_stop_enabled
            and updated.entry_timestamp is not None
            and timestamp - updated.entry_timestamp
            >= self.management.max_trade_duration_minutes * 60_000
        ):
            closed = self._close(
                updated,
                status=PaperTradeStatus.EXPIRED,
                exit_price=float(candle.close),
                timestamp=timestamp,
                reason="TJR-Trade ist am konfigurierten Time-Stop abgelaufen.",
            )
            return closed, (
                *events,
                self._event(closed, "EXPIRED", timestamp, closed.reason),
            )
        return (
            replace(
                updated,
                updated_at=timestamp,
                last_processed_candle_timestamp=timestamp,
            ),
            events,
        )

    def manual_close(
        self,
        trade: PaperTrade,
        *,
        timestamp: int,
        exit_price: float | None = None,
    ) -> tuple[PaperTrade, PaperTradeEvent]:
        if trade.status == PaperTradeStatus.PENDING_ENTRY:
            updated = replace(
                trade,
                status=PaperTradeStatus.CANCELLED,
                updated_at=timestamp,
                closed_at=timestamp,
                close_reason="Ausstehender Paper-Entry wurde manuell abgebrochen.",
                reason="Ausstehender Paper-Entry wurde manuell abgebrochen.",
                last_processed_candle_timestamp=timestamp,
            )
            return updated, self._event(
                updated,
                "CANCELLED",
                timestamp,
                updated.reason,
            )
        price = exit_price or trade.simulated_fill_price or trade.entry
        updated = self._close(
            trade,
            status=PaperTradeStatus.CLOSED,
            exit_price=price,
            timestamp=timestamp,
            reason="Paper-Trade wurde manuell geschlossen.",
        )
        return updated, self._event(updated, "CANCELLED", timestamp, updated.reason)

    def _update_pending(
        self,
        trade: PaperTrade,
        candle: Candle,
        timestamp: int,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        if trade.expires_at is not None and timestamp >= trade.expires_at:
            updated = replace(
                trade,
                status=PaperTradeStatus.EXPIRED,
                updated_at=timestamp,
                closed_at=timestamp,
                close_reason="Paper-Entry ist ohne Fill abgelaufen.",
                reason="Paper-Entry ist ohne Fill abgelaufen.",
                last_processed_candle_timestamp=timestamp,
            )
            return updated, (
                self._event(updated, "EXPIRED", timestamp, updated.reason),
            )
        invalidation_hit = self._level_hit(
            trade.direction,
            candle,
            trade.setup_invalidation,
            adverse=True,
        )
        target_hit = self._level_hit(
            trade.direction,
            candle,
            trade.target,
            adverse=False,
        )
        if invalidation_hit:
            updated = replace(
                trade,
                status=PaperTradeStatus.INVALIDATED,
                updated_at=timestamp,
                closed_at=timestamp,
                close_reason="Setup-Invalidation wurde vor dem Fill verletzt.",
                reason="Setup-Invalidation wurde vor dem Fill verletzt.",
                intrabar_ambiguity=target_hit,
                last_processed_candle_timestamp=timestamp,
            )
            return updated, (
                self._event(
                    updated,
                    "INVALIDATED",
                    timestamp,
                    updated.reason,
                    intrabar_ambiguity=target_hit,
                ),
            )
        if target_hit:
            updated = replace(
                trade,
                status=PaperTradeStatus.CANCELLED,
                updated_at=timestamp,
                closed_at=timestamp,
                close_reason="Ziel wurde vor einem regelkonformen Fill erreicht.",
                reason="Ziel wurde vor einem regelkonformen Fill erreicht.",
                last_processed_candle_timestamp=timestamp,
            )
            return updated, (self._event(updated, "MISSED", timestamp, updated.reason),)
        fill = self.broker.fill_price(trade, candle)
        if fill is None:
            return (
                replace(
                    trade,
                    updated_at=timestamp,
                    last_processed_candle_timestamp=timestamp,
                ),
                (),
            )
        slippage = (
            abs(fill - float(trade.requested_entry or trade.entry)) * trade.quantity
        )
        updated = replace(
            trade,
            status=PaperTradeStatus.ACTIVE,
            entry=fill,
            simulated_fill_price=fill,
            entry_timestamp=timestamp,
            updated_at=timestamp,
            slippage=slippage,
            last_processed_candle_timestamp=timestamp,
            reason="Paper-Limit wurde auf einer neuen abgeschlossenen Kerze gefüllt.",
        )
        filled_event = self._event(updated, "FILLED", timestamp, updated.reason)
        stop_hit = self._level_hit(
            updated.direction,
            candle,
            updated.execution_stop,
            adverse=True,
        )
        if stop_hit and self.broker.config.conservative_fill:
            stopped = self._close(
                updated,
                status=PaperTradeStatus.STOPPED,
                exit_price=updated.execution_stop,
                timestamp=timestamp,
                reason=(
                    "Entry und Stop lagen in derselben Kerze; konservativ wurde "
                    "der Stop als Folge angenommen."
                ),
                intrabar_ambiguity=True,
            )
            return stopped, (
                filled_event,
                self._event(
                    stopped,
                    "STOPPED",
                    timestamp,
                    stopped.reason,
                    intrabar_ambiguity=True,
                ),
            )
        return updated, (filled_event,)

    def _update_active(
        self,
        trade: PaperTrade,
        candle: Candle,
        timestamp: int,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        stop_hit = self._level_hit(
            trade.direction,
            candle,
            trade.execution_stop,
            adverse=True,
        )
        target_hit = self._level_hit(
            trade.direction,
            candle,
            trade.target,
            adverse=False,
        )
        if stop_hit:
            ambiguity = target_hit
            updated = self._close(
                trade,
                status=PaperTradeStatus.STOPPED,
                exit_price=trade.execution_stop,
                timestamp=timestamp,
                reason="Execution-Stop im Paper-Modus erreicht.",
                intrabar_ambiguity=ambiguity,
            )
            return updated, (
                self._event(
                    updated,
                    "STOPPED",
                    timestamp,
                    updated.reason,
                    intrabar_ambiguity=ambiguity,
                ),
            )
        invalidation_hit = self._level_hit(
            trade.direction,
            candle,
            trade.setup_invalidation,
            adverse=True,
        )
        if invalidation_hit:
            updated = self._close(
                trade,
                status=PaperTradeStatus.INVALIDATED,
                exit_price=trade.setup_invalidation,
                timestamp=timestamp,
                reason="Setup-Invalidation im Paper-Modus erreicht.",
            )
            return updated, (
                self._event(updated, "INVALIDATED", timestamp, updated.reason),
            )

        updated, events = self._apply_partial_targets(trade, candle, timestamp)
        if target_hit:
            closed = self._close(
                updated,
                status=PaperTradeStatus.TARGET_HIT,
                exit_price=updated.target,
                timestamp=timestamp,
                reason="Dynamisches Hauptziel im Paper-Modus erreicht.",
            )
            return closed, (
                *events,
                self._event(closed, "TARGET_HIT", timestamp, closed.reason),
            )

        if (
            self.management.time_stop_enabled
            and updated.entry_timestamp is not None
            and timestamp - updated.entry_timestamp
            >= self.management.max_trade_duration_minutes * 60_000
        ):
            exit_price = float(candle.close)
            closed = self._close(
                updated,
                status=PaperTradeStatus.EXPIRED,
                exit_price=exit_price,
                timestamp=timestamp,
                reason="Paper-Time-Stop wurde erreicht.",
            )
            return closed, (
                *events,
                self._event(closed, "TIME_STOP", timestamp, closed.reason),
            )

        updated, management_events = self._apply_management(updated, candle, timestamp)
        updated = replace(
            updated,
            updated_at=timestamp,
            last_processed_candle_timestamp=timestamp,
        )
        return updated, (*events, *management_events)

    def _apply_partial_targets(
        self,
        trade: PaperTrade,
        candle: Candle,
        timestamp: int,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        updated = trade
        events: list[PaperTradeEvent] = []
        targets: list[PartialTarget] = []
        remaining = float(updated.remaining_quantity or 0.0)
        for partial in updated.partial_targets:
            if partial.hit or not self._level_hit(
                updated.direction,
                candle,
                partial.price,
                adverse=False,
            ):
                targets.append(partial)
                continue
            close_quantity = min(
                remaining,
                updated.quantity * partial.close_percent / 100,
            )
            pnl = self._net_pnl(updated, partial.price, close_quantity)
            fill = updated.simulated_fill_price or updated.entry
            factor = 1 if updated.direction == TradeDirection.LONG else -1
            gross_pnl = (partial.price - fill) * factor * close_quantity
            remaining -= close_quantity
            total_pnl = updated.realized_pnl + pnl
            total_gross_pnl = updated.realized_gross_pnl + gross_pnl
            total_r = self._realized_r(updated, total_pnl)
            hit = replace(partial, hit=True, hit_at=timestamp)
            targets.append(hit)
            updated = replace(
                updated,
                status=PaperTradeStatus.PARTIAL_TP,
                remaining_quantity=remaining,
                realized_pnl=total_pnl,
                realized_gross_pnl=total_gross_pnl,
                realized_r=total_r,
                partial_targets=tuple(
                    (*targets, *updated.partial_targets[len(targets) :])
                ),
            )
            events.append(
                self._event(
                    updated,
                    "PARTIAL_TP",
                    timestamp,
                    f"Teilziel {partial.r_multiple:.2f}R erreicht.",
                    fill_price=partial.price,
                    fill_quantity=close_quantity,
                )
            )
        return updated, tuple(events)

    def _apply_management(
        self,
        trade: PaperTrade,
        candle: Candle,
        timestamp: int,
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        updated = trade
        events: list[PaperTradeEvent] = []
        fill = updated.simulated_fill_price or updated.entry
        original_stop = updated.original_execution_stop or updated.execution_stop
        risk = abs(fill - original_stop)
        break_even_level = (
            fill + risk * self.management.break_even_after_r
            if updated.direction == TradeDirection.LONG
            else fill - risk * self.management.break_even_after_r
        )
        if (
            self.management.break_even_enabled
            and not updated.break_even_activated
            and self._level_hit(
                updated.direction,
                candle,
                break_even_level,
                adverse=False,
            )
        ):
            updated = replace(
                updated,
                status=PaperTradeStatus.BREAK_EVEN,
                execution_stop=fill,
                break_even_activated=True,
            )
            events.append(
                self._event(
                    updated,
                    "BREAK_EVEN",
                    timestamp,
                    "Execution-Stop wurde für zukünftige Kerzen auf Break-even gesetzt.",
                )
            )
        if self.management.trailing_enabled:
            points = (
                *updated.recent_candle_points,
                (timestamp, float(candle.high), float(candle.low)),
            )[-3:]
            updated = replace(updated, recent_candle_points=points)
            if len(points) == 3:
                previous, middle, current = points
                swing_confirmed = (
                    middle[2] < previous[2] and middle[2] < current[2]
                    if updated.direction == TradeDirection.LONG
                    else middle[1] > previous[1] and middle[1] > current[1]
                )
                candidate = (
                    middle[2] if updated.direction == TradeDirection.LONG else middle[1]
                )
                improved = (
                    candidate > updated.execution_stop
                    if updated.direction == TradeDirection.LONG
                    else candidate < updated.execution_stop
                )
                if swing_confirmed and improved:
                    updated = replace(
                        updated,
                        status=PaperTradeStatus.TRAILING,
                        execution_stop=candidate,
                        trailing_activated=True,
                    )
                    events.append(
                        self._event(
                            updated,
                            "TRAILING",
                            timestamp,
                            "Bestätigter 1m-Swing aktualisiert den Stop ab der nächsten Kerze.",
                        )
                    )
        return updated, tuple(events)

    def _close(
        self,
        trade: PaperTrade,
        *,
        status: PaperTradeStatus,
        exit_price: float,
        timestamp: int,
        reason: str,
        intrabar_ambiguity: bool = False,
    ) -> PaperTrade:
        remaining = float(trade.remaining_quantity or 0.0)
        final_pnl = self._net_pnl(trade, exit_price, remaining)
        realized_pnl = trade.realized_pnl + final_pnl
        realized_r = self._realized_r(trade, realized_pnl)
        fill = trade.simulated_fill_price or trade.entry
        factor = 1 if trade.direction == TradeDirection.LONG else -1
        gross_per_unit = (exit_price - fill) * factor
        realized_gross_pnl = trade.realized_gross_pnl + gross_per_unit * remaining
        return replace(
            trade,
            status=status,
            updated_at=timestamp,
            closed_at=timestamp,
            close_reason=reason,
            exit_price=exit_price,
            exit_timestamp=timestamp,
            gross_pnl_points=realized_gross_pnl,
            net_pnl_points=realized_pnl,
            r_multiple=realized_r,
            realized_pnl=realized_pnl,
            realized_gross_pnl=realized_gross_pnl,
            realized_r=realized_r,
            remaining_quantity=0.0,
            fees=trade.estimated_costs,
            intrabar_ambiguity=intrabar_ambiguity,
            last_processed_candle_timestamp=timestamp,
            reason=reason,
        )

    @staticmethod
    def _level_hit(
        direction: TradeDirection,
        candle: Candle,
        level: float,
        *,
        adverse: bool,
    ) -> bool:
        if direction == TradeDirection.LONG:
            return (
                float(candle.low) <= level if adverse else float(candle.high) >= level
            )
        return float(candle.high) >= level if adverse else float(candle.low) <= level

    @staticmethod
    def _net_pnl(trade: PaperTrade, exit_price: float, quantity: float) -> float:
        if quantity <= 0:
            return 0.0
        fill = trade.simulated_fill_price or trade.entry
        factor = 1 if trade.direction == TradeDirection.LONG else -1
        gross = (exit_price - fill) * factor * quantity
        costs = trade.estimated_cost_points_per_unit * quantity
        return gross - costs

    @staticmethod
    def _realized_r(trade: PaperTrade, pnl: float) -> float:
        fill = trade.simulated_fill_price or trade.entry
        original_stop = trade.original_execution_stop or trade.execution_stop
        initial_risk = abs(fill - original_stop) * trade.quantity
        return pnl / initial_risk if initial_risk > 0 else 0.0

    @staticmethod
    def _event(
        trade: PaperTrade,
        event_type: str,
        timestamp: int,
        message: str,
        *,
        intrabar_ambiguity: bool = False,
        fill_price: float | None = None,
        fill_quantity: float | None = None,
    ) -> PaperTradeEvent:
        event_id = sha256(
            f"{trade.trade_id}|{event_type}|{timestamp}|{message}".encode("utf-8")
        ).hexdigest()
        return PaperTradeEvent(
            event_id=event_id,
            trade_id=trade.trade_id,
            event_type=event_type,
            timestamp=timestamp,
            message=message,
            intrabar_ambiguity=intrabar_ambiguity,
            fill_price=fill_price,
            fill_quantity=fill_quantity,
        )


class PaperTradeManager:
    """Dedupliziert, eröffnet, überwacht und persistiert mehrere Paper-Trades."""

    def __init__(
        self,
        *,
        broker: BrokerProtocol,
        monitor: PositionMonitorProtocol,
        portfolio: PortfolioRiskManager,
        repository: AtlasRepository,
        notifier: Notifier | None = None,
        enabled: bool = True,
    ) -> None:
        self.broker = broker
        self.monitor = monitor
        self.portfolio = portfolio
        self.repository = repository
        self.notifier = notifier or NullNotifier()
        self.enabled = enabled
        self._lock = asyncio.Lock()
        self._trades: dict[str, PaperTrade] = {}
        self.restore()

    def restore(self) -> tuple[PaperTrade, ...]:
        payloads = self.repository.load_paper_trade_payloads(
            statuses=tuple(status.value for status in OPEN_PAPER_STATUSES)
        )
        restored_items: list[PaperTrade] = []
        sequence_ids: set[str] = set()
        for payload in payloads:
            try:
                trade = PaperTrade.from_mapping(payload)
                self._validate_restored_trade(trade)
                if trade.sequence_id in sequence_ids:
                    raise ValueError("Doppelte Sequence-ID im Restore.")
            except (KeyError, TypeError, ValueError) as error:
                self.notifier.notify(
                    Notification(
                        "RESTORE_REJECTED",
                        str(error),
                        str(payload.get("symbol", "unknown")),
                    )
                )
                continue
            sequence_ids.add(trade.sequence_id)
            restored_items.append(trade)
        restored = tuple(restored_items)
        self._trades = {trade.trade_id: trade for trade in restored}
        return restored

    @staticmethod
    def _validate_restored_trade(trade: PaperTrade) -> None:
        if not trade.trade_id or not trade.sequence_id or not trade.symbol:
            raise ValueError("Paper-Trade-Restore enthält keine stabile Identität.")
        if not trade.is_open:
            raise ValueError("Nur offene Paper-Trades dürfen reaktiviert werden.")
        if trade.quantity <= 0 or float(trade.remaining_quantity or 0) < 0:
            raise ValueError(
                "Paper-Trade-Restore enthält eine ungültige Positionsgröße."
            )
        if trade.direction == TradeDirection.LONG:
            valid_geometry = (
                trade.execution_stop < trade.entry < trade.target
                and trade.setup_invalidation <= trade.entry
            )
        else:
            valid_geometry = (
                trade.execution_stop > trade.entry > trade.target
                and trade.setup_invalidation >= trade.entry
            )
        if not valid_geometry:
            raise ValueError("Paper-Trade-Restore enthält widersprüchliche Preislevel.")

    def open_trades(self) -> tuple[PaperTrade, ...]:
        return tuple(trade for trade in self._trades.values() if trade.is_open)

    def all_trades(self) -> tuple[PaperTrade, ...]:
        payloads = self.repository.load_paper_trade_payloads()
        return tuple(PaperTrade.from_mapping(payload) for payload in payloads)

    async def submit_batch(
        self,
        items: tuple[tuple[TradeSignal, MarketContext], ...],
        timestamp: int,
    ) -> tuple[PaperTrade, ...]:
        contexts = {signal.signal_id: context for signal, context in items}
        ranked = self.portfolio.rank_signals(tuple(signal for signal, _ in items))
        opened: list[PaperTrade] = []
        for ranked_signal in ranked:
            trade = await self.submit(
                ranked_signal.signal,
                contexts[ranked_signal.signal.signal_id],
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
        async with self._lock:
            if not self._context_is_trade_ready(signal, context, timestamp):
                return None
            if self.repository.signal_exists(signal.signal_id):
                return None
            if not self.enabled:
                registered = self.repository.register_signal(
                    signal_id=signal.signal_id,
                    sequence_id=signal.sequence_id,
                    entry_event_id=signal.entry_event_id,
                    symbol=signal.symbol,
                    direction=signal.direction.value,
                    status=RuntimeSignalStatus.ACCEPTED.value,
                    validation_hash=signal.validation_hash,
                    payload=signal,
                )
                if not registered:
                    return None
                self.repository.update_signal_status(
                    signal.signal_id,
                    RuntimeSignalStatus.ACCEPTED.value,
                )
                self.notifier.notify(
                    Notification(
                        "TRADE_READY",
                        "Signal gespeichert; Paper-Ausführung ist deaktiviert.",
                        signal.symbol,
                        timestamp,
                    )
                )
                return None
            decision = self.portfolio.evaluate(signal, self.open_trades())
            if not decision.allowed:
                self.repository.register_signal(
                    signal_id=signal.signal_id,
                    sequence_id=signal.sequence_id,
                    entry_event_id=signal.entry_event_id,
                    symbol=signal.symbol,
                    direction=signal.direction.value,
                    status=RuntimeSignalStatus.REJECTED.value,
                    validation_hash=signal.validation_hash,
                    payload=signal,
                )
                self.notifier.notify(
                    Notification(
                        "PORTFOLIO_LIMIT",
                        " | ".join(decision.reasons),
                        signal.symbol,
                        timestamp,
                    )
                )
                return None
            if signal.strategy_id in TJR_STRATEGY_IDS:
                atlas_config = context.atlas.config
                assert atlas_config is not None
                cost_rate = (
                    2 * atlas_config.costs.taker_fee_rate
                    + atlas_config.costs.spread_rate
                    + 2 * atlas_config.costs.slippage_rate
                )
                sizing = context.atlas.position_sizing_engine.calculate(
                    entry=signal.requested_entry,
                    stop=signal.execution_stop,
                    estimated_cost_rate=cost_rate,
                )
            else:
                sizing = context.atlas.position_size()
            if (
                not sizing.is_valid
                or sizing.risk_percent
                > self.portfolio.config.max_risk_per_trade_percent + 1e-9
            ):
                self.repository.register_signal(
                    signal_id=signal.signal_id,
                    sequence_id=signal.sequence_id,
                    entry_event_id=signal.entry_event_id,
                    symbol=signal.symbol,
                    direction=signal.direction.value,
                    status=RuntimeSignalStatus.REJECTED.value,
                    validation_hash=signal.validation_hash,
                    payload=signal,
                )
                return None
            trade = self.broker.create_trade(signal, sizing, timestamp)
            if not self.repository.create_signal_and_paper_trade(
                signal_id=signal.signal_id,
                sequence_id=signal.sequence_id,
                entry_event_id=signal.entry_event_id,
                symbol=signal.symbol,
                direction=signal.direction.value,
                validation_hash=signal.validation_hash,
                signal_payload=signal,
                trade_id=trade.trade_id,
                trade_status=trade.status.value,
                trade_payload=trade,
            ):
                return None
            self._trades[trade.trade_id] = trade
            self._persist(trade)
            self.portfolio.record_open(signal.symbol)
            context.open_paper_position_ids.add(trade.trade_id)
            if (
                signal.strategy_id in TJR_STRATEGY_IDS
                and context.tjr_engine is not None
                and context.tjr_result is not None
                and context.tjr_result.sequence is not None
            ):
                context.tjr_engine.mark_sequence_consumed(context.tjr_result.sequence)
            event_type = (
                "PAPER_TRADE_OPENED"
                if trade.status == PaperTradeStatus.ACTIVE
                else trade.status.name
            )
            self._record_event(
                PaperTradeEvent(
                    event_id=sha256(
                        f"{trade.trade_id}|{event_type}|{timestamp}".encode("utf-8")
                    ).hexdigest(),
                    trade_id=trade.trade_id,
                    event_type=event_type,
                    timestamp=timestamp,
                    message=trade.reason,
                ),
                trade,
            )
            return trade

    async def process_candle(
        self,
        symbol: str,
        candle: Candle,
    ) -> tuple[PaperTrade, ...]:
        async with self._lock:
            updated_trades: list[PaperTrade] = []
            for trade in tuple(self.open_trades()):
                if trade.symbol != symbol:
                    continue
                updated, events = self.monitor.update(trade, candle)
                if updated == trade:
                    continue
                self._trades[trade.trade_id] = updated
                self._persist(updated)
                for event in events:
                    self._record_event(event, updated)
                if trade.is_open and not updated.is_open:
                    self.portfolio.record_close(updated)
                updated_trades.append(updated)
            return tuple(updated_trades)

    async def close(
        self,
        trade_id: str,
        *,
        timestamp: int,
        exit_price: float | None = None,
    ) -> PaperTrade:
        async with self._lock:
            try:
                trade = self._trades[trade_id]
            except KeyError as error:
                raise ValueError(
                    f"Offener Paper-Trade nicht gefunden: {trade_id}"
                ) from error
            updated, event = self.monitor.manual_close(
                trade,
                timestamp=timestamp,
                exit_price=exit_price,
            )
            self._trades[trade_id] = updated
            self._persist(updated)
            self._record_event(event, updated)
            self.portfolio.record_close(updated)
            return updated

    def _persist(self, trade: PaperTrade) -> None:
        self.repository.save_paper_trade(
            trade_id=trade.trade_id,
            sequence_id=trade.sequence_id,
            status=trade.status.value,
            payload=trade,
        )

    def _record_event(self, event: PaperTradeEvent, trade: PaperTrade) -> None:
        inserted = self.repository.record_paper_trade_event(
            event_id=event.event_id,
            trade_id=event.trade_id,
            event_type=event.event_type,
            timestamp=event.timestamp,
            payload=event,
        )
        if not inserted:
            return
        if event.event_type in {"PARTIAL_TP", "TP1_HIT"}:
            if event.fill_price is not None and event.fill_quantity is not None:
                self.repository.record_partial_fill(
                    fill_id=event.event_id,
                    trade_id=trade.trade_id,
                    timestamp=event.timestamp,
                    quantity=event.fill_quantity,
                    price=event.fill_price,
                    payload=event,
                )
        self.notifier.notify(
            Notification(
                event.event_type,
                event.message,
                trade.symbol,
                event.timestamp,
                sequence_id=trade.sequence_id,
                reason_code=event.event_type,
                trade_id=trade.trade_id,
            )
        )

    @staticmethod
    def _context_is_trade_ready(
        signal: TradeSignal,
        context: MarketContext,
        timestamp: int,
    ) -> bool:
        if signal.symbol != getattr(context, "symbol", signal.symbol):
            return False
        atlas_config = context.atlas.config
        if atlas_config is None:
            return False
        freshness_getter = getattr(context, "freshness_at", None)
        if callable(freshness_getter):
            freshness = freshness_getter(timestamp)
            if freshness.status != FreshnessStatus.FRESH:
                return False
        snapshot_getter = getattr(context, "snapshot_view", None)
        snapshot = snapshot_getter() if callable(snapshot_getter) else None
        if signal.strategy_id in TJR_STRATEGY_IDS:
            result = snapshot.tjr_result if snapshot is not None else context.tjr_result
            data_health = (
                snapshot.data_health if snapshot is not None else context.data_health
            )
            plan = result.trade_plan if result is not None else None
            return bool(
                result is not None
                and result.is_trade_ready
                and result.session.is_tradable
                and result.strategy_id == signal.strategy_id
                and result.sequence_id == signal.sequence_id
                and result.direction == signal.direction
                and plan is not None
                and plan.is_valid
                and plan.signal_age_bars
                <= atlas_config.tjr_exact.max_execution_delay_bars
                and plan.weighted_net_rr
                >= atlas_config.tjr_exact.minimum_weighted_net_rr
                and data_health is not None
                and data_health.is_usable
            )
        minimum_rr = atlas_config.strategy.minimum_rr
        max_entry_age = atlas_config.freshness.max_entry_age_bars
        setup_state = (
            snapshot.setup_state if snapshot is not None else context.setup_state
        )
        validation = (
            snapshot.validation_result
            if snapshot is not None
            else context.validation_result
        )
        entry = snapshot.entry_plan if snapshot is not None else context.entry_plan
        risk = snapshot.risk_plan if snapshot is not None else context.risk_plan
        target = snapshot.target_plan if snapshot is not None else context.target_plan
        data_health = (
            snapshot.data_health if snapshot is not None else context.data_health
        )
        return bool(
            setup_state is not None
            and setup_state.status == SetupState.TRADE_READY
            and setup_state.direction == signal.direction
            and validation is not None
            and validation.is_valid
            and validation.status == ValidationStatus.VALID
            and validation.sequence_id == signal.sequence_id
            and entry is not None
            and entry.status == EntryStatus.READY
            and entry.entry_ready
            and entry.parent_sequence_id == signal.sequence_id
            and entry.direction == signal.direction
            and risk is not None
            and risk.status == RiskStatus.READY
            and risk.sequence_id == signal.sequence_id
            and risk.direction == signal.direction
            and target is not None
            and target.status == TakeProfitStatus.VALID
            and target.target_ready
            and target.sequence_id == signal.sequence_id
            and target.direction == signal.direction
            and data_health is not None
            and data_health.is_usable
            and signal.net_rr >= minimum_rr
            and signal.signal_age_bars <= max_entry_age
        )
