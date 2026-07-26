from __future__ import annotations

import time
from dataclasses import replace
from hashlib import sha256
from typing import Callable

from engine.configuration import LiveConfig
from engine.live_exchange import LiveExchangeError, LiveExchangeGateway
from engine.live_models import (
    LiveOrder,
    LivePreflightResult,
    LiveRiskSnapshot,
    LiveStatus,
    MarketExecutionSnapshot,
    OrderProposal,
    OrderRole,
    OrderSide,
    OrderStatus,
    ReconciliationResult,
    RemoteOrder,
)
from engine.live_safety import (
    CircuitBreaker,
    LiveRiskEngine,
    LiveSessionAuthorizer,
    PersistentKillSwitch,
)
from engine.paper_manager import PaperBroker
from engine.paper_trading import PaperTrade
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingResult
from engine.runtime_models import TradeSignal

ALLOWED_TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.CREATED: frozenset({OrderStatus.VALIDATING, OrderStatus.REJECTED}),
    OrderStatus.VALIDATING: frozenset(
        {
            OrderStatus.SUBMITTING,
            OrderStatus.REJECTED,
            OrderStatus.RECONCILIATION_REQUIRED,
        }
    ),
    OrderStatus.SUBMITTING: frozenset(
        {
            OrderStatus.SUBMITTED,
            OrderStatus.ACKNOWLEDGED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.UNKNOWN,
            OrderStatus.RECONCILIATION_REQUIRED,
        }
    ),
    OrderStatus.SUBMITTED: frozenset(
        {
            OrderStatus.ACKNOWLEDGED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCEL_PENDING,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.UNKNOWN,
        }
    ),
    OrderStatus.ACKNOWLEDGED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCEL_PENDING,
            OrderStatus.CANCELLED,
            OrderStatus.UNKNOWN,
        }
    ),
    OrderStatus.PARTIALLY_FILLED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCEL_PENDING,
            OrderStatus.CANCELLED,
            OrderStatus.UNKNOWN,
        }
    ),
    OrderStatus.FILLED: frozenset({OrderStatus.CLOSED}),
    OrderStatus.CANCEL_PENDING: frozenset(
        {
            OrderStatus.CANCELLED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.UNKNOWN,
            OrderStatus.RECONCILIATION_REQUIRED,
        }
    ),
    OrderStatus.UNKNOWN: frozenset(
        {
            OrderStatus.RECONCILIATION_REQUIRED,
            OrderStatus.ACKNOWLEDGED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.RECONCILIATION_REQUIRED: frozenset(
        {
            OrderStatus.ACKNOWLEDGED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.CANCELLED: frozenset({OrderStatus.CLOSED}),
    OrderStatus.REJECTED: frozenset({OrderStatus.CLOSED}),
    OrderStatus.CLOSED: frozenset(),
}


def stable_client_order_id(proposal: OrderProposal) -> str:
    """Stable, <=32 alphanumeric ID containing all identity dimensions in its hash."""

    identity = "|".join(
        (
            proposal.strategy_id,
            proposal.market,
            proposal.sequence_id,
            proposal.trade_id,
            proposal.role.value,
            str(proposal.attempt),
        )
    )
    digest = sha256(identity.encode("utf-8")).hexdigest().upper()
    role = {
        OrderRole.ENTRY: "E",
        OrderRole.STOP: "S",
        OrderRole.TAKE_PROFIT: "T",
        OrderRole.EMERGENCY_CLOSE: "X",
    }[proposal.role]
    return f"A{role}{digest[:30]}"


class OrderStateMachine:
    @staticmethod
    def transition(
        order: LiveOrder, status: OrderStatus, *, timestamp: int
    ) -> LiveOrder:
        if status not in ALLOWED_TRANSITIONS[order.status]:
            raise ValueError(
                f"Ungültiger Orderübergang {order.status.value} -> {status.value}"
            )
        return replace(
            order,
            status=status,
            updated_at=timestamp,
            reconciliation_required=status
            in {OrderStatus.UNKNOWN, OrderStatus.RECONCILIATION_REQUIRED},
        )


class LiveProposalValidator:
    def __init__(self, config: LiveConfig) -> None:
        self.config = config

    def validate(
        self,
        proposal: OrderProposal,
        market: MarketExecutionSnapshot,
        *,
        now_ms: int,
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        if proposal.quantity <= 0:
            blockers.append("quantity_invalid")
        rules = (market.tick_size, market.lot_size, market.minimum_quantity)
        if any(value is None or value <= 0 for value in rules):
            blockers.append("instrument_rules_missing")
        else:
            tick_size = float(market.tick_size or 0)
            lot_size = float(market.lot_size or 0)
            minimum_quantity = float(market.minimum_quantity or 0)
            if proposal.quantity < minimum_quantity or not self._aligned(
                proposal.quantity, lot_size
            ):
                blockers.append("quantity_not_aligned_to_instrument")
            if proposal.price is not None and not self._aligned(
                proposal.price, tick_size
            ):
                blockers.append("price_not_aligned_to_tick")
        if not proposal.candle_closed:
            blockers.append("signal_candle_open")
        if proposal.signal_timestamp is None or (
            now_ms - proposal.signal_timestamp
            > self.config.signal_max_age_seconds * 1000
        ):
            blockers.append("signal_stale")
        if now_ms - market.timestamp_ms > self.config.signal_max_age_seconds * 1000:
            blockers.append("market_data_stale")
        if market.current_price <= 0 or market.bid <= 0 or market.ask <= 0:
            blockers.append("market_price_invalid")
        if market.ask < market.bid:
            blockers.append("crossed_market")
        spread_percent = (
            ((market.ask - market.bid) / market.current_price) * 100
            if market.current_price > 0
            else float("inf")
        )
        if spread_percent > self.config.maximum_spread_percent:
            blockers.append("spread_too_wide")
        if (
            proposal.entry_zone_low is not None
            and proposal.entry_zone_high is not None
            and not proposal.entry_zone_low
            <= market.current_price
            <= proposal.entry_zone_high
        ):
            blockers.append("price_outside_entry_zone")
        if proposal.expected_price and proposal.expected_price > 0:
            slippage = (
                abs(market.current_price - proposal.expected_price)
                / proposal.expected_price
                * 100
            )
            if slippage > self.config.maximum_slippage_percent:
                blockers.append("slippage_too_high")
        stop = proposal.execution_stop
        target = proposal.target
        if stop is None or target is None:
            blockers.append("protection_incomplete")
        else:
            if proposal.side == OrderSide.BUY:
                if market.current_price <= stop:
                    blockers.append("execution_stop_already_violated")
                if market.current_price >= target:
                    blockers.append("target_already_reached")
            else:
                if market.current_price >= stop:
                    blockers.append("execution_stop_already_violated")
                if market.current_price <= target:
                    blockers.append("target_already_reached")
            stop_distance = abs(market.current_price - stop)
            required_atr = (
                max(market.atr_1m, market.atr_5m) * self.config.minimum_stop_atr_ratio
            )
            if required_atr <= 0 or stop_distance < required_atr:
                blockers.append("stop_too_tight_for_atr")
        invalidation = proposal.setup_invalidation
        if invalidation is None:
            blockers.append("setup_invalidation_missing")
        elif proposal.side == OrderSide.BUY and market.current_price <= invalidation:
            blockers.append("setup_invalidated")
        elif proposal.side == OrderSide.SELL and market.current_price >= invalidation:
            blockers.append("setup_invalidated")
        return tuple(dict.fromkeys(blockers))

    @staticmethod
    def _aligned(value: float, step: float) -> bool:
        if step <= 0:
            return False
        quotient = value / step
        return abs(quotient - round(quotient)) <= 1e-8

    @staticmethod
    def validate_reduce_only_exit(
        proposal: OrderProposal,
        *,
        position_side: OrderSide,
        open_quantity: float,
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        if proposal.role not in {
            OrderRole.STOP,
            OrderRole.TAKE_PROFIT,
            OrderRole.EMERGENCY_CLOSE,
        }:
            blockers.append("exit_role_invalid")
        if not proposal.reduce_only:
            blockers.append("exit_must_be_reduce_only")
        if proposal.quantity <= 0 or proposal.quantity > open_quantity:
            blockers.append("exit_quantity_exceeds_position")
        expected_side = (
            OrderSide.SELL if position_side == OrderSide.BUY else OrderSide.BUY
        )
        if proposal.side != expected_side:
            blockers.append("exit_side_would_increase_position")
        return tuple(blockers)


class ShadowBroker:
    """Deprecated fail-closed adapter; SHADOW must not create simulated positions."""

    def __init__(self, local_broker: PaperBroker, repository: AtlasRepository) -> None:
        self.local_broker = local_broker
        self.repository = repository

    def create_trade(
        self,
        signal: TradeSignal,
        sizing: PositionSizingResult,
        timestamp: int,
    ) -> PaperTrade:
        del signal, sizing, timestamp
        raise RuntimeError("SHADOW darf weder Fill noch Position erzeugen.")


class LiveOrderCoordinator:
    def __init__(
        self,
        *,
        gateway: LiveExchangeGateway,
        repository: AtlasRepository,
        config: LiveConfig,
        authorizer: LiveSessionAuthorizer,
        kill_switch: PersistentKillSwitch,
        risk_engine: LiveRiskEngine,
        circuit_breaker: CircuitBreaker,
        preflight: Callable[[], LivePreflightResult],
    ) -> None:
        self.gateway = gateway
        self.repository = repository
        self.config = config
        self.authorizer = authorizer
        self.kill_switch = kill_switch
        self.risk_engine = risk_engine
        self.circuit_breaker = circuit_breaker
        self.preflight = preflight
        self.entries_blocked = False

    def submit_entry(
        self,
        proposal: OrderProposal,
        *,
        market: MarketExecutionSnapshot,
        risk: LiveRiskSnapshot,
        refresh_market: Callable[[], MarketExecutionSnapshot],
        now_ms: int | None = None,
    ) -> LiveOrder:
        if proposal.role != OrderRole.ENTRY or proposal.reduce_only:
            raise ValueError(
                "submit_entry akzeptiert nur nicht-reduce-only Entry-Orders."
            )
        timestamp = now_ms or int(time.time() * 1000)
        client_order_id = stable_client_order_id(proposal)
        order = LiveOrder(
            client_order_id=client_order_id,
            sequence_id=proposal.sequence_id,
            trade_id=proposal.trade_id,
            market=proposal.market,
            role=proposal.role,
            side=proposal.side,
            order_type=proposal.order_type,
            status=OrderStatus.CREATED,
            requested_quantity=proposal.quantity,
            reduce_only=proposal.reduce_only,
            created_at=timestamp,
            updated_at=timestamp,
            payload={"attempt": proposal.attempt},
        )
        if not self.repository.reserve_live_trade(
            trade_id=proposal.trade_id,
            sequence_id=proposal.sequence_id,
            market=proposal.market,
            payload=proposal,
        ):
            raise RuntimeError("Trade oder Sequenz ist bereits atomar reserviert.")
        self.repository.append_live_audit_event(
            event_type="LIVE_TRADE_RESERVED",
            payload={
                "market": proposal.market,
                "sequence_id": proposal.sequence_id,
                "trade_id": proposal.trade_id,
                "client_order_id": client_order_id,
                "reason_code": "ATOMIC_RESERVATION",
            },
        )
        self.repository.append_live_audit_event(
            event_type="LIVE_SIGNAL_ACCEPTED",
            payload={
                "market": proposal.market,
                "sequence_id": proposal.sequence_id,
                "trade_id": proposal.trade_id,
                "client_order_id": client_order_id,
                "reason_code": "CLOSED_FRESH_SIGNAL_VALIDATION_STARTED",
            },
        )
        if not self.repository.save_broker_order(
            client_order_id=client_order_id,
            sequence_id=proposal.sequence_id,
            broker_mode="LEGACY_LIVE_TEST_ADAPTER",
            status=order.status.value,
            payload=order,
        ):
            raise RuntimeError(
                "Client-Order-ID existiert bereits; keine neue Order gesendet."
            )
        self.repository.append_live_audit_event(
            event_type="LIVE_ORDER_CREATED", payload=order
        )
        order = self._transition(order, OrderStatus.VALIDATING, "pre_submit_validation")
        blockers = list(
            LiveProposalValidator(self.config).validate(
                proposal, market, now_ms=timestamp
            )
        )
        risk_decision = self.risk_engine.evaluate(risk)
        blockers.extend(risk_decision.blockers)
        if {"daily_loss_limit", "consecutive_loss_stop"}.intersection(
            risk_decision.blockers
        ):
            self.entries_blocked = True
            self.kill_switch.activate(
                "Live-Risikolimit erreicht",
                source="live_risk_engine",
            )
            self.repository.append_live_audit_event(
                event_type="RISK_KILL_SWITCH",
                payload={
                    "market": proposal.market,
                    "sequence_id": proposal.sequence_id,
                    "trade_id": proposal.trade_id,
                    "client_order_id": client_order_id,
                    "reason_code": ",".join(risk_decision.blockers),
                },
            )
        gate = self.preflight()
        if not gate.is_valid:
            blockers.extend(gate.blockers)
        if not self.authorizer.authorized:
            blockers.append("live_session_not_authorized")
        if self.kill_switch.active:
            blockers.append("kill_switch_active")
        if self.entries_blocked:
            blockers.append("new_entries_blocked")
        if not self.circuit_breaker.allows_request:
            blockers.append("circuit_breaker_open")
        if blockers:
            order = replace(order, payload={"blockers": tuple(dict.fromkeys(blockers))})
            return self._transition(order, OrderStatus.REJECTED, "validation_failed")

        existing = self.gateway.find_order(proposal.market, client_order_id)
        if existing is not None:
            return self._apply_remote(order, existing, "pre_submit_remote_match")
        final_market = refresh_market()
        final_blockers = LiveProposalValidator(self.config).validate(
            proposal,
            final_market,
            now_ms=max(timestamp, final_market.timestamp_ms),
        )
        if final_blockers:
            order = replace(order, payload={"blockers": final_blockers})
            return self._transition(
                order,
                OrderStatus.REJECTED,
                "immediate_pre_submit_revalidation_failed",
            )
        order = self._transition(order, OrderStatus.SUBMITTING, "single_submit_attempt")
        self.repository.append_live_audit_event(
            event_type="ORDER_SUBMIT_STARTED",
            payload={
                "market": proposal.market,
                "sequence_id": proposal.sequence_id,
                "trade_id": proposal.trade_id,
                "client_order_id": client_order_id,
                "previous_state": OrderStatus.VALIDATING.value,
                "new_state": OrderStatus.SUBMITTING.value,
                "reason_code": "SINGLE_SUBMIT_ATTEMPT",
            },
        )
        try:
            remote = self.gateway.submit_order(proposal, client_order_id)
        except LiveExchangeError as error:
            self.circuit_breaker.failure()
            order = replace(order, last_error_code=error.code)
            if error.ambiguous_submission:
                recovered = self.gateway.find_order(proposal.market, client_order_id)
                if recovered is not None:
                    return self._apply_remote(
                        order, recovered, "timeout_recovered_by_id"
                    )
                self.entries_blocked = True
                return self._transition(
                    order,
                    OrderStatus.RECONCILIATION_REQUIRED,
                    "ambiguous_submit_no_remote_match",
                )
            return self._transition(order, OrderStatus.REJECTED, "exchange_rejected")
        self.circuit_breaker.success()
        self.repository.append_live_audit_event(
            event_type="EXCHANGE_ORDER_RESPONSE",
            payload={
                "market": proposal.market,
                "sequence_id": proposal.sequence_id,
                "trade_id": proposal.trade_id,
                "client_order_id": client_order_id,
                "new_state": remote.status.value,
                "reason_code": "ACK_BY_CLIENT_ORDER_ID",
            },
        )
        return self._apply_remote(order, remote, "exchange_submit_response")

    def apply_remote_update(self, order: LiveOrder, remote: RemoteOrder) -> LiveOrder:
        if remote.client_order_id != order.client_order_id:
            raise ValueError("Remote-Update gehört nicht zur lokalen Order.")
        previous_fill = order.filled_quantity
        updated = replace(
            order,
            exchange_order_id=remote.exchange_order_id or order.exchange_order_id,
            filled_quantity=remote.filled_quantity,
            average_fill_price=remote.average_fill_price,
            fee_paid=remote.fee_paid,
        )
        if remote.status != order.status:
            updated = self._transition(updated, remote.status, "remote_order_update")
        else:
            self.repository.update_broker_order(
                order.client_order_id, status=order.status.value, payload=updated
            )
        fill_delta = remote.filled_quantity - previous_fill
        if fill_delta > 0 and remote.average_fill_price is not None:
            fill_id = sha256(
                f"{order.client_order_id}|{remote.filled_quantity}|{remote.average_fill_price}".encode(
                    "utf-8"
                )
            ).hexdigest()
            self.repository.record_broker_fill(
                fill_id=fill_id,
                client_order_id=order.client_order_id,
                fill_type=(
                    "PARTIAL"
                    if remote.status == OrderStatus.PARTIALLY_FILLED
                    else "FINAL"
                ),
                timestamp=int(time.time() * 1000),
                price=remote.average_fill_price,
                quantity=fill_delta,
                payload=remote,
            )
            self.repository.append_live_audit_event(
                event_type=(
                    "PARTIAL_FILL"
                    if remote.status == OrderStatus.PARTIALLY_FILLED
                    else "FILL"
                ),
                payload={
                    "market": order.market,
                    "sequence_id": order.sequence_id,
                    "trade_id": order.trade_id,
                    "client_order_id": order.client_order_id,
                    "new_state": remote.status.value,
                    "fill_quantity": fill_delta,
                    "reason_code": "REMOTE_CUMULATIVE_FILL_UPDATE",
                },
            )
        return updated

    def ensure_fill_protection(
        self, order: LiveOrder, *, stop_price: float
    ) -> RemoteOrder:
        if order.filled_quantity <= 0:
            raise ValueError(
                "Eine ungefüllte Order darf keine Positionsprotection erzeugen."
            )
        if order.side == OrderSide.BUY and stop_price >= (
            order.average_fill_price or 0
        ):
            raise ValueError("Long-Stop muss unter dem Fill liegen.")
        if order.side == OrderSide.SELL and stop_price <= (
            order.average_fill_price or 0
        ):
            raise ValueError("Short-Stop muss über dem Fill liegen.")
        try:
            protection = self.gateway.place_protection(
                order,
                quantity=order.filled_quantity,
                stop_price=stop_price,
            )
        except LiveExchangeError as error:
            self.entries_blocked = True
            self.kill_switch.activate(
                f"Schutzorder fehlgeschlagen ({error.code})",
                source="protection_engine",
            )
            self.repository.append_live_audit_event(
                event_type="PROTECTION_FAILURE",
                payload={"client_order_id": order.client_order_id, "code": error.code},
            )
            raise RuntimeError(
                "Protection fehlgeschlagen; Kill Switch wurde aktiviert."
            ) from None
        self.repository.append_live_audit_event(
            event_type="PROTECTION_CONFIRMED",
            payload={
                "entry_order_id": order.client_order_id,
                "protection_order_id": protection.client_order_id,
                "protected_quantity": order.filled_quantity,
                "reduce_only": True,
            },
        )
        return protection

    def cancel(self, order: LiveOrder) -> LiveOrder:
        if order.status not in {
            OrderStatus.SUBMITTED,
            OrderStatus.ACKNOWLEDGED,
            OrderStatus.PARTIALLY_FILLED,
        }:
            raise ValueError("Nur eine offene Order kann storniert werden.")
        pending = self._transition(
            order, OrderStatus.CANCEL_PENDING, "manual_cancel_requested"
        )
        self.repository.append_live_audit_event(
            event_type="CANCEL_REQUESTED",
            payload={
                "market": order.market,
                "sequence_id": order.sequence_id,
                "trade_id": order.trade_id,
                "client_order_id": order.client_order_id,
                "previous_state": order.status.value,
                "new_state": OrderStatus.CANCEL_PENDING.value,
                "reason_code": "SINGLE_CANCEL_ATTEMPT",
            },
            actor="operator",
        )
        try:
            remote = self.gateway.cancel_order(order.market, order.client_order_id)
        except LiveExchangeError:
            recovered = self.gateway.find_order(order.market, order.client_order_id)
            if recovered is not None:
                return self.apply_remote_update(pending, recovered)
            self.entries_blocked = True
            return self._transition(
                pending,
                OrderStatus.RECONCILIATION_REQUIRED,
                "cancel_result_ambiguous",
            )
        if remote.status == OrderStatus.CANCEL_PENDING:
            updated = replace(
                pending,
                exchange_order_id=remote.exchange_order_id or pending.exchange_order_id,
            )
            self.repository.update_broker_order(
                updated.client_order_id,
                status=updated.status.value,
                payload=updated,
            )
            return updated
        return self.apply_remote_update(pending, remote)

    def _apply_remote(
        self,
        order: LiveOrder,
        remote: RemoteOrder,
        reason: str,
    ) -> LiveOrder:
        target_status = remote.status
        if order.status == OrderStatus.VALIDATING:
            order = self._transition(
                order, OrderStatus.SUBMITTING, "remote_match_before_submit"
            )
        updated = replace(
            order,
            exchange_order_id=remote.exchange_order_id,
            filled_quantity=remote.filled_quantity,
            average_fill_price=remote.average_fill_price,
            fee_paid=remote.fee_paid,
        )
        return self._transition(updated, target_status, reason)

    def _transition(
        self,
        order: LiveOrder,
        status: OrderStatus,
        reason: str,
    ) -> LiveOrder:
        updated = OrderStateMachine.transition(
            order, status, timestamp=int(time.time() * 1000)
        )
        changed = self.repository.transition_broker_order(
            order.client_order_id,
            from_statuses=(order.status.value,),
            to_status=status.value,
            reason=reason,
            payload=updated,
        )
        if not changed:
            self.entries_blocked = True
            raise RuntimeError(
                "Orderstatus wurde parallel verändert; Reconciliation nötig."
            )
        audit_event_type = {
            OrderStatus.REJECTED: "ORDER_REJECTED",
            OrderStatus.CANCELLED: "ORDER_CANCELLED",
            OrderStatus.CLOSED: "ORDER_CLOSED",
        }.get(status, "ORDER_TRANSITION")
        self.repository.append_live_audit_event(
            event_type=audit_event_type,
            payload={
                "client_order_id": order.client_order_id,
                "from": order.status.value,
                "to": status.value,
                "reason": reason,
            },
        )
        return updated


class LiveReconciler:
    def __init__(
        self, gateway: LiveExchangeGateway, repository: AtlasRepository
    ) -> None:
        self.gateway = gateway
        self.repository = repository

    def reconcile(self) -> ReconciliationResult:
        local_rows = self.repository.list_broker_orders()
        local_ids = {
            str(item.get("client_order_id"))
            for item in local_rows
            if item.get("client_order_id")
        }
        remote_orders = self.gateway.open_orders()
        remote_ids = {item.client_order_id for item in remote_orders}
        terminal = {
            OrderStatus.CANCELLED.value,
            OrderStatus.REJECTED.value,
            OrderStatus.CLOSED.value,
            OrderStatus.FILLED.value,
        }
        active_local = {
            str(item.get("client_order_id"))
            for item in local_rows
            if item.get("client_order_id") and str(item.get("status")) not in terminal
        }
        unknown_local = tuple(sorted(active_local - remote_ids))
        unknown_remote = tuple(sorted(remote_ids - local_ids))
        known_position_markets = {
            str(item.get("market"))
            for item in local_rows
            if str(item.get("status"))
            in {OrderStatus.PARTIALLY_FILLED.value, OrderStatus.FILLED.value}
        }
        remote_positions = self.gateway.open_positions()
        unknown_positions = tuple(
            sorted(
                item.market
                for item in remote_positions
                if item.market not in known_position_markets
            )
        )
        blockers = tuple(
            item
            for item, values in (
                ("local_order_missing_remote", unknown_local),
                ("unknown_remote_order", unknown_remote),
                ("unknown_remote_position", unknown_positions),
            )
            if values
        )
        result = ReconciliationResult(
            not blockers,
            LiveStatus.LOCKED if not blockers else LiveStatus.RECONCILIATION_REQUIRED,
            tuple(sorted(local_ids & remote_ids)),
            unknown_local,
            unknown_remote,
            unknown_positions,
            blockers,
        )
        self.repository.save_broker_reconciliation(
            state_id=sha256(repr(result).encode("utf-8")).hexdigest(),
            status=result.status.value,
            payload=result,
        )
        self.repository.append_live_audit_event(
            event_type="RECONCILIATION", payload=result
        )
        return result
