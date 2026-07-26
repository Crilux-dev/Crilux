from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest

from engine.configuration import LiveConfig
from engine.live_exchange import LiveExchangeError
from engine.live_models import (
    LivePreflightResult,
    LiveRiskSnapshot,
    LiveStatus,
    MarketExecutionSnapshot,
    OrderProposal,
    OrderRole,
    OrderSide,
    OrderStatus,
    OrderType,
    RemoteOrder,
    RemotePosition,
)
from engine.live_orders import (
    LiveOrderCoordinator,
    LiveProposalValidator,
    LiveReconciler,
    stable_client_order_id,
)
from engine.live_safety import (
    CircuitBreaker,
    LiveRiskEngine,
    LiveSessionAuthorizer,
    PersistentKillSwitch,
)
from engine.persistence import AtlasRepository


class FakeGateway:
    def __init__(self) -> None:
        self.submit_error: LiveExchangeError | None = None
        self.submit_calls = 0
        self.find_results: list[RemoteOrder | None] = []
        self.protection_error: LiveExchangeError | None = None
        self.protected_quantity: float | None = None
        self.remote_orders: tuple[RemoteOrder, ...] = ()
        self.remote_positions: tuple[RemotePosition, ...] = ()

    def preflight(self, market: str):  # pragma: no cover - coordinator gets a result
        raise AssertionError(market)

    def find_order(self, market: str, client_order_id: str) -> RemoteOrder | None:
        del market, client_order_id
        return self.find_results.pop(0) if self.find_results else None

    def submit_order(
        self, proposal: OrderProposal, client_order_id: str
    ) -> RemoteOrder:
        self.submit_calls += 1
        if self.submit_error is not None:
            raise self.submit_error
        return RemoteOrder(
            client_order_id,
            "exchange-1",
            proposal.market,
            OrderStatus.SUBMITTED,
            proposal.quantity,
            0.0,
        )

    def cancel_order(self, market: str, client_order_id: str) -> RemoteOrder:
        return RemoteOrder(
            client_order_id, None, market, OrderStatus.CANCEL_PENDING, 0, 0
        )

    def place_protection(
        self, order, *, quantity: float, stop_price: float
    ) -> RemoteOrder:
        del stop_price
        if self.protection_error is not None:
            raise self.protection_error
        self.protected_quantity = quantity
        return RemoteOrder(
            order.client_order_id[:23] + "SL",
            "stop-1",
            order.market,
            OrderStatus.SUBMITTED,
            quantity,
            0,
        )

    def open_orders(self) -> tuple[RemoteOrder, ...]:
        return self.remote_orders

    def open_positions(self) -> tuple[RemotePosition, ...]:
        return self.remote_positions


def _proposal(now_ms: int = 1_000_000) -> OrderProposal:
    return OrderProposal(
        strategy_id="TJR_EXACT",
        market="BTC-USDT-SWAP",
        sequence_id="sequence-1",
        trade_id="trade-1",
        role=OrderRole.ENTRY,
        attempt=1,
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=0.01,
        price=100.0,
        execution_stop=98.0,
        setup_invalidation=97.5,
        target=104.0,
        signal_timestamp=now_ms - 1_000,
        entry_zone_low=99.0,
        entry_zone_high=101.0,
        expected_price=100.0,
    )


def _market(now_ms: int = 1_000_000) -> MarketExecutionSnapshot:
    return MarketExecutionSnapshot(
        100.0,
        99.98,
        100.02,
        1.0,
        1.5,
        now_ms - 100,
        tick_size=0.01,
        lot_size=0.001,
        minimum_quantity=0.001,
    )


def _risk() -> LiveRiskSnapshot:
    return LiveRiskSnapshot(10_000, 0, 0, 0, 0, 0.0, 5.0, 2.0)


def _valid_preflight() -> LivePreflightResult:
    return LivePreflightResult(True, LiveStatus.AWAITING_CONFIRMATION, (), ())


def _authorized() -> LiveSessionAuthorizer:
    authorizer = LiveSessionAuthorizer()
    phrase = authorizer.begin(selected_live_tiny=True)
    assert authorizer.confirm(phrase, rerun_preflight=_valid_preflight).is_valid
    return authorizer


def _coordinator(tmp_path, gateway: FakeGateway) -> LiveOrderCoordinator:
    config = LiveConfig(state_directory=str(tmp_path / "safety"))
    return LiveOrderCoordinator(
        gateway=gateway,
        repository=AtlasRepository(tmp_path / "atlas.db"),
        config=config,
        authorizer=_authorized(),
        kill_switch=PersistentKillSwitch(tmp_path / "kill.json"),
        risk_engine=LiveRiskEngine(config.risk),
        circuit_breaker=CircuitBreaker(failure_threshold=3, reset_seconds=60),
        preflight=_valid_preflight,
    )


def test_client_order_id_is_stable_complete_and_exchange_safe() -> None:
    proposal = _proposal()
    first = stable_client_order_id(proposal)
    assert first == stable_client_order_id(proposal)
    assert len(first) == 32
    assert first.isalnum()
    assert first != stable_client_order_id(replace(proposal, attempt=2))
    assert first != stable_client_order_id(replace(proposal, role=OrderRole.STOP))


def test_valid_entry_is_submitted_exactly_once_and_audited(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    order = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.SUBMITTED
    assert gateway.submit_calls == 1
    assert coordinator.repository.verify_live_audit_chain() is True


def test_validation_failure_never_calls_exchange_submit(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    stale = replace(_proposal(), candle_closed=False)
    order = coordinator.submit_entry(
        stale,
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.REJECTED
    assert gateway.submit_calls == 0
    assert "signal_candle_open" in order.payload["blockers"]


def test_immediate_price_revalidation_can_stop_a_late_submit(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    moved = replace(_market(), current_price=105.0, bid=104.98, ask=105.02)
    order = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=lambda: moved,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.REJECTED
    assert "price_outside_entry_zone" in order.payload["blockers"]
    assert gateway.submit_calls == 0


def test_ambiguous_submit_is_never_blindly_retried(tmp_path) -> None:
    gateway = FakeGateway()
    gateway.submit_error = LiveExchangeError(
        "NETWORK_TIMEOUT", retryable=False, ambiguous_submission=True
    )
    gateway.find_results = [None, None]
    coordinator = _coordinator(tmp_path, gateway)
    order = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.RECONCILIATION_REQUIRED
    assert gateway.submit_calls == 1
    assert coordinator.entries_blocked is True


def test_duplicate_sequence_never_creates_a_second_exchange_order(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    with pytest.raises(RuntimeError, match="reserviert"):
        coordinator.submit_entry(
            replace(_proposal(), attempt=2),
            market=_market(),
            risk=_risk(),
            refresh_market=_market,
            now_ms=1_000_000,
        )
    assert gateway.submit_calls == 1


def test_daily_loss_or_two_losses_activate_kill_switch(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    blocked_risk = replace(_risk(), consecutive_losses=2, realized_loss_today=20.0)
    order = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=blocked_risk,
        refresh_market=_market,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.REJECTED
    assert coordinator.kill_switch.active is True
    assert coordinator.entries_blocked is True
    assert gateway.submit_calls == 0


def test_unauthorized_live_lock_can_never_submit(tmp_path) -> None:
    gateway = FakeGateway()
    config = LiveConfig(state_directory=str(tmp_path / "safety"))
    coordinator = LiveOrderCoordinator(
        gateway=gateway,
        repository=AtlasRepository(tmp_path / "atlas.db"),
        config=config,
        authorizer=LiveSessionAuthorizer(),
        kill_switch=PersistentKillSwitch(tmp_path / "kill.json"),
        risk_engine=LiveRiskEngine(config.risk),
        circuit_breaker=CircuitBreaker(failure_threshold=3, reset_seconds=60),
        preflight=_valid_preflight,
    )
    order = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    assert order.status == OrderStatus.REJECTED
    assert "live_session_not_authorized" in order.payload["blockers"]
    assert gateway.submit_calls == 0


def test_partial_fill_persists_delta_and_protects_exact_filled_size(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    submitted = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    remote = RemoteOrder(
        submitted.client_order_id,
        "exchange-1",
        submitted.market,
        OrderStatus.PARTIALLY_FILLED,
        submitted.requested_quantity,
        0.004,
        100.0,
        0.01,
    )
    partial = coordinator.apply_remote_update(submitted, remote)
    assert partial.status == OrderStatus.PARTIALLY_FILLED
    coordinator.ensure_fill_protection(partial, stop_price=98.0)
    assert gateway.protected_quantity == 0.004


def test_cancel_is_sent_once_and_enters_cancel_pending(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    submitted = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    cancelled = coordinator.cancel(submitted)
    assert cancelled.status == OrderStatus.CANCEL_PENDING
    assert gateway.submit_calls == 1


def test_protection_failure_activates_persistent_kill_switch(tmp_path) -> None:
    gateway = FakeGateway()
    coordinator = _coordinator(tmp_path, gateway)
    submitted = coordinator.submit_entry(
        _proposal(),
        market=_market(),
        risk=_risk(),
        refresh_market=_market,
        now_ms=1_000_000,
    )
    filled = coordinator.apply_remote_update(
        submitted,
        RemoteOrder(
            submitted.client_order_id,
            "exchange-1",
            submitted.market,
            OrderStatus.FILLED,
            0.01,
            0.01,
            100.0,
        ),
    )
    gateway.protection_error = LiveExchangeError("STOP_REJECTED")
    with pytest.raises(RuntimeError, match="Protection"):
        coordinator.ensure_fill_protection(filled, stop_price=98.0)
    assert coordinator.kill_switch.active is True
    assert coordinator.entries_blocked is True


def test_reconciliation_blocks_unknown_remote_state(tmp_path) -> None:
    gateway = FakeGateway()
    gateway.remote_orders = (
        RemoteOrder("foreign", "1", "BTC-USDT-SWAP", OrderStatus.ACKNOWLEDGED, 1, 0),
    )
    gateway.remote_positions = (RemotePosition("ETH-USDT-SWAP", "long", 1),)
    repository = AtlasRepository(tmp_path / "atlas.db")
    result = LiveReconciler(gateway, repository).reconcile()
    assert result.is_consistent is False
    assert result.status == LiveStatus.RECONCILIATION_REQUIRED
    assert result.unknown_remote_order_ids == ("foreign",)
    assert result.unknown_positions == ("ETH-USDT-SWAP",)


def test_exit_validation_forbids_position_increase() -> None:
    unsafe = replace(
        _proposal(),
        role=OrderRole.TAKE_PROFIT,
        side=OrderSide.BUY,
        quantity=0.02,
        reduce_only=False,
    )
    blockers = LiveProposalValidator.validate_reduce_only_exit(
        unsafe,
        position_side=OrderSide.BUY,
        open_quantity=0.01,
    )
    assert "exit_must_be_reduce_only" in blockers
    assert "exit_quantity_exceeds_position" in blockers
    assert "exit_side_would_increase_position" in blockers


def test_audit_chain_detects_payload_tampering(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    repository.append_live_audit_event(event_type="ONE", payload={"safe": True})
    repository.append_live_audit_event(event_type="TWO", payload={"safe": True})
    assert repository.verify_live_audit_chain() is True
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE live_audit_events SET payload = ? WHERE event_type = ?",
            ('{"safe":false}', "ONE"),
        )
    assert repository.verify_live_audit_chain() is False


def test_audit_log_redacts_secret_fields(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    repository.append_live_audit_event(
        event_type="SECRET_TEST",
        payload={
            "api_key": "TOPSECRETKEY",
            "nested": {"passphrase": "TOPSECRETPHRASE"},
        },
    )
    with sqlite3.connect(repository.database_path) as connection:
        row = connection.execute(
            "SELECT payload FROM live_audit_events WHERE event_type = ?",
            ("SECRET_TEST",),
        ).fetchone()
    assert row is not None
    payload = str(row[0])
    assert "TOPSECRET" not in payload
    assert "[REDACTED]" in payload
