from __future__ import annotations

import time
from dataclasses import replace
from decimal import Decimal

import pytest

from engine.configuration import (
    AtlasConfig,
    ExecutionConfig,
    ExecutionMode,
    OkxDemoConfig,
)
from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryModel
from engine.okx_demo import (
    DemoOrderResult,
    OkxDemoBroker,
    OkxDemoClient,
    OkxDemoCredentials,
    OkxDemoError,
    OkxDemoPositionMonitor,
    UnknownOrderStateError,
)
from engine.paper_manager import DisabledLiveBroker, PaperBroker
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingResult
from engine.runtime_models import RuntimeSignalStatus, TradeSignal

CREDS = OkxDemoCredentials("demo-key", "demo-secret", "demo-passphrase")


class CaptureTransport:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def request(self, **kwargs):
        self.calls.append(kwargs)
        return {"code": "0", "data": [{"ok": True}]}


class FakeDemoClient:
    def __init__(self) -> None:
        self.orders: dict[str, dict[str, object]] = {}
        self.posts: list[tuple[str, dict[str, object]]] = []
        self.fail_account = False
        self.timeout_entry = False
        self.appear_after_timeout = False
        self.remote_positions: list[dict[str, object]] = []
        self.protection_orders: list[dict[str, object]] = []

    def get(self, path: str, parameters=None):
        if path == "/api/v5/public/time":
            return {
                "code": "0",
                "data": [{"ts": str(int(time.time() * 1000))}],
            }
        if path in {"/api/v5/account/balance", "/api/v5/account/config"}:
            if self.fail_account:
                raise OkxDemoError("authentication failed")
            if path == "/api/v5/account/balance":
                return {
                    "code": "0",
                    "data": [{"details": [{"ccy": "USDT", "availBal": "1000"}]}],
                }
            return {
                "code": "0",
                "data": [
                    {
                        "demo": True,
                        "posMode": "net_mode",
                        "perm": "read_only,trade",
                    }
                ],
            }
        if path == "/api/v5/account/instruments":
            return {
                "code": "0",
                "data": [
                    {
                        "tickSz": "0.1",
                        "lotSz": "1",
                        "minSz": "1",
                        "ctVal": "0.01",
                        "ctValCcy": "BTC",
                        "state": "live",
                    }
                ],
            }
        if path == "/api/v5/trade/order":
            client_id = parameters["clOrdId"]
            if client_id not in self.orders:
                raise OkxDemoError("OKX-Demo 51603: Order does not exist")
            return {"code": "0", "data": [self.orders[client_id]]}
        if path == "/api/v5/trade/orders-pending":
            return {
                "code": "0",
                "data": [
                    item for item in self.orders.values() if item.get("state") == "live"
                ],
            }
        if path == "/api/v5/account/positions":
            return {"code": "0", "data": self.remote_positions}
        if path == "/api/v5/trade/orders-algo-pending":
            return {"code": "0", "data": self.protection_orders}
        raise AssertionError(path)

    def post(self, path: str, payload):
        self.posts.append((path, payload))
        if (
            path == "/api/v5/trade/order"
            and self.timeout_entry
            and payload.get("ordType") == "market"
        ):
            if self.appear_after_timeout:
                self.orders[payload["clOrdId"]] = {
                    "clOrdId": payload["clOrdId"],
                    "ordId": "order-timeout",
                    "state": "filled",
                    "avgPx": "100.2",
                }
            raise ConnectionError("timeout")
        if path == "/api/v5/trade/order":
            order = {
                "clOrdId": payload["clOrdId"],
                "ordId": f"order-{len(self.orders) + 1}",
                "state": "filled",
                "avgPx": "100.2",
                "fillTime": "1700000000000",
            }
            self.orders[payload["clOrdId"]] = order
            return {"code": "0", "data": [order]}
        if path == "/api/v5/trade/order-algo":
            return {"code": "0", "data": [{"algoId": "algo-1"}]}
        raise AssertionError(path)


def demo_config() -> AtlasConfig:
    return AtlasConfig(
        execution=ExecutionConfig(
            mode=ExecutionMode.OKX_DEMO,
            okx_demo=OkxDemoConfig(enabled=True),
        )
    )


def make_signal() -> TradeSignal:
    return TradeSignal(
        signal_id="signal-1",
        sequence_id="sequence-1",
        entry_event_id="reaction-1",
        symbol="BTC-USDT-SWAP",
        direction=TradeDirection.LONG,
        created_at=1_700_000_000_000,
        entry_model=EntryModel.MITIGATION,
        validation_hash="hash-1",
        status=RuntimeSignalStatus.NEW,
        entry_timestamp=1_700_000_000_000,
        requested_entry=100,
        zone_lower=99,
        zone_upper=101,
        execution_stop=95,
        setup_invalidation=94,
        minimum_target=108,
        dynamic_target=112,
        gross_rr=2.0,
        net_rr=1.8,
        direction_evidence=85,
        setup_quality=100,
        trade_readiness=100,
        signal_age_bars=0,
        strategy_id="TJR_EXACT",
        planned_entry=100,
        confirmation_candle_time=1_700_000_000_000,
        tp1=108,
        tp2=112,
    )


def make_sizing() -> PositionSizingResult:
    return PositionSizingResult(
        True, 1_000, 0.5, 5, 100, 95, 0.1, 10, 1, 10, 0.5, 0.6, "test"
    )


def make_broker(
    tmp_path,
    client=None,
    *,
    credentials=CREDS,
    kill_switch_active=None,
):
    config = demo_config()
    repository = AtlasRepository(tmp_path / "atlas.db")
    local = PaperBroker(
        config=config.paper,
        management=config.management,
        cost_engine=TradingCostEngine(),
        slippage_rate=0,
    )
    return OkxDemoBroker(
        config=config,
        repository=repository,
        local_broker=local,
        client=client or FakeDemoClient(),
        credentials=credentials,
        kill_switch_active=kill_switch_active,
    )


def test_client_always_signs_demo_header() -> None:
    transport = CaptureTransport()
    client = OkxDemoClient(
        credentials=CREDS,
        base_url="https://eea.okx.com",
        timeout=5,
        transport=transport,
    )

    client.get("/api/v5/account/balance")

    headers = transport.calls[0]["headers"]
    assert headers["x-simulated-trading"] == "1"
    assert headers["OK-ACCESS-KEY"] == "demo-key"
    assert headers["OK-ACCESS-SIGN"]
    assert "OK-ACCESS-TIMESTAMP" in headers


def test_missing_demo_header_is_blocked_before_transport() -> None:
    with pytest.raises(OkxDemoError):
        OkxDemoClient._validate_demo_headers({})


def test_production_credential_namespace_blocks_demo_start(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("OKX_LIVE_API_KEY", "production-key-must-not-be-used")
    result = make_broker(tmp_path, FakeDemoClient()).startup_check()
    assert not result.is_ready
    assert "Produktions-Credential" in result.reason


def test_partial_tp_fill_cannot_activate_break_even() -> None:
    partial = DemoOrderResult(
        client_order_id="tp1",
        order_id="1",
        state="partially_filled",
        requested_size=Decimal("10"),
        actual_fill=108.0,
        raw={},
        filled_size_contracts=Decimal("5"),
    )
    assert not OkxDemoPositionMonitor._fully_filled(partial)


def test_remote_position_without_protection_blocks_reconciliation(tmp_path) -> None:
    client = FakeDemoClient()
    client.remote_positions = [
        {
            "instId": "BTC-USDT-SWAP",
            "pos": "10",
            "mgnMode": "cross",
            "lever": "1",
        }
    ]
    broker = make_broker(tmp_path, client)
    assert broker.startup_check().is_ready
    result = broker.reconcile()
    assert not result.is_consistent
    assert "MISSING_PROTECTION:BTC-USDT-SWAP" in result.warnings


def test_missing_credentials_block_start_without_network(tmp_path) -> None:
    client = FakeDemoClient()
    broker = make_broker(tmp_path, client, credentials=OkxDemoCredentials("", "", ""))
    result = broker.startup_check()
    assert not result.is_ready
    assert result.status == "STARTUP_BLOCKED"


def test_kill_switch_blocks_demo_preflight_and_audits(tmp_path) -> None:
    broker = make_broker(
        tmp_path,
        FakeDemoClient(),
        kill_switch_active=lambda: True,
    )
    result = broker.startup_check()

    assert not result.is_ready
    assert "KILL_SWITCH_ACTIVE" in result.reason
    events = broker.repository.load_live_audit_events()
    assert any(item["event_type"] == "OKX_DEMO_REQUEST_BLOCKED" for item in events)


def test_failed_demo_account_check_blocks_start(tmp_path) -> None:
    client = FakeDemoClient()
    client.fail_account = True
    result = make_broker(tmp_path, client).startup_check()
    assert not result.is_ready
    assert "Kontoprüfung" in result.reason


def test_demo_order_uses_instrument_rules_and_actual_fill(tmp_path) -> None:
    client = FakeDemoClient()
    broker = make_broker(tmp_path, client)
    assert broker.startup_check().is_ready

    trade = broker.create_trade(make_signal(), make_sizing(), 1_700_000_000_000)

    assert trade.execution_mode == "OKX_DEMO"
    assert trade.actual_fill == 100.2
    assert trade.status.name == "ACTIVE"
    entry = next(payload for path, payload in client.posts if path.endswith("/order"))
    assert entry["sz"] == "1E+1"
    assert entry["attachAlgoOrds"][0]["slTriggerPx"] == "95"


def test_duplicate_client_order_id_does_not_send_again(tmp_path) -> None:
    client = FakeDemoClient()
    broker = make_broker(tmp_path, client)
    broker.startup_check()
    first = broker.place_entry(make_signal(), 0.1)
    post_count = len(client.posts)
    second = broker.place_entry(make_signal(), 0.1)
    assert second.client_order_id == first.client_order_id
    assert len(client.posts) == post_count


def test_timeout_recovers_by_client_order_id(tmp_path) -> None:
    client = FakeDemoClient()
    client.timeout_entry = True
    client.appear_after_timeout = True
    broker = make_broker(tmp_path, client)
    broker.startup_check()
    result = broker.place_entry(make_signal(), 0.1)
    assert result.state == "filled"
    assert len([path for path, _ in client.posts if path.endswith("/order")]) == 1


def test_timeout_with_unknown_state_blocks_retry(tmp_path) -> None:
    client = FakeDemoClient()
    client.timeout_entry = True
    broker = make_broker(tmp_path, client)
    broker.startup_check()
    with pytest.raises(UnknownOrderStateError):
        broker.place_entry(make_signal(), 0.1)
    with pytest.raises(UnknownOrderStateError):
        broker.place_entry(make_signal(), 0.1)
    assert len(client.posts) == 1


def test_partial_close_break_even_tp2_and_reconciliation(tmp_path) -> None:
    client = FakeDemoClient()
    broker = make_broker(tmp_path, client)
    broker.startup_check()
    trade = broker.create_trade(make_signal(), make_sizing(), 1_700_000_000_000)

    broker.close_partial(trade, quantity_fraction=0.5, action="tp1")
    broker.move_stop_to_break_even(replace(trade, remaining_quantity=0.05))
    broker.close_partial(trade, quantity_fraction=0.5, action="tp2")
    reconciliation = broker.reconcile()

    assert reconciliation.is_consistent
    assert any(path.endswith("order-algo") for path, _ in client.posts)
    actions = [
        payload["clOrdId"] for path, payload in client.posts if path.endswith("/order")
    ]
    assert len(set(actions)) == len(actions)


def test_live_execution_is_impossible() -> None:
    with pytest.raises(ValueError, match="Live-Trading"):
        ExecutionConfig(live_enabled=True)
    with pytest.raises(RuntimeError, match="Live-Orderausführung"):
        DisabledLiveBroker().create_trade(make_signal(), make_sizing(), 1)
