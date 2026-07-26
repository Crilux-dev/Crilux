from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import socket
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from typing import Any, Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from engine.configuration import AtlasConfig, ExecutionMode
from engine.decision import TradeDirection
from engine.paper_manager import PaperBroker, PaperTradeEvent, PositionMonitor
from engine.paper_trading import PaperTrade, PaperTradeStatus
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingResult
from engine.runtime_models import TradeSignal


class OkxDemoError(RuntimeError):
    pass


class UnknownOrderStateError(OkxDemoError):
    pass


class JsonTransport(Protocol):
    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: int,
    ) -> dict[str, Any]: ...


class UrllibJsonTransport:
    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: int,
    ) -> dict[str, Any]:
        request = Request(url, data=body, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, socket.timeout) as error:
            raise ConnectionError(str(error)) from error
        if not isinstance(decoded, dict):
            raise OkxDemoError("OKX-Demo-Antwort ist kein JSON-Objekt.")
        return decoded


@dataclass(frozen=True, slots=True)
class OkxDemoCredentials:
    api_key: str
    secret_key: str
    passphrase: str

    @classmethod
    def from_environment(cls) -> OkxDemoCredentials:
        return cls(
            api_key=os.getenv("OKX_DEMO_API_KEY", "").strip(),
            secret_key=os.getenv("OKX_DEMO_API_SECRET", "").strip(),
            passphrase=os.getenv("OKX_DEMO_PASSPHRASE", "").strip(),
        )

    @property
    def complete(self) -> bool:
        return bool(self.api_key and self.secret_key and self.passphrase)


@dataclass(frozen=True, slots=True)
class DemoStartupResult:
    is_ready: bool
    status: str
    reason: str
    demo_header_verified: bool
    checks: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    available_balance_usdt: float | None = None
    checked_at: int | None = None


@dataclass(frozen=True, slots=True)
class InstrumentRules:
    instrument_id: str
    tick_size: Decimal
    lot_size: Decimal
    minimum_size: Decimal
    contract_value: Decimal
    contract_value_currency: str | None = None
    state: str | None = None

    def normalize_contracts(self, base_quantity: float) -> Decimal:
        value = Decimal(str(base_quantity))
        contracts = value / self.contract_value if self.contract_value > 0 else value
        normalized = (contracts / self.lot_size).to_integral_value(
            rounding=ROUND_DOWN
        ) * self.lot_size
        if normalized < self.minimum_size:
            raise ValueError(
                f"Normalisierte Größe {normalized} liegt unter {self.minimum_size}."
            )
        return normalized

    def normalize_price(self, price: float) -> Decimal:
        value = Decimal(str(price))
        return (value / self.tick_size).to_integral_value(
            rounding=ROUND_DOWN
        ) * self.tick_size

    def normalize_and_split_half(
        self,
        base_quantity: float,
    ) -> tuple[Decimal, Decimal, Decimal]:
        total = self.normalize_contracts(base_quantity)
        half = total / Decimal("2")
        normalized_half = (half / self.lot_size).to_integral_value(
            rounding=ROUND_DOWN
        ) * self.lot_size
        if (
            normalized_half < self.minimum_size
            or normalized_half * Decimal("2") != total
        ):
            raise ValueError(
                "Positionsgröße ist nach lotSz/minSz nicht exakt 50/50 teilbar."
            )
        return total, normalized_half, normalized_half


@dataclass(frozen=True, slots=True)
class DemoOrderResult:
    client_order_id: str
    order_id: str | None
    state: str
    requested_size: Decimal
    actual_fill: float | None
    raw: dict[str, Any]
    filled_size_contracts: Decimal | None = None


@dataclass(frozen=True, slots=True)
class DemoReconciliationResult:
    is_consistent: bool
    open_orders: tuple[dict[str, Any], ...]
    open_positions: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]
    protection_orders: tuple[dict[str, Any], ...] = ()


class OkxDemoClient:
    """Private REST client that always sends OKX's mandatory demo header."""

    ALLOWED_HOSTS = frozenset(
        {"eea.okx.com", "www.okx.com", "app.okx.com", "openapi.okx.com"}
    )

    def __init__(
        self,
        *,
        credentials: OkxDemoCredentials,
        base_url: str,
        timeout: int,
        transport: JsonTransport | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or parsed.hostname not in self.ALLOWED_HOSTS:
            raise ValueError("OKX-Demo-Basis-URL ist nicht explizit erlaubt.")
        self.credentials = credentials
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport or UrllibJsonTransport()

    def get(
        self, path: str, parameters: dict[str, str] | None = None
    ) -> dict[str, Any]:
        request_path = path
        if parameters:
            request_path += "?" + urlencode(sorted(parameters.items()))
        return self._request("GET", request_path, None)

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, payload)

    def _request(
        self,
        method: str,
        request_path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not self.credentials.complete:
            raise OkxDemoError("OKX-Demo-Zugangsdaten fehlen.")
        body_text = (
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
            if payload is not None
            else ""
        )
        timestamp = (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        prehash = f"{timestamp}{method}{request_path}{body_text}"
        signature = base64.b64encode(
            hmac.new(
                self.credentials.secret_key.encode("utf-8"),
                prehash.encode("utf-8"),
                hashlib.sha256,
            ).digest()
        ).decode("ascii")
        headers = {
            "Content-Type": "application/json",
            "OK-ACCESS-KEY": self.credentials.api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.credentials.passphrase,
            "x-simulated-trading": "1",
        }
        self._validate_demo_headers(headers)
        response = self.transport.request(
            method=method,
            url=self.base_url + request_path,
            headers=headers,
            body=body_text.encode("utf-8") if body_text else None,
            timeout=self.timeout,
        )
        if str(response.get("code", "")) != "0":
            raise OkxDemoError(
                f"OKX-Demo {response.get('code', '?')}: {response.get('msg', '')}"
            )
        return response

    @staticmethod
    def _validate_demo_headers(headers: dict[str, str]) -> None:
        if headers.get("x-simulated-trading") != "1":
            raise OkxDemoError(
                "Private Demo-Anfrage ohne x-simulated-trading=1 blockiert."
            )


class OkxDemoBroker:
    """Demo-only execution adapter; there is deliberately no production mode."""

    def __init__(
        self,
        *,
        config: AtlasConfig,
        repository: AtlasRepository,
        local_broker: PaperBroker,
        client: OkxDemoClient | None = None,
        credentials: OkxDemoCredentials | None = None,
        kill_switch_active: Callable[[], bool] | None = None,
    ) -> None:
        self.atlas_config = config
        self.repository = repository
        self.local_broker = local_broker
        self.config = local_broker.config
        self.credentials = credentials or OkxDemoCredentials.from_environment()
        self.client = client or OkxDemoClient(
            credentials=self.credentials,
            base_url=config.execution.okx_demo.base_url,
            timeout=config.execution.okx_demo.request_timeout_seconds,
        )
        self.startup_result: DemoStartupResult | None = None
        self.last_reconciliation_result: DemoReconciliationResult | None = None
        self.position_mode = "net_mode"
        self._preflight_in_progress = False
        self._kill_switch_active = kill_switch_active or (lambda: False)

    def startup_check(self) -> DemoStartupResult:
        execution = self.atlas_config.execution
        if execution.live_enabled:
            raise RuntimeError("Live-Trading ist technisch deaktiviert.")
        if execution.mode != ExecutionMode.OKX_DEMO or not execution.okx_demo.enabled:
            self.startup_result = DemoStartupResult(
                False,
                "STARTUP_BLOCKED",
                "OKX_DEMO ist nicht explizit aktiviert.",
                False,
                (),
                (),
            )
            return self.startup_result
        if any(
            os.getenv(name, "").strip()
            for name in (
                "OKX_LIVE_API_KEY",
                "OKX_LIVE_SECRET_KEY",
                "OKX_LIVE_PASSPHRASE",
                "OKX_API_KEY",
                "OKX_SECRET_KEY",
                "OKX_PASSPHRASE",
            )
        ):
            self.startup_result = DemoStartupResult(
                False,
                "STARTUP_BLOCKED",
                "Produktions-Credential-Namespace ist im Demo-Prozess gesetzt.",
                False,
                (),
                ("DEMO_PRODUCTION_CREDENTIAL_MIX_BLOCKED",),
            )
            return self.startup_result
        if not self.credentials.complete:
            self.startup_result = DemoStartupResult(
                False,
                "STARTUP_BLOCKED",
                "OKX_DEMO_API_KEY, OKX_DEMO_API_SECRET oder OKX_DEMO_PASSPHRASE fehlt.",
                False,
                (),
                (),
            )
            return self.startup_result
        self._preflight_in_progress = True
        try:
            self._guard_private_operation("PREFLIGHT_SERVER_TIME")
            server_time = self._first_data(self.client.get("/api/v5/public/time"))
            server_timestamp = int(server_time["ts"])
            if (
                abs(server_timestamp - int(time.time() * 1000))
                > self.atlas_config.live.maximum_clock_drift_ms
            ):
                raise OkxDemoError("Demo-Serverzeit ist nicht ausreichend synchron.")
            self._guard_private_operation("PREFLIGHT_BALANCE")
            balance = self.client.get("/api/v5/account/balance")
            balance_data = self._first_data(balance)
            details = balance_data.get("details")
            currencies = details if isinstance(details, list) else []
            usdt = next(
                (
                    item
                    for item in currencies
                    if isinstance(item, dict) and item.get("ccy") == "USDT"
                ),
                None,
            )
            if usdt is None or float(usdt.get("availBal") or 0.0) < 0:
                raise OkxDemoError(
                    "Demo-Kontowährung oder verfügbares USDT-Guthaben ist unbekannt."
                )
            available_balance = float(usdt.get("availBal") or 0.0)
            self._guard_private_operation("PREFLIGHT_ACCOUNT_CONFIG")
            account = self.client.get("/api/v5/account/config")
            account_data = self._first_data(account)
            self.position_mode = str(account_data.get("posMode") or "net_mode")
            permissions = str(account_data.get("perm") or "")
            if "trade" not in permissions.lower():
                raise OkxDemoError("Demo-API-Key besitzt keine Trading-Berechtigung.")
            if self.position_mode not in {"net_mode", "long_short_mode"}:
                raise OkxDemoError("Demo-Positionsmodus ist nicht kompatibel.")
            orders = self.open_orders()
            positions = self.open_positions()
            protection_orders = self.pending_protection_orders()
            if self.atlas_config.live.required_margin_mode != "cross":
                raise OkxDemoError("Demo-Orders müssen Cross-Margin verwenden.")
            if self.atlas_config.live.maximum_leverage > 1.0:
                raise OkxDemoError("Demo-Leverage überschreitet das Atlas-Maximum.")
            for position in positions:
                margin_mode = str(position.get("mgnMode") or "cross")
                leverage = float(position.get("lever") or 1)
                if margin_mode != "cross" or leverage > 1.0:
                    raise OkxDemoError(
                        "Remote Demo-Position verletzt Margin-/Leverage-Regel."
                    )
            for symbol in self.atlas_config.markets.enabled:
                rules = self.instrument_rules(symbol)
                if (
                    any(
                        value <= 0
                        for value in (
                            rules.tick_size,
                            rules.lot_size,
                            rules.minimum_size,
                            rules.contract_value,
                        )
                    )
                    or not rules.contract_value_currency
                    or rules.state != "live"
                ):
                    raise OkxDemoError(f"Instrumentregeln für {symbol} sind ungültig.")
            self._data(balance)
        except (ConnectionError, KeyError, OkxDemoError, ValueError) as error:
            self._preflight_in_progress = False
            self.startup_result = DemoStartupResult(
                False,
                "STARTUP_BLOCKED",
                f"Demo-Kontoprüfung fehlgeschlagen: {error}",
                True,
                (),
                (),
            )
            return self.startup_result
        self._preflight_in_progress = False
        warnings = tuple(
            item
            for item in (
                "REMOTE_ORDERS_REQUIRE_RECONCILIATION" if orders else "",
                "REMOTE_POSITIONS_REQUIRE_RECONCILIATION" if positions else "",
                (
                    "REMOTE_PROTECTION_RECONCILIATION_REQUIRED"
                    if positions or protection_orders
                    else ""
                ),
            )
            if item
        )
        self.startup_result = DemoStartupResult(
            True,
            "READY",
            "Demo-Konto authentifiziert; x-simulated-trading=1 ist erzwungen.",
            True,
            (
                "DEMO_MODE_EXPLICIT",
                "DEMO_CREDENTIAL_NAMESPACE",
                "DEMO_ACCOUNT_AUTHENTICATED",
                "SERVER_TIME_SYNCHRONIZED",
                "ACCOUNT_PERMISSIONS_CHECKED",
                "USDT_BALANCE_VERIFIED",
                "POSITION_MODE_COMPATIBLE",
                "CROSS_MARGIN_REQUIRED",
                "MAXIMUM_LEVERAGE_ONE",
                "INSTRUMENT_RULES_COMPLETE",
                "OPEN_ORDERS_QUERIED",
                "OPEN_POSITIONS_QUERIED",
                "PROTECTION_ORDERS_QUERIED",
                "DEMO_HEADER_ENFORCED",
            ),
            warnings,
            available_balance_usdt=available_balance,
            checked_at=int(time.time() * 1000),
        )
        return self.startup_result

    def create_trade(
        self,
        signal: TradeSignal,
        sizing: PositionSizingResult,
        timestamp: int,
    ) -> PaperTrade:
        self._guard_private_operation("CREATE_TRADE")
        reconciliation = self.reconcile()
        if not reconciliation.is_consistent:
            raise RuntimeError(
                "RECONCILIATION_REQUIRED: Remote Demo-Zustand ist nicht eindeutig."
            )
        if sizing.quantity is None:
            raise ValueError("OKX-Demo benötigt eine gültige Positionsgröße.")
        result = self.place_entry(signal, sizing.quantity)
        rules = self.instrument_rules(signal.symbol)
        filled_base_quantity = (
            float(result.filled_size_contracts * rules.contract_value)
            if result.filled_size_contracts is not None
            else None
        )
        effective_sizing = (
            self._resize_sizing(sizing, filled_base_quantity)
            if filled_base_quantity is not None
            else sizing
        )
        fill_timestamp = int(result.raw.get("fillTime") or timestamp)
        if result.actual_fill is not None and filled_base_quantity is not None:
            self.repository.record_broker_fill(
                fill_id=f"{result.client_order_id}:entry",
                client_order_id=result.client_order_id,
                fill_type="entry",
                timestamp=fill_timestamp,
                price=result.actual_fill,
                quantity=filled_base_quantity,
                payload=result,
            )
        local = self.local_broker.create_trade(signal, effective_sizing, timestamp)
        actual = result.actual_fill
        active = result.state in {"filled", "partially_filled"} and actual is not None
        estimate = (
            self.local_broker.cost_engine.estimate(
                entry=actual,
                stop=signal.execution_stop,
                target=signal.dynamic_target,
            )
            if actual is not None
            else None
        )
        return replace(
            local,
            status=(
                PaperTradeStatus.ACTIVE if active else PaperTradeStatus.PENDING_ORDER
            ),
            entry=actual or local.entry,
            simulated_fill_price=actual,
            actual_fill=actual,
            estimated_cost_points_per_unit=(
                estimate.estimated_total_cost_points
                if estimate is not None
                else local.estimated_cost_points_per_unit
            ),
            estimated_costs=(
                estimate.estimated_total_cost_points
                * float(effective_sizing.quantity or 0.0)
                if estimate is not None
                else local.estimated_costs
            ),
            gross_rr=estimate.gross_rr if estimate is not None else local.gross_rr,
            net_rr=estimate.net_rr if estimate is not None else local.net_rr,
            entry_timestamp=fill_timestamp if active else None,
            execution_mode="OKX_DEMO",
            reason=(
                "OKX-Demo-Marketorder bestätigt und Fill übernommen."
                if active
                else "OKX-Demo-Order gesendet; eindeutiger Fill steht noch aus."
            ),
        )

    @staticmethod
    def _resize_sizing(
        sizing: PositionSizingResult,
        filled_quantity: float,
    ) -> PositionSizingResult:
        original = float(sizing.quantity or 0.0)
        if filled_quantity <= 0 or original <= 0 or filled_quantity > original:
            raise ValueError("Demo-Fillmenge ist mit der Planung nicht konsistent.")
        ratio = filled_quantity / original
        return replace(
            sizing,
            quantity=filled_quantity,
            nominal_position_value=(
                float(sizing.nominal_position_value or 0.0) * ratio
            ),
            margin=float(sizing.margin or 0.0) * ratio,
            maximum_loss_before_costs=(
                float(sizing.maximum_loss_before_costs or 0.0) * ratio
            ),
            maximum_loss_with_costs=(
                float(sizing.maximum_loss_with_costs or 0.0) * ratio
            ),
        )

    def fill_price(self, trade: PaperTrade, candle: Any) -> float | None:
        del candle
        return self.sync_trade(trade).actual_fill

    def place_entry(self, signal: TradeSignal, base_quantity: float) -> DemoOrderResult:
        self._guard_private_operation("PLACE_ENTRY")
        client_id = self.client_order_id(signal.sequence_id, "entry")
        existing = self.repository.load_broker_order(client_id)
        if existing is not None:
            if str(existing.get("state", existing.get("status", "unknown"))) in {
                "unknown",
                "requested",
            }:
                raise UnknownOrderStateError(
                    "Gespeicherter Orderstatus ist unbekannt; neue Aktion blockiert."
                )
            rules = self.instrument_rules(signal.symbol)
            size, _tp1, _tp2 = rules.normalize_and_split_half(base_quantity)
            return self._order_result(existing, client_id, size)
        remote = self._find_order(signal.symbol, client_id)
        if remote is not None:
            rules = self.instrument_rules(signal.symbol)
            size, _tp1, _tp2 = rules.normalize_and_split_half(base_quantity)
            remote = dict(remote)
            remote.setdefault("sz", str(size))
            self.repository.save_broker_order(
                client_order_id=client_id,
                sequence_id=signal.sequence_id,
                broker_mode="OKX_DEMO",
                status=str(remote.get("state", "unknown")),
                payload=remote,
            )
            return self._order_result(remote, client_id, size)
        rules = self.instrument_rules(signal.symbol)
        size, _tp1_size, _tp2_size = rules.normalize_and_split_half(base_quantity)
        stop = rules.normalize_price(signal.execution_stop)
        payload: dict[str, Any] = {
            "instId": signal.symbol,
            "tdMode": "cross",
            "clOrdId": client_id,
            "side": "buy" if signal.direction == TradeDirection.LONG else "sell",
            "ordType": "market",
            "sz": str(size),
            "attachAlgoOrds": [
                {
                    "attachAlgoClOrdId": self.client_order_id(
                        signal.sequence_id, "stop"
                    ),
                    "slTriggerPx": str(stop),
                    "slOrdPx": "-1",
                    "slTriggerPxType": "last",
                }
            ],
        }
        if self.position_mode == "long_short_mode":
            payload["posSide"] = (
                "long" if signal.direction == TradeDirection.LONG else "short"
            )
        reserved = self.repository.save_broker_order(
            client_order_id=client_id,
            sequence_id=signal.sequence_id,
            broker_mode="OKX_DEMO",
            status="requested",
            payload=payload,
        )
        if not reserved:
            stored = self.repository.load_broker_order(client_id) or payload
            return self._order_result(stored, client_id, size)
        try:
            response = self.client.post("/api/v5/trade/order", payload)
        except ConnectionError as error:
            found = self._find_order(signal.symbol, client_id)
            if found is None:
                self.repository.update_broker_order(
                    client_id, status="unknown", payload=payload
                )
                raise UnknownOrderStateError(
                    "Orderstatus nach Timeout unbekannt; keine automatische Wiederholung."
                ) from error
            response = {"code": "0", "data": [found]}
        data = self._first_data(response)
        details = self._find_order(signal.symbol, client_id) or data
        details = dict(details)
        details.setdefault("sz", str(size))
        self.repository.update_broker_order(
            client_id, status=str(details.get("state", "submitted")), payload=details
        )
        return self._order_result(details, client_id, size)

    def instrument_rules(self, instrument_id: str) -> InstrumentRules:
        self._guard_private_operation("INSTRUMENT_RULES")
        response = self.client.get(
            "/api/v5/account/instruments",
            {"instType": "SWAP", "instId": instrument_id},
        )
        data = self._first_data(response)
        return InstrumentRules(
            instrument_id=instrument_id,
            tick_size=Decimal(str(data["tickSz"])),
            lot_size=Decimal(str(data["lotSz"])),
            minimum_size=Decimal(str(data["minSz"])),
            contract_value=Decimal(str(data.get("ctVal") or "1")),
            contract_value_currency=(
                str(data["ctValCcy"]) if data.get("ctValCcy") else None
            ),
            state=str(data["state"]) if data.get("state") else None,
        )

    def get_order(self, instrument_id: str, client_order_id: str) -> dict[str, Any]:
        self._guard_private_operation("GET_ORDER")
        response = self.client.get(
            "/api/v5/trade/order",
            {"instId": instrument_id, "clOrdId": client_order_id},
        )
        return self._first_data(response)

    def open_orders(self) -> tuple[dict[str, Any], ...]:
        self._guard_private_operation("OPEN_ORDERS")
        return self._data(self.client.get("/api/v5/trade/orders-pending"))

    def open_positions(self) -> tuple[dict[str, Any], ...]:
        self._guard_private_operation("OPEN_POSITIONS")
        return self._data(self.client.get("/api/v5/account/positions"))

    def pending_protection_orders(self) -> tuple[dict[str, Any], ...]:
        self._guard_private_operation("PROTECTION_ORDERS")
        return self._data(
            self.client.get(
                "/api/v5/trade/orders-algo-pending",
                {"ordType": "conditional"},
            )
        )

    def cancel_pending_order(self, trade: PaperTrade) -> dict[str, Any]:
        self._guard_private_operation("CANCEL_ORDER")
        payload = {
            "instId": trade.symbol,
            "clOrdId": self.client_order_id(trade.sequence_id, "entry"),
        }
        response = self.client.post("/api/v5/trade/cancel-order", payload)
        self.repository.update_broker_order(
            payload["clOrdId"], status="canceled", payload=self._first_data(response)
        )
        return response

    def close_partial(
        self,
        trade: PaperTrade,
        *,
        quantity_fraction: float,
        action: str,
    ) -> DemoOrderResult:
        self._guard_private_operation("PARTIAL_CLOSE")
        if not 0 < quantity_fraction <= 1:
            raise ValueError("Schließungsanteil muss zwischen 0 und 1 liegen.")
        client_id = self.client_order_id(trade.sequence_id, action)
        quantity = float(trade.remaining_quantity or 0.0) * quantity_fraction
        rules = self.instrument_rules(trade.symbol)
        size = rules.normalize_contracts(quantity)
        payload = {
            "instId": trade.symbol,
            "tdMode": "cross",
            "clOrdId": client_id,
            "side": "sell" if trade.direction == TradeDirection.LONG else "buy",
            "ordType": "market",
            "sz": str(size),
            "reduceOnly": True,
        }
        if self.position_mode == "long_short_mode":
            payload["posSide"] = (
                "long" if trade.direction == TradeDirection.LONG else "short"
            )
        existing = self.repository.load_broker_order(client_id)
        if existing is not None:
            state = str(existing.get("state", existing.get("status", "unknown")))
            if state in {"requested", "live", "partially_filled"}:
                remote = self._find_order(trade.symbol, client_id)
                if remote is None:
                    raise UnknownOrderStateError(
                        "Teilclose-Zustand remote nicht eindeutig; Lifecycle blockiert."
                    )
                self.repository.update_broker_order(
                    client_id,
                    status=str(remote.get("state", "unknown")),
                    payload=remote,
                )
                return self._order_result(remote, client_id, size)
            if state == "unknown":
                raise UnknownOrderStateError(
                    "Teilclose-Zustand ist unbekannt; Lifecycle blockiert."
                )
            return self._order_result(existing, client_id, size)
        if not self.repository.save_broker_order(
            client_order_id=client_id,
            sequence_id=trade.sequence_id,
            broker_mode="OKX_DEMO",
            status="requested",
            payload=payload,
        ):
            raise UnknownOrderStateError("Duplicate Client-Order-ID ohne Zustand.")
        response = self.client.post("/api/v5/trade/order", payload)
        details = self._find_order(trade.symbol, client_id) or self._first_data(
            response
        )
        self.repository.update_broker_order(
            client_id, status=str(details.get("state", "submitted")), payload=details
        )
        result = self._order_result(details, client_id, size)
        if result.actual_fill is not None:
            self.repository.record_broker_fill(
                fill_id=f"{client_id}:{action}",
                client_order_id=client_id,
                fill_type=action,
                timestamp=int(
                    details.get("fillTime")
                    or datetime.now(timezone.utc).timestamp() * 1000
                ),
                price=result.actual_fill,
                quantity=quantity,
                payload=result,
            )
        return result

    def move_stop_to_break_even(self, trade: PaperTrade) -> dict[str, Any]:
        self._guard_private_operation("MOVE_STOP_BREAK_EVEN")
        rules = self.instrument_rules(trade.symbol)
        stop = rules.normalize_price(trade.actual_fill or trade.entry)
        payload = {
            "instId": trade.symbol,
            "tdMode": "cross",
            "side": "sell" if trade.direction == TradeDirection.LONG else "buy",
            "ordType": "conditional",
            "sz": str(
                rules.normalize_contracts(float(trade.remaining_quantity or 0.0))
            ),
            "slTriggerPx": str(stop),
            "slOrdPx": "-1",
            "slTriggerPxType": "last",
            "reduceOnly": True,
            "algoClOrdId": self.client_order_id(trade.sequence_id, "breakEven"),
        }
        if self.position_mode == "long_short_mode":
            payload["posSide"] = (
                "long" if trade.direction == TradeDirection.LONG else "short"
            )
        response = self.client.post("/api/v5/trade/order-algo", payload)
        self.repository.save_broker_reconciliation(
            state_id=self.client_order_id(trade.sequence_id, "breakEven"),
            status="break_even_updated",
            payload=response,
        )
        return response

    def sync_trade(self, trade: PaperTrade) -> PaperTrade:
        self._guard_private_operation("SYNC_TRADE")
        details = self.get_order(
            trade.symbol, self.client_order_id(trade.sequence_id, "entry")
        )
        state = str(details.get("state", "unknown"))
        fill = self._optional_float(details.get("avgPx"))
        if state in {"filled", "partially_filled"} and fill is not None:
            return replace(
                trade,
                status=PaperTradeStatus.ACTIVE,
                entry=fill,
                actual_fill=fill,
                simulated_fill_price=fill,
                entry_timestamp=int(details.get("fillTime") or trade.updated_at),
                reason="OKX-Demo-Fill reconciled.",
            )
        if state not in {"live", "partially_filled", "filled"}:
            raise UnknownOrderStateError(f"Unbekannter Demo-Orderstatus: {state}")
        return trade

    def reconcile(self) -> DemoReconciliationResult:
        self._guard_private_operation("RECONCILE")
        orders = self.open_orders()
        positions = self.open_positions()
        protections = self.pending_protection_orders()
        warnings = [
            f"Unbekannter Orderstatus {item.get('state')}"
            for item in orders
            if item.get("state") not in {"live", "partially_filled"}
        ]
        protected_symbols = {
            str(item.get("instId"))
            for item in protections
            if item.get("instId") and item.get("state", "live") in {"live", "effective"}
        }
        for position in positions:
            size = abs(float(position.get("pos") or 0.0))
            symbol = str(position.get("instId") or "")
            if size > 0 and symbol not in protected_symbols:
                warnings.append(f"MISSING_PROTECTION:{symbol}")
        warning_tuple = tuple(warnings)
        result = DemoReconciliationResult(
            not warning_tuple,
            orders,
            positions,
            warning_tuple,
            protections,
        )
        self.repository.save_broker_reconciliation(
            state_id="okx-demo",
            status="consistent" if result.is_consistent else "blocked",
            payload=result,
        )
        self.last_reconciliation_result = result
        return result

    def _guard_private_operation(self, operation: str) -> None:
        execution = self.atlas_config.execution
        blockers: list[str] = []
        if execution.mode != ExecutionMode.OKX_DEMO or not execution.okx_demo.enabled:
            blockers.append("DEMO_MODE_NOT_EXPLICIT")
        if execution.live_enabled:
            blockers.append("PRODUCTION_FLAG_FORBIDDEN")
        if not self.credentials.complete:
            blockers.append("DEMO_CREDENTIALS_INCOMPLETE")
        if self._kill_switch_active():
            blockers.append("KILL_SWITCH_ACTIVE")
        if any(
            os.getenv(name, "").strip()
            for name in (
                "OKX_LIVE_API_KEY",
                "OKX_LIVE_SECRET_KEY",
                "OKX_LIVE_PASSPHRASE",
                "OKX_API_KEY",
                "OKX_SECRET_KEY",
                "OKX_PASSPHRASE",
            )
        ):
            blockers.append("PRODUCTION_CREDENTIAL_NAMESPACE_PRESENT")
        if not self._preflight_in_progress and (
            self.startup_result is None or not self.startup_result.is_ready
        ):
            blockers.append("DEMO_PREFLIGHT_NOT_READY")
        if not blockers:
            return
        self.repository.append_live_audit_event(
            event_type="OKX_DEMO_REQUEST_BLOCKED",
            payload={
                "operation": operation,
                "blockers": blockers,
                "broker_mode": "OKX_DEMO",
            },
        )
        raise OkxDemoError(f"OKX-DEMO BLOCKED ({operation}): " + ", ".join(blockers))

    @staticmethod
    def client_order_id(sequence_id: str, action: str) -> str:
        digest = hashlib.sha256(f"{sequence_id}|{action}".encode("utf-8")).hexdigest()
        return f"AT{action[:5]}{digest[:24]}"[:32]

    def _find_order(
        self, instrument_id: str, client_order_id: str
    ) -> dict[str, Any] | None:
        try:
            return self.get_order(instrument_id, client_order_id)
        except OkxDemoError as error:
            if "51603" in str(error) or "does not exist" in str(error).lower():
                return None
            raise

    @staticmethod
    def _order_result(
        payload: dict[str, Any], client_id: str, size: Decimal
    ) -> DemoOrderResult:
        state = str(payload.get("state", "unknown"))
        filled_raw = payload.get("accFillSz")
        filled_size = (
            Decimal(str(filled_raw))
            if filled_raw not in {None, ""}
            else size if state == "filled" else None
        )
        return DemoOrderResult(
            client_order_id=client_id,
            order_id=str(payload.get("ordId")) if payload.get("ordId") else None,
            state=state,
            requested_size=size,
            actual_fill=OkxDemoBroker._optional_float(payload.get("avgPx")),
            raw=payload,
            filled_size_contracts=filled_size,
        )

    @staticmethod
    def _first_data(response: dict[str, Any]) -> dict[str, Any]:
        data = OkxDemoBroker._data(response)
        if not data:
            raise OkxDemoError("OKX-Demo-Antwort enthält keine Daten.")
        return data[0]

    @staticmethod
    def _data(response: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        data = response.get("data", ())
        if not isinstance(data, list):
            raise OkxDemoError("OKX-Demo-Datenformat ist ungültig.")
        return tuple(item for item in data if isinstance(item, dict))

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None


class OkxDemoPositionMonitor:
    """Executes TJR management on demo first, then mirrors the confirmed result."""

    def __init__(self, broker: OkxDemoBroker, local_monitor: PositionMonitor) -> None:
        self.broker = broker
        self.local_monitor = local_monitor

    def update(
        self, trade: PaperTrade, candle: Any
    ) -> tuple[PaperTrade, tuple[PaperTradeEvent, ...]]:
        if trade.status in {
            PaperTradeStatus.PENDING_ENTRY,
            PaperTradeStatus.PENDING_ORDER,
        }:
            trade = self.broker.sync_trade(trade)
            if trade.status == PaperTradeStatus.PENDING_ORDER:
                return trade, ()
        if trade.status in {PaperTradeStatus.ACTIVE, PaperTradeStatus.TP1_HIT}:
            adverse = (
                candle.low <= trade.execution_stop
                if trade.direction == TradeDirection.LONG
                else candle.high >= trade.execution_stop
            )
            tp1_pending = any(not item.hit for item in trade.partial_targets)
            tp1 = trade.tp1 if trade.tp1 is not None else trade.target
            tp2 = trade.tp2 if trade.tp2 is not None else trade.target
            tp1_hit = tp1_pending and (
                candle.high >= tp1
                if trade.direction == TradeDirection.LONG
                else candle.low <= tp1
            )
            tp2_hit = (
                candle.high >= tp2
                if trade.direction == TradeDirection.LONG
                else candle.low <= tp2
            )
            if adverse:
                result = self.broker.close_partial(
                    trade, quantity_fraction=1.0, action="stop"
                )
                if not self._fully_filled(result):
                    return trade, ()
            elif tp2_hit:
                if tp1_pending:
                    first = self.broker.close_partial(
                        trade, quantity_fraction=0.5, action="tp1"
                    )
                    if not self._fully_filled(first):
                        return trade, ()
                    second = self.broker.close_partial(
                        trade, quantity_fraction=0.5, action="tp2"
                    )
                    if not self._fully_filled(second):
                        return trade, ()
                else:
                    second = self.broker.close_partial(
                        trade, quantity_fraction=1.0, action="tp2"
                    )
                    if not self._fully_filled(second):
                        return trade, ()
            elif tp1_hit:
                first = self.broker.close_partial(
                    trade, quantity_fraction=0.5, action="tp1"
                )
                if not self._fully_filled(first):
                    return trade, ()
                remaining = replace(
                    trade,
                    remaining_quantity=float(trade.remaining_quantity or 0.0) * 0.5,
                )
                self.broker.move_stop_to_break_even(remaining)
        return self.local_monitor.update(trade, candle)

    @staticmethod
    def _fully_filled(result: DemoOrderResult) -> bool:
        return (
            result.state == "filled"
            and result.actual_fill is not None
            and result.filled_size_contracts == result.requested_size
        )

    def manual_close(
        self,
        trade: PaperTrade,
        *,
        timestamp: int,
        exit_price: float | None = None,
    ) -> tuple[PaperTrade, PaperTradeEvent]:
        if trade.status == PaperTradeStatus.PENDING_ORDER:
            self.broker.cancel_pending_order(trade)
            trade = replace(trade, status=PaperTradeStatus.PENDING_ENTRY)
        elif trade.status not in {
            PaperTradeStatus.PENDING_ENTRY,
            PaperTradeStatus.PENDING_ORDER,
        }:
            self.broker.close_partial(trade, quantity_fraction=1.0, action="manual")
        return self.local_monitor.manual_close(
            trade, timestamp=timestamp, exit_price=exit_price
        )
