from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from engine.configuration import LiveConfig
from engine.live_models import (
    ExchangePreflightSnapshot,
    LiveOrder,
    OrderProposal,
    OrderStatus,
    RemoteOrder,
    RemotePosition,
)


class LiveExchangeError(RuntimeError):
    def __init__(
        self,
        code: str,
        *,
        retryable: bool = False,
        ambiguous_submission: bool = False,
    ) -> None:
        super().__init__(f"Börsenfehler {code}")
        self.code = code
        self.retryable = retryable
        self.ambiguous_submission = ambiguous_submission


@dataclass(frozen=True, slots=True)
class OkxLiveCredentials:
    api_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    passphrase: str = field(repr=False)

    @classmethod
    def from_environment(cls) -> OkxLiveCredentials:
        credentials = cls(
            api_key=os.getenv("OKX_LIVE_API_KEY", "").strip(),
            secret_key=os.getenv("OKX_LIVE_SECRET_KEY", "").strip(),
            passphrase=os.getenv("OKX_LIVE_PASSPHRASE", "").strip(),
        )
        if not all(
            (credentials.api_key, credentials.secret_key, credentials.passphrase)
        ):
            raise RuntimeError(
                "Live-Zugangsdaten fehlen in OKX_LIVE_API_KEY, "
                "OKX_LIVE_SECRET_KEY oder OKX_LIVE_PASSPHRASE."
            )
        return credentials


class LiveExchangeGateway(Protocol):
    def preflight(self, market: str) -> ExchangePreflightSnapshot: ...

    def find_order(self, market: str, client_order_id: str) -> RemoteOrder | None: ...

    def submit_order(
        self, proposal: OrderProposal, client_order_id: str
    ) -> RemoteOrder: ...

    def cancel_order(self, market: str, client_order_id: str) -> RemoteOrder: ...

    def place_protection(
        self,
        order: LiveOrder,
        *,
        quantity: float,
        stop_price: float,
    ) -> RemoteOrder: ...

    def open_orders(self) -> tuple[RemoteOrder, ...]: ...

    def open_positions(self) -> tuple[RemotePosition, ...]: ...


class OkxLiveClient:
    """Minimal signed REST client. Mutating requests are never auto-retried."""

    def __init__(
        self,
        *,
        credentials: OkxLiveCredentials,
        config: LiveConfig,
    ) -> None:
        self.credentials = credentials
        self.base_url = config.base_url.rstrip("/")
        self.timeout = config.request_timeout_seconds

    def request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        authenticated: bool = True,
        expiry_ms: int | None = None,
    ) -> dict[str, Any]:
        method = method.upper()
        query_string = urllib.parse.urlencode(query or {})
        request_path = path + (f"?{query_string}" if query_string else "")
        encoded_body = (
            json.dumps(body, separators=(",", ":"), sort_keys=True)
            if body is not None
            else ""
        )
        headers = {"Content-Type": "application/json"}
        if authenticated:
            timestamp = (
                datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
            signature_payload = f"{timestamp}{method}{request_path}{encoded_body}"
            signature = base64.b64encode(
                hmac.new(
                    self.credentials.secret_key.encode("utf-8"),
                    signature_payload.encode("utf-8"),
                    hashlib.sha256,
                ).digest()
            ).decode("ascii")
            headers.update(
                {
                    "OK-ACCESS-KEY": self.credentials.api_key,
                    "OK-ACCESS-SIGN": signature,
                    "OK-ACCESS-TIMESTAMP": timestamp,
                    "OK-ACCESS-PASSPHRASE": self.credentials.passphrase,
                }
            )
        if expiry_ms is not None:
            headers["expTime"] = str(expiry_ms)
        request = urllib.request.Request(
            self.base_url + request_path,
            data=encoded_body.encode("utf-8") if encoded_body else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise LiveExchangeError(
                f"HTTP_{error.code}", retryable=error.code >= 500
            ) from None
        except (TimeoutError, urllib.error.URLError):
            raise LiveExchangeError(
                "NETWORK_TIMEOUT",
                retryable=method == "GET",
                ambiguous_submission=method in {"POST", "PUT", "DELETE"},
            ) from None
        except (UnicodeDecodeError, ValueError):
            raise LiveExchangeError("INVALID_RESPONSE") from None
        if not isinstance(decoded, dict):
            raise LiveExchangeError("INVALID_RESPONSE")
        code = str(decoded.get("code", "0"))
        if code != "0":
            raise LiveExchangeError(code)
        return decoded


class OkxLiveGateway:
    STATE_MAP = {
        "live": OrderStatus.ACKNOWLEDGED,
        "partially_filled": OrderStatus.PARTIALLY_FILLED,
        "filled": OrderStatus.FILLED,
        "canceled": OrderStatus.CANCELLED,
        "mmp_canceled": OrderStatus.CANCELLED,
    }

    def __init__(self, *, client: OkxLiveClient, config: LiveConfig) -> None:
        self.client = client
        self.config = config

    def preflight(self, market: str) -> ExchangePreflightSnapshot:
        local_time_ms = int(time.time() * 1000)
        errors: list[str] = []
        try:
            server = self.client.request(
                "GET", "/api/v5/public/time", authenticated=False
            )
            server_time = int(self._first(server).get("ts", 0))
            account = self._first(self.client.request("GET", "/api/v5/account/config"))
            balance_payload = self.client.request(
                "GET", "/api/v5/account/balance", query={"ccy": "USDT"}
            )
            instruments = self._first(
                self.client.request(
                    "GET",
                    "/api/v5/account/instruments",
                    query={"instType": "SWAP", "instId": market},
                )
            )
            leverage_rows = self.client.request(
                "GET",
                "/api/v5/account/leverage-info",
                query={"instId": market, "mgnMode": self.config.required_margin_mode},
            ).get("data", [])
            orders = self.open_orders()
            positions = self.open_positions()
        except (LiveExchangeError, KeyError, TypeError, ValueError) as error:
            code = (
                error.code
                if isinstance(error, LiveExchangeError)
                else "PREFLIGHT_PARSE"
            )
            errors.append(code)
            return ExchangePreflightSnapshot(
                False,
                None,
                local_time_ms,
                (),
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                None,
                "USDT",
                errors=tuple(errors),
            )
        permission_text = str(account.get("perm", ""))
        permissions = tuple(
            item.strip().lower() for item in permission_text.split(",") if item.strip()
        )
        balance = self._balance(balance_payload)
        leverage_ok = bool(leverage_rows) and all(
            float(item.get("lever", 0)) <= self.config.maximum_leverage
            for item in leverage_rows
            if isinstance(item, dict)
        )
        margin_mode_ok = bool(leverage_rows) and all(
            str(item.get("mgnMode", self.config.required_margin_mode))
            == self.config.required_margin_mode
            for item in leverage_rows
            if isinstance(item, dict)
        )
        rules_ok = all(
            self._positive(instruments.get(key)) for key in ("tickSz", "lotSz", "minSz")
        )
        return ExchangePreflightSnapshot(
            True,
            server_time,
            local_time_ms,
            permissions,
            "withdraw" in permissions,
            str(account.get("acctLv", "")) in {"2", "3", "4"},
            str(account.get("posMode", "")) == "net_mode",
            margin_mode_ok,
            leverage_ok,
            rules_ok,
            str(instruments.get("state", "")) == "live",
            balance,
            "USDT",
            orders,
            positions,
            tuple(errors),
        )

    def find_order(self, market: str, client_order_id: str) -> RemoteOrder | None:
        try:
            response = self.client.request(
                "GET",
                "/api/v5/trade/order",
                query={"instId": market, "clOrdId": client_order_id},
            )
        except LiveExchangeError as error:
            if error.code in {"51603", "ORDER_NOT_FOUND"}:
                return None
            raise
        data = response.get("data", [])
        if not data:
            return None
        return self._remote(data[0])

    def submit_order(
        self, proposal: OrderProposal, client_order_id: str
    ) -> RemoteOrder:
        body: dict[str, Any] = {
            "instId": proposal.market,
            "tdMode": self.config.required_margin_mode,
            "clOrdId": client_order_id,
            "side": proposal.side.value,
            "ordType": proposal.order_type.value,
            "sz": self._number(proposal.quantity),
        }
        if proposal.price is not None:
            body["px"] = self._number(proposal.price)
        if proposal.reduce_only:
            body["reduceOnly"] = True
        response = self.client.request(
            "POST",
            "/api/v5/trade/order",
            body=body,
            expiry_ms=int(time.time() * 1000)
            + self.config.request_timeout_seconds * 1000,
        )
        result = self._first(response)
        result_code = str(result.get("sCode", "0"))
        if result_code != "0":
            raise LiveExchangeError(result_code)
        return RemoteOrder(
            client_order_id,
            str(result.get("ordId") or "") or None,
            proposal.market,
            OrderStatus.SUBMITTED,
            proposal.quantity,
            0.0,
        )

    def cancel_order(self, market: str, client_order_id: str) -> RemoteOrder:
        response = self.client.request(
            "POST",
            "/api/v5/trade/cancel-order",
            body={"instId": market, "clOrdId": client_order_id},
        )
        result = self._first(response)
        return RemoteOrder(
            client_order_id,
            str(result.get("ordId") or "") or None,
            market,
            OrderStatus.CANCEL_PENDING,
            0.0,
            0.0,
        )

    def place_protection(
        self,
        order: LiveOrder,
        *,
        quantity: float,
        stop_price: float,
    ) -> RemoteOrder:
        stop_client_id = f"{order.client_order_id[:23]}SL"
        protection_body: dict[str, Any] = {
            "instId": order.market,
            "tdMode": self.config.required_margin_mode,
            "clOrdId": stop_client_id,
            "side": "sell" if order.side.value == "buy" else "buy",
            "ordType": "conditional",
            "sz": self._number(quantity),
            "slTriggerPx": self._number(stop_price),
            "slOrdPx": "-1",
            "reduceOnly": True,
        }
        pending = self.client.request(
            "GET",
            "/api/v5/trade/orders-algo-pending",
            query={"ordType": "conditional", "instId": order.market},
        ).get("data", [])
        existing = next(
            (
                item
                for item in pending
                if isinstance(item, dict) and item.get("clOrdId") == stop_client_id
            ),
            None,
        )
        if existing is None:
            response = self.client.request(
                "POST",
                "/api/v5/trade/order-algo",
                body=protection_body,
            )
        else:
            response = self.client.request(
                "POST",
                "/api/v5/trade/amend-algos",
                body={
                    "instId": order.market,
                    "algoId": str(existing.get("algoId", "")),
                    "newSz": self._number(quantity),
                    "newSlTriggerPx": self._number(stop_price),
                    "newSlOrdPx": "-1",
                },
            )
        result = self._first(response)
        result_code = str(result.get("sCode", "0"))
        if result_code != "0":
            raise LiveExchangeError(result_code)
        return RemoteOrder(
            stop_client_id,
            str(result.get("algoId") or "") or None,
            order.market,
            OrderStatus.SUBMITTED,
            quantity,
            0.0,
        )

    def open_orders(self) -> tuple[RemoteOrder, ...]:
        response = self.client.request("GET", "/api/v5/trade/orders-pending")
        return tuple(
            self._remote(item)
            for item in response.get("data", [])
            if isinstance(item, dict)
        )

    def open_positions(self) -> tuple[RemotePosition, ...]:
        response = self.client.request("GET", "/api/v5/account/positions")
        positions: list[RemotePosition] = []
        for item in response.get("data", []):
            if not isinstance(item, dict):
                continue
            quantity = abs(float(item.get("pos") or 0))
            if quantity <= 0:
                continue
            positions.append(
                RemotePosition(
                    str(item.get("instId", "")),
                    str(
                        item.get("posSide")
                        or ("long" if float(item.get("pos", 0)) > 0 else "short")
                    ),
                    quantity,
                    float(str(item.get("avgPx"))) if item.get("avgPx") else None,
                )
            )
        return tuple(positions)

    @classmethod
    def _remote(cls, item: dict[str, Any]) -> RemoteOrder:
        requested = float(item.get("sz") or 0)
        filled = float(item.get("accFillSz") or item.get("fillSz") or 0)
        average = item.get("avgPx") or item.get("fillPx")
        return RemoteOrder(
            str(item.get("clOrdId", "")),
            str(item.get("ordId") or "") or None,
            str(item.get("instId", "")),
            cls.STATE_MAP.get(str(item.get("state", "")), OrderStatus.UNKNOWN),
            requested,
            filled,
            float(average) if average else None,
            abs(float(item.get("fee") or 0)),
        )

    @staticmethod
    def _first(payload: dict[str, Any]) -> dict[str, Any]:
        data = payload.get("data", [])
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise LiveExchangeError("EMPTY_RESPONSE")
        return data[0]

    @staticmethod
    def _balance(payload: dict[str, Any]) -> float | None:
        account = OkxLiveGateway._first(payload)
        for detail in account.get("details", []):
            if isinstance(detail, dict) and detail.get("ccy") == "USDT":
                return float(detail.get("eq") or detail.get("cashBal") or 0)
        return float(str(account.get("totalEq"))) if account.get("totalEq") else None

    @staticmethod
    def _positive(value: object) -> bool:
        try:
            return float(str(value)) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _number(value: float) -> str:
        return format(value, ".16g")
