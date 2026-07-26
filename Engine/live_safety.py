from __future__ import annotations

import json
import os
import random
import secrets
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable

from engine.configuration import LiveRiskConfig
from engine.live_models import (
    ExchangePreflightSnapshot,
    LivePreflightResult,
    LiveRiskSnapshot,
    LiveStatus,
    PreflightCheck,
    RiskDecision,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass(frozen=True, slots=True)
class InstanceLease:
    acquired: bool
    read_only: bool
    instance_id: str
    reason: str


class SingleInstanceGuard:
    """Fail-closed process lease. A second process is read-only."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.instance_id = secrets.token_hex(12)
        self.started_at = _now_ms()
        self._owned = False

    def acquire(self) -> InstanceLease:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "started_at": self.started_at,
            "heartbeat_at": _now_ms(),
            "instance_id": self.instance_id,
        }
        try:
            descriptor = os.open(
                self.path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            return InstanceLease(
                False,
                True,
                self.instance_id,
                "Eine Atlas-Instanz besitzt bereits die Live-Lease.",
            )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        self._owned = True
        return InstanceLease(True, False, self.instance_id, "Live-Lease erworben.")

    def heartbeat(self) -> bool:
        if not self._owned:
            return False
        current = self._read()
        if current.get("instance_id") != self.instance_id:
            self._owned = False
            return False
        current["heartbeat_at"] = _now_ms()
        _atomic_json(self.path, current)
        return True

    def release(self) -> None:
        if not self._owned:
            return
        current = self._read()
        if current.get("instance_id") == self.instance_id:
            self.path.unlink(missing_ok=True)
        self._owned = False

    @property
    def owned(self) -> bool:
        return self._owned

    def _read(self) -> dict[str, object]:
        try:
            decoded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return decoded if isinstance(decoded, dict) else {}


class PersistentKillSwitch:
    RESET_PHRASE = "RESET ATLAS KILL SWITCH"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def active(self) -> bool:
        return bool(self._state().get("active", False))

    def activate(self, reason: str, *, source: str = "system") -> None:
        _atomic_json(
            self.path,
            {
                "active": True,
                "reason": reason,
                "source": source,
                "changed_at": _now_ms(),
            },
        )

    def reset(self, phrase: str) -> bool:
        if not secrets.compare_digest(phrase, self.RESET_PHRASE):
            return False
        _atomic_json(
            self.path,
            {
                "active": False,
                "reason": "Manuell zurückgesetzt",
                "source": "operator",
                "changed_at": _now_ms(),
            },
        )
        return True

    def describe(self) -> str:
        state = self._state()
        if not state.get("active", False):
            return "INAKTIV"
        return f"AKTIV – {state.get('reason', 'kein Grund gespeichert')}"

    def _state(self) -> dict[str, object]:
        if not self.path.exists():
            return {"active": False}
        try:
            decoded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"active": True, "reason": "Kill-Switch-Datei nicht lesbar"}
        return decoded if isinstance(decoded, dict) else {"active": True}


class LiveQualificationStore:
    REQUIRED_PHASES = (
        "test_suite",
        "paper_soak",
        "shadow_soak",
        "demo_sandbox",
        "operator_review",
    )
    CONFIRM_PHRASE = "DOCUMENT LIVE QUALIFICATION"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def status(self) -> dict[str, bool]:
        empty = {name: False for name in self.REQUIRED_PHASES}
        if not self.path.exists():
            return empty
        try:
            decoded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
        if not isinstance(decoded, dict):
            return empty
        return {name: decoded.get(name) is True for name in self.REQUIRED_PHASES}

    @property
    def complete(self) -> bool:
        return all(self.status().values())

    def document_phase(self, phase: str, phrase: str) -> bool:
        if phase not in self.REQUIRED_PHASES:
            raise ValueError(f"Unbekannte Qualifikationsphase: {phase}")
        if not secrets.compare_digest(phrase, self.CONFIRM_PHRASE):
            return False
        state = self.status()
        state[phase] = True
        payload: dict[str, object] = dict(state)
        payload["updated_at"] = _now_ms()
        _atomic_json(self.path, payload)
        return True


class LiveRiskEngine:
    def __init__(self, config: LiveRiskConfig) -> None:
        self.config = config

    def evaluate(self, snapshot: LiveRiskSnapshot) -> RiskDecision:
        budget = self.config.trade_risk_budget(snapshot.account_balance)
        daily_limit = self.config.daily_loss_limit(snapshot.account_balance)
        blockers: list[str] = []
        if snapshot.account_currency.upper() != "USDT":
            blockers.append("risk_currency_not_usdt")
        if snapshot.requested_risk <= 0 or snapshot.requested_risk > budget:
            blockers.append("trade_risk_limit")
        if snapshot.open_positions >= self.config.maximum_concurrent_positions:
            blockers.append("maximum_concurrent_positions")
        if (
            snapshot.trades_for_market_today
            >= self.config.maximum_trades_per_market_per_day
        ):
            blockers.append("market_daily_trade_limit")
        if snapshot.total_trades_today >= self.config.maximum_total_trades_per_day:
            blockers.append("total_daily_trade_limit")
        if snapshot.consecutive_losses >= self.config.consecutive_loss_stop:
            blockers.append("consecutive_loss_stop")
        if snapshot.realized_loss_today >= daily_limit:
            blockers.append("daily_loss_limit")
        if snapshot.net_rr < self.config.minimum_net_rr:
            blockers.append("net_rr_below_minimum")
        return RiskDecision(not blockers, budget, daily_limit, tuple(blockers))


class LiveSafetyGate:
    def __init__(
        self,
        *,
        maximum_clock_drift_ms: int,
        kill_switch: PersistentKillSwitch,
        qualification: LiveQualificationStore,
        instance_guard: SingleInstanceGuard,
    ) -> None:
        self.maximum_clock_drift_ms = maximum_clock_drift_ms
        self.kill_switch = kill_switch
        self.qualification = qualification
        self.instance_guard = instance_guard

    def evaluate(self, snapshot: ExchangePreflightSnapshot) -> LivePreflightResult:
        checks: list[PreflightCheck] = []

        def check(name: str, passed: bool, detail: str) -> None:
            checks.append(PreflightCheck(name, passed, detail))

        clock_ok = (
            snapshot.server_time_ms is not None
            and abs(snapshot.local_time_ms - snapshot.server_time_ms)
            <= self.maximum_clock_drift_ms
        )
        permissions = {item.lower() for item in snapshot.permissions}
        check("single_instance", self.instance_guard.owned, "Exklusive Live-Lease")
        check("kill_switch", not self.kill_switch.active, self.kill_switch.describe())
        check("qualification", self.qualification.complete, "Soak-Phasen dokumentiert")
        check("exchange_connection", snapshot.connected, "Börsenverbindung")
        check("clock_sync", clock_ok, "Serverzeit innerhalb Toleranz")
        check(
            "read_permission",
            "read_only" in permissions or "read" in permissions,
            "Read",
        )
        check("trade_permission", "trade" in permissions, "Trade")
        check(
            "no_withdrawal", not snapshot.withdrawal_permission, "Kein Withdraw-Recht"
        )
        check("account_mode", snapshot.account_mode_ok, "Kontomodus")
        check("position_mode", snapshot.position_mode_ok, "Positionsmodus")
        check("margin_mode", snapshot.margin_mode_ok, "Margin-Modus")
        check("leverage", snapshot.leverage_ok, "Leverage-Limit")
        check("instrument_rules", snapshot.instrument_rules_ok, "Tick/Lot/Min-Size")
        check(
            "instrument_tradeable",
            snapshot.instrument_tradeable,
            "Instrument handelbar",
        )
        check(
            "positive_balance",
            bool(snapshot.balance and snapshot.balance > 0),
            "Kontostand",
        )
        check(
            "known_orders", not snapshot.open_orders, "Keine unbekannten offenen Orders"
        )
        check(
            "known_positions",
            not snapshot.open_positions,
            "Keine unbekannten Positionen",
        )
        check("exchange_errors", not snapshot.errors, "Keine Preflight-Fehler")
        blockers = tuple(item.name for item in checks if not item.passed)
        status = LiveStatus.LOCKED if blockers else LiveStatus.AWAITING_CONFIRMATION
        return LivePreflightResult(not blockers, status, tuple(checks), blockers)


class LiveSessionAuthorizer:
    """Two-step authorization kept only in memory for the current process."""

    WORDS = ("ATLAS", "TINY", "RISK", "VERIFY", "SESSION", "MANUAL")

    def __init__(self) -> None:
        self._phrase_hash: str | None = None
        self._operator_selected = False
        self._authorized = False

    def begin(self, *, selected_live_tiny: bool) -> str:
        self._operator_selected = selected_live_tiny
        self._authorized = False
        entropy = secrets.token_hex(3).upper()
        words = random.SystemRandom().sample(self.WORDS, 3)
        phrase = " ".join((*words, entropy))
        self._phrase_hash = sha256(phrase.encode("utf-8")).hexdigest()
        return phrase

    def confirm(
        self,
        phrase: str,
        *,
        rerun_preflight: Callable[[], LivePreflightResult],
    ) -> LivePreflightResult:
        phrase_hash = sha256(phrase.encode("utf-8")).hexdigest()
        matching = (
            self._operator_selected
            and self._phrase_hash is not None
            and secrets.compare_digest(phrase_hash, self._phrase_hash)
        )
        preflight = rerun_preflight()
        self._phrase_hash = None
        if not matching or not preflight.is_valid:
            self._authorized = False
            return LivePreflightResult(
                False,
                LiveStatus.PREFLIGHT_FAILED,
                preflight.checks,
                preflight.blockers + (() if matching else ("manual_confirmation",)),
                preflight.warnings,
            )
        self._authorized = True
        return LivePreflightResult(
            True,
            LiveStatus.SESSION_AUTHORIZED,
            preflight.checks,
            (),
            preflight.warnings,
        )

    @property
    def authorized(self) -> bool:
        return self._authorized

    def revoke(self) -> None:
        self._authorized = False
        self._phrase_hash = None


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int, reset_seconds: int) -> None:
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def allows_request(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.reset_seconds:
            self.failures = 0
            self.opened_at = None
            return True
        return False

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()

    def retry_delay(
        self, attempt: int, *, base: float = 0.25, cap: float = 5.0
    ) -> float:
        bounded_attempt = min(max(attempt, 0), 8)
        return min(cap, base * (2**bounded_attempt)) + random.SystemRandom().uniform(
            0, base
        )
