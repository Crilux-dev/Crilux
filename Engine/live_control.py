from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time

from engine.configuration import AtlasConfig, ExecutionMode
from engine.live_exchange import (
    LiveExchangeError,
    OkxLiveClient,
    OkxLiveCredentials,
    OkxLiveGateway,
)
from engine.live_models import (
    ExchangePreflightSnapshot,
    LivePreflightResult,
    LiveStatus,
    ReconciliationResult,
)
from engine.live_orders import LiveReconciler
from engine.live_safety import (
    LiveQualificationStore,
    LiveSafetyGate,
    LiveSessionAuthorizer,
    PersistentKillSwitch,
    SingleInstanceGuard,
)
from engine.persistence import SCHEMA_VERSION, AtlasRepository


@dataclass(frozen=True, slots=True)
class LiveControlStatus:
    configured_mode: ExecutionMode
    effective_mode: ExecutionMode
    status: LiveStatus
    session_authorized: bool
    kill_switch: str
    qualification: dict[str, bool]
    single_instance_owned: bool
    display_status: str
    api_connection: str
    account_balance: float | None
    daily_pnl: float | None
    remaining_daily_risk: float | None
    open_real_positions: int
    open_real_orders: int
    last_reconciliation_at: int | None
    active_limits: tuple[str, ...]
    detail: str


class LiveControlCenter:
    """Owns live authorization state. Nothing here survives as authorization."""

    def __init__(self, config: AtlasConfig, repository: AtlasRepository) -> None:
        state_directory = Path(config.live.state_directory)
        self.config = config
        self.repository = repository
        self.guard = SingleInstanceGuard(state_directory / "atlas-live.lock")
        self.kill_switch = PersistentKillSwitch(state_directory / "kill-switch.json")
        self.qualification = LiveQualificationStore(
            state_directory / "qualification.json"
        )
        self.authorizer = LiveSessionAuthorizer()
        self.gateway: OkxLiveGateway | None = None
        self.market: str | None = None
        self.last_preflight: LivePreflightResult | None = None
        self.last_exchange_snapshot: ExchangePreflightSnapshot | None = None
        self.last_reconciliation: ReconciliationResult | None = None
        self.last_reconciliation_at: int | None = None
        self.execution_adapter_active = False
        self._heartbeat_stop = Event()
        self._heartbeat_thread: Thread | None = None
        self._last_reconciliation = 0.0

    def status(self) -> LiveControlStatus:
        if self.kill_switch.active:
            live_status = LiveStatus.KILLED
            detail = "Der persistente Kill Switch sperrt neue Orders."
        elif self.authorizer.authorized:
            live_status = LiveStatus.SESSION_AUTHORIZED
            detail = "Nur diese laufende Sitzung ist autorisiert."
        elif self.last_preflight is not None and not self.last_preflight.is_valid:
            live_status = LiveStatus.PREFLIGHT_FAILED
            detail = "Preflight enthält Sperrgründe."
        else:
            live_status = LiveStatus.LOCKED
            detail = "Live ist nach Start grundsätzlich gesperrt."
        display_status = (
            "ACTIVE"
            if self.authorizer.authorized and self.execution_adapter_active
            else (
                "ARMED"
                if self.authorizer.authorized
                or (self.last_preflight is not None and self.last_preflight.is_valid)
                else "BLOCKED"
            )
        )
        exchange = self.last_exchange_snapshot
        risk = self.config.live.risk
        return LiveControlStatus(
            self.config.execution.mode,
            self.config.execution.effective_mode,
            live_status,
            self.authorizer.authorized,
            self.kill_switch.describe(),
            self.qualification.status(),
            self.guard.owned,
            display_status,
            (
                "VERBUNDEN"
                if exchange is not None and exchange.connected
                else "NICHT GEPRÜFT"
            ),
            exchange.balance if exchange is not None else None,
            None,
            None,
            len(exchange.open_positions) if exchange is not None else 0,
            len(exchange.open_orders) if exchange is not None else 0,
            self.last_reconciliation_at,
            (
                f"Trade-Risiko ≤ {risk.risk_percent_per_trade:g}% und ≤ {risk.absolute_risk_cap_usdt:g} USDT",
                f"Positionen ≤ {risk.maximum_concurrent_positions}",
                f"Trades/Tag ≤ {risk.maximum_total_trades_per_day}",
                f"Trades/Markt/Tag ≤ {risk.maximum_trades_per_market_per_day}",
                f"Verlustserie < {risk.consecutive_loss_stop}",
                f"Tagesverlust ≤ {risk.daily_loss_percent:g}% und ≤ {risk.daily_loss_cap_usdt:g} USDT",
            ),
            detail,
        )

    def preflight(self, market: str) -> LivePreflightResult:
        repository_status = self.repository.status()
        if (
            not repository_status.available
            or repository_status.schema_version != SCHEMA_VERSION
            or self.repository.corrupt_backup_path is not None
        ):
            result = LivePreflightResult(
                False,
                LiveStatus.PREFLIGHT_FAILED,
                (),
                ("database_not_live_safe",),
            )
            self.last_preflight = result
            return result
        if not self.guard.owned:
            lease = self.guard.acquire()
            if not lease.acquired:
                result = LivePreflightResult(
                    False,
                    LiveStatus.PREFLIGHT_FAILED,
                    (),
                    ("single_instance",),
                    (lease.reason,),
                )
                self.last_preflight = result
                return result
            self._start_heartbeat()
        if self.gateway is None:
            try:
                credentials = OkxLiveCredentials.from_environment()
            except RuntimeError:
                result = LivePreflightResult(
                    False,
                    LiveStatus.PREFLIGHT_FAILED,
                    (),
                    ("live_credentials_missing",),
                )
                self.last_preflight = result
                return result
            client = OkxLiveClient(credentials=credentials, config=self.config.live)
            self.gateway = OkxLiveGateway(client=client, config=self.config.live)
        self.market = market
        reconciliation = LiveReconciler(self.gateway, self.repository).reconcile()
        self.last_reconciliation = reconciliation
        self.last_reconciliation_at = int(time() * 1000)
        if not reconciliation.is_consistent:
            result = LivePreflightResult(
                False,
                LiveStatus.RECONCILIATION_REQUIRED,
                (),
                reconciliation.blockers,
            )
            self.last_preflight = result
            return result
        gate = LiveSafetyGate(
            maximum_clock_drift_ms=self.config.live.maximum_clock_drift_ms,
            kill_switch=self.kill_switch,
            qualification=self.qualification,
            instance_guard=self.guard,
        )
        exchange_snapshot = self.gateway.preflight(market)
        self.last_exchange_snapshot = exchange_snapshot
        result = gate.evaluate(exchange_snapshot)
        self.last_preflight = result
        self.repository.append_live_audit_event(
            event_type="LIVE_PREFLIGHT", payload=result
        )
        return result

    def begin_authorization(
        self, market: str
    ) -> tuple[LivePreflightResult, str | None]:
        preflight = self.preflight(market)
        if not preflight.is_valid:
            return preflight, None
        phrase = self.authorizer.begin(selected_live_tiny=True)
        return preflight, phrase

    def confirm_authorization(self, phrase: str) -> LivePreflightResult:
        if self.market is None:
            raise RuntimeError("Live-Preflight wurde noch nicht gestartet.")
        market = self.market
        result = self.authorizer.confirm(
            phrase,
            rerun_preflight=lambda: self.preflight(market),
        )
        self.repository.append_live_audit_event(
            event_type="LIVE_SESSION_AUTHORIZATION",
            payload={"authorized": result.is_valid, "status": result.status.value},
            actor="operator",
        )
        return result

    def activate_kill_switch(self, reason: str) -> None:
        self.authorizer.revoke()
        self.kill_switch.activate(reason, source="operator")
        self.repository.append_live_audit_event(
            event_type="KILL_SWITCH_ACTIVATED",
            payload={"reason": reason},
            actor="operator",
        )

    def close(self) -> None:
        self.repository.append_live_audit_event(
            event_type="LIVE_CONTROL_SHUTDOWN",
            payload={
                "instance_id": self.guard.instance_id,
                "new_state": "LOCKED",
                "reason_code": "PROCESS_SHUTDOWN",
            },
        )
        self.authorizer.revoke()
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=2)
        self.guard.release()

    def _start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        self._heartbeat_stop.clear()
        self._heartbeat_thread = Thread(
            target=self._heartbeat_loop,
            name="atlas-live-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        interval = self.config.live.heartbeat_interval_seconds
        while not self._heartbeat_stop.wait(interval):
            if not self.guard.heartbeat():
                self._fail_closed("Exklusive Live-Lease verloren", "LIVE_LEASE_LOST")
                return
            if not self.authorizer.authorized or self.gateway is None:
                continue
            if (
                monotonic() - self._last_reconciliation
                < self.config.live.reconciliation_interval_seconds
            ):
                continue
            try:
                reconciliation = LiveReconciler(
                    self.gateway, self.repository
                ).reconcile()
            except LiveExchangeError as error:
                self._fail_closed(
                    f"Reconciliation-Börsenfehler {error.code}",
                    "RECONCILIATION_ERROR",
                )
                return
            self._last_reconciliation = monotonic()
            self.last_reconciliation = reconciliation
            self.last_reconciliation_at = int(time() * 1000)
            if not reconciliation.is_consistent:
                self._fail_closed(
                    "Regelmäßige Reconciliation ist nicht eindeutig",
                    "RECONCILIATION_MISMATCH",
                )
                return

    def _fail_closed(self, reason: str, event_type: str) -> None:
        self.authorizer.revoke()
        self.kill_switch.activate(reason, source="live_control")
        self.repository.append_live_audit_event(
            event_type=event_type,
            payload={"fail_closed": True, "reason": reason},
        )
