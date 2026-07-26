from __future__ import annotations

from dataclasses import replace

import pytest

from engine.configuration import (
    AtlasConfig,
    ExecutionConfig,
    ExecutionMode,
    LiveConfig,
    LiveRiskConfig,
    PersistenceConfig,
)
from engine.live_control import LiveControlCenter
from engine.live_models import (
    ExchangePreflightSnapshot,
    LiveRiskSnapshot,
    LiveStatus,
    RemotePosition,
)
from engine.live_safety import (
    CircuitBreaker,
    LiveQualificationStore,
    LiveRiskEngine,
    LiveSafetyGate,
    LiveSessionAuthorizer,
    PersistentKillSwitch,
    SingleInstanceGuard,
)
from engine.persistence import AtlasRepository
from main import build_parser


def test_default_and_restart_mode_are_fail_closed() -> None:
    assert ExecutionConfig().mode == ExecutionMode.PAPER
    migrated = AtlasConfig.from_mapping({"execution": {"mode": "LIVE_TINY"}})
    assert migrated.execution.mode == ExecutionMode.LIVE_LOCKED
    assert migrated.execution.effective_mode == ExecutionMode.LIVE_LOCKED
    legacy = AtlasConfig.from_mapping({"execution": {"mode": "LOCAL_PAPER"}})
    assert legacy.execution.mode == ExecutionMode.PAPER


def test_production_preflight_and_qualification_are_not_cli_commands() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(("live", "preflight"))
    with pytest.raises(SystemExit):
        parser.parse_args(("live", "qualify"))


def test_single_instance_guard_makes_second_instance_read_only(tmp_path) -> None:
    path = tmp_path / "atlas.lock"
    first = SingleInstanceGuard(path)
    second = SingleInstanceGuard(path)
    assert first.acquire().acquired is True
    lease = second.acquire()
    assert lease.acquired is False
    assert lease.read_only is True
    assert first.heartbeat() is True
    second.release()
    assert path.exists()
    first.release()
    assert not path.exists()


def test_kill_switch_is_persistent_and_requires_phrase(tmp_path) -> None:
    path = tmp_path / "kill.json"
    switch = PersistentKillSwitch(path)
    switch.activate("Test")
    assert PersistentKillSwitch(path).active is True
    assert switch.reset("wrong") is False
    assert switch.active is True
    assert switch.reset(PersistentKillSwitch.RESET_PHRASE) is True
    assert switch.active is False


def test_qualification_requires_all_manually_documented_phases(tmp_path) -> None:
    store = LiveQualificationStore(tmp_path / "qualification.json")
    assert store.complete is False
    for phase in store.REQUIRED_PHASES:
        assert store.document_phase(phase, "wrong") is False
        assert store.document_phase(phase, store.CONFIRM_PHRASE) is True
    assert store.complete is True


def _ready_gate(tmp_path) -> tuple[LiveSafetyGate, SingleInstanceGuard]:
    guard = SingleInstanceGuard(tmp_path / "atlas.lock")
    assert guard.acquire().acquired
    kill = PersistentKillSwitch(tmp_path / "kill.json")
    qualification = LiveQualificationStore(tmp_path / "qualification.json")
    for phase in qualification.REQUIRED_PHASES:
        qualification.document_phase(phase, qualification.CONFIRM_PHRASE)
    return (
        LiveSafetyGate(
            maximum_clock_drift_ms=2_000,
            kill_switch=kill,
            qualification=qualification,
            instance_guard=guard,
        ),
        guard,
    )


def _exchange_snapshot() -> ExchangePreflightSnapshot:
    return ExchangePreflightSnapshot(
        connected=True,
        server_time_ms=1_000_000,
        local_time_ms=1_000_500,
        permissions=("read_only", "trade"),
        withdrawal_permission=False,
        account_mode_ok=True,
        position_mode_ok=True,
        margin_mode_ok=True,
        leverage_ok=True,
        instrument_rules_ok=True,
        instrument_tradeable=True,
        balance=100.0,
        balance_currency="USDT",
    )


def test_preflight_rejects_withdraw_permission_and_unknown_position(tmp_path) -> None:
    gate, guard = _ready_gate(tmp_path)
    snapshot = replace(_exchange_snapshot(), withdrawal_permission=True)
    result = gate.evaluate(snapshot)
    assert result.is_valid is False
    assert "no_withdrawal" in result.blockers
    no_trade = gate.evaluate(
        replace(
            _exchange_snapshot(),
            permissions=("read_only",),
            open_positions=(RemotePosition("BTC-USDT-SWAP", "long", 1),),
        )
    )
    assert "trade_permission" in no_trade.blockers
    assert "known_positions" in no_trade.blockers
    guard.release()


def test_missing_live_credentials_return_a_blocked_preflight(
    tmp_path, monkeypatch
) -> None:
    for name in (
        "OKX_LIVE_API_KEY",
        "OKX_LIVE_SECRET_KEY",
        "OKX_LIVE_PASSPHRASE",
    ):
        monkeypatch.delenv(name, raising=False)
    config = AtlasConfig(
        live=LiveConfig(state_directory=str(tmp_path / "safety")),
        persistence=PersistenceConfig(database_path=str(tmp_path / "atlas.db")),
    )
    repository = AtlasRepository(config.persistence.database_path)
    control = LiveControlCenter(config, repository)
    result = control.preflight("BTC-USDT-SWAP")
    assert result.is_valid is False
    assert result.blockers == ("live_credentials_missing",)
    control.close()


def test_recovered_corrupt_database_cannot_start_live(tmp_path) -> None:
    database = tmp_path / "atlas.db"
    database.write_bytes(b"not a sqlite database")
    config = AtlasConfig(
        live=LiveConfig(state_directory=str(tmp_path / "safety")),
        persistence=PersistenceConfig(database_path=str(database)),
    )
    repository = AtlasRepository(database)
    assert repository.corrupt_backup_path is not None
    control = LiveControlCenter(config, repository)
    result = control.preflight("BTC-USDT-SWAP")
    assert result.blockers == ("database_not_live_safe",)
    control.close()


def test_session_confirmation_is_one_time_and_current_process_only(tmp_path) -> None:
    gate, guard = _ready_gate(tmp_path)

    def preflight():
        return gate.evaluate(_exchange_snapshot())

    authorizer = LiveSessionAuthorizer()
    phrase = authorizer.begin(selected_live_tiny=True)
    result = authorizer.confirm(phrase, rerun_preflight=preflight)
    assert result.status == LiveStatus.SESSION_AUTHORIZED
    assert authorizer.authorized is True
    authorizer.revoke()
    assert authorizer.authorized is False
    failed = authorizer.confirm(phrase, rerun_preflight=preflight)
    assert failed.is_valid is False
    guard.release()


def test_live_risk_uses_lower_percentage_or_absolute_cap() -> None:
    config = LiveRiskConfig()
    engine = LiveRiskEngine(config)
    assert config.trade_risk_budget(1_000) == 1.0
    assert config.trade_risk_budget(100_000) == 5.0
    approved = engine.evaluate(LiveRiskSnapshot(10_000, 0, 0, 0, 0, 0.0, 5.0, 2.0))
    assert approved.approved is True
    blocked = engine.evaluate(LiveRiskSnapshot(10_000, 1, 1, 2, 2, 20.0, 6.0, 1.0))
    assert blocked.approved is False
    assert len(blocked.blockers) >= 6
    wrong_currency = engine.evaluate(
        LiveRiskSnapshot(10_000, 0, 0, 0, 0, 0.0, 5.0, 2.0, "EUR")
    )
    assert "risk_currency_not_usdt" in wrong_currency.blockers


def test_circuit_breaker_opens_after_bounded_failures() -> None:
    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=60)
    breaker.failure()
    assert breaker.allows_request is True
    breaker.failure()
    assert breaker.allows_request is False
    assert 0 <= breaker.retry_delay(99) <= 5.25
