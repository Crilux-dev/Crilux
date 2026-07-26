from __future__ import annotations

from dataclasses import replace

from engine.configuration import (
    AtlasConfig,
    ExecutionConfig,
    ExecutionMode,
    PersistenceConfig,
)
from engine.live_models import LiveStatus
from engine.paper_coordinator import PaperTradingCoordinator
from engine.runtime import AtlasRuntime


def test_shadow_runtime_never_constructs_live_exchange_client(
    tmp_path, monkeypatch
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError((args, kwargs))

    monkeypatch.setattr("engine.live_exchange.OkxLiveClient.__init__", forbidden)
    base = AtlasConfig()
    config = replace(
        base,
        execution=ExecutionConfig(mode=ExecutionMode.SHADOW),
        persistence=PersistenceConfig(database_path=str(tmp_path / "atlas.db")),
    )
    runtime = AtlasRuntime(symbols=("BTC-USDT-SWAP",), config=config)
    assert isinstance(runtime.paper_manager, PaperTradingCoordinator)
    assert runtime.paper_manager.open_trades() == ()
    assert runtime.live_control.status().session_authorized is False
    runtime.stop()


def test_paper_runtime_never_constructs_live_exchange_client(
    tmp_path, monkeypatch
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError((args, kwargs))

    monkeypatch.setattr("engine.live_exchange.OkxLiveClient.__init__", forbidden)
    base = AtlasConfig()
    config = replace(
        base,
        execution=ExecutionConfig(mode=ExecutionMode.PAPER),
        persistence=PersistenceConfig(database_path=str(tmp_path / "atlas.db")),
    )
    runtime = AtlasRuntime(symbols=("BTC-USDT-SWAP",), config=config)
    assert runtime.live_control.status().display_status == "BLOCKED"
    runtime.stop()


def test_live_locked_configuration_starts_with_disabled_broker(tmp_path) -> None:
    base = AtlasConfig()
    config = replace(
        base,
        execution=ExecutionConfig(mode=ExecutionMode.LIVE_LOCKED),
        persistence=PersistenceConfig(database_path=str(tmp_path / "atlas.db")),
    )
    runtime = AtlasRuntime(symbols=("BTC-USDT-SWAP",), config=config)
    assert runtime.config.execution.effective_mode == ExecutionMode.LIVE_LOCKED
    assert runtime.paper_manager.enabled is False
    assert runtime.live_control.status().status == LiveStatus.LOCKED
    runtime.stop()
