from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from engine.configuration import AtlasConfig, PersistenceConfig, ScannerConfig
from engine.data.health import TIMEFRAME_MILLISECONDS
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.market.candle import Candle
from engine.market.loader import CandleLoader
from engine.market.market_data import MarketData
from engine.monitoring import utc_now_ms
from engine.persistence import AtlasRepository
from engine.runtime_models import ScanResult
from engine.scanner import AnalysisCoordinator, ScannerService


class FakePaperManager:
    def __init__(self) -> None:
        self.signal_batches = 0
        self.candles = 0

    async def submit_batch(self, items, timestamp):
        del timestamp
        self.signal_batches += len(items)
        return ()

    async def process_candle(self, symbol, candle):
        del symbol, candle
        self.candles += 1
        return ()


class FakeCoordinator:
    def __init__(self, failing_symbol: str | None = None) -> None:
        self.failing_symbol = failing_symbol
        self.calls: dict[str, int] = {}
        self.active = 0
        self.maximum_active = 0

    async def scan(self, context, *, timestamp=None):
        del timestamp
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            await asyncio.sleep(0.002)
            self.calls[context.symbol] = self.calls.get(context.symbol, 0) + 1
            if context.symbol == self.failing_symbol:
                raise RuntimeError("isolierter Testfehler")
            return ScanResult(
                symbol=context.symbol,
                analyzed=True,
                changed_timeframes=("1m",),
                new_closed_1m_candles=(),
                state_changed=False,
                signal=None,
            )
        finally:
            self.active -= 1


def make_context(symbol: str):
    return SimpleNamespace(
        symbol=symbol,
        paused_until=None,
        consecutive_errors=0,
        last_scan=None,
        last_error=None,
        setup_state=None,
    )


def scanner_config(tmp_path, *, parallel: int = 2) -> AtlasConfig:
    return AtlasConfig(
        scanner=ScannerConfig(
            polling_seconds=0.001,
            max_parallel_markets=parallel,
            initial_candle_limit=20,
            incremental_candle_limit=2,
            failure_pause_threshold=10,
            failure_cooldown_seconds=0,
        ),
        persistence=PersistenceConfig(
            enabled=False,
            database_path=str(tmp_path / "atlas.db"),
        ),
    )


def test_market_contexts_keep_independent_engines_and_memories(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    coordinator = AnalysisCoordinator(config=config, repository=repository)

    btc = coordinator.create_context("BTC-USDT-SWAP")
    eth = coordinator.create_context("ETH-USDT-SWAP")

    assert btc.atlas is not eth.atlas
    assert btc.memory is not eth.memory
    assert btc.active_sequence_ids is not eth.active_sequence_ids
    btc.active_sequence_ids.add("btc-sequence")
    assert not eth.active_sequence_ids


def test_recent_candles_and_market_summary_restore_into_new_context(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    now = utc_now_ms()
    for timeframe, interval in TIMEFRAME_MILLISECONDS.items():
        newest = now - interval
        candles = tuple(
            Candle(
                newest - (19 - index) * interval,
                100,
                102,
                99,
                101,
                10,
                True,
            )
            for index in range(20)
        )
        repository.save_candles(
            symbol="BTC-USDT-SWAP",
            timeframe=timeframe,
            candles=candles,
        )
    repository.save_runtime_state(
        "market:BTC-USDT-SWAP",
        {"setup_status": "ARMED", "health": "HEALTHY"},
    )

    coordinator = AnalysisCoordinator(config=config, repository=repository)
    context = coordinator.create_context("BTC-USDT-SWAP")

    assert context.atlas.market is not None
    assert all(
        len(context.atlas.market.get(timeframe)) == 20
        for timeframe in TIMEFRAME_MILLISECONDS
    )
    assert context.persisted_summary["setup_status"] == "ARMED"


def test_public_refresh_replaces_stale_restored_analysis(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    now = utc_now_ms()
    symbol = "BTC-USDT-SWAP"
    for timeframe, interval in TIMEFRAME_MILLISECONDS.items():
        newest = now // interval * interval - interval
        repository.save_candles(
            symbol=symbol,
            timeframe=timeframe,
            candles=tuple(
                Candle(
                    newest - (19 - index) * interval,
                    100,
                    101,
                    99,
                    100,
                    10,
                    True,
                )
                for index in range(20)
            ),
        )
    coordinator = AnalysisCoordinator(config=config, repository=repository)
    context = coordinator.create_context(symbol)
    assert context.atlas.market is not None
    context.set_freshness(
        FreshnessResult.restored(
            analysis_timestamp=now - 60_000,
            last_candle_timestamp=now - 60_000,
            now_ms=now,
            maximum_age_ms=900_000,
        ),
        blockers=("RESTORED_STALE",),
    )

    class PublicLoader:
        TIMEFRAMES = tuple(TIMEFRAME_MILLISECONDS)
        server_time_offset_ms = 0

        def __init__(self) -> None:
            self.calls: list[str] = []

        def load_timeframe(self, requested_symbol, timeframe, *, limit):
            assert requested_symbol == symbol
            self.calls.append(timeframe)
            assert context.atlas.market is not None
            return context.atlas.market.get(timeframe)[-limit:]

    loader = PublicLoader()
    context.atlas.loader = loader

    result = asyncio.run(coordinator.scan(context, timestamp=now))

    assert result.error is None
    assert result.analyzed is True
    assert set(loader.calls) == set(TIMEFRAME_MILLISECONDS)
    assert context.freshness.status == FreshnessStatus.FRESH
    assert context.requires_public_refresh is False
    assert context.snapshot_view() is not None
    assert context.snapshot_view().source.value == "LIVE_SCAN"


def test_scanner_limits_parallelism_and_completes_three_market_cycles(
    tmp_path,
) -> None:
    config = scanner_config(tmp_path, parallel=2)
    repository = AtlasRepository(tmp_path / "atlas.db")
    coordinator = FakeCoordinator()
    contexts = {
        symbol: make_context(symbol)
        for symbol in ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP")
    }
    service = ScannerService(
        contexts=contexts,
        coordinator=coordinator,
        paper_manager=FakePaperManager(),
        config=config,
        repository=repository,
    )

    asyncio.run(service.run(max_cycles=3))

    assert coordinator.maximum_active <= 2
    assert coordinator.calls == {
        "BTC-USDT-SWAP": 3,
        "ETH-USDT-SWAP": 3,
        "SOL-USDT-SWAP": 3,
    }
    assert service.completed_cycles == {
        "BTC-USDT-SWAP": 3,
        "ETH-USDT-SWAP": 3,
        "SOL-USDT-SWAP": 3,
    }


def test_one_market_failure_does_not_stop_other_markets(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    coordinator = FakeCoordinator(failing_symbol="SOL-USDT-SWAP")
    contexts = {
        symbol: make_context(symbol)
        for symbol in ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP")
    }
    service = ScannerService(
        contexts=contexts,
        coordinator=coordinator,
        paper_manager=FakePaperManager(),
        config=config,
        repository=repository,
    )

    asyncio.run(service.run(max_cycles=3))

    assert coordinator.calls["BTC-USDT-SWAP"] == 3
    assert coordinator.calls["ETH-USDT-SWAP"] == 3
    assert coordinator.calls["SOL-USDT-SWAP"] == 1
    assert contexts["SOL-USDT-SWAP"].last_error == "isolierter Testfehler"
    assert contexts["SOL-USDT-SWAP"].retry_after is not None
    assert service.completed_cycles["SOL-USDT-SWAP"] == 3


def test_runtime_state_is_persisted_after_graceful_stop(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    contexts = {"BTC-USDT-SWAP": make_context("BTC-USDT-SWAP")}
    service = ScannerService(
        contexts=contexts,
        coordinator=FakeCoordinator(),
        paper_manager=FakePaperManager(),
        config=config,
        repository=repository,
    )

    asyncio.run(service.run(max_cycles=1))
    state = repository.load_runtime_state("scanner")

    assert state is not None
    assert state["completed_cycles"]["BTC-USDT-SWAP"] == 1


def test_scanner_configuration_is_replaceable_for_fast_test_runs(tmp_path) -> None:
    config = scanner_config(tmp_path)
    adjusted = replace(
        config,
        scanner=replace(config.scanner, max_parallel_markets=1),
    )

    assert adjusted.scanner.max_parallel_markets == 1


def test_incremental_update_does_not_reload_or_analyze_same_closed_candle(
    tmp_path,
) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    coordinator = AnalysisCoordinator(config=config, repository=repository)
    now = utc_now_ms()
    market = MarketData()

    class Loader:
        TIMEFRAMES = tuple(TIMEFRAME_MILLISECONDS)
        server_time_offset_ms = 0
        calls = 0

        def load_timeframe(self, symbol, timeframe, *, limit):
            del symbol, timeframe, limit
            self.calls += 1
            return []

    loader = Loader()
    for timeframe, interval in TIMEFRAME_MILLISECONDS.items():
        market.add_timeframe(
            timeframe,
            [Candle(now - interval // 2, 100, 101, 99, 100, 10, True)],
        )
    atlas = SimpleNamespace(market=market, loader=loader)
    context = SimpleNamespace(
        symbol="BTC-USDT-SWAP",
        atlas=atlas,
        last_processed_timestamp={},
        newest_closed_timestamp={},
    )

    changed, new_1m = asyncio.run(coordinator._incremental_update(context, now))

    assert changed == ()
    assert new_1m == ()
    assert loader.calls == 0


def test_graceful_stop_finishes_workers_and_persists_heartbeats(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    service = ScannerService(
        contexts={"BTC-USDT-SWAP": make_context("BTC-USDT-SWAP")},
        coordinator=FakeCoordinator(),
        paper_manager=FakePaperManager(),
        config=config,
        repository=repository,
    )

    async def exercise() -> None:
        task = asyncio.create_task(service.run())
        await asyncio.sleep(0.01)
        service.stop()
        await asyncio.wait_for(task, timeout=1)

    asyncio.run(exercise())

    state = repository.load_runtime_state("scanner")
    assert state is not None
    assert state["scanner_heartbeat"] is not None
    assert state["position_monitor_heartbeat"] is not None


def test_repeated_shutdown_signal_is_idempotent(tmp_path) -> None:
    config = scanner_config(tmp_path)
    repository = AtlasRepository(tmp_path / "atlas.db")
    service = ScannerService(
        contexts={"BTC-USDT-SWAP": make_context("BTC-USDT-SWAP")},
        coordinator=FakeCoordinator(),
        paper_manager=FakePaperManager(),
        config=config,
        repository=repository,
    )

    service.stop()
    service.stop()

    assert service._stop.is_set()  # type: ignore[attr-defined]


def test_loader_paginates_closed_candle_backfill_without_a_gap(monkeypatch) -> None:
    base = 1_700_000_000_000
    rows = [
        [
            str(base + index * 60_000),
            "100",
            "101",
            "99",
            "100",
            "10",
            "0",
            "0",
            "1",
        ]
        for index in range(351)
    ]
    calls = 0

    def request(url: str):
        nonlocal calls
        calls += 1
        query = parse_qs(urlparse(url).query)
        cursor = int(query["after"][0]) if "after" in query else None
        eligible = [row for row in rows if cursor is None or int(row[0]) < cursor]
        eligible.sort(key=lambda row: int(row[0]), reverse=True)
        return {"code": "0", "data": eligible[:300]}

    loader = CandleLoader(cache_enabled=False)
    monkeypatch.setattr(loader, "_request_json", request)

    candles = loader.load_since(
        "BTC-USDT-SWAP",
        "1m",
        since_timestamp=base,
        max_bars=600,
    )

    assert calls == 2
    assert len(candles) == 350
    assert candles[0].timestamp == base + 60_000
    assert candles[-1].timestamp == base + 350 * 60_000
    assert all(candle.is_closed for candle in candles)


def test_loader_fails_closed_if_backfill_window_cannot_bridge(monkeypatch) -> None:
    base = 1_700_000_000_000
    rows = [
        [
            str(base + index * 60_000),
            "100",
            "101",
            "99",
            "100",
            "10",
            "0",
            "0",
            "1",
        ]
        for index in range(301, 601)
    ]
    loader = CandleLoader(cache_enabled=False)
    monkeypatch.setattr(
        loader,
        "_request_json",
        lambda url: {"code": "0", "data": list(reversed(rows))},
    )

    with pytest.raises(RuntimeError, match="Backfill"):
        loader.load_since(
            "BTC-USDT-SWAP",
            "1m",
            since_timestamp=base,
            max_bars=300,
        )
