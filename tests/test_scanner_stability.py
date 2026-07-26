from __future__ import annotations

from dataclasses import replace
from threading import Event, Thread

import pytest

from engine.atlas_engine import AtlasEngine
from engine.configuration import AtlasConfig, PersistenceConfig, ScannerConfig
from engine.decision import TradeDirection
from engine.market_state import (
    MarketSnapshot,
    ReadinessBreakdown,
    ReadinessCalculator,
    SnapshotSource,
    TransitionReasonCode,
)
from engine.monitoring import utc_now_ms
from engine.notifications import (
    DeduplicatingNotifier,
    Notification,
    NotificationQueue,
    QueueNotifier,
)
from engine.persistence import AtlasRepository
from engine.runtime_models import MarketContext
from engine.scanner import AnalysisCoordinator
from engine.tjr_models import SessionName, SessionState, TjrResult, TjrStatus


def config(tmp_path) -> AtlasConfig:
    return AtlasConfig(
        scanner=ScannerConfig(
            polling_seconds=0.001,
            max_parallel_markets=3,
            initial_candle_limit=20,
            incremental_candle_limit=2,
            failure_cooldown_seconds=0.01,
        ),
        persistence=PersistenceConfig(
            enabled=True,
            database_path=str(tmp_path / "atlas.db"),
        ),
    )


def snapshot(
    market: str,
    *,
    version: int = 1,
    direction: TradeDirection = TradeDirection.LONG,
    status: str = "WAITING_FOR_MSS",
    sequence_id: str | None = "sequence-1",
    source: SnapshotSource = SnapshotSource.LIVE_SCAN,
    updated_at: int | None = None,
) -> MarketSnapshot:
    breakdown = ReadinessBreakdown(bias=True, liquidity_sweep=True)
    moment = updated_at or utc_now_ms()
    return MarketSnapshot(
        market=market,
        direction=direction,
        setup_status=status,
        previous_setup_status=None,
        sequence_id=sequence_id,
        readiness=25,
        readiness_breakdown=breakdown,
        state_version=version,
        updated_at=moment,
        source=source,
        last_closed_candle_times=tuple(
            (timeframe, moment - 60_000)
            for timeframe in ("1m", "5m", "15m", "1H", "4H")
        ),
        persistence_status="SAVED",
    )


def context(tmp_path, market: str = "BTC-USDT-SWAP") -> MarketContext:
    atlas_config = config(tmp_path)
    atlas = AtlasEngine(market, config=atlas_config)
    return MarketContext(symbol=market, atlas=atlas, memory=atlas.memory)


def test_market_snapshots_and_mutable_fields_are_fully_isolated(tmp_path) -> None:
    btc = context(tmp_path, "BTC-USDT-SWAP")
    eth = context(tmp_path, "ETH-USDT-SWAP")
    btc.commit_snapshot(snapshot(btc.symbol, sequence_id="btc-sequence"))
    eth.commit_snapshot(
        snapshot(
            eth.symbol,
            direction=TradeDirection.SHORT,
            sequence_id="eth-sequence",
        )
    )

    btc.open_paper_position_ids.add("btc-trade")
    btc.last_processed_timestamp["1m"] = 1

    assert btc.snapshot_view() is not eth.snapshot_view()
    assert btc.snapshot_view().direction == TradeDirection.LONG  # type: ignore[union-attr]
    assert eth.snapshot_view().direction == TradeDirection.SHORT  # type: ignore[union-attr]
    assert not eth.open_paper_position_ids
    assert eth.last_processed_timestamp["1m"] != 1


def test_valid_restore_is_visible_only_as_restored_until_live_scan(tmp_path) -> None:
    atlas_config = config(tmp_path)
    repository = AtlasRepository(atlas_config.persistence.database_path)
    restored = snapshot(
        "BTC-USDT-SWAP",
        version=7,
        source=SnapshotSource.RESTORED,
    )
    repository.save_runtime_state(
        "market:BTC-USDT-SWAP",
        restored.to_runtime_payload(strategy_id="TJR_EXACT"),
    )

    coordinator = AnalysisCoordinator(config=atlas_config, repository=repository)
    market_context = coordinator.create_context("BTC-USDT-SWAP")
    loaded = market_context.snapshot_view()

    assert loaded is not None
    assert loaded.source == SnapshotSource.RESTORED
    assert loaded.state_version == 7
    assert market_context.restore_rejected_reason is None


def test_expired_and_inconsistent_restore_are_rejected(tmp_path) -> None:
    atlas_config = config(tmp_path)
    repository = AtlasRepository(atlas_config.persistence.database_path)
    old = snapshot(
        "BTC-USDT-SWAP",
        source=SnapshotSource.RESTORED,
        updated_at=utc_now_ms() - 9 * 60 * 60_000,
    ).to_runtime_payload(strategy_id="TJR_EXACT")
    old["trade_readiness"] = 65
    repository.save_runtime_state("market:BTC-USDT-SWAP", old)

    coordinator = AnalysisCoordinator(config=atlas_config, repository=repository)
    market_context = coordinator.create_context("BTC-USDT-SWAP")

    assert market_context.snapshot_view() is None
    assert market_context.restore_rejected_reason is not None


def test_older_snapshot_cannot_overwrite_newer_live_state(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    newest = snapshot("BTC-USDT-SWAP", version=5)
    older = snapshot("BTC-USDT-SWAP", version=4, direction=TradeDirection.SHORT)

    assert repository.save_market_runtime_state(
        market=newest.market,
        state_version=newest.state_version,
        payload=newest.to_runtime_payload(strategy_id="TJR_EXACT"),
    )
    assert not repository.save_market_runtime_state(
        market=older.market,
        state_version=older.state_version,
        payload=older.to_runtime_payload(strategy_id="TJR_EXACT"),
    )
    stored = repository.load_runtime_state("market:BTC-USDT-SWAP")

    assert stored is not None
    assert stored["state_version"] == 5
    assert stored["direction"] == "LONG"


def test_legacy_process_cannot_downgrade_versioned_market_state(tmp_path) -> None:
    repository = AtlasRepository(tmp_path / "atlas.db")
    current = snapshot("BTC-USDT-SWAP", version=3)
    repository.save_market_runtime_state(
        market=current.market,
        state_version=current.state_version,
        payload=current.to_runtime_payload(strategy_id="TJR_EXACT"),
    )

    repository.save_runtime_state(
        "market:BTC-USDT-SWAP",
        {
            "symbol": "BTC-USDT-SWAP",
            "direction": "SHORT",
            "setup_status": "WAITING_FOR_RETRACE",
            "trade_readiness": 65,
        },
    )
    stored = repository.load_runtime_state("market:BTC-USDT-SWAP")

    assert stored is not None
    assert stored["schema_version"] == 1
    assert stored["state_version"] == 3
    assert stored["direction"] == "LONG"


def test_first_live_snapshot_replaces_restore_with_transition(tmp_path) -> None:
    market_context = context(tmp_path)
    restored = snapshot(
        market_context.symbol,
        version=4,
        direction=TradeDirection.LONG,
        status="WAITING_FOR_RETRACE",
        sequence_id="restored-long",
        source=SnapshotSource.RESTORED,
    )
    market_context.commit_snapshot(restored)
    transition = AnalysisCoordinator._transition_for(
        context=market_context,
        previous=restored,
        new_status="WAITING_FOR_MSS",
        new_direction=TradeDirection.SHORT,
        new_sequence_id="live-short",
        timestamp=utc_now_ms(),
        invalidation_reason=None,
    )
    candidate = replace(
        snapshot(
            market_context.symbol,
            version=5,
            direction=TradeDirection.SHORT,
            status="WAITING_FOR_MSS",
            sequence_id="live-short",
        ),
        transition=transition,
    )

    published = market_context.publish_analysis_snapshot(candidate)

    assert published.source == SnapshotSource.LIVE_SCAN
    assert published.state_version == 5
    assert published.transition is not None
    assert (
        published.transition.reason_code == TransitionReasonCode.RESTORED_STATE_REPLACED
    )
    assert market_context.last_successful_scan == published.updated_at


def test_corrupt_database_is_backed_up_and_recreated(tmp_path) -> None:
    database = tmp_path / "atlas.db"
    database.write_bytes(b"not a sqlite database")

    repository = AtlasRepository(database)

    assert repository.status().available
    assert repository.corrupt_backup_path is not None
    assert repository.corrupt_backup_path.read_bytes() == b"not a sqlite database"


def test_direction_flip_has_transition_and_requires_new_sequence(tmp_path) -> None:
    market_context = context(tmp_path)
    previous = snapshot(
        market_context.symbol,
        direction=TradeDirection.LONG,
        status="WAITING_FOR_RETRACE",
        sequence_id="long-sequence",
    )
    event = AnalysisCoordinator._transition_for(
        context=market_context,
        previous=previous,
        new_status="WAITING_FOR_MSS",
        new_direction=TradeDirection.SHORT,
        new_sequence_id="short-sequence",
        timestamp=utc_now_ms(),
        invalidation_reason=None,
    )

    assert event is not None
    assert event.reason_code == TransitionReasonCode.STRUCTURE_FLIPPED
    assert event.old_sequence_id == "long-sequence"
    assert event.new_sequence_id == "short-sequence"

    with pytest.raises(RuntimeError, match="Sequence-ID"):
        AnalysisCoordinator._transition_for(
            context=market_context,
            previous=previous,
            new_status="WAITING_FOR_MSS",
            new_direction=TradeDirection.SHORT,
            new_sequence_id="long-sequence",
            timestamp=utc_now_ms(),
            invalidation_reason=None,
        )


def test_atomic_snapshot_readers_never_see_mixed_fields(tmp_path) -> None:
    market_context = context(tmp_path)
    market_context.commit_snapshot(snapshot(market_context.symbol, version=1))
    finished = Event()
    failures: list[str] = []

    def writer() -> None:
        for version in range(2, 300):
            is_even = version % 2 == 0
            market_context.commit_snapshot(
                snapshot(
                    market_context.symbol,
                    version=version,
                    direction=(
                        TradeDirection.LONG if is_even else TradeDirection.SHORT
                    ),
                    status="EVEN" if is_even else "ODD",
                    sequence_id=f"sequence-{version}",
                )
            )
        finished.set()

    def reader() -> None:
        while not finished.is_set():
            current = market_context.snapshot_view()
            if current is None:
                failures.append("missing")
                continue
            if (
                current.setup_status == "EVEN"
                and current.direction != TradeDirection.LONG
            ):
                failures.append("mixed-even")
            if (
                current.setup_status == "ODD"
                and current.direction != TradeDirection.SHORT
            ):
                failures.append("mixed-odd")

    writer_thread = Thread(target=writer)
    reader_thread = Thread(target=reader)
    reader_thread.start()
    writer_thread.start()
    writer_thread.join(timeout=2)
    reader_thread.join(timeout=2)

    assert not failures
    assert not writer_thread.is_alive()
    assert not reader_thread.is_alive()


def test_scanner_notifications_dedupe_but_trade_events_never_do() -> None:
    queue = NotificationQueue()
    notifier = DeduplicatingNotifier(QueueNotifier(queue))
    ordinary = Notification(
        "SETUP_STATE",
        "WAITING_FOR_MSS",
        "BTC-USDT-SWAP",
        1_000,
        sequence_id="sequence-1",
        state="WAITING_FOR_MSS",
        direction="short",
        reason_code="STATE_OBSERVED",
        candle_close_timestamp=900,
    )
    notifier.notify(ordinary)
    notifier.notify(ordinary)
    notifier.notify(
        replace(
            ordinary,
            state="WAITING_FOR_RETRACE",
            message="WAITING_FOR_RETRACE",
        )
    )
    trade = Notification(
        "TP1_HIT",
        "TP1",
        "BTC-USDT-SWAP",
        2_000,
        trade_id="trade-1",
    )
    notifier.notify(trade)
    notifier.notify(trade)

    events = queue.drain()
    assert [item.event_type for item in events] == [
        "SETUP_STATE",
        "SETUP_STATE",
        "TP1_HIT",
        "TP1_HIT",
    ]


def test_event_queue_is_safe_for_parallel_producers() -> None:
    queue = NotificationQueue(maximum_size=500)

    def producer(prefix: str) -> None:
        for index in range(100):
            queue.put(Notification("TEST", f"{prefix}-{index}"))

    workers = [Thread(target=producer, args=(str(index),)) for index in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=2)

    events = queue.drain(limit=500)
    assert len(events) == 300
    assert len({item.message for item in events}) == 300


def test_terminal_setup_readiness_is_reset() -> None:
    session = SessionState(
        SessionName.LONDON,
        True,
        "2026-07-25 07:00:00 EDT",
        "2026-07-25 13:00:00 CEST",
        utc_now_ms(),
        "2026-07-25",
        "London-Session ist handelbar.",
    )
    result = TjrResult(
        strategy_id="TJR_EXACT",
        symbol="BTC-USDT-SWAP",
        status=TjrStatus.INVALIDATED,
        direction=TradeDirection.LONG,
        session=session,
        liquidity_levels=(),
        sequence=None,
        readiness=65,
        summary_line="Altwert",
        detail_line="Altwert darf nicht weiterleben.",
        missing_condition="Neuer Sweep",
    )

    readiness = ReadinessCalculator().for_tjr(result)

    assert readiness.points == 0
    assert not any(readiness.breakdown.as_dict().values())


def test_successful_atomic_commit_resets_error_backoff(tmp_path) -> None:
    market_context = context(tmp_path)
    market_context.mark_scan_error(
        message="temporär",
        timestamp=1_000,
        retry_after=2_000,
    )
    market_context.commit_snapshot(
        snapshot(market_context.symbol, version=1, updated_at=3_000)
    )

    assert market_context.last_error is None
    assert market_context.consecutive_errors == 0
    assert market_context.retry_after is None
    assert market_context.backoff_state == "READY"
