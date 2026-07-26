from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

from engine.configuration import (
    AtlasConfig,
    CorrelationGroupsConfig,
    ExecutionMode,
    ManagementConfig,
    PaperConfig,
    PortfolioConfig,
)
from engine.costs import TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryModel, EntryStatus
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.market.candle import Candle
from engine.notifications import NullNotifier
from engine.paper_coordinator import (
    PaperTradingCoordinator,
    ShadowStatus,
)
from engine.paper_manager import PaperBroker, PaperTradeManager, PositionMonitor
from engine.paper_trading import PaperTradeStatus
from engine.persistence import AtlasRepository
from engine.portfolio import PortfolioRiskManager
from engine.position_sizing import PositionSizingResult
from engine.risk import RiskStatus
from engine.runtime_models import RuntimeSignalStatus, TradeSignal
from engine.setup_state import SetupState
from engine.take_profit import TakeProfitStatus
from engine.tjr_models import SessionName, SessionState, TjrResult, TjrStatus
from engine.trade_plan_validation import ValidationStatus

BASE = 1_900_000_000_000


class FakeAtlas:
    config = AtlasConfig()

    @staticmethod
    def position_size() -> PositionSizingResult:
        return PositionSizingResult(
            True,
            1_000,
            0.5,
            5,
            100,
            95,
            1,
            100,
            1,
            100,
            5,
            5.2,
            "Testgröße",
        )


def make_signal(
    sequence_id: str = "sequence-1",
    symbol: str = "BTC-USDT-SWAP",
) -> TradeSignal:
    return TradeSignal(
        signal_id=f"signal-{sequence_id}",
        sequence_id=sequence_id,
        entry_event_id=f"entry-{sequence_id}",
        symbol=symbol,
        direction=TradeDirection.LONG,
        created_at=BASE,
        entry_model=EntryModel.MITIGATION,
        validation_hash=f"hash-{sequence_id}",
        status=RuntimeSignalStatus.NEW,
        entry_timestamp=BASE,
        requested_entry=100,
        zone_lower=99,
        zone_upper=101,
        execution_stop=95,
        setup_invalidation=94,
        minimum_target=110,
        dynamic_target=112,
        gross_rr=2.4,
        net_rr=2.1,
        direction_evidence=85,
        setup_quality=90,
        trade_readiness=100,
        signal_age_bars=0,
    )


def make_context(
    signal: TradeSignal,
    freshness: FreshnessResult,
) -> SimpleNamespace:
    context = SimpleNamespace(
        symbol=signal.symbol,
        atlas=FakeAtlas(),
        freshness=freshness,
        snapshot_view=lambda: None,
        setup_state=SimpleNamespace(
            status=SetupState.TRADE_READY,
            direction=signal.direction,
        ),
        validation_result=SimpleNamespace(
            is_valid=True,
            sequence_id=signal.sequence_id,
            status=ValidationStatus.VALID,
        ),
        entry_plan=SimpleNamespace(
            status=EntryStatus.READY,
            entry_ready=True,
            parent_sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        risk_plan=SimpleNamespace(
            status=RiskStatus.READY,
            sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        target_plan=SimpleNamespace(
            status=TakeProfitStatus.VALID,
            target_ready=True,
            sequence_id=signal.sequence_id,
            direction=signal.direction,
        ),
        data_health=SimpleNamespace(is_usable=True),
        open_paper_position_ids=set(),
        execution_blockers=(),
        tjr_result=None,
        tjr_engine=None,
    )
    context.freshness_at = lambda timestamp: context.freshness.at(timestamp)
    return context


def make_coordinator(
    tmp_path,
    mode: ExecutionMode,
    *,
    repository: AtlasRepository | None = None,
) -> tuple[PaperTradingCoordinator, AtlasRepository]:
    repository = repository or AtlasRepository(tmp_path / "atlas.db")
    portfolio_config = PortfolioConfig()
    portfolio = PortfolioRiskManager(
        config=portfolio_config,
        correlation_groups=CorrelationGroupsConfig(),
        repository=repository,
        account_balance=1_000,
        trading_timezone="America/New_York",
    )
    management = ManagementConfig(trailing_enabled=False)
    broker = PaperBroker(
        config=PaperConfig(entry_mode="MARKET_SIMULATION", use_slippage=False),
        management=management,
        cost_engine=TradingCostEngine(),
        slippage_rate=0,
    )
    manager = PaperTradeManager(
        broker=broker,
        monitor=PositionMonitor(broker=broker, management=management),
        portfolio=portfolio,
        repository=repository,
        notifier=NullNotifier(),
        enabled=mode == ExecutionMode.PAPER,
    )
    return (
        PaperTradingCoordinator(
            mode=mode,
            manager=manager,
            portfolio=portfolio,
            repository=repository,
            starting_balance=1_000,
            portfolio_config=portfolio_config,
        ),
        repository,
    )


def fresh(maximum_age_ms: int = 60_000) -> FreshnessResult:
    return FreshnessResult.fresh(
        analysis_timestamp=BASE,
        last_candle_timestamp=BASE,
        maximum_age_ms=maximum_age_ms,
    )


def test_restored_state_never_opens_a_paper_trade(tmp_path) -> None:
    coordinator, repository = make_coordinator(tmp_path, ExecutionMode.PAPER)
    signal = make_signal()
    restored = FreshnessResult.restored(
        analysis_timestamp=BASE,
        last_candle_timestamp=BASE,
        now_ms=BASE,
        maximum_age_ms=60_000,
    )
    context = make_context(signal, restored)

    opened = asyncio.run(coordinator.submit(signal, context, timestamp=BASE))

    assert opened is None
    assert coordinator.open_trades() == ()
    assert "RESTORED_STALE" in context.execution_blockers
    assert "RESTORED_STATE_IS_NOT_A_TRADE_APPROVAL" in context.execution_blockers
    assert repository.verify_live_audit_chain() is True


def test_fresh_trade_ready_plan_opens_local_paper_and_updates_ledger(tmp_path) -> None:
    coordinator, repository = make_coordinator(tmp_path, ExecutionMode.PAPER)
    signal = make_signal()
    context = make_context(signal, fresh())

    opened = asyncio.run(coordinator.submit(signal, context, timestamp=BASE))
    account = coordinator.account_snapshot()

    assert opened is not None
    assert len(coordinator.open_trades()) == 1
    assert account.open_positions == 1
    assert account.trades_today == 1
    assert account.open_risk == 5
    assert account.remaining_daily_risk == 5
    assert account.available_balance < account.starting_balance
    assert repository.load_latest_paper_account_snapshot() is not None


def test_expired_freshness_blocks_a_previous_trade_ready_plan(tmp_path) -> None:
    coordinator, _ = make_coordinator(tmp_path, ExecutionMode.PAPER)
    signal = make_signal()
    context = make_context(signal, fresh(maximum_age_ms=1_000))

    opened = asyncio.run(coordinator.submit(signal, context, timestamp=BASE + 1_001))

    assert opened is None
    assert "EXPIRED" in context.execution_blockers


def test_shadow_stores_hypothesis_without_fill_or_position_and_survives_restart(
    tmp_path,
) -> None:
    coordinator, repository = make_coordinator(tmp_path, ExecutionMode.SHADOW)
    signal = make_signal()
    context = make_context(signal, fresh())

    opened = asyncio.run(coordinator.submit(signal, context, timestamp=BASE))
    asyncio.run(
        coordinator.process_candle(
            signal.symbol,
            Candle(BASE + 60_000, 111, 113, 109, 112, 10, True),
        )
    )

    assert opened is None
    assert coordinator.open_trades() == ()
    assert repository.load_paper_trade_payloads() == ()
    assert coordinator.shadow_orders()[0].status == ShadowStatus.TARGET_LEVEL_TOUCHED

    restored, _ = make_coordinator(
        tmp_path,
        ExecutionMode.SHADOW,
        repository=repository,
    )
    assert restored.open_trades() == ()
    assert restored.shadow_orders()[0].status == ShadowStatus.TARGET_LEVEL_TOUCHED
    assert repository.verify_live_audit_chain() is True


def test_closed_session_is_an_explicit_coordinator_blocker(tmp_path) -> None:
    coordinator, _ = make_coordinator(tmp_path, ExecutionMode.SHADOW)
    signal = make_signal()
    signal = replace(signal, strategy_id="TJR_EXACT")
    context = make_context(signal, fresh())
    context.tjr_result = TjrResult(
        "TJR_EXACT",
        signal.symbol,
        TjrStatus.SESSION_CLOSED,
        TradeDirection.NONE,
        SessionState(
            SessionName.CLOSED,
            False,
            "geschlossen",
            "geschlossen",
            BASE,
            "2030-03-17",
            "Session geschlossen.",
        ),
        (),
        None,
        0,
        "Session geschlossen.",
        "Kein Entry erlaubt.",
        "Handelbare Session",
    )

    asyncio.run(coordinator.submit(signal, context, timestamp=BASE))

    assert "SESSION_CLOSED" in context.execution_blockers
    assert coordinator.open_trades() == ()


def test_daily_trade_counter_and_market_counter_restore_from_database(tmp_path) -> None:
    coordinator, repository = make_coordinator(tmp_path, ExecutionMode.PAPER)
    signal = make_signal()
    asyncio.run(
        coordinator.submit(signal, make_context(signal, fresh()), timestamp=BASE)
    )

    restored_portfolio = PortfolioRiskManager(
        config=PortfolioConfig(),
        correlation_groups=CorrelationGroupsConfig(),
        repository=repository,
        account_balance=1_000,
        trading_timezone="America/New_York",
    )

    assert restored_portfolio.daily_state.new_trades == 1
    assert dict(restored_portfolio.daily_state.trades_by_market) == {"BTC-USDT-SWAP": 1}


def test_default_daily_limits_allow_two_total_but_one_per_market(tmp_path) -> None:
    coordinator, _ = make_coordinator(tmp_path, ExecutionMode.PAPER)
    btc = make_signal("btc", "BTC-USDT-SWAP")
    coordinator.portfolio.record_open(btc.symbol)

    same_market = coordinator.portfolio.evaluate(btc, ())
    assert any("diesen Markt" in reason for reason in same_market.reasons)

    coordinator.portfolio.record_open("ETH-USDT-SWAP")
    third = coordinator.portfolio.evaluate(
        make_signal("sol", "SOL-USDT-SWAP"),
        (),
    )
    assert any("neuer Trades" in reason for reason in third.reasons)


def test_two_losses_activate_the_daily_discipline_stop(tmp_path) -> None:
    coordinator, _ = make_coordinator(tmp_path, ExecutionMode.PAPER)
    signal = make_signal()
    opened = asyncio.run(
        coordinator.submit(signal, make_context(signal, fresh()), timestamp=BASE)
    )
    assert opened is not None
    loss = replace(
        opened,
        status=PaperTradeStatus.STOPPED,
        realized_r=-1,
        realized_pnl=-5,
    )
    coordinator.portfolio.record_close(loss)
    coordinator.portfolio.record_close(loss)

    decision = coordinator.portfolio.evaluate(
        make_signal("after-losses", "SOL-USDT-SWAP"),
        (),
    )

    assert any(
        "aufeinanderfolgenden Verlusten" in reason for reason in decision.reasons
    )


def test_freshness_state_machine_expires_and_never_upgrades_restored_data() -> None:
    current = fresh(maximum_age_ms=1_000)
    restored = FreshnessResult.restored(
        analysis_timestamp=BASE,
        last_candle_timestamp=BASE,
        now_ms=BASE,
        maximum_age_ms=1_000,
    )

    assert current.status == FreshnessStatus.FRESH
    assert current.at(BASE + 1_001).status == FreshnessStatus.EXPIRED
    assert restored.at(BASE).status == FreshnessStatus.RESTORED_STALE
