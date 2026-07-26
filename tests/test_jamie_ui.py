from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

from engine.configuration import (
    AtlasConfig,
    ExecutionConfig,
    ExecutionMode,
    OkxDemoConfig,
)
from engine.decision import TradeDirection
from engine.freshness import FreshnessResult
from engine.jamie_ui import JamieDashboard, JamieMentorEngine, JamieTerminalUI
from engine.tjr_models import SessionName, SessionState, TjrResult, TjrStatus


def result(status: TjrStatus = TjrStatus.NO_SETUP) -> TjrResult:
    return TjrResult(
        strategy_id="TJR_EXACT",
        symbol="BTC-USDT-SWAP",
        status=status,
        direction=TradeDirection.NONE,
        session=SessionState(
            SessionName.LONDON,
            True,
            "2026-07-24 07:00:00 EDT",
            "2026-07-24 13:00:00 CEST",
            1_700_000_000_000,
            "2026-07-24",
            "London-Session ist handelbar.",
        ),
        liquidity_levels=(),
        sequence=None,
        readiness=5,
        summary_line="Kein vollständiger TJR-Setup-Pfad aktiv.",
        detail_line="London-Session ist handelbar.",
        missing_condition="Sweep eines bestätigten Levels",
    )


def context() -> SimpleNamespace:
    return SimpleNamespace(
        symbol="BTC-USDT-SWAP",
        tjr_result=result(),
        data_health=SimpleNamespace(status=SimpleNamespace(name="HEALTHY")),
        strategy_id="TJR_EXACT",
        last_scan=1_700_000_000_000,
    )


def runtime() -> SimpleNamespace:
    config = AtlasConfig()
    ctx = context()
    return SimpleNamespace(
        config=config,
        symbols=("BTC-USDT-SWAP",),
        contexts={ctx.symbol: ctx},
        scanner=SimpleNamespace(is_running=True),
        paper_manager=SimpleNamespace(open_trades=lambda: ()),
    )


def test_dashboard_contains_required_menu_and_is_compact() -> None:
    rendered = JamieDashboard().render(runtime())
    assert "ATLAS – JAMIES TRADING MENTOR" in rendered
    assert "Strategie:        TJR_VIDEO_EXACT_V1" in rendered
    assert "Live-Trading:     🔴 DEAKTIVIERT" in rendered
    for index in range(8):
        assert f"[{index}]" in rendered
    assert "[9] OKX-DEMO Status" in rendered
    assert "[10] Trade-Statistiken" in rendered
    assert "[11] Tages-/Wochen-/Monatsreport" in rendered
    assert "[G] Strategie-Glossar" in rendered
    market_block = rendered.split("BTC  ", 1)[1].split("\n\n", 1)[0]
    assert len(market_block.splitlines()) == 11
    assert "Trade Readiness:" in market_block
    assert "Direction Evidence:" in market_block
    assert "keine Gewinnwahrscheinlichkeit" in market_block
    assert "Frische:" in market_block
    assert "Quelle: LIVE" in market_block
    assert "Sequenz:" in market_block
    assert "Öffentliche Marktdaten-API:" in rendered
    assert "Private Trading-API:        NICHT ERFORDERLICH" in rendered
    assert "Serverzeit-Synchronisation:" in rendered
    assert "Paper-Kontostand:" in rendered
    assert "Paper-Limits:" in rendered
    assert "Echte Positionen:" not in rendered
    assert "Kontostand:       -" not in rendered


def test_full_details_are_hidden_behind_separate_renderer() -> None:
    dashboard = JamieDashboard()
    overview = dashboard.render(runtime())
    details = dashboard.render_details(context())
    assert "Sequence-ID" not in overview
    assert "New-York-Zeit" in details
    assert "Data Health: HEALTHY" in details


def test_demo_dashboard_never_mixes_paper_balance() -> None:
    data = runtime()
    data.config = replace(
        data.config,
        execution=ExecutionConfig(
            mode=ExecutionMode.OKX_DEMO,
            okx_demo=OkxDemoConfig(enabled=True),
        ),
    )
    data.demo_broker = SimpleNamespace(
        startup_result=SimpleNamespace(
            is_ready=True,
            available_balance_usdt=1234.5,
            checked_at=1_700_000_000_000,
        ),
        last_reconciliation_result=SimpleNamespace(
            open_positions=(),
            open_orders=(),
        ),
    )

    rendered = JamieDashboard().render(cast(Any, data))

    assert "OKX DEMO – KEIN ECHTES GELD" in rendered
    assert "Demo-Kontostand: 1234.50 USDT" in rendered
    assert "Paper-Kontostand:" not in rendered


def test_real_order_banner_is_unambiguous() -> None:
    order = SimpleNamespace(
        market="BTC-USDT-SWAP",
        client_order_id="ABC",
        status=SimpleNamespace(value="SUBMITTED"),
    )
    rendered = JamieDashboard.render_live_order(order)
    assert "ECHTE ORDER" in rendered
    assert "echtes Börsenkonto" in rendered


def test_mentor_message_is_emitted_once_per_state_change() -> None:
    mentor = JamieMentorEngine()
    ctx = context()
    first = mentor.on_state_change(ctx)
    second = mentor.on_state_change(ctx)
    ctx.tjr_result = result(TjrStatus.SESSION_CLOSED)
    third = mentor.on_state_change(ctx)
    assert first is not None
    assert second is None
    assert third is not None


def test_mentor_explains_all_blockers_and_restored_safety_rule() -> None:
    mentor = JamieMentorEngine()
    ctx = context()
    ctx.execution_blockers = ("BLOCKER_A", "BLOCKER_B")
    ctx.freshness = FreshnessResult.restored(
        analysis_timestamp=1_700_000_000_000,
        last_candle_timestamp=1_700_000_000_000,
        now_ms=1_700_000_060_000,
        maximum_age_ms=900_000,
    )

    rendered = mentor.render(ctx)

    assert "RESTORED_STALE" in rendered
    assert "keine aktuelle Tradefreigabe" in rendered
    assert "BLOCKER_A" in rendered
    assert "BLOCKER_B" in rendered
    assert "keine automatische Tradefreigabe" in rendered
    assert "keine Gewinnwahrscheinlichkeit" in rendered


def test_mentor_says_session_closed_blocks_a_new_entry() -> None:
    ctx = context()
    closed = replace(
        result(TjrStatus.SESSION_CLOSED),
        session=replace(result().session, is_tradable=False),
    )
    ctx.tjr_result = closed

    rendered = JamieMentorEngine().render(ctx)
    overview = "\n".join(JamieDashboard._market_lines(cast(Any, ctx), ()))

    assert "SESSION_CLOSED" in rendered
    assert "Session blockiert einen neuen Entry" in rendered
    assert "BLOCKED_BY_SESSION" in rendered
    assert "Blocker: keine" not in overview


def test_runtime_position_blocker_overrides_trade_ready_display() -> None:
    ctx = context()
    ctx.tjr_result = replace(
        result(TjrStatus.TRADE_READY),
        strategy_match=True,
        execution_permission=True,
    )
    ctx.execution_blockers = ("PERSISTENT_SYMBOL_OR_SEQUENCE_RESERVATION_EXISTS",)

    overview = "\n".join(JamieDashboard._market_lines(cast(Any, ctx), ()))
    mentor = JamieMentorEngine().render(cast(Any, ctx))

    assert "BLOCKED BY POSITION" in overview
    assert "Execution Permission: NEIN" in mentor
    assert "BLOCKED_BY_POSITION" in mentor


class FakeInteractiveRuntime:
    def __init__(self) -> None:
        data = runtime()
        self.config = data.config
        self.symbols = data.symbols
        self.contexts = data.contexts
        self.scanner = data.scanner
        self.paper_manager = data.paper_manager
        self.repository = SimpleNamespace(load_trade_recaps=lambda: ())
        self.ticks = 0
        self.stopped = False

    async def run(self, *, max_cycles=None, show_updates=False) -> None:
        del max_cycles, show_updates
        while not self.stopped:
            self.ticks += 1
            await asyncio.sleep(0.003)

    def stop(self) -> None:
        self.stopped = True

    def positions(self):
        return ()

    def history(self):
        return ()


def test_windows_input_bridge_does_not_block_scanner() -> None:
    fake = FakeInteractiveRuntime()

    def delayed_exit(_prompt: str) -> str:
        time.sleep(0.03)
        return "0"

    asyncio.run(JamieTerminalUI(cast(Any, fake), input_function=delayed_exit).run())
    assert fake.ticks > 1
    assert fake.stopped


def test_eof_stops_dashboard_cleanly() -> None:
    fake = FakeInteractiveRuntime()

    def eof(_prompt: str) -> str:
        raise EOFError

    asyncio.run(JamieTerminalUI(cast(Any, fake), input_function=eof).run())
    assert fake.stopped


def test_keyboard_interrupt_stops_dashboard_cleanly() -> None:
    fake = FakeInteractiveRuntime()

    def interrupted(_prompt: str) -> str:
        raise KeyboardInterrupt

    asyncio.run(JamieTerminalUI(cast(Any, fake), input_function=interrupted).run())
    assert fake.stopped


def test_statistics_period_reports_and_glossary_are_fact_only() -> None:
    ui = JamieTerminalUI(cast(Any, FakeInteractiveRuntime()))

    statistics = ui._statistics_report()
    periods = ui._period_reports()
    glossary = ui._strategy_glossary()

    assert "Stichprobe: 0 abgeschlossene Trades" in statistics
    assert "Noch keine abgeschlossenen Trades" in statistics
    assert "HEUTE" in periods and "DIESE WOCHE" in periods
    assert "Market Structure Shift (MSS)" in glossary
    assert "keine Gewinnwahrscheinlichkeit" in glossary
    assert "Volumen: reine Information" in glossary
