from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, replace

from engine.atlas_engine import AtlasEngine
from engine.configuration import AtlasConfig, ExecutionConfig, ExecutionMode
from engine.costs import TradingCostConfig, TradingCostEngine
from engine.jamie_ui import JamieTerminalUI
from engine.live_control import LiveControlCenter
from engine.live_safety import PersistentKillSwitch
from engine.market_selection import MarketSelector
from engine.monitoring import configure_logging
from engine.okx_demo import OkxDemoBroker
from engine.paper_manager import PaperBroker
from engine.paper_trading import PaperTrade
from engine.persistence import AtlasRepository
from engine.runtime import AtlasRuntime
from engine.setup_state import SetupState
from engine.statistics import StatisticsEngine
from engine.tjr_video_strategy import TJR_STRATEGY_IDS

DEFAULT_SYMBOL = "BTC-USDT-SWAP"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas",
        description=(
            "Atlas analysiert Märkte und simuliert Paper-Trades lokal. "
            "OKX Demo ist optional; Produktionshandel bleibt technisch gesperrt."
        ),
    )
    parser.add_argument("--config", default="atlas.toml")
    subparsers = parser.add_subparsers(dest="command")

    for command in ("analyze", "report", "backtest", "health"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--symbol", default=DEFAULT_SYMBOL)

    scan = subparsers.add_parser("scan")
    scan.add_argument("markets", nargs="*")
    scan.add_argument("--markets", dest="market_options", nargs="+")
    scan.add_argument("--watchlist")
    scan.add_argument("--interactive", action="store_true")
    scan.add_argument("--paper", action="store_true")
    scan.add_argument("--shadow", action="store_true")
    scan.add_argument("--okx-demo", action="store_true")
    scan.add_argument("--dashboard", action="store_true")
    scan.add_argument("--max-cycles", type=int)
    scan.add_argument("--quiet", action="store_true")

    paper = subparsers.add_parser("paper")
    paper.add_argument("--symbol", default=DEFAULT_SYMBOL)
    paper_commands = paper.add_subparsers(dest="paper_command")
    paper_commands.add_parser("status")
    positions = paper_commands.add_parser("positions")
    positions.add_argument("--all", action="store_true")
    paper_commands.add_parser("history")
    recap = paper_commands.add_parser("recap")
    recap.add_argument("trade_id", nargs="?")
    statistics = paper_commands.add_parser("statistics")
    statistics.add_argument("--format", choices=("json", "csv"), default="json")
    paper_commands.add_parser("health")
    close = paper_commands.add_parser("close")
    close.add_argument("trade_reference", nargs="?")
    close.add_argument("--trade-id")
    close.add_argument("--price", type=float)

    strategy = subparsers.add_parser("strategy")
    strategy_commands = strategy.add_subparsers(dest="strategy_command")
    strategy_commands.add_parser("status")
    explain = strategy_commands.add_parser("explain")
    explain.add_argument("--symbol", default=DEFAULT_SYMBOL)

    demo = subparsers.add_parser("demo")
    demo_commands = demo.add_subparsers(dest="demo_command")
    demo_commands.add_parser("status")
    demo_commands.add_parser("reconcile")

    live = subparsers.add_parser("live")
    live_commands = live.add_subparsers(dest="live_command")
    live_commands.add_parser("status")
    live_kill = live_commands.add_parser("kill")
    live_kill.add_argument("--reason", default="Manuell über CLI aktiviert")
    live_commands.add_parser("reset-kill")

    dashboard = subparsers.add_parser("dashboard")
    dashboard.add_argument("--markets", dest="market_options", nargs="+")
    dashboard.add_argument("--watchlist")
    dashboard.add_argument("--max-cycles", type=int)
    return parser


def run_analysis(symbol: str, config: AtlasConfig | None = None) -> AtlasEngine:
    atlas = AtlasEngine(symbol, config=config)
    atlas.analyze()
    return atlas


def print_analysis(atlas: AtlasEngine) -> None:
    print(atlas.report())
    brain = atlas.brain_result()
    if brain is not None:
        print()
        print("══════════════════════════════")
        print("ATLAS BRAIN")
        print("══════════════════════════════")
        print()
        print("Kurzbewertung:")
        print(brain.conclusion)
        if brain.warnings:
            print("\nOffene Punkte:")
            for item in brain.warnings:
                print(f"- {item}")
        print("\nNächste Schritte:")
        for item in brain.next_steps:
            print(f"- {item}")
    print(atlas.mentor_report())


def _runtime_symbols(config: AtlasConfig) -> tuple[str, ...]:
    repository = AtlasRepository(config.persistence.database_path)
    persisted = repository.load_watched_markets()
    return persisted or MarketSelector(config).resolve().symbols


def _trade_rows(trades: tuple[PaperTrade, ...]) -> str:
    if not trades:
        return "Keine passenden Paper-Trades vorhanden."
    lines = [
        "ID         Markt             Richtung Status         Entry        Stop       Ziel        R"
    ]
    for item in trades:
        trade = item
        r_value = trade.realized_r if trade.closed_at is not None else 0.0
        lines.append(
            f"{trade.trade_id[:10]:<10} {trade.symbol:<17} "
            f"{trade.direction.value:<8} {trade.status.name:<14} "
            f"{trade.entry:>10.2f} {trade.execution_stop:>10.2f} "
            f"{trade.target:>10.2f} {r_value:>+6.2f}"
        )
    return "\n".join(lines)


async def _run_scan(args: argparse.Namespace, config: AtlasConfig) -> int:
    if args.shadow and args.okx_demo:
        raise ValueError("--shadow und --okx-demo dürfen nicht kombiniert werden.")
    if args.okx_demo:
        config = _demo_config(config)
    elif args.shadow:
        config = _shadow_config(config)
    selector = MarketSelector(config)
    selection = (
        selector.interactive()
        if args.interactive
        else selector.resolve(
            markets=args.market_options or args.markets,
            watchlist=args.watchlist,
        )
    )
    runtime = AtlasRuntime(
        symbols=selection.symbols,
        config=config,
        paper_enabled=bool(
            args.okx_demo
            or args.shadow
            or (args.paper and config.safety.paper_trading_enabled)
        ),
    )
    if args.dashboard:
        await JamieTerminalUI(runtime).run(max_cycles=args.max_cycles)
    else:
        await runtime.run(
            max_cycles=args.max_cycles,
            show_updates=not args.quiet,
        )
    return 0


async def _run_dashboard(args: argparse.Namespace, config: AtlasConfig) -> int:
    selection = MarketSelector(config).resolve(
        markets=getattr(args, "market_options", None),
        watchlist=getattr(args, "watchlist", None),
    )
    runtime = AtlasRuntime(
        symbols=selection.symbols,
        config=config,
        paper_enabled=config.safety.paper_trading_enabled,
    )
    if sys.stdin.isatty():
        await JamieTerminalUI(runtime).run(max_cycles=getattr(args, "max_cycles", None))
    else:
        await runtime.run(
            max_cycles=getattr(args, "max_cycles", None) or 1,
            show_updates=False,
        )
    return 0


async def _run_strategy_command(args: argparse.Namespace, config: AtlasConfig) -> int:
    if args.strategy_command in {None, "status"}:
        print(f"Strategie: {config.strategy.active}")
        print(f"Primärer Timeframe: {config.tjr_exact.primary_timeframe}")
        print(f"Zeitzone: {config.tjr_exact.timezone}")
        print("Handelbare Sessions: London | New York")
        print(
            f"Mindest gewichtetes Netto-RR: {config.tjr_exact.minimum_weighted_net_rr:.2f}"
        )
        print("Live-Trading: DEAKTIVIERT")
        return 0
    runtime = AtlasRuntime(symbols=(args.symbol,), config=config, paper_enabled=False)
    context = runtime.contexts[args.symbol]
    scan = await runtime.coordinator.scan(context)
    if scan.error:
        raise RuntimeError(scan.error)
    events = runtime.repository.load_paper_trade_events(symbol=args.symbol)
    print(runtime.dashboard.render_details(context, trade_events=events))
    print()
    print(runtime.jamie_mentor.render(context))
    return 0


def _demo_broker(config: AtlasConfig) -> OkxDemoBroker:
    demo_config = _demo_config(config)
    repository = AtlasRepository(demo_config.persistence.database_path)
    costs = TradingCostEngine(
        TradingCostConfig(
            fee_rate_per_side=demo_config.costs.taker_fee_rate,
            spread_rate=demo_config.costs.spread_rate,
            slippage_rate_per_side=demo_config.costs.slippage_rate,
            funding_rate=demo_config.costs.funding_percent / 100,
        )
    )
    local = PaperBroker(
        config=demo_config.paper,
        management=demo_config.management,
        cost_engine=costs,
        slippage_rate=demo_config.costs.slippage_rate,
    )
    return OkxDemoBroker(
        config=demo_config,
        repository=repository,
        local_broker=local,
    )


def _demo_config(config: AtlasConfig) -> AtlasConfig:
    return replace(
        config,
        execution=ExecutionConfig(
            mode=ExecutionMode.OKX_DEMO,
            live_enabled=False,
            okx_demo=replace(config.execution.okx_demo, enabled=True),
        ),
    )


def _shadow_config(config: AtlasConfig) -> AtlasConfig:
    return replace(
        config,
        execution=ExecutionConfig(
            mode=ExecutionMode.SHADOW,
            live_enabled=False,
            okx_demo=config.execution.okx_demo,
        ),
    )


def _run_demo_command(args: argparse.Namespace, config: AtlasConfig) -> int:
    broker = _demo_broker(config)
    startup = broker.startup_check()
    print(f"OKX Demo: {startup.status}")
    print(startup.reason)
    print("Live-Trading: DEAKTIVIERT")
    if args.demo_command == "reconcile":
        if not startup.is_ready:
            return 1
        result = broker.reconcile()
        print(f"Reconciliation: {'OK' if result.is_consistent else 'BLOCKIERT'}")
        print(f"Offene Demo-Orders: {len(result.open_orders)}")
        print(f"Offene Demo-Positionen: {len(result.open_positions)}")
    return 0 if startup.is_ready else 1


def _run_live_command(args: argparse.Namespace, config: AtlasConfig) -> int:
    repository = AtlasRepository(config.persistence.database_path)
    control = LiveControlCenter(config, repository)
    try:
        if args.live_command in {None, "status"}:
            status = control.status()
            print(f"Live-Status: {status.status.value}")
            print(f"Konfigurierter Modus: {status.configured_mode.value}")
            print(f"Nach Neustart wirksam: {status.effective_mode.value}")
            print(f"Kill Switch: {status.kill_switch}")
            print("Produktionsausführung: NICHT UNTERSTÜTZT")
            return 0
        if args.live_command == "kill":
            control.activate_kill_switch(args.reason)
            print("Kill Switch aktiviert. Neue Live-Orders sind gesperrt.")
            return 0
        if args.live_command == "reset-kill":
            phrase = input(
                f'Zum Zurücksetzen exakt "{PersistentKillSwitch.RESET_PHRASE}" eingeben: '
            )
            if not control.kill_switch.reset(phrase):
                print("Falsche Phrase; Kill Switch bleibt aktiv.")
                return 1
            repository.append_live_audit_event(
                event_type="KILL_SWITCH_RESET",
                payload={"confirmed": True},
                actor="operator",
            )
            print("Kill Switch manuell zurückgesetzt. Live bleibt dennoch gesperrt.")
            return 0
        return 1
    finally:
        control.close()


async def _run_paper_command(
    args: argparse.Namespace,
    config: AtlasConfig,
) -> int:
    runtime = AtlasRuntime(
        symbols=_runtime_symbols(config),
        config=config,
        paper_enabled=config.safety.paper_trading_enabled,
    )
    if args.paper_command == "status" or (
        args.paper_command is None and config.strategy.active in TJR_STRATEGY_IDS
    ):
        print(runtime.render_status())
    elif args.paper_command == "positions":
        print(_trade_rows(runtime.positions(include_closed=args.all)))
    elif args.paper_command == "history":
        print(_trade_rows(runtime.history()))
    elif args.paper_command == "recap":
        recaps = runtime.repository.load_trade_recaps()
        if args.trade_id:
            recaps = tuple(
                item for item in recaps if item.get("trade_id") == args.trade_id
            )
        print(json.dumps(recaps, indent=2, ensure_ascii=False, default=str))
    elif args.paper_command == "statistics":
        statistics_engine = StatisticsEngine()
        statistics = statistics_engine.calculate(runtime.repository.load_trade_recaps())
        print(
            statistics_engine.to_csv(statistics)
            if args.format == "csv"
            else statistics_engine.to_json(statistics)
        )
    elif args.paper_command == "health":
        print(
            json.dumps(
                runtime.health_payload(),
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    elif args.paper_command == "close":
        trade_reference = args.trade_id or args.trade_reference
        if not trade_reference:
            raise ValueError("paper close benötigt --trade-id <ID>.")
        trade = await runtime.close_paper_trade(
            trade_reference,
            exit_price=args.price,
        )
        print(_trade_rows((trade,)))
        print("Nur lokal geschlossen; es wurde keine Börsenorder gesendet.")
    else:
        atlas = run_analysis(args.symbol, config)
        if atlas.last_setup_state.status != SetupState.TRADE_READY:
            print(
                "Paper-Trade nicht eröffnet: Setup-Status ist "
                f"{atlas.last_setup_state.status.name}."
            )
            print("Es wurde keine Order gesendet.")
        else:
            trade = atlas.open_paper_trade()
            print(json.dumps(asdict(trade), indent=2, ensure_ascii=False, default=str))
            print("Lokale Paper-Simulation aktiv; keine Börsenorder gesendet.")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    configure_logging()
    args = build_parser().parse_args(argv)
    command = args.command or "dashboard"

    try:
        config = AtlasConfig.load(args.config)
        if command == "scan":
            return asyncio.run(_run_scan(args, config))
        if command == "dashboard":
            return asyncio.run(_run_dashboard(args, config))
        if command == "strategy":
            return asyncio.run(_run_strategy_command(args, config))
        if command == "demo":
            return _run_demo_command(args, config)
        if command == "live":
            return _run_live_command(args, config)
        if command == "paper":
            return asyncio.run(_run_paper_command(args, config))

        symbol = getattr(args, "symbol", DEFAULT_SYMBOL)
        if (
            command in {"analyze", "report"}
            and config.strategy.active in TJR_STRATEGY_IDS
        ):
            explain_args = argparse.Namespace(
                strategy_command="explain",
                symbol=symbol,
            )
            return asyncio.run(_run_strategy_command(explain_args, config))
        atlas = run_analysis(symbol, config)
        if command in {"analyze", "report"}:
            print_analysis(atlas)
        elif command == "health":
            print(json.dumps(asdict(atlas.health()), indent=2, ensure_ascii=False))
        elif command == "backtest":
            entry_timestamp = (
                atlas.last_entry_result.entry_timestamp
                if atlas.last_entry_result is not None
                else None
            )
            if entry_timestamp is None:
                print("Backtest übersprungen: kein bestätigter Entry-Zeitstempel.")
            else:
                result = atlas.backtest_last_plan(
                    candles=atlas.memory.get_timeframe("1m").candles,
                    signal_timestamp=entry_timestamp,
                )
                print(
                    json.dumps(
                        asdict(result), indent=2, ensure_ascii=False, default=str
                    )
                )
        return 0
    except KeyboardInterrupt:
        print("\nAtlas wurde sauber beendet.")
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Atlas-Fehler: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
