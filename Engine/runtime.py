from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone

from engine.configuration import AtlasConfig, ExecutionMode
from engine.costs import TradingCostConfig, TradingCostEngine
from engine.jamie_ui import JamieDashboard, JamieMentorEngine
from engine.live_control import LiveControlCenter
from engine.notifications import (
    CompositeNotifier,
    ConsoleWriter,
    DeduplicatingNotifier,
    FileNotifier,
    Notification,
    NotificationQueue,
    Notifier,
    QueueNotifier,
)
from engine.okx_demo import OkxDemoBroker, OkxDemoPositionMonitor
from engine.paper_coordinator import PaperTradingCoordinator
from engine.paper_manager import (
    BrokerProtocol,
    DisabledLiveBroker,
    PaperBroker,
    PaperTradeManager,
    PositionMonitor,
    PositionMonitorProtocol,
)
from engine.paper_trading import PaperTrade
from engine.persistence import AtlasRepository
from engine.portfolio import PortfolioRiskManager
from engine.runtime_models import MarketContext, ScanResult
from engine.scanner import AnalysisCoordinator, ScannerService
from engine.tjr_video_strategy import TJR_STRATEGY_IDS


class AtlasRuntime:
    """Composition root for scanning, persistence and local paper execution."""

    def __init__(
        self,
        *,
        symbols: tuple[str, ...],
        config: AtlasConfig,
        paper_enabled: bool | None = None,
        notifier: Notifier | None = None,
        coordinator: AnalysisCoordinator | None = None,
    ) -> None:
        if not symbols:
            raise ValueError("Mindestens ein Markt muss ausgewählt sein.")
        self.symbols = symbols
        self.config = config
        self.repository = AtlasRepository(config.persistence.database_path)
        self.live_control = LiveControlCenter(config, self.repository)
        self.repository.save_configuration_snapshot(config)
        self.repository.save_watched_markets(symbols)
        self.console_writer = ConsoleWriter()
        self.event_queue = NotificationQueue(
            maximum_size=max(100, config.scanner.maximum_queue_size * 4)
        )
        self.notifier = notifier or self._build_notifier(config, self.event_queue)
        self.coordinator = coordinator or AnalysisCoordinator(
            config=config,
            repository=self.repository,
        )
        self.contexts: dict[str, MarketContext] = {
            symbol: self.coordinator.create_context(symbol) for symbol in symbols
        }
        cost_engine = TradingCostEngine(
            TradingCostConfig(
                fee_rate_per_side=config.costs.taker_fee_rate,
                spread_rate=config.costs.spread_rate,
                slippage_rate_per_side=config.costs.slippage_rate,
                funding_rate=config.costs.funding_percent / 100,
            )
        )
        self.portfolio = PortfolioRiskManager(
            config=config.portfolio,
            correlation_groups=config.correlation_groups,
            repository=self.repository,
            account_balance=config.risk.account_balance,
            trading_timezone=config.sessions.timezone,
        )
        local_broker = PaperBroker(
            config=config.paper,
            management=config.management,
            cost_engine=cost_engine,
            slippage_rate=config.costs.slippage_rate,
        )
        local_monitor = PositionMonitor(
            broker=local_broker,
            management=config.management,
        )
        self.demo_broker: OkxDemoBroker | None = None
        broker: BrokerProtocol
        monitor: PositionMonitorProtocol
        effective_mode = config.execution.effective_mode
        if effective_mode == ExecutionMode.OKX_DEMO:
            if self.live_control.status().status.value == "KILLED":
                raise RuntimeError(
                    "STARTUP_BLOCKED: Kill Switch blockiert auch OKX-DEMO-Orders."
                )
            demo_broker = OkxDemoBroker(
                config=config,
                repository=self.repository,
                local_broker=local_broker,
                kill_switch_active=lambda: self.live_control.kill_switch.active,
            )
            startup = demo_broker.startup_check()
            if not startup.is_ready:
                raise RuntimeError(f"{startup.status}: {startup.reason}")
            reconciliation = demo_broker.reconcile()
            if not reconciliation.is_consistent:
                raise RuntimeError(
                    "STARTUP_BLOCKED: OKX-Demo-Reconciliation ist nicht eindeutig."
                )
            broker = demo_broker
            monitor = OkxDemoPositionMonitor(demo_broker, local_monitor)
            self.demo_broker = demo_broker
        elif effective_mode == ExecutionMode.LIVE_LOCKED:
            broker = DisabledLiveBroker()
            monitor = local_monitor
        else:
            broker = local_broker
            monitor = local_monitor
        enabled = (
            (
                effective_mode == ExecutionMode.OKX_DEMO
                or (
                    effective_mode == ExecutionMode.PAPER
                    and config.safety.paper_trading_enabled
                )
            )
            if paper_enabled is None
            else paper_enabled
        )
        local_manager = PaperTradeManager(
            broker=broker,
            monitor=monitor,
            portfolio=self.portfolio,
            repository=self.repository,
            notifier=self.notifier,
            enabled=enabled,
        )
        self.paper_manager: PaperTradeManager | PaperTradingCoordinator
        if effective_mode in {
            ExecutionMode.PAPER,
            ExecutionMode.SHADOW,
            ExecutionMode.OKX_DEMO,
        }:
            self.paper_manager = PaperTradingCoordinator(
                mode=effective_mode,
                manager=local_manager,
                portfolio=self.portfolio,
                repository=self.repository,
                starting_balance=config.risk.account_balance,
                portfolio_config=config.portfolio,
            )
        else:
            self.paper_manager = local_manager
        for trade in self.paper_manager.open_trades():
            context = self.contexts.get(trade.symbol)
            if context is not None:
                context.attach_restored_trade(trade.trade_id)
        self.scanner = ScannerService(
            contexts=self.contexts,
            coordinator=self.coordinator,
            paper_manager=self.paper_manager,
            config=config,
            repository=self.repository,
            notifier=self.notifier,
            on_update=self._on_update,
        )
        self._show_running_updates = True
        self.dashboard = JamieDashboard()
        self.jamie_mentor = JamieMentorEngine()
        self._stop_requested = False

    async def run(
        self,
        *,
        max_cycles: int | None = None,
        show_updates: bool = True,
    ) -> None:
        self._show_running_updates = show_updates
        self.scanner.is_running = True
        self.console_writer.write(self.render_status())
        scanner_task = asyncio.create_task(self.scanner.run(max_cycles=max_cycles))
        renderer_task = (
            asyncio.create_task(self._event_renderer(scanner_task))
            if show_updates
            else None
        )
        await scanner_task
        if renderer_task is not None:
            await renderer_task
        self.portfolio.snapshot(self.paper_manager.open_trades())
        self.console_writer.write(self.render_status())

    def stop(self) -> None:
        if self._stop_requested:
            return
        self._stop_requested = True
        self.scanner.stop()
        self.live_control.close()

    def render_status(self) -> str:
        if self.config.strategy.active in TJR_STRATEGY_IDS:
            return self.dashboard.render(self)
        scan_timestamps = [
            int(value)
            for context in self.contexts.values()
            for value in (
                context.last_scan or context.persisted_summary.get("last_scan"),
            )
            if isinstance(value, (int, float))
        ]
        last_scan = (
            datetime.fromtimestamp(max(scan_timestamps) / 1000).strftime("%H:%M:%S")
            if scan_timestamps
            else "-"
        )
        lines = [
            "ATLAS SCANNER | "
            f"Scanner: {'RUNNING' if self.scanner.is_running else 'READY'} | "
            f"Paper: {'AN' if self.paper_manager.enabled else 'AUS'} | "
            "Live-Orders: AUS",
            f"Märkte: {len(self.contexts)} | Letzter Scan: {last_scan} | "
            f"Intervall: {self.config.scanner.polling_seconds:g}s",
            "Markt             Health Setup          Richtung Ready Entry  Risk     Valid. Paper",
        ]
        open_trades = self.paper_manager.open_trades()
        for symbol, context in self.contexts.items():
            snapshot = context.snapshot_view()
            health = self._health_label(context)
            setup = (
                snapshot.setup_status
                if snapshot is not None
                else str(context.persisted_summary.get("setup_status", "NO_DATA"))
            )
            direction = (
                snapshot.direction.value.upper()
                if snapshot is not None
                else str(context.persisted_summary.get("direction", "-"))
            )
            entry = (
                snapshot.entry_plan.status.name
                if snapshot is not None and snapshot.entry_plan is not None
                else str(context.persisted_summary.get("entry_status", "-"))
            )
            risk = (
                snapshot.risk_plan.status.name
                if snapshot is not None and snapshot.risk_plan is not None
                else str(context.persisted_summary.get("risk_status", "-"))
            )
            validation = (
                snapshot.validation_result.status.name
                if snapshot is not None and snapshot.validation_result is not None
                else str(context.persisted_summary.get("validation_status", "-"))
            )
            restored_readiness = context.persisted_summary.get(
                "trade_readiness",
                0,
            )
            readiness = (
                snapshot.readiness
                if snapshot is not None
                else (restored_readiness if isinstance(restored_readiness, int) else 0)
            )
            paper = (
                ",".join(
                    trade.status.name for trade in open_trades if trade.symbol == symbol
                )
                or "-"
            )
            lines.append(
                f"{symbol:<17} {health:<6} {setup:<14} {direction:<8} "
                f"{readiness:>3}%  {entry:<6} {risk:<8} {validation:<6} {paper}"
            )
            if context.last_error:
                lines.append(f"  Fehler: {context.last_error}")
        lines.append("Offene Positionen:")
        if open_trades:
            for trade in open_trades:
                lines.append(
                    f"{trade.symbol} {trade.direction.value.upper()} | "
                    f"Entry {trade.entry:.4f} | Stop {trade.execution_stop:.4f} | "
                    f"TP {trade.target:.4f} | {trade.realized_r:+.2f}R | "
                    f"{trade.status.name}"
                )
        else:
            lines.append("- keine")
        portfolio_snapshot = self.portfolio.snapshot(open_trades)
        lines.append(
            "Portfolio: "
            f"{portfolio_snapshot['open_positions']} offen | "
            f"Risiko {portfolio_snapshot['open_risk_percent']:.2f}% | "
            f"freie Slots {portfolio_snapshot['free_slots']}/"
            f"{self.config.portfolio.max_open_positions} | "
            f"Tag {portfolio_snapshot['daily_realized_r']:+.2f}R"
        )
        return "\n".join(lines)

    def positions(self, *, include_closed: bool = False) -> tuple[PaperTrade, ...]:
        trades = self.paper_manager.all_trades()
        if include_closed:
            return trades
        return tuple(trade for trade in trades if trade.is_open)

    def history(self) -> tuple[PaperTrade, ...]:
        return tuple(
            trade for trade in self.paper_manager.all_trades() if not trade.is_open
        )

    async def close_paper_trade(
        self,
        trade_reference: str,
        *,
        exit_price: float | None = None,
    ) -> PaperTrade:
        matches = tuple(
            trade
            for trade in self.paper_manager.open_trades()
            if trade.trade_id == trade_reference
            or trade.trade_id.startswith(trade_reference)
        )
        if len(matches) != 1:
            raise ValueError(
                "Paper-Trade-Referenz ist nicht eindeutig oder nicht offen."
            )
        timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
        return await self.paper_manager.close(
            matches[0].trade_id,
            timestamp=timestamp,
            exit_price=exit_price,
        )

    def health_payload(self) -> dict[str, object]:
        account_getter = getattr(self.paper_manager, "account_snapshot", None)
        account = account_getter() if callable(account_getter) else None
        return {
            "runtime": self.repository.load_runtime_state("scanner"),
            "database": asdict(self.repository.status()),
            "markets": {
                symbol: self._market_health_payload(context)
                for symbol, context in self.contexts.items()
            },
            "portfolio": self.portfolio.snapshot(self.paper_manager.open_trades()),
            "paper_account": asdict(account) if account is not None else None,
        }

    def _on_update(self, result: ScanResult) -> None:
        if result.state_changed:
            context = self.contexts.get(result.symbol)
            if context is not None:
                shadow_getter = getattr(self.paper_manager, "shadow_orders", None)
                account_getter = getattr(self.paper_manager, "account_snapshot", None)
                message = self.jamie_mentor.on_state_change(
                    context,
                    trades=self.paper_manager.open_trades(),
                    shadow_orders=(shadow_getter() if callable(shadow_getter) else ()),
                    account=(account_getter() if callable(account_getter) else None),
                )
                if message is not None:
                    snapshot = context.snapshot_view()
                    self.notifier.notify(
                        Notification(
                            "MENTOR_STATE",
                            message,
                            result.symbol,
                            context.last_scan,
                            sequence_id=(
                                snapshot.sequence_id if snapshot is not None else None
                            ),
                            state=(
                                snapshot.setup_status if snapshot is not None else None
                            ),
                            direction=(
                                snapshot.direction.value
                                if snapshot is not None
                                else None
                            ),
                            reason_code=(
                                snapshot.transition.reason_code.value
                                if snapshot is not None
                                and snapshot.transition is not None
                                else "STATE_CHANGED"
                            ),
                        )
                    )

    @staticmethod
    def _market_health_payload(context: MarketContext) -> dict[str, object]:
        snapshot = context.snapshot_view()
        return {
            "last_scan": context.last_scan,
            "last_successful_scan": context.last_successful_scan,
            "scan_count": context.scan_count,
            "last_error": context.last_error,
            "consecutive_errors": context.consecutive_errors,
            "paused_until": context.paused_until,
            "retry_after": context.retry_after,
            "backoff_state": context.backoff_state,
            "newest_closed_timestamp": context.newest_closed_timestamp,
            "freshness": (
                asdict(
                    context.freshness_at(
                        int(datetime.now(timezone.utc).timestamp() * 1000)
                    )
                )
                if hasattr(context, "freshness_at")
                else None
            ),
            "execution_blockers": list(getattr(context, "execution_blockers", ())),
            "state_version": snapshot.state_version if snapshot is not None else None,
            "source": snapshot.source.value if snapshot is not None else None,
            "runtime_summary": context.persisted_summary,
        }

    @staticmethod
    def _health_label(context: MarketContext) -> str:
        if context.last_error:
            return "ERROR"
        if context.data_health is None:
            return str(context.persisted_summary.get("health", "WAIT"))
        return context.data_health.status.name

    @staticmethod
    def _build_notifier(
        config: AtlasConfig,
        event_queue: NotificationQueue,
    ) -> Notifier:
        notifiers: list[Notifier] = [QueueNotifier(event_queue)]
        if config.notifications.file_enabled:
            notifiers.append(FileNotifier(config.notifications.file_path))
        composite: Notifier = CompositeNotifier(tuple(notifiers))
        return DeduplicatingNotifier(composite)

    def drain_events(self) -> tuple[Notification, ...]:
        return self.event_queue.drain(limit=200)

    async def _event_renderer(self, scanner_task: asyncio.Task[None]) -> None:
        while not scanner_task.done() or not self.event_queue.empty():
            for event in self.drain_events():
                self.console_writer.write(self._render_event(event))
            await asyncio.sleep(0.05)
        for event in self.drain_events():
            self.console_writer.write(self._render_event(event))

    @staticmethod
    def _render_event(event: Notification) -> str:
        symbol = f" [{event.symbol}]" if event.symbol else ""
        return f"ATLAS {event.event_type}{symbol}: {event.message}"
