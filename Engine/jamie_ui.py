from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable

from engine.decision import TradeDirection
from engine.freshness import FreshnessResult, FreshnessStatus
from engine.market_state import MarketSnapshot, SnapshotSource
from engine.paper_trading import PaperTrade, PaperTradeStatus
from engine.runtime_models import MarketContext
from engine.statistics import StatisticsEngine, StatisticsResult
from engine.tjr_models import TjrResult, TjrStatus

if TYPE_CHECKING:
    from engine.runtime import AtlasRuntime


DIVIDER = "═" * 46


def _short_symbol(symbol: str) -> str:
    return symbol.split("-")[0]


def _snapshot(context: MarketContext) -> MarketSnapshot | None:
    getter = getattr(context, "snapshot_view", None)
    return getter() if callable(getter) else None


def _freshness(context: MarketContext) -> FreshnessResult | None:
    snapshot = _snapshot(context)
    result = (
        snapshot.freshness
        if snapshot is not None
        else getattr(context, "freshness", None)
    )
    if result is None:
        return None
    return result.at(int(datetime.now().timestamp() * 1000))


class JamieMentorEngine:
    """Turns structured TJR state into concise coaching, without inventing facts."""

    def __init__(self) -> None:
        self._last_keys: dict[str, tuple[str, str | None]] = {}

    def on_state_change(
        self,
        context: MarketContext,
        *,
        trades: tuple[PaperTrade, ...] = (),
        shadow_orders: tuple[object, ...] = (),
        account: object | None = None,
    ) -> str | None:
        snapshot = _snapshot(context)
        result = snapshot.tjr_result if snapshot is not None else context.tjr_result
        if result is None:
            return None
        key = (result.status.value, result.sequence_id)
        if self._last_keys.get(context.symbol) == key:
            return None
        self._last_keys[context.symbol] = key
        return self.render(
            context,
            trades=trades,
            shadow_orders=shadow_orders,
            account=account,
        )

    def render(
        self,
        context: MarketContext,
        *,
        trades: tuple[PaperTrade, ...] = (),
        shadow_orders: tuple[object, ...] = (),
        account: object | None = None,
    ) -> str:
        snapshot = _snapshot(context)
        result = snapshot.tjr_result if snapshot is not None else context.tjr_result
        freshness = _freshness(context)
        symbol = _short_symbol(context.symbol)
        if result is None:
            freshness_name = (
                freshness.status.value if freshness is not None else "INVALID"
            )
            return "\n".join(
                (
                    "ATLAS MENTOR",
                    "",
                    f"Aktueller Status:\n⚪ NO_SETUP – {symbol} ist nicht handelsbereit.",
                    f"Datenqualität:\n{freshness_name}",
                    "Was Atlas gerade sieht:\nKeine vollständig strukturierte Auswertung.",
                    "Warum das wichtig ist:\nOhne validierte Fakten gibt es keine Tradefreigabe.",
                    "Warum kein Trade:\nEine frische, abgeschlossene Marktanalyse fehlt.",
                    "Was als Nächstes passieren muss:\nDer öffentliche Datenscan muss erfolgreich abschließen.",
                    "Invalidation:\nKeine aktive Setup-Sequenz vorhanden.",
                    "Risiko:\nKein validierter Paper-Risikoplan vorhanden.",
                    "Was der Nutzer jetzt tun sollte:\nBeobachten und die Aktualisierung abwarten.",
                    "Nicht tun:\nKeinen Trade aus wiederhergestellten oder fehlenden Daten ableiten.",
                    "Lernpunkt des Setups:\nKeine Daten sind ebenfalls eine klare Handlungsgrenze.",
                    "Kurzes Fazit:\nWarten; keine Freigabe.",
                )
            )

        active = next(
            (item for item in trades if item.symbol == context.symbol and item.is_open),
            None,
        )
        shadow = next(
            (
                item
                for item in reversed(shadow_orders)
                if getattr(item, "symbol", None) == context.symbol
            ),
            None,
        )
        blockers = list(snapshot.blockers if snapshot is not None else ())
        blockers.extend(getattr(context, "execution_blockers", ()))
        if not result.session.is_tradable:
            blockers.append("BLOCKED_BY_SESSION")
        status, icon, meaning = self._mentor_status(
            result,
            freshness,
            active,
            shadow,
            blockers,
        )
        direction = result.direction.value.upper()
        direction_score = snapshot.direction_confidence if snapshot is not None else 0
        setup_score = snapshot.setup_quality if snapshot is not None else 0
        readiness = snapshot.readiness if snapshot is not None else result.readiness
        sequence = result.sequence
        seen_parts = [result.summary_line]
        if sequence is not None:
            seen_parts.append(f"Sequence-ID {sequence.sequence_id}")
            seen_parts.append(
                f"{sequence.sweep.sweep_kind}-Sweep an "
                f"{sequence.liquidity_level.level_type.value}"
            )
            seen_parts.append(
                (
                    f"MSS bestätigt ({sequence.mss.structure_mode})"
                    if sequence.mss is not None
                    else "MSS fehlt"
                )
            )
            if sequence.bos_events:
                seen_parts.append(f"{len(sequence.bos_events)} späterer BOS erkannt")
            seen_parts.append(
                (
                    f"POI {sequence.poi.primary_type.value} vorhanden"
                    if sequence.poi is not None
                    else "POI fehlt"
                )
            )
            seen_parts.append(
                "Entry-Reaktion bestätigt"
                if sequence.reaction is not None
                else "Entry-Reaktion fehlt"
            )
        seeing = " | ".join(seen_parts)
        invalidation = (
            sequence.invalidation_reason
            if sequence is not None and sequence.invalidation_reason
            else "Keine aktive Invalidation gemeldet."
        )
        missing = result.missing_condition or "Keine weitere Setup-Bedingung gemeldet."
        next_action = missing
        if freshness is not None and freshness.status != FreshnessStatus.FRESH:
            next_action = "Eine neue öffentliche Analyse mit abgeschlossenen Kerzen muss FRESH werden."
        elif not result.session.is_tradable:
            next_action = "Eine konfigurierte handelbare Session muss öffnen."
        what_to_do = "Warten, Frische und Pflichtbedingungen beobachten."
        avoid = "Kein Market-Entry, kein FOMO-Trade und keine Regelumgehung."
        if active is not None:
            what_to_do = (
                "Die lokale Paper-Position nur nach dem definierten Plan beobachten."
            )
            avoid = "Stop und Ziel nicht impulsiv verschieben; keine zweite Position eröffnen."
        source = freshness.source if freshness is not None else "UNBEKANNT"
        age = (
            f"{freshness.data_age_ms / 1000:.0f} s"
            if freshness is not None and freshness.data_age_ms is not None
            else "-"
        )
        blocker_text = ", ".join(dict.fromkeys(blockers)) or "keine"
        effective_execution_permission = bool(
            result.execution_permission
            and not blockers
            and freshness is not None
            and freshness.status == FreshnessStatus.FRESH
            and result.session.is_tradable
        )
        risk_text = "Kein vollständig strukturierter Tradeplan."
        if sequence is not None and sequence.trade_plan is not None:
            plan = sequence.trade_plan
            risk_text = (
                f"Entry {plan.planned_entry:.4f}, Execution-Stop "
                f"{plan.execution_stop:.4f}, TP1 {plan.tp1:.4f}, TP2 {plan.tp2:.4f}, "
                f"gewichtetes Netto-RR {plan.weighted_net_rr:.2f}."
            )
        if account is not None:
            risk_text += (
                f" Paper-Tages-PnL {getattr(account, 'daily_pnl', 0.0):+.2f} USDT, "
                f"offenes Risiko {getattr(account, 'open_risk', 0.0):.2f} USDT, "
                f"Rest-Tagesrisiko {getattr(account, 'remaining_daily_risk', 0.0):.2f} USDT."
            )
        return "\n".join(
            (
                "ATLAS MENTOR",
                "",
                f"Aktueller Status:\n{icon} {status} – {meaning}",
                (
                    "Datenqualität:\n"
                    f"{freshness.status.value if freshness is not None else 'UNBEKANNT'} | "
                    f"Quelle: {source} | Alter: {age}"
                ),
                f"Was Atlas sieht:\n{seeing}",
                (
                    "Video-Regelwerk:\n"
                    f"Strategie {result.strategy_id} | Setup-Session "
                    f"{sequence.setup_session.value if sequence and sequence.setup_session else '-'} | "
                    f"Entry-Session {sequence.entry_session.value if sequence and sequence.entry_session else '-'} | "
                    "Volume wird angezeigt, ist aber kein Filter und keine Freigabebedingung."
                ),
                (
                    "Warum das wichtig ist:\n"
                    f"Richtungsevidenz {direction_score}/100, Setup-Qualität "
                    f"{setup_score}/100 und Trade-Bereitschaft {readiness}/100 werden getrennt bewertet. "
                    "Diese Werte sind keine Gewinnwahrscheinlichkeit."
                ),
                f"Warum kein Trade:\n{missing}\nAlle Blocker: {blocker_text}",
                (
                    "Validierung:\n"
                    f"Strategy Match: {'JA' if result.strategy_match else 'NEIN'} | "
                    "Execution Permission: "
                    f"{'JA' if effective_execution_permission else 'NEIN'} | "
                    f"Fehler: {', '.join(result.validation_failures) or 'keine'}"
                ),
                f"Was als Nächstes passieren muss:\n{next_action}",
                f"Invalidation:\n{invalidation}",
                f"Risiko:\n{risk_text}",
                f"Was der Nutzer jetzt tun sollte:\n{what_to_do}",
                f"Nicht tun:\n{avoid}",
                (
                    "Lernpunkt des Setups:\n"
                    "Eine hohe Richtungsevidenz ist keine automatische Tradefreigabe; "
                    "Session, Frische, Entry und Risiko bleiben Pflicht."
                ),
                (
                    "Kurzes Fazit:\n"
                    f"Die aktuelle Evidenz bevorzugt {direction}, sofern die genannten "
                    "Bedingungen gültig bleiben."
                    if result.direction != TradeDirection.NONE
                    else "Kurzes Fazit:\nKeine eindeutige Richtung; diszipliniert warten."
                ),
            )
        )

    @staticmethod
    def _mentor_status(
        result: TjrResult,
        freshness: FreshnessResult | None,
        active: PaperTrade | None,
        shadow: object | None,
        blockers: list[str],
    ) -> tuple[str, str, str]:
        if active is not None:
            return "PAPER_POSITION_OPEN", "🟢", "Eine lokale Paper-Position ist offen."
        if freshness is not None and freshness.status == FreshnessStatus.RESTORED_STALE:
            return (
                "RESTORED_STALE",
                "🟠",
                "Wiederhergestellte Werte sind keine aktuelle Tradefreigabe.",
            )
        if freshness is not None and freshness.status == FreshnessStatus.EXPIRED:
            return "EXPIRED", "🔴", "Die öffentliche Analyse ist abgelaufen."
        if freshness is not None and freshness.status == FreshnessStatus.INVALID:
            return "INVALID", "🔴", "Die öffentliche Analyse ist ungültig."
        if shadow is not None:
            shadow_status = getattr(
                getattr(shadow, "status", None),
                "value",
                "OBSERVING",
            )
            if shadow_status != "REJECTED":
                return (
                    "SHADOW_OBSERVING",
                    "🔵",
                    f"Der hypothetische Plan wird nur beobachtet ({shadow_status}).",
                )
        if not result.session.is_tradable:
            return "SESSION_CLOSED", "⚪", "Die Session blockiert einen neuen Entry."
        if blockers and result.execution_permission:
            blocked_status = JamieDashboard._blocked_status(tuple(blockers))
            return (
                blocked_status,
                "🔴",
                "Die Strategie passt, aber mindestens ein Ausführungsgate blockiert.",
            )
        if any("Risiko" in item or "risk" in item.lower() for item in blockers):
            return "BLOCKED_BY_RISK", "🔴", "Eine Risikoregel blockiert den Plan."
        mapping = {
            TjrStatus.WAITING_SESSION: (
                "WAITING_SESSION",
                "⚪",
                "Atlas wartet auf London oder New York.",
            ),
            TjrStatus.WAITING_SWEEP: (
                "WAITING_SWEEP",
                "⚪",
                "Kein eindeutiger Sweep vorbestehender Liquidität.",
            ),
            TjrStatus.AMBIGUOUS: (
                "AMBIGUOUS",
                "🔴",
                "Dieselbe 5m-Kerze nahm Ober- und Unterseitenliquidität; kein Trade.",
            ),
            TjrStatus.SWEEP_DETECTED: (
                "SWEEP_DETECTED",
                "🟡",
                "Der passende Sweep ist erkannt.",
            ),
            TjrStatus.WAITING_MSS: (
                "WAITING_MSS",
                "🟡",
                "Der erste bestätigte Gegenstrukturbruch fehlt.",
            ),
            TjrStatus.WAITING_POI: (
                "WAITING_POI",
                "🟠",
                "MSS ist bestätigt; ein aktiver POI fehlt.",
            ),
            TjrStatus.POI_AVAILABLE: (
                "POI_AVAILABLE",
                "🟠",
                "Ein regelkonformer POI ist verfügbar.",
            ),
            TjrStatus.WAITING_REACTION: (
                "WAITING_REACTION",
                "🟠",
                "Die abgeschlossene 5m-Reaktionskerze fehlt.",
            ),
            TjrStatus.ENTRY_READY: (
                "ENTRY_READY",
                "🟣",
                "Die Reaktion ist bestätigt; Ausführungschecks laufen.",
            ),
            TjrStatus.NO_SETUP: (
                "OBSERVING" if result.direction != TradeDirection.NONE else "NO_SETUP",
                "⚪",
                "Keine vollständige Sequenz.",
            ),
            TjrStatus.SWEEP_FOUND: (
                "SEQUENCE_FORMING",
                "🟡",
                "Ein Sweep ist erkannt; Bestätigungen fehlen.",
            ),
            TjrStatus.WAITING_FOR_MSS: (
                "SEQUENCE_FORMING",
                "🟡",
                "Der Strukturbruch fehlt.",
            ),
            TjrStatus.MSS_CONFIRMED: (
                "SEQUENCE_FORMING",
                "🟠",
                "MSS bestätigt; POI/Entry fehlen.",
            ),
            TjrStatus.WAITING_FOR_POI: (
                "SEQUENCE_FORMING",
                "🟠",
                "Ein passender POI fehlt.",
            ),
            TjrStatus.WAITING_FOR_RETRACE: (
                "ARMED",
                "🟡",
                "Die Idee steht; der Retrace fehlt.",
            ),
            TjrStatus.WAITING_FOR_REACTION: (
                "ENTRY_READY",
                "🟠",
                "Die Reaktionsbestätigung fehlt.",
            ),
            TjrStatus.TRADE_READY: (
                "TRADE_READY",
                "🟢",
                "Alle strukturierten Pflichtbedingungen sind erfüllt.",
            ),
        }
        if result.status in mapping:
            return mapping[result.status]
        if result.status in {
            TjrStatus.INVALIDATED,
            TjrStatus.EXPIRED,
            TjrStatus.MISSED,
            TjrStatus.SETUP_INVALIDATED,
            TjrStatus.SETUP_EXPIRED,
        }:
            return "INVALIDATED", "🔴", "Die Setup-Sequenz ist nicht mehr gültig."
        return result.status.name, "🔴", result.detail_line

    @staticmethod
    def trade_event(trade: PaperTrade) -> str:
        symbol = _short_symbol(trade.symbol)
        direction = trade.direction.value.upper()
        if trade.status == PaperTradeStatus.TP1_HIT:
            return (
                f"Jo Jamie, {symbol} {direction} hat TP1 erreicht.\n"
                "✅ 50 % geschlossen\n✅ Stop auf Break-even\n"
                "➡ Restposition läuft zu TP2"
            )
        if trade.status == PaperTradeStatus.CLOSED_TP2:
            return (
                f"Jo Jamie, {symbol} {direction} hat TP2 erreicht.\n"
                f"✅ Trade abgeschlossen\nErgebnis: {trade.realized_r:+.2f}R\n"
                "Regelkonform: Ja"
            )
        if trade.status in {
            PaperTradeStatus.STOPPED,
            PaperTradeStatus.BREAK_EVEN_EXIT,
        }:
            return (
                f"Jo Jamie, {symbol} {direction} wurde beendet.\n"
                f"Ergebnis: {trade.realized_r:+.2f}R\nRegelkonform: Ja\n"
                "Atlas sucht diszipliniert weiter."
            )
        return f"Jo Jamie, {symbol} {direction} ist im lokalen Paper-Modus aktiv."


class JamieDashboard:
    MENU = (
        "[1] Übersicht aktualisieren",
        "[2] Vollständige Details öffnen",
        "[3] Offene Trades anzeigen",
        "[4] Märkte auswählen",
        "[5] Trade-Historie",
        "[6] Atlas Mentor",
        "[7] Einstellungen",
        "[8] Sicherheitsstatus",
        "[9] OKX-DEMO Status",
        "[10] Trade-Statistiken",
        "[11] Tages-/Wochen-/Monatsreport",
        "[G] Strategie-Glossar",
        "[K] Kill Switch aktivieren",
        "[0] Atlas sicher beenden",
    )

    def render(self, runtime: AtlasRuntime) -> str:
        updates: list[int] = []
        for context in runtime.contexts.values():
            snapshot = _snapshot(context)
            restored = getattr(context, "persisted_summary", {}).get("last_scan")
            value = (
                snapshot.updated_at
                if snapshot is not None
                else context.last_scan if context.last_scan is not None else restored
            )
            if isinstance(value, (int, float)):
                updates.append(int(value))
        last_update = (
            datetime.fromtimestamp(max(updates) / 1000).strftime("%H:%M:%S")
            if updates
            else "-"
        )
        effective_mode = runtime.config.execution.effective_mode.value
        mode = {
            "OKX_DEMO": "OKX DEMO – KEIN ECHTES GELD",
            "SHADOW": "SHADOW – keine Börsenorders",
            "LIVE_LOCKED": "LIVE_LOCKED",
        }.get(effective_mode, "PAPER TRADING")
        live_control = getattr(runtime, "live_control", None)
        live_status = live_control.status() if live_control is not None else None
        freshness_values = tuple(
            value
            for context in runtime.contexts.values()
            if (value := _freshness(context)) is not None
        )
        fresh_public_data = any(
            item.status == FreshnessStatus.FRESH for item in freshness_values
        )
        synchronized_clocks = tuple(
            bool(
                getattr(
                    getattr(getattr(context, "atlas", None), "loader", None),
                    "server_time_synchronized",
                    False,
                )
            )
            for context in runtime.contexts.values()
        )
        if fresh_public_data:
            public_api = "🟢 VERBUNDEN"
            time_sync = (
                "🟢 SYNCHRONISIERT"
                if synchronized_clocks and all(synchronized_clocks)
                else "⚪ NICHT BESTÄTIGT"
            )
        elif any(
            item.status == FreshnessStatus.REFRESHING for item in freshness_values
        ):
            public_api = "🟡 AKTUALISIERT"
            time_sync = "🟡 WIRD GEPRÜFT"
        elif any(
            getattr(item, "last_error", None) for item in runtime.contexts.values()
        ):
            public_api = "🔴 FEHLER"
            time_sync = "🔴 NICHT BESTÄTIGT"
        else:
            public_api = "⚪ NOCH NICHT FRISCH VALIDIERT"
            time_sync = "⚪ NOCH NICHT BESTÄTIGT"
        local_mode = effective_mode in {"PAPER", "SHADOW"}
        demo_broker = getattr(runtime, "demo_broker", None)
        demo_startup = getattr(demo_broker, "startup_result", None)
        demo_reconciliation = getattr(demo_broker, "last_reconciliation_result", None)
        private_api = (
            "NICHT ERFORDERLICH (lokaler Modus)"
            if local_mode
            else (
                "🟢 VERBUNDEN"
                if demo_startup is not None and demo_startup.is_ready
                else "🔴 NICHT KONFIGURIERT ODER BLOCKIERT"
            )
        )
        account_getter = getattr(runtime.paper_manager, "account_snapshot", None)
        paper_account = account_getter() if callable(account_getter) else None
        live_line = "Live-Trading:     🔴 DEAKTIVIERT"
        markets = " | ".join(_short_symbol(item) for item in runtime.symbols)
        lines = [
            DIVIDER,
            "ATLAS – JAMIES TRADING MENTOR",
            DIVIDER,
            "",
            f"Scanner:          {'🟢 LÄUFT' if runtime.scanner.is_running else '⚪ BEREIT'}",
            f"Strategie:        {runtime.config.strategy.active}",
            f"Modus:            {mode}",
            live_line,
            f"Öffentliche Marktdaten-API: {public_api}",
            (
                f"Demo Trading API:           {private_api}"
                if effective_mode == "OKX_DEMO"
                else f"Private Trading-API:        {private_api}"
            ),
            f"Serverzeit-Synchronisation: {time_sync}",
            (
                f"Kill Switch:     {live_status.kill_switch}"
                if live_status is not None
                else "Kill Switch:     NICHT GEPRÜFT"
            ),
        ]
        if local_mode:
            lines.extend(
                (
                    (
                        f"Paper-Kontostand: {paper_account.available_balance:.2f} USDT"
                        if paper_account is not None
                        else "Paper-Kontostand: -"
                    ),
                    (
                        f"Paper Tages-PnL: {paper_account.daily_pnl:+.2f} USDT | "
                        f"Rest-Tagesrisiko: {paper_account.remaining_daily_risk:.2f} USDT"
                        if paper_account is not None
                        else "Paper Tages-PnL: - | Rest-Tagesrisiko: -"
                    ),
                    (
                        f"Paper offene Risiken: {paper_account.open_risk:.2f} USDT | "
                        f"Offene Positionen: {paper_account.open_positions}"
                        if paper_account is not None
                        else "Paper offene Risiken: - | Offene Positionen: -"
                    ),
                    (
                        f"Paper Gebühren: {paper_account.fees:.2f} | Slippage: "
                        f"{paper_account.slippage:.2f} | Trades heute: {paper_account.trades_today}"
                        if paper_account is not None
                        else "Paper Gebühren: - | Slippage: - | Trades heute: -"
                    ),
                    (
                        "Paper-Limits:     "
                        f"Risiko/Trade ≤ {runtime.config.portfolio.max_risk_per_trade_percent:g}% | "
                        f"Positionen ≤ {runtime.config.portfolio.max_open_positions} | "
                        f"Trades/Tag ≤ {runtime.config.portfolio.max_new_trades_per_day}"
                    ),
                )
            )
        else:
            demo_positions = (
                len(demo_reconciliation.open_positions)
                if demo_reconciliation is not None
                else 0
            )
            demo_orders = (
                len(demo_reconciliation.open_orders)
                if demo_reconciliation is not None
                else 0
            )
            lines.extend(
                (
                    f"Demo-Positionen: {demo_positions} | Demo-Orders: {demo_orders}",
                    (
                        "Demo-Kontostand: "
                        + (
                            f"{demo_startup.available_balance_usdt:.2f} USDT"
                            if demo_startup is not None
                            and demo_startup.available_balance_usdt is not None
                            else "-"
                        )
                    ),
                    "Paper-Ledger:      getrennt und in diesem Modus nicht angezeigt.",
                    (
                        "Letzter Demo-Preflight: "
                        + (
                            self._time(demo_startup.checked_at)
                            if demo_startup is not None
                            else "-"
                        )
                    ),
                )
            )
        lines.extend(
            (
                f"Aktive Märkte:    {markets}",
                f"Letztes Update:   {last_update}",
                "",
                "MÄRKTE",
                "",
            )
        )
        trades = runtime.paper_manager.open_trades()
        shadow_getter = getattr(runtime.paper_manager, "shadow_orders", None)
        shadow_orders = shadow_getter() if callable(shadow_getter) else ()
        for context in runtime.contexts.values():
            lines.extend(self._market_lines(context, trades, shadow_orders))
            lines.append("")
        lines.append(DIVIDER)
        lines.append("")
        lines.extend(self.MENU)
        return "\n".join(lines)

    def render_details(
        self,
        context: MarketContext,
        *,
        trade_events: tuple[dict[str, object], ...] = (),
    ) -> str:
        snapshot = _snapshot(context)
        result = snapshot.tjr_result if snapshot is not None else context.tjr_result
        health = (
            snapshot.data_health.status.name
            if snapshot is not None and snapshot.data_health is not None
            else (
                context.data_health.status.name
                if context.data_health is not None
                else "WAIT"
            )
        )
        if result is None:
            if snapshot is not None:
                return "\n".join(
                    (
                        f"Symbol: {context.symbol}",
                        f"Strategie: {context.strategy_id}",
                        f"Status: {snapshot.setup_status}",
                        f"Richtung: {snapshot.direction.value.upper()}",
                        f"State-Version: {snapshot.state_version}",
                        f"Sequence-ID: {snapshot.sequence_id or '-'}",
                        "Quelle: RESTORED – Live-Prüfung ausstehend",
                        f"Aktualisiert: {self._time(snapshot.updated_at)}",
                        "Letzte geschlossene Kerzen: " + self._candle_times(snapshot),
                        "Readiness-Breakdown: " + self._breakdown(snapshot),
                        f"Persistenzstatus: {snapshot.persistence_status}",
                    )
                )
            return (
                f"Symbol: {context.symbol}\nStrategie: {context.strategy_id}\n"
                f"Data Health: {health}\nNoch keine TJR-Auswertung vorhanden."
            )
        sequence = result.sequence
        freshness = _freshness(context)
        execution_blockers = tuple(getattr(context, "execution_blockers", ()))
        effective_execution_permission = bool(
            result.execution_permission
            and not execution_blockers
            and freshness is not None
            and freshness.status == FreshnessStatus.FRESH
            and result.session.is_tradable
        )
        lines = [
            f"Symbol: {context.symbol}",
            f"Strategie: {result.strategy_id}",
            f"Session: {result.session.session.value}",
            f"New-York-Zeit: {result.session.new_york_time}",
            f"Lokale Zeit: {result.session.local_time}",
            f"Data Health: {health}",
            (
                f"Datenfrische: {freshness.status.value} | Quelle: {freshness.source} | "
                f"Alter: {freshness.data_age_ms / 1000:.0f} s"
                if freshness is not None and freshness.data_age_ms is not None
                else "Datenfrische: UNBEKANNT"
            ),
            f"Status: {result.status.name}",
            f"Offene Bedingung: {result.missing_condition or '-'}",
            f"State-Version: {snapshot.state_version if snapshot is not None else '-'}",
            (
                "Quelle: "
                + (
                    "LIVE"
                    if snapshot is not None and snapshot.is_live
                    else (
                        "RESTORED – Live-Prüfung ausstehend"
                        if snapshot is not None
                        else "-"
                    )
                )
            ),
            (
                "Transition-Grund: "
                + (
                    snapshot.transition.human_readable_reason
                    if snapshot is not None and snapshot.transition is not None
                    else "-"
                )
            ),
            (
                "Letzte geschlossene Kerzen: "
                + (self._candle_times(snapshot) if snapshot is not None else "-")
            ),
            (
                "Readiness-Breakdown: "
                + (self._breakdown(snapshot) if snapshot is not None else "-")
            ),
            (
                f"Persistenzstatus: {snapshot.persistence_status}"
                if snapshot is not None
                else "Persistenzstatus: -"
            ),
        ]
        if sequence is None:
            lines.append("Keine aktive Sequence-ID.")
            return "\n".join(lines)
        lines.extend(
            (
                f"Sequence-ID: {sequence.sequence_id}",
                (
                    "Liquidity: "
                    f"{sequence.liquidity_level.level_type.value} "
                    f"@ {sequence.liquidity_level.price:.4f}"
                ),
                (
                    f"Sweep: {sequence.sweep.sweep_extreme:.4f} "
                    f"@ {sequence.sweep.sweep_timestamp} | "
                    f"Art: {sequence.sweep.sweep_kind} | "
                    f"Primary: {sequence.sweep.primary_sweep_level_id or sequence.sweep.liquidity_level_id}"
                ),
                "Gesweepte Level: "
                + ", ".join(
                    sequence.sweep.swept_level_ids
                    or (sequence.sweep.liquidity_level_id,)
                ),
                (
                    "Sweep-Volume (nur Information): "
                    f"{sequence.sweep.volume if sequence.sweep.volume is not None else '-'}"
                ),
            )
        )
        if sequence.mss is not None:
            metrics = sequence.mss.displacement
            lines.extend(
                (
                    f"MSS: Close-Bruch {sequence.mss.structure_price:.4f}",
                    f"MSS-Modus: {sequence.mss.structure_mode}",
                    (
                        "Displacement: "
                        f"Body/Range {metrics.body_to_range:.2f}, "
                        f"Body/ATR {metrics.body_to_atr:.2f}, "
                        f"Close/ATR {metrics.close_beyond_structure_atr:.2f}"
                    ),
                )
            )
        for bos in sequence.bos_events:
            lines.append(
                f"BOS: Close-Bruch {bos.structure_price:.4f} @ {bos.break_timestamp}"
            )
        if sequence.poi is not None:
            types = ", ".join(item.value for item in sequence.poi.poi_types)
            lines.extend(
                (
                    f"POI-Typen: {types}",
                    f"POI: {sequence.poi.lower:.4f} – {sequence.poi.upper:.4f}",
                    f"POI-Mitte / 50 %: {sequence.poi.midpoint:.4f}",
                    f"POI-Auswahl: {sequence.selected_poi_reason or '-'}",
                )
            )
        if sequence.reaction is not None:
            lines.append(
                f"Reaktionskerze: {sequence.reaction.timestamp}, "
                f"Body/Range {sequence.reaction.body_to_range:.2f}"
            )
        if sequence.trade_plan is not None:
            plan = sequence.trade_plan
            lines.extend(
                (
                    f"Planned Entry: {plan.planned_entry:.4f}",
                    f"Requested Entry: {plan.requested_entry:.4f}",
                    f"Execution Stop: {plan.execution_stop:.4f}",
                    f"Stop-Herkunft: {plan.stop_source}",
                    f"Tick/Puffer: {plan.tick_size or 0:g} / {plan.stop_buffer_ticks} Ticks",
                    f"Setup Invalidation: {plan.setup_invalidation:.4f}",
                    f"TP1: {plan.tp1:.4f}",
                    f"TP2: {plan.tp2:.4f}",
                    f"Brutto-RR: {plan.gross_rr_tp1:.2f} / {plan.gross_rr_tp2:.2f}",
                    f"Netto-RR: {plan.net_rr_tp1:.2f} / {plan.net_rr_tp2:.2f}",
                    f"Gewichtetes Netto-RR: {plan.weighted_net_rr:.2f}",
                    f"Strategy Match: {'JA' if plan.strategy_match else 'NEIN'}",
                    "Execution Permission (gesamt): "
                    f"{'JA' if effective_execution_permission else 'NEIN'}",
                    "Execution-Blocker: " + (", ".join(execution_blockers) or "keine"),
                )
            )
        lines.append(
            "Validierungsfehler: " + (", ".join(result.validation_failures) or "keine")
        )
        lines.append(f"Invalidationsgrund: {sequence.invalidation_reason or '-'}")
        lines.append("Trade-Events:")
        lines.extend(
            f"- {item.get('event_type', '?')} @ {item.get('timestamp', '?')}"
            for item in trade_events
        )
        if not trade_events:
            lines.append("- keine")
        return "\n".join(lines)

    @staticmethod
    def render_live_order(order: object) -> str:
        return "\n".join(
            (
                "🔴 ECHTE ORDER",
                f"Markt: {getattr(order, 'market', '-')}",
                f"Client-Order-ID: {getattr(order, 'client_order_id', '-')}",
                f"Status: {getattr(getattr(order, 'status', None), 'value', '-')}",
                "Warnung: Diese Ausführung betrifft ein echtes Börsenkonto.",
            )
        )

    @staticmethod
    def _market_lines(
        context: MarketContext,
        trades: tuple[PaperTrade, ...],
        shadow_orders: tuple[object, ...] = (),
    ) -> list[str]:
        symbol = _short_symbol(context.symbol)
        active = next(
            (trade for trade in trades if trade.symbol == context.symbol), None
        )
        snapshot = _snapshot(context)
        result = snapshot.tjr_result if snapshot is not None else context.tjr_result
        freshness = _freshness(context)
        freshness_name = (
            freshness.status.value if freshness is not None else "UNBEKANNT"
        )
        age = (
            f"{freshness.data_age_ms / 1000:.0f} s"
            if freshness is not None and freshness.data_age_ms is not None
            else "-"
        )
        last_candle = (
            JamieDashboard._time(freshness.last_candle_timestamp)
            if freshness is not None
            else "-"
        )
        readiness = (
            snapshot.readiness
            if snapshot is not None
            else (result.readiness if result is not None else 0)
        )
        direction_score = snapshot.direction_confidence if snapshot is not None else 0
        setup_quality = snapshot.setup_quality if snapshot is not None else 0
        direction = (
            snapshot.direction.value.upper()
            if snapshot is not None
            else result.direction.value.upper() if result is not None else "NONE"
        )
        status = (
            snapshot.setup_status
            if snapshot is not None
            else result.status.name if result is not None else "NO_DATA"
        )
        session = (
            result.session.session.value.upper()
            if result is not None
            else snapshot.session_status if snapshot is not None else "UNKNOWN"
        )
        source = (
            "RESTORED – letzte bekannte Werte, keine Tradefreigabe"
            if snapshot is not None and snapshot.source == SnapshotSource.RESTORED
            else freshness.source if freshness is not None else "LIVE"
        )
        restored_prefix = (
            "Letzte bekannte "
            if snapshot is not None and snapshot.source == SnapshotSource.RESTORED
            else ""
        )
        sequence_id = (
            snapshot.sequence_id
            if snapshot is not None
            else result.sequence_id if result is not None else None
        )
        blockers = list(snapshot.blockers if snapshot is not None else ())
        execution_blockers = tuple(getattr(context, "execution_blockers", ()))
        blockers.extend(execution_blockers)
        if result is not None and not result.session.is_tradable:
            blockers.append("BLOCKED_BY_SESSION")
        if freshness is not None and freshness.status != FreshnessStatus.FRESH:
            blockers.append(freshness.status.value)
        if getattr(context, "last_error", None):
            blockers.append(f"DATENFEHLER: {context.last_error}")
        position = "keine"
        if active is not None:
            position = (
                f"{active.direction.value.upper()} {active.status.name} | "
                f"realisiert {active.realized_r:+.2f}R"
            )
        shadow = next(
            (
                item
                for item in reversed(shadow_orders)
                if getattr(item, "symbol", None) == context.symbol
            ),
            None,
        )
        shadow_status = (
            getattr(getattr(shadow, "status", None), "value", "-")
            if shadow is not None
            else "-"
        )
        icon = (
            JamieDashboard._status_icon(result.status)
            if result is not None and freshness_name == FreshnessStatus.FRESH.value
            else "🟠" if freshness_name in {"RESTORED_STALE", "REFRESHING"} else "🔴"
        )
        if (
            result is not None
            and result.status == TjrStatus.TRADE_READY
            and execution_blockers
        ):
            status = JamieDashboard._blocked_status(execution_blockers)
            icon = "🔴"
        return [
            f"{symbol}  {icon} {status.replace('_', ' ')}",
            f"     Session: {session}",
            f"     Frische: {freshness_name} | Alter: {age} | letzte Kerze: {last_candle}",
            f"     {restored_prefix}Richtung: {direction}",
            f"     {restored_prefix}Direction Evidence: {direction_score}/100 (keine Gewinnwahrscheinlichkeit)",
            f"     {restored_prefix}Setup Quality: {setup_quality}/100 | Trade Readiness: {readiness}/100",
            f"     Quelle: {source}",
            f"     Sequenz: {sequence_id or '-'}",
            f"     Blocker: {', '.join(dict.fromkeys(blockers)) or 'keine'}",
            f"     Paper-Position: {position}",
            f"     Shadow-Beobachtung: {shadow_status}",
        ]

    @staticmethod
    def _status_icon(status: TjrStatus) -> str:
        if status == TjrStatus.TRADE_READY:
            return "🟢"
        if status in {
            TjrStatus.WAITING_POI,
            TjrStatus.POI_AVAILABLE,
            TjrStatus.WAITING_REACTION,
            TjrStatus.ENTRY_READY,
            TjrStatus.WAITING_FOR_POI,
            TjrStatus.WAITING_FOR_RETRACE,
            TjrStatus.WAITING_FOR_REACTION,
            TjrStatus.MSS_CONFIRMED,
        }:
            return "🟠"
        if status in {
            TjrStatus.WAITING_MSS,
            TjrStatus.SWEEP_DETECTED,
            TjrStatus.WAITING_FOR_MSS,
            TjrStatus.SWEEP_FOUND,
        }:
            return "🟡"
        if status in {
            TjrStatus.NO_SETUP,
            TjrStatus.WAITING_SESSION,
            TjrStatus.WAITING_SWEEP,
            TjrStatus.SESSION_CLOSED,
        }:
            return "⚪"
        return "🔴"

    @staticmethod
    def _blocked_status(blockers: tuple[str, ...]) -> str:
        normalized = " ".join(blockers).upper()
        if any(
            token in normalized
            for token in ("POSITION", "SYMBOL", "RESERVATION", "PENDING")
        ):
            return "BLOCKED_BY_POSITION"
        if "DAILY" in normalized or "TAGES" in normalized:
            return "BLOCKED_BY_DAILY_LIMIT"
        if "SESSION" in normalized:
            return "BLOCKED_BY_SESSION"
        if "RECONCILIATION" in normalized or "REMOTE" in normalized:
            return "RECONCILIATION_REQUIRED"
        if "RISK" in normalized or "RISIKO" in normalized or "LIMIT" in normalized:
            return "BLOCKED_BY_RISK"
        return "EXECUTION_BLOCKED"

    @staticmethod
    def _time(timestamp: int | None) -> str:
        if timestamp is None:
            return "-"
        return datetime.fromtimestamp(timestamp / 1000).strftime("%H:%M:%S")

    @staticmethod
    def _candle_times(snapshot: MarketSnapshot) -> str:
        return (
            ", ".join(
                f"{timeframe}={JamieDashboard._time(timestamp)}"
                for timeframe, timestamp in snapshot.last_closed_candle_times
            )
            or "-"
        )

    @staticmethod
    def _breakdown(snapshot: MarketSnapshot) -> str:
        return ", ".join(
            f"{name}={'✓' if value else '×'}"
            for name, value in snapshot.readiness_breakdown.as_dict().items()
        )


class JamieTerminalUI:
    """Windows-compatible non-blocking input bridge for the async scanner."""

    def __init__(
        self,
        runtime: AtlasRuntime,
        *,
        input_function: Callable[[str], str] = input,
    ) -> None:
        self.runtime = runtime
        self.input_function = input_function
        self.dashboard = JamieDashboard()
        self.mentor = JamieMentorEngine()

    async def run(self, *, max_cycles: int | None = None) -> None:
        scanner_task = asyncio.create_task(
            self.runtime.run(max_cycles=max_cycles, show_updates=False)
        )
        try:
            while not scanner_task.done():
                event_text = self._event_text()
                if event_text:
                    self._write(event_text)
                self._write(self.dashboard.render(self.runtime))
                try:
                    choice = await asyncio.to_thread(self.input_function, "\nAuswahl: ")
                except (EOFError, KeyboardInterrupt):
                    self.runtime.stop()
                    break
                if choice.strip() == "0":
                    self.runtime.stop()
                    break
                await self._handle(choice.strip())
        finally:
            if not scanner_task.done():
                self.runtime.stop()
            await scanner_task
            event_text = self._event_text()
            if event_text:
                self._write(event_text)

    async def _handle(self, choice: str) -> None:
        if choice == "1":
            return
        if choice in {"2", "6"}:
            symbol = await asyncio.to_thread(self.input_function, "Markt (z. B. BTC): ")
            context = self._resolve_context(symbol)
            if choice == "2":
                self._write("\n" + self.dashboard.render_details(context))
            else:
                shadow_getter = getattr(
                    self.runtime.paper_manager,
                    "shadow_orders",
                    None,
                )
                shadow_orders = shadow_getter() if callable(shadow_getter) else ()
                account_getter = getattr(
                    self.runtime.paper_manager,
                    "account_snapshot",
                    None,
                )
                account = account_getter() if callable(account_getter) else None
                self._write(
                    "\n"
                    + self.mentor.render(
                        context,
                        trades=self.runtime.positions(),
                        shadow_orders=shadow_orders,
                        account=account,
                    )
                )
            await asyncio.to_thread(
                self.input_function, "\n[Enter] Zurück zur Übersicht"
            )
            return
        if choice == "3":
            self._write("\n" + self._trades(self.runtime.positions()))
        elif choice == "4":
            self._write(
                "\nMarktauswahl wird beim nächsten Scannerstart mit --markets geändert."
            )
        elif choice == "5":
            self._write("\n" + self._trades(self.runtime.history()))
        elif choice == "7":
            self._write(
                "\nStrategie: "
                f"{self.runtime.config.strategy.active} | "
                f"Modus: {self.runtime.config.execution.mode.value} | "
                "Live: nach jedem Start gesperrt"
            )
        elif choice == "8":
            self._write("\n" + self._live_status())
        elif choice == "9":
            self._write("\n" + self._demo_status())
        elif choice == "10":
            self._write("\n" + self._statistics_report())
        elif choice == "11":
            self._write("\n" + self._period_reports())
        elif choice.upper() == "G":
            self._write("\n" + self._strategy_glossary())
        elif choice.upper() == "K":
            confirmation = await asyncio.to_thread(
                self.input_function,
                "Zum sofortigen Sperren KILL eingeben: ",
            )
            if confirmation.strip() == "KILL":
                self.runtime.live_control.activate_kill_switch(
                    "Manuell über Jamie UI aktiviert"
                )
                self._write("\nKill Switch ist aktiv. Neue Live-Orders sind gesperrt.")

    def _live_status(self) -> str:
        status = self.runtime.live_control.status()
        return "\n".join(
            (
                "LIVE-SICHERHEITSSTATUS",
                f"Status: {status.status.value}",
                f"Konfiguriert: {status.configured_mode.value}",
                f"Nach Neustart wirksam: {status.effective_mode.value}",
                f"Kill Switch: {status.kill_switch}",
                "Produktionsausführung: NICHT UNTERSTÜTZT",
                f"Live-Status: {status.display_status}",
                f"API-Verbindung: {status.api_connection}",
                (
                    f"Kontostand: {status.account_balance:.2f} USDT"
                    if status.account_balance is not None
                    else "Kontostand: -"
                ),
                "Tages-PnL: - (keine aktive Live-Buchhaltung)",
                "Verbleibendes Tagesrisiko: - (keine aktive Live-Buchhaltung)",
                f"Offene echte Positionen: {status.open_real_positions}",
                f"Offene echte Orders: {status.open_real_orders}",
                (
                    "Letzte Reconciliation: "
                    + (
                        self.dashboard._time(status.last_reconciliation_at)
                        if status.last_reconciliation_at is not None
                        else "-"
                    )
                ),
                "Aktive Limits: " + " | ".join(status.active_limits),
                status.detail,
            )
        )

    def _demo_status(self) -> str:
        config = self.runtime.config.execution
        enabled = config.mode.value == "OKX_DEMO" and config.okx_demo.enabled
        broker = getattr(self.runtime, "demo_broker", None)
        startup = getattr(broker, "startup_result", None)
        reconciliation = getattr(broker, "last_reconciliation_result", None)
        return "\n".join(
            (
                "OKX-DEMO STATUS",
                f"Aktiviert: {'JA' if enabled else 'NEIN'}",
                "Kontoart: ausschließlich simuliertes OKX-Demo-Konto",
                (
                    f"Preflight: {startup.status} – {startup.reason}"
                    if startup is not None
                    else "Preflight: NICHT AUSGEFÜHRT"
                ),
                (
                    "Reconciliation: "
                    + (
                        "KONSISTENT"
                        if reconciliation is not None and reconciliation.is_consistent
                        else "NICHT BESTÄTIGT"
                    )
                ),
                "Pflichtheader: x-simulated-trading=1",
                "Produktionsorders: technisch deaktiviert",
                "Hinweis: Demo-Positionen verwenden keinen Paper-Kontostand.",
            )
        )

    def _statistics_report(self) -> str:
        recaps = self.runtime.repository.load_trade_recaps()
        return self._format_statistics(
            "TRADE-STATISTIK – NUR ABGESCHLOSSENE TRADES",
            StatisticsEngine().calculate(recaps),
        )

    def _period_reports(self) -> str:
        now = datetime.now().astimezone()
        start_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        start_week = start_day - timedelta(days=start_day.weekday())
        start_month = start_day.replace(day=1)
        recaps = self.runtime.repository.load_trade_recaps()
        periods = (
            ("HEUTE", self._recaps_since(recaps, start_day)),
            ("DIESE WOCHE", self._recaps_since(recaps, start_week)),
            ("DIESER MONAT", self._recaps_since(recaps, start_month)),
        )
        engine = StatisticsEngine()
        return "\n\n".join(
            self._format_statistics(title, engine.calculate(rows))
            for title, rows in periods
        )

    @staticmethod
    def _recaps_since(
        recaps: tuple[dict[str, Any], ...],
        start: datetime,
    ) -> tuple[dict[str, Any], ...]:
        start_ms = int(start.timestamp() * 1000)
        return tuple(
            recap
            for recap in recaps
            if isinstance(recap.get("closed_at"), (int, float))
            and int(recap["closed_at"]) >= start_ms
        )

    @staticmethod
    def _format_statistics(title: str, result: StatisticsResult) -> str:
        profit_factor = (
            "∞"
            if result.profit_factor == float("inf")
            else f"{result.profit_factor:.2f}"
        )
        return "\n".join(
            (
                title,
                f"Stichprobe: {result.closed_trades} abgeschlossene Trades",
                (
                    f"Wins/Losses/Break-even: {result.wins}/"
                    f"{result.losses}/{result.break_evens}"
                ),
                f"Winrate inklusive Break-even: {result.win_rate_percent:.1f} %",
                f"Gesamt-R netto: {result.total_r:+.2f}R",
                f"Expectancy: {result.expectancy_r:+.2f}R",
                f"Profit Factor: {profit_factor}",
                f"Max Drawdown: {result.max_drawdown_r:.2f}R",
                (
                    "Hinweis: Historische Stichprobe; keine Gewinnprognose."
                    if result.closed_trades
                    else "Noch keine abgeschlossenen Trades in diesem Zeitraum."
                ),
            )
        )

    @staticmethod
    def _strategy_glossary() -> str:
        return "\n".join(
            (
                "STRATEGIE-GLOSSAR – TJR_VIDEO_EXACT_V1",
                "Liquidity Sweep: Durchstich eines vorher vorhandenen relevanten Hochs oder Tiefs.",
                "Market Structure Shift (MSS): erster Gegenrichtungs-Strukturbruch nach dem Sweep.",
                "Break of Structure (BOS): späterer Fortsetzungsbruch nach bestätigtem MSS.",
                "Point of Interest (POI): gültige FVG-, Orderblock- oder Fibonacci-50-Zone.",
                "Reaktionskerze: geschlossene 5m-Kerze, die im POI richtungstreu reagiert.",
                "Strategy Match: Videoregeln erfüllt; keine Gewinnwahrscheinlichkeit.",
                "Execution Permission: zusätzliche Sicherheits- und Risikofreigabe.",
                "Break-even: Stop erst nach vollständig bestätigtem TP1-Fill auf Entry.",
                "Volumen: reine Information und niemals Trade-Gate dieser Strategie.",
            )
        )

    def _event_text(self) -> str:
        drain = getattr(self.runtime, "drain_events", None)
        if not callable(drain):
            return ""
        events = drain()
        return "\n\n".join(
            self.runtime._render_event(event) for event in events  # noqa: SLF001
        )

    def _write(self, message: str) -> None:
        writer = getattr(self.runtime, "console_writer", None)
        if writer is not None:
            writer.write(message)
        else:
            print(message)

    def _resolve_context(self, value: str) -> MarketContext:
        normalized = value.strip().upper()
        matches = [
            context
            for symbol, context in self.runtime.contexts.items()
            if symbol.upper() == normalized or _short_symbol(symbol) == normalized
        ]
        if len(matches) != 1:
            raise ValueError(f"Markt nicht eindeutig gefunden: {value}")
        return matches[0]

    @staticmethod
    def _trades(trades: tuple[PaperTrade, ...]) -> str:
        if not trades:
            return "Keine Trades vorhanden."
        return "\n".join(
            f"{item.trade_id[:10]} {item.symbol} {item.direction.value.upper()} "
            f"{item.status.name} {item.realized_r:+.2f}R"
            for item in trades
        )
