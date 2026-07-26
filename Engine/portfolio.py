from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from engine.configuration import (
    CorrelationGroupsConfig,
    PortfolioConfig,
)
from engine.paper_trading import PaperTrade
from engine.persistence import AtlasRepository
from engine.runtime_models import TradeSignal
from engine.timezones import resolve_timezone


@dataclass(frozen=True, slots=True)
class DailyRiskState:
    day: str
    new_trades: int = 0
    realized_percent: float = 0.0
    realized_r: float = 0.0
    consecutive_losses: int = 0
    realized_amount: float = 0.0
    trades_by_market: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class PortfolioDecision:
    allowed: bool
    reasons: tuple[str, ...]
    open_risk_percent: float
    free_slots: int


@dataclass(frozen=True, slots=True)
class RankedSignal:
    signal: TradeSignal
    score: float


class PortfolioRiskManager:
    """Begrenzt Paper-Risiko marktübergreifend und rangiert Signale."""

    def __init__(
        self,
        *,
        config: PortfolioConfig,
        correlation_groups: CorrelationGroupsConfig,
        repository: AtlasRepository | None = None,
        account_balance: float = 1_000.0,
        trading_timezone: str = "UTC",
    ) -> None:
        self.config = config
        self.correlation_groups = correlation_groups.groups
        self.repository = repository
        self.account_balance = account_balance
        self.trading_timezone = resolve_timezone(trading_timezone)
        self.daily_state = self._restore_daily_state()

    def evaluate(
        self,
        signal: TradeSignal,
        open_trades: tuple[PaperTrade, ...],
    ) -> PortfolioDecision:
        self._ensure_current_day()
        reasons: list[str] = []
        risk_percent = min(
            self.config.max_risk_per_trade_percent,
            self.config.max_total_risk_percent,
        )
        open_risk = sum(trade.risk_percent for trade in open_trades if trade.is_open)
        active = tuple(trade for trade in open_trades if trade.is_open)
        if len(active) >= self.config.max_open_positions:
            reasons.append("Maximale Anzahl offener Positionen erreicht.")
        if (
            sum(trade.symbol == signal.symbol for trade in active)
            >= self.config.max_positions_per_symbol
        ):
            reasons.append("Positionslimit für diesen Markt erreicht.")
        if (
            sum(trade.direction == signal.direction for trade in active)
            >= self.config.max_same_direction_positions
        ):
            reasons.append("Limit gleichgerichteter Positionen erreicht.")
        if open_risk + risk_percent > self.config.max_total_risk_percent + 1e-9:
            reasons.append("Maximales offenes Gesamtrisiko würde überschritten.")

        group = self._group_for(signal.symbol)
        if group is not None:
            members = set(self.correlation_groups[group])
            correlated = tuple(
                trade
                for trade in active
                if trade.symbol in members and trade.direction == signal.direction
            )
            if len(correlated) >= self.config.max_correlated_positions:
                reasons.append(f"Korrelationslimit der Gruppe '{group}' ist erreicht.")
            correlated_risk = sum(trade.risk_percent for trade in correlated)
            if (
                correlated_risk + risk_percent
                > self.config.max_correlated_risk_percent + 1e-9
            ):
                reasons.append(
                    f"Korrelationsrisiko der Gruppe '{group}' würde überschritten."
                )

        if self.daily_state.realized_percent <= -self.config.daily_loss_limit_percent:
            reasons.append("Tägliches Verlustlimit ist erreicht.")
        daily_amount_limit = min(
            self.account_balance * self.config.daily_loss_limit_percent / 100,
            self.config.daily_loss_limit_amount,
        )
        if self.daily_state.realized_amount <= -daily_amount_limit:
            reasons.append("Absolutes tägliches Verlustlimit ist erreicht.")
        if self.daily_state.new_trades >= self.config.max_new_trades_per_day:
            reasons.append("Maximale Anzahl neuer Trades für heute ist erreicht.")
        market_count = dict(self.daily_state.trades_by_market).get(signal.symbol, 0)
        if market_count >= self.config.max_trades_per_market_per_day:
            reasons.append("Für diesen Markt wurde heute bereits ein Trade eröffnet.")
        if (
            self.daily_state.consecutive_losses
            >= self.config.pause_after_consecutive_losses
        ):
            reasons.append("Pause nach aufeinanderfolgenden Verlusten ist aktiv.")
        return PortfolioDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            open_risk_percent=open_risk,
            free_slots=max(0, self.config.max_open_positions - len(active)),
        )

    def rank(self, signal: TradeSignal) -> float:
        rr_points = min(max(signal.net_rr, 0.0), 5.0) / 5.0 * 10.0
        freshness_points = max(0.0, 10.0 - signal.signal_age_bars * 2.0)
        return round(
            signal.trade_readiness * 0.35
            + signal.setup_quality * 0.30
            + signal.direction_evidence * 0.15
            + rr_points
            + freshness_points,
            2,
        )

    def rank_signals(
        self, signals: tuple[TradeSignal, ...]
    ) -> tuple[RankedSignal, ...]:
        return tuple(
            sorted(
                (RankedSignal(signal, self.rank(signal)) for signal in signals),
                key=lambda item: (-item.score, item.signal.created_at),
            )
        )

    def record_open(self, symbol: str = "") -> None:
        self._ensure_current_day()
        market_counts = dict(self.daily_state.trades_by_market)
        if symbol:
            market_counts[symbol] = market_counts.get(symbol, 0) + 1
        self.daily_state = DailyRiskState(
            day=self.daily_state.day,
            new_trades=self.daily_state.new_trades + 1,
            realized_percent=self.daily_state.realized_percent,
            realized_r=self.daily_state.realized_r,
            consecutive_losses=self.daily_state.consecutive_losses,
            realized_amount=self.daily_state.realized_amount,
            trades_by_market=tuple(sorted(market_counts.items())),
        )
        self._persist_daily_state()

    def record_close(self, trade: PaperTrade) -> None:
        self._ensure_current_day()
        realized_r = trade.realized_r
        realized_percent = realized_r * trade.risk_percent
        if realized_r < 0:
            consecutive_losses = self.daily_state.consecutive_losses + 1
        elif realized_r > 0:
            consecutive_losses = 0
        else:
            consecutive_losses = self.daily_state.consecutive_losses
        self.daily_state = DailyRiskState(
            day=self.daily_state.day,
            new_trades=self.daily_state.new_trades,
            realized_percent=self.daily_state.realized_percent + realized_percent,
            realized_r=self.daily_state.realized_r + realized_r,
            consecutive_losses=consecutive_losses,
            realized_amount=self.daily_state.realized_amount + trade.realized_pnl,
            trades_by_market=self.daily_state.trades_by_market,
        )
        self._persist_daily_state()

    def snapshot(self, open_trades: tuple[PaperTrade, ...]) -> dict[str, float | int]:
        active = tuple(trade for trade in open_trades if trade.is_open)
        payload: dict[str, float | int] = {
            "open_positions": len(active),
            "open_risk_percent": sum(trade.risk_percent for trade in active),
            "free_slots": max(0, self.config.max_open_positions - len(active)),
            "daily_realized_percent": self.daily_state.realized_percent,
            "daily_realized_r": self.daily_state.realized_r,
            "daily_realized_amount": self.daily_state.realized_amount,
            "trades_today": self.daily_state.new_trades,
        }
        if self.repository is not None:
            self.repository.save_portfolio_snapshot(payload)
        return payload

    def _group_for(self, symbol: str) -> str | None:
        return next(
            (
                name
                for name, symbols in self.correlation_groups.items()
                if symbol in symbols
            ),
            None,
        )

    def _restore_daily_state(self) -> DailyRiskState:
        day = self._current_day()
        if self.repository is None:
            return DailyRiskState(day=day)
        payload = self.repository.load_daily_risk_state(day)
        if payload is None:
            return DailyRiskState(day=day)
        return DailyRiskState(
            day=day,
            new_trades=int(payload.get("new_trades", 0)),
            realized_percent=float(payload.get("realized_percent", 0.0)),
            realized_r=float(payload.get("realized_r", 0.0)),
            consecutive_losses=int(payload.get("consecutive_losses", 0)),
            realized_amount=float(payload.get("realized_amount", 0.0)),
            trades_by_market=tuple(
                sorted(
                    (str(key), int(value))
                    for key, value in dict(payload.get("trades_by_market", {})).items()
                )
            ),
        )

    def _persist_daily_state(self) -> None:
        if self.repository is not None:
            self.repository.save_daily_risk_state(
                self.daily_state.day,
                asdict(self.daily_state),
            )

    def _current_day(self) -> str:
        return (
            datetime.now(timezone.utc)
            .astimezone(self.trading_timezone)
            .date()
            .isoformat()
        )

    def _ensure_current_day(self) -> None:
        day = self._current_day()
        if self.daily_state.day != day:
            self.daily_state = DailyRiskState(day=day)
            self._persist_daily_state()
