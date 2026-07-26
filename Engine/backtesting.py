from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable

from engine.costs import TradingCostConfig, TradingCostEngine
from engine.decision import TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.market.candle import Candle
from engine.market.market_data import MarketData
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SetupSequenceEngine
from engine.take_profit import TakeProfitResult, TakeProfitStatus
from engine.tjr_video_strategy import TjrVideoExactEngine
from engine.trade_plan_validation import ValidationResult


class BacktestTradeStatus(str, Enum):
    COMPLETED = "completed"
    OPEN = "open"
    NOT_TRIGGERED = "not_triggered"
    SKIPPED = "skipped"
    INVALID = "invalid"


class BacktestOutcome(str, Enum):
    WIN = "win"
    LOSS = "loss"
    OPEN = "open"
    NONE = "none"


class BacktestExitReason(str, Enum):
    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    END_OF_DATA = "end_of_data"
    ENTRY_NOT_REACHED = "entry_not_reached"
    SETUP_NOT_READY = "setup_not_ready"
    INVALID_PLAN = "invalid_plan"


@dataclass(frozen=True)
class BacktestTradeResult:
    status: BacktestTradeStatus
    outcome: BacktestOutcome
    exit_reason: BacktestExitReason
    direction: TradeDirection
    signal_timestamp: int
    entry_timestamp: int | None
    exit_timestamp: int | None
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    exit_price: float | None
    risk_points: float | None
    reward_points: float | None
    planned_rr: float | None
    pnl_points: float | None
    r_multiple: float | None
    bars_waited: int
    bars_held: int
    reason: str
    estimated_cost_points: float = 0.0
    net_pnl_points: float | None = None
    net_r_multiple: float | None = None


@dataclass(frozen=True)
class BacktestSummary:
    total_signals: int
    executed_trades: int
    wins: int
    losses: int
    open_trades: int
    not_triggered: int
    skipped_or_invalid: int
    win_rate: float
    total_r: float
    average_r: float
    profit_factor: float = 0.0
    expectancy_r: float = 0.0
    max_drawdown_r: float = 0.0
    maximum_loss_streak: int = 0
    maximum_win_streak: int = 0


@dataclass(frozen=True, slots=True)
class VideoBacktestTrade:
    sequence_id: str
    symbol: str
    direction: TradeDirection
    signal_timestamp: int
    entry_timestamp: int
    exit_timestamp: int | None
    entry: float
    stop: float
    original_stop: float
    tp1: float
    tp2: float
    tp1_filled: bool
    status: str
    gross_r: float
    net_r: float
    reason: str


class TjrVideoEventBacktester:
    """Candle-by-candle adapter around the production video strategy engine."""

    def __init__(
        self,
        strategy: TjrVideoExactEngine,
        *,
        slippage_rate: float = 0.0,
        fee_rate_per_side: float = 0.0,
    ) -> None:
        if slippage_rate < 0 or fee_rate_per_side < 0:
            raise ValueError("Backtest-Kosten dürfen nicht negativ sein.")
        self.strategy = strategy
        self.slippage_rate = slippage_rate
        self.fee_rate_per_side = fee_rate_per_side

    def run(self, *, symbol: str, market: MarketData) -> tuple[VideoBacktestTrade, ...]:
        candles = sorted(
            (candle for candle in market.get("5m") if candle.is_closed),
            key=lambda item: item.timestamp,
        )
        completed: list[VideoBacktestTrade] = []
        active: VideoBacktestTrade | None = None
        pending: tuple[int, object] | None = None
        consumed_sequences: set[str] = set()
        for index, candle in enumerate(candles):
            if active is not None:
                active = self._advance(active, candle)
                if active.status != "ACTIVE":
                    completed.append(active)
                    active = None
            if pending is not None and pending[0] == index and active is None:
                result = pending[1]
                plan = getattr(result, "trade_plan", None)
                sequence_id = getattr(result, "sequence_id", None)
                direction = getattr(result, "direction", TradeDirection.NONE)
                if plan is not None and sequence_id is not None:
                    factor = (
                        1 + self.slippage_rate
                        if direction == TradeDirection.LONG
                        else 1 - self.slippage_rate
                    )
                    entry = float(candle.open) * factor
                    geometry = (
                        plan.execution_stop < entry < plan.tp1 < plan.tp2
                        if direction == TradeDirection.LONG
                        else plan.execution_stop > entry > plan.tp1 > plan.tp2
                    )
                    if geometry:
                        active = VideoBacktestTrade(
                            sequence_id=sequence_id,
                            symbol=symbol,
                            direction=direction,
                            signal_timestamp=int(plan.confirmation_candle_time),
                            entry_timestamp=int(candle.timestamp),
                            exit_timestamp=None,
                            entry=entry,
                            stop=float(plan.execution_stop),
                            original_stop=float(plan.execution_stop),
                            tp1=float(plan.tp1),
                            tp2=float(plan.tp2),
                            tp1_filled=False,
                            status="ACTIVE",
                            gross_r=0.0,
                            net_r=0.0,
                            reason="Entry am frühestmöglichen nächsten 5m-Open.",
                        )
                        active = self._advance(active, candle)
                        if active.status != "ACTIVE":
                            completed.append(active)
                            active = None
                pending = None
            if active is not None or pending is not None or index + 1 >= len(candles):
                continue
            historical = MarketData(
                {
                    timeframe: [
                        item
                        for item in market.get(timeframe)
                        if item.is_closed and item.timestamp <= candle.timestamp
                    ]
                    for timeframe in ("5m", "1H", "4H")
                }
            )
            result = self.strategy.evaluate(
                symbol=symbol,
                market=historical,
                as_of=int(candle.timestamp),
                data_healthy=True,
            )
            if (
                result.is_trade_ready
                and result.sequence_id is not None
                and result.sequence_id not in consumed_sequences
            ):
                consumed_sequences.add(result.sequence_id)
                pending = (index + 1, result)
        if active is not None:
            completed.append(active)
        return tuple(completed)

    def _advance(
        self,
        trade: VideoBacktestTrade,
        candle: Candle,
    ) -> VideoBacktestTrade:
        if candle.timestamp < trade.entry_timestamp:
            return trade
        long = trade.direction == TradeDirection.LONG
        stop_hit = candle.low <= trade.stop if long else candle.high >= trade.stop
        tp1_hit = candle.high >= trade.tp1 if long else candle.low <= trade.tp1
        tp2_hit = candle.high >= trade.tp2 if long else candle.low <= trade.tp2
        risk = abs(trade.entry - trade.original_stop)
        if not trade.tp1_filled:
            if stop_hit:
                return self._close(
                    trade,
                    candle.timestamp,
                    -1.0,
                    "STOPPED",
                    "Stop vor TP1; bei Intrabar-Konflikt konservativ.",
                )
            if not tp1_hit:
                return trade
            return replace(trade, tp1_filled=True, stop=trade.entry)
        # On and after TP1, an ambiguous BE/TP2 candle resolves to BE first.
        break_even_hit = (
            candle.low <= trade.entry if long else candle.high >= trade.entry
        )
        tp1_r = abs(trade.tp1 - trade.entry) / risk if risk else 0.0
        if break_even_hit:
            return self._close(
                trade,
                candle.timestamp,
                tp1_r * 0.5,
                "PARTIAL_WIN_BE",
                "TP1 50 %, Rest am Break-even.",
            )
        if tp2_hit:
            tp2_r = abs(trade.tp2 - trade.entry) / risk if risk else 0.0
            return self._close(
                trade,
                candle.timestamp,
                (tp1_r + tp2_r) / 2,
                "FULL_WIN",
                "TP1 und TP2 jeweils 50 %.",
            )
        return trade

    def _close(
        self,
        trade: VideoBacktestTrade,
        timestamp: int,
        gross_r: float,
        status: str,
        reason: str,
    ) -> VideoBacktestTrade:
        risk = abs(trade.entry - trade.original_stop)
        cost_points = trade.entry * (2 * self.fee_rate_per_side + self.slippage_rate)
        net_r = gross_r - (cost_points / risk if risk else 0.0)
        return replace(
            trade,
            exit_timestamp=int(timestamp),
            status=status,
            gross_r=gross_r,
            net_r=net_r,
            reason=reason,
        )


class BacktestEngine:
    """
    Simuliert freigegebene Atlas-Pläne auf späteren geschlossenen Kerzen.

    Gebühren, Spread und Slippage sind konfigurierbar. Ohne Tickdaten
    bleibt die konservative Stop-Annahme bestehen.
    Bei unklarer Intrabar-Reihenfolge gilt die konservative Stop-Annahme.
    """

    def __init__(
        self,
        *,
        max_entry_wait_bars: int | None = None,
        max_holding_bars: int | None = None,
        cost_engine: TradingCostEngine | None = None,
    ) -> None:
        if max_entry_wait_bars is not None and max_entry_wait_bars < 1:
            raise ValueError("max_entry_wait_bars muss mindestens 1 sein.")
        if max_holding_bars is not None and max_holding_bars < 1:
            raise ValueError("max_holding_bars muss mindestens 1 sein.")
        self.max_entry_wait_bars = max_entry_wait_bars
        self.max_holding_bars = max_holding_bars
        self.cost_engine = cost_engine or TradingCostEngine(
            TradingCostConfig(
                fee_rate_per_side=0.0,
                spread_rate=0.0,
                slippage_rate_per_side=0.0,
            )
        )

    def simulate_trade(
        self,
        *,
        entry_result: EntryResult | None,
        risk_plan: RiskPlan | None,
        take_profit_result: TakeProfitResult | None,
        candles: Iterable[Candle],
        signal_timestamp: int,
        validation_result: ValidationResult | None = None,
    ) -> BacktestTradeResult:
        normalized_signal = SetupSequenceEngine.normalize_timestamp(signal_timestamp)
        direction = (
            entry_result.direction if entry_result is not None else TradeDirection.NONE
        )

        if validation_result is not None and not validation_result.is_valid:
            return self._empty_trade(
                status=BacktestTradeStatus.SKIPPED,
                exit_reason=BacktestExitReason.SETUP_NOT_READY,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Tradeplan-Validierung hat das Backtest-Signal gesperrt.",
            )

        if (
            entry_result is None
            or entry_result.status != EntryStatus.READY
            or not entry_result.entry_ready
            or take_profit_result is None
            or take_profit_result.status != TakeProfitStatus.VALID
            or not take_profit_result.target_ready
        ):
            return self._empty_trade(
                status=BacktestTradeStatus.SKIPPED,
                exit_reason=BacktestExitReason.SETUP_NOT_READY,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Setup, Entry oder dynamisches TP war nicht freigegeben.",
            )

        if risk_plan is None or risk_plan.status != RiskStatus.READY:
            return self._empty_trade(
                status=BacktestTradeStatus.INVALID,
                exit_reason=BacktestExitReason.INVALID_PLAN,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Kein gültiger Risikoplan vorhanden.",
            )

        if not (
            entry_result.direction
            == risk_plan.direction
            == take_profit_result.direction
        ):
            return self._empty_trade(
                status=BacktestTradeStatus.INVALID,
                exit_reason=BacktestExitReason.INVALID_PLAN,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Entry-, Risk- und TP-Richtung stimmen nicht überein.",
            )

        entry = entry_result.entry_price
        stop_loss = risk_plan.stop_loss
        take_profit = take_profit_result.take_profit
        if entry is None or stop_loss is None or take_profit is None:
            return self._empty_trade(
                status=BacktestTradeStatus.INVALID,
                exit_reason=BacktestExitReason.INVALID_PLAN,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Entry, Stop-Loss oder Take-Profit fehlt.",
            )

        entry = float(entry)
        stop_loss = float(stop_loss)
        take_profit = float(take_profit)
        if not self._levels_are_valid(
            direction=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
        ):
            return self._empty_trade(
                status=BacktestTradeStatus.INVALID,
                exit_reason=BacktestExitReason.INVALID_PLAN,
                direction=direction,
                signal_timestamp=normalized_signal,
                reason="Preislevel sind für die Handelsrichtung ungültig.",
            )

        risk_points = abs(entry - stop_loss)
        reward_points = abs(take_profit - entry)
        planned_rr = reward_points / risk_points
        cost_estimate = self.cost_engine.estimate(
            entry=entry,
            stop=stop_loss,
            target=take_profit,
        )
        estimated_costs = (
            cost_estimate.estimated_total_cost_points
            if cost_estimate is not None
            else 0.0
        )
        future_candles = sorted(
            (
                candle
                for candle in candles
                if getattr(candle, "is_closed", True)
                and SetupSequenceEngine.normalize_timestamp(candle.timestamp)
                > normalized_signal
            ),
            key=lambda candle: SetupSequenceEngine.normalize_timestamp(
                candle.timestamp
            ),
        )

        entry_timestamp: int | None = None
        bars_waited = 0
        bars_held = 0
        for candle in future_candles:
            timestamp = SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            if entry_timestamp is None:
                if (
                    self.max_entry_wait_bars is not None
                    and bars_waited >= self.max_entry_wait_bars
                ):
                    break
                bars_waited += 1
                if not self._candle_touches(candle, entry):
                    continue
                entry_timestamp = timestamp

            bars_held += 1
            stop_hit, target_hit = self._exit_hits(
                candle=candle,
                direction=direction,
                stop_loss=stop_loss,
                take_profit=take_profit,
            )

            # Ohne Tickdaten ist die Reihenfolge innerhalb einer Kerze unbekannt.
            # Bei gleichzeitigem Treffer wird konservativ der Stop angenommen.
            if stop_hit:
                return BacktestTradeResult(
                    status=BacktestTradeStatus.COMPLETED,
                    outcome=BacktestOutcome.LOSS,
                    exit_reason=BacktestExitReason.STOP_LOSS,
                    direction=direction,
                    signal_timestamp=normalized_signal,
                    entry_timestamp=entry_timestamp,
                    exit_timestamp=timestamp,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    exit_price=stop_loss,
                    risk_points=risk_points,
                    reward_points=reward_points,
                    planned_rr=planned_rr,
                    pnl_points=-risk_points,
                    r_multiple=-1.0,
                    bars_waited=bars_waited,
                    bars_held=bars_held,
                    reason="Stop-Loss wurde erreicht.",
                    estimated_cost_points=estimated_costs,
                    net_pnl_points=-risk_points - estimated_costs,
                    net_r_multiple=(-risk_points - estimated_costs) / risk_points,
                )

            if target_hit:
                return BacktestTradeResult(
                    status=BacktestTradeStatus.COMPLETED,
                    outcome=BacktestOutcome.WIN,
                    exit_reason=BacktestExitReason.TAKE_PROFIT,
                    direction=direction,
                    signal_timestamp=normalized_signal,
                    entry_timestamp=entry_timestamp,
                    exit_timestamp=timestamp,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    exit_price=take_profit,
                    risk_points=risk_points,
                    reward_points=reward_points,
                    planned_rr=planned_rr,
                    pnl_points=reward_points,
                    r_multiple=planned_rr,
                    bars_waited=bars_waited,
                    bars_held=bars_held,
                    reason="Dynamisches Take-Profit-Ziel wurde erreicht.",
                    estimated_cost_points=estimated_costs,
                    net_pnl_points=reward_points - estimated_costs,
                    net_r_multiple=(reward_points - estimated_costs) / risk_points,
                )

            if self.max_holding_bars is not None and bars_held >= self.max_holding_bars:
                break

        if entry_timestamp is None:
            return BacktestTradeResult(
                status=BacktestTradeStatus.NOT_TRIGGERED,
                outcome=BacktestOutcome.NONE,
                exit_reason=BacktestExitReason.ENTRY_NOT_REACHED,
                direction=direction,
                signal_timestamp=normalized_signal,
                entry_timestamp=None,
                exit_timestamp=None,
                entry_price=entry,
                stop_loss=stop_loss,
                take_profit=take_profit,
                exit_price=None,
                risk_points=risk_points,
                reward_points=reward_points,
                planned_rr=planned_rr,
                pnl_points=None,
                r_multiple=None,
                bars_waited=bars_waited,
                bars_held=0,
                reason="Entry wurde im verfügbaren Zeitraum nicht erreicht.",
            )

        return BacktestTradeResult(
            status=BacktestTradeStatus.OPEN,
            outcome=BacktestOutcome.OPEN,
            exit_reason=BacktestExitReason.END_OF_DATA,
            direction=direction,
            signal_timestamp=normalized_signal,
            entry_timestamp=entry_timestamp,
            exit_timestamp=None,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            exit_price=None,
            risk_points=risk_points,
            reward_points=reward_points,
            planned_rr=planned_rr,
            pnl_points=None,
            r_multiple=None,
            bars_waited=bars_waited,
            bars_held=bars_held,
            reason="Trade ist am Ende der verfügbaren Daten noch offen.",
        )

    @staticmethod
    def summarize(results: Iterable[BacktestTradeResult]) -> BacktestSummary:
        trades = tuple(results)
        wins = sum(item.outcome == BacktestOutcome.WIN for item in trades)
        losses = sum(item.outcome == BacktestOutcome.LOSS for item in trades)
        open_trades = sum(item.status == BacktestTradeStatus.OPEN for item in trades)
        not_triggered = sum(
            item.status == BacktestTradeStatus.NOT_TRIGGERED for item in trades
        )
        skipped_or_invalid = sum(
            item.status in (BacktestTradeStatus.SKIPPED, BacktestTradeStatus.INVALID)
            for item in trades
        )
        completed = wins + losses
        r_values_list: list[float] = []
        for item in trades:
            value = (
                item.net_r_multiple
                if item.net_r_multiple is not None
                else item.r_multiple
            )
            if value is not None:
                r_values_list.append(value)
        r_values = tuple(r_values_list)
        total_r = sum(r_values)
        gains = sum(value for value in r_values if value > 0)
        losses_r = abs(sum(value for value in r_values if value < 0))
        equity = 0.0
        peak = 0.0
        max_drawdown = 0.0
        win_streak = loss_streak = max_wins = max_losses = 0
        for value in r_values:
            equity += value
            peak = max(peak, equity)
            max_drawdown = max(max_drawdown, peak - equity)
            if value > 0:
                win_streak += 1
                loss_streak = 0
            elif value < 0:
                loss_streak += 1
                win_streak = 0
            max_wins = max(max_wins, win_streak)
            max_losses = max(max_losses, loss_streak)
        return BacktestSummary(
            total_signals=len(trades),
            executed_trades=completed + open_trades,
            wins=wins,
            losses=losses,
            open_trades=open_trades,
            not_triggered=not_triggered,
            skipped_or_invalid=skipped_or_invalid,
            win_rate=(wins / completed * 100) if completed else 0.0,
            total_r=total_r,
            average_r=(total_r / completed) if completed else 0.0,
            profit_factor=(
                (gains / losses_r) if losses_r > 0 else (float("inf") if gains else 0.0)
            ),
            expectancy_r=(total_r / completed) if completed else 0.0,
            max_drawdown_r=max_drawdown,
            maximum_loss_streak=max_losses,
            maximum_win_streak=max_wins,
        )

    @staticmethod
    def _levels_are_valid(
        *,
        direction: TradeDirection,
        entry: float,
        stop_loss: float,
        take_profit: float,
    ) -> bool:
        if direction == TradeDirection.LONG:
            return stop_loss < entry < take_profit
        if direction == TradeDirection.SHORT:
            return take_profit < entry < stop_loss
        return False

    @staticmethod
    def _candle_touches(candle: Candle, price: float) -> bool:
        return float(candle.low) <= price <= float(candle.high)

    @staticmethod
    def _exit_hits(
        *,
        candle: Candle,
        direction: TradeDirection,
        stop_loss: float,
        take_profit: float,
    ) -> tuple[bool, bool]:
        if direction == TradeDirection.LONG:
            return (
                float(candle.low) <= stop_loss,
                float(candle.high) >= take_profit,
            )
        return (
            float(candle.high) >= stop_loss,
            float(candle.low) <= take_profit,
        )

    @staticmethod
    def _empty_trade(
        *,
        status: BacktestTradeStatus,
        exit_reason: BacktestExitReason,
        direction: TradeDirection,
        signal_timestamp: int,
        reason: str,
    ) -> BacktestTradeResult:
        return BacktestTradeResult(
            status=status,
            outcome=BacktestOutcome.NONE,
            exit_reason=exit_reason,
            direction=direction,
            signal_timestamp=signal_timestamp,
            entry_timestamp=None,
            exit_timestamp=None,
            entry_price=None,
            stop_loss=None,
            take_profit=None,
            exit_price=None,
            risk_points=None,
            reward_points=None,
            planned_rr=None,
            pnl_points=None,
            r_multiple=None,
            bars_waited=0,
            bars_held=0,
            reason=reason,
        )
