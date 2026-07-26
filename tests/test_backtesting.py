import unittest

from engine.backtesting import (
    BacktestEngine,
    BacktestExitReason,
    BacktestOutcome,
    BacktestTradeStatus,
)
from engine.decision import TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.market.candle import Candle
from engine.risk import RiskPlan, RiskStatus
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)


class BacktestEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = BacktestEngine()

    def test_long_trade_wins(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[
                self._candle(200, 99.0, 101.0, 98.0, 100.0),
                self._candle(300, 110.0, 121.0, 109.0, 120.0),
            ],
        )
        self.assertEqual(result.outcome, BacktestOutcome.WIN)
        self.assertEqual(result.r_multiple, 2.0)

    def test_short_trade_wins(self) -> None:
        result = self._simulate(
            TradeDirection.SHORT,
            candles=[
                self._candle(200, 101.0, 102.0, 99.0, 100.0),
                self._candle(300, 90.0, 91.0, 79.0, 80.0),
            ],
        )
        self.assertEqual(result.outcome, BacktestOutcome.WIN)

    def test_stop_loss_is_counted_as_loss(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 100.0, 105.0, 89.0, 90.0)],
        )
        self.assertEqual(result.outcome, BacktestOutcome.LOSS)
        self.assertEqual(result.r_multiple, -1.0)

    def test_same_candle_stop_and_target_is_conservative_loss(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 100.0, 121.0, 89.0, 110.0)],
        )
        self.assertEqual(result.exit_reason, BacktestExitReason.STOP_LOSS)

    def test_entry_not_reached(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 110.0, 115.0, 105.0, 112.0)],
        )
        self.assertEqual(result.status, BacktestTradeStatus.NOT_TRIGGERED)

    def test_signal_candle_is_not_used(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[
                self._candle(100, 100.0, 121.0, 99.0, 120.0),
                self._candle(200, 110.0, 115.0, 105.0, 112.0),
            ],
        )
        self.assertEqual(result.status, BacktestTradeStatus.NOT_TRIGGERED)

    def test_unreleased_entry_is_skipped(self) -> None:
        entry = self._entry(TradeDirection.LONG)
        entry = EntryResult(
            **{**entry.__dict__, "status": EntryStatus.WAITING, "entry_ready": False}
        )
        result = self.engine.simulate_trade(
            entry_result=entry,
            risk_plan=self._risk(TradeDirection.LONG),
            take_profit_result=self._tp(TradeDirection.LONG),
            candles=[],
            signal_timestamp=100,
        )
        self.assertEqual(result.status, BacktestTradeStatus.SKIPPED)

    def test_trade_can_remain_open(self) -> None:
        result = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 100.0, 110.0, 95.0, 105.0)],
        )
        self.assertEqual(result.status, BacktestTradeStatus.OPEN)
        self.assertEqual(result.outcome, BacktestOutcome.OPEN)

    def test_summary_calculates_win_rate_and_total_r(self) -> None:
        win = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 100.0, 121.0, 99.0, 120.0)],
        )
        loss = self._simulate(
            TradeDirection.LONG,
            candles=[self._candle(200, 100.0, 105.0, 89.0, 90.0)],
        )
        summary = self.engine.summarize([win, loss])
        self.assertEqual(summary.executed_trades, 2)
        self.assertEqual(summary.win_rate, 50.0)
        self.assertEqual(summary.total_r, 1.0)
        self.assertEqual(summary.average_r, 0.5)

    def _simulate(self, direction, *, candles):
        return self.engine.simulate_trade(
            entry_result=self._entry(direction),
            risk_plan=self._risk(direction),
            take_profit_result=self._tp(direction),
            candles=candles,
            signal_timestamp=100,
        )

    @staticmethod
    def _entry(direction):
        return EntryResult(
            status=EntryStatus.READY,
            direction=direction,
            timeframe="1m",
            entry_price=100.0,
            zone_lower=99.0,
            zone_upper=101.0,
            current_price=100.0,
            price_inside_zone=True,
            confirmation_required=False,
            entry_ready=True,
            reason="test",
        )

    @staticmethod
    def _risk(direction):
        return RiskPlan(
            status=RiskStatus.READY,
            direction=direction,
            entry=100.0,
            stop_loss=90.0 if direction == TradeDirection.LONG else 110.0,
            take_profit=120.0 if direction == TradeDirection.LONG else 80.0,
            risk_points=10.0,
            reward_points=20.0,
            risk_reward_ratio=2.0,
            reason="test",
        )

    @staticmethod
    def _tp(direction):
        return TakeProfitResult(
            status=TakeProfitStatus.VALID,
            direction=direction,
            timeframe="15m",
            target_type=TakeProfitTargetType.SWING_LIQUIDITY,
            entry_price=100.0,
            stop_loss=90.0 if direction == TradeDirection.LONG else 110.0,
            take_profit=120.0 if direction == TradeDirection.LONG else 80.0,
            target_timestamp=50,
            risk_points=10.0,
            reward_points=20.0,
            risk_reward_ratio=2.0,
            candidate_count=1,
            target_ready=True,
            reason="test",
        )

    @staticmethod
    def _candle(timestamp, open_price, high, low, close):
        return Candle(timestamp, open_price, high, low, close, 1.0)


if __name__ == "__main__":
    unittest.main()
