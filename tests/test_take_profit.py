import unittest

from engine.decision import DecisionResult, SetupGrade, TradeDirection
from engine.market.candle import Candle
from engine.market.swing_detector import SwingPoint
from engine.memory.market_memory import MarketMemory
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.take_profit import (
    TakeProfitEngine,
    TakeProfitStatus,
    TakeProfitTargetType,
)


class TakeProfitEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = TakeProfitEngine(minimum_rr=2.0)

    def test_long_uses_nearest_eligible_swing_high(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(
                swings=[
                    SwingPoint(1, 200, 140.0, "HIGH"),
                    SwingPoint(2, 300, 130.0, "HIGH"),
                ]
            ),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=self._sequence(TradeDirection.LONG),
        )
        self.assertEqual(result.status, TakeProfitStatus.VALID)
        self.assertEqual(result.take_profit, 130.0)
        self.assertEqual(result.risk_reward_ratio, 3.0)
        self.assertEqual(result.target_type, TakeProfitTargetType.SWING_LIQUIDITY)

    def test_short_uses_nearest_eligible_swing_low(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(
                swings=[
                    SwingPoint(1, 200, 60.0, "LOW"),
                    SwingPoint(2, 300, 70.0, "LOW"),
                ]
            ),
            decision=self._decision(TradeDirection.SHORT, allowed=True),
            risk_plan=self._risk(TradeDirection.SHORT),
            sequence_result=self._sequence(TradeDirection.SHORT),
        )
        self.assertEqual(result.take_profit, 70.0)
        self.assertEqual(result.risk_reward_ratio, 3.0)

    def test_target_below_minimum_rr_is_skipped(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(
                swings=[
                    SwingPoint(1, 200, 115.0, "HIGH"),
                    SwingPoint(2, 300, 125.0, "HIGH"),
                ]
            ),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=self._sequence(TradeDirection.LONG),
        )
        self.assertEqual(result.take_profit, 125.0)
        self.assertEqual(result.candidate_count, 1)

    def test_swept_target_is_ignored(self) -> None:
        memory = self._memory(
            swings=[
                SwingPoint(1, 200, 130.0, "HIGH"),
                SwingPoint(2, 300, 140.0, "HIGH"),
            ]
        )
        candles = list(memory.get_timeframe("15m").candles)
        candles[-1] = Candle(600, 120.0, 131.0, 119.0, 120.0, 1.0)
        memory.update_timeframe("15m", candles=candles)

        result = self.engine.calculate(
            memory=memory,
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=self._sequence(TradeDirection.LONG),
        )
        self.assertEqual(result.take_profit, 140.0)

    def test_no_structure_target_uses_minimum_rr_fallback(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(swings=[]),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=self._sequence(TradeDirection.LONG),
        )
        self.assertEqual(
            result.target_type,
            TakeProfitTargetType.MINIMUM_RR_FALLBACK,
        )
        self.assertEqual(result.take_profit, 120.0)

    def test_unreleased_setup_returns_preview(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(swings=[]),
            decision=self._decision(TradeDirection.LONG, allowed=False),
            risk_plan=self._risk(
                TradeDirection.LONG,
                status=RiskStatus.PREVIEW,
            ),
            sequence_result=self._sequence(TradeDirection.LONG),
        )
        self.assertEqual(result.status, TakeProfitStatus.PREVIEW)
        self.assertFalse(result.target_ready)

    def test_invalid_sequence_has_no_target(self) -> None:
        sequence = self._sequence(TradeDirection.LONG)
        sequence = SetupSequenceResult(
            **{
                **sequence.__dict__,
                "status": SequenceStatus.INCOMPLETE,
                "sequence_valid": False,
            }
        )
        result = self.engine.calculate(
            memory=self._memory(swings=[]),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=sequence,
        )
        self.assertEqual(result.status, TakeProfitStatus.NOT_AVAILABLE)
        self.assertIsNone(result.take_profit)

    def test_unconfirmed_future_swing_is_not_used(self) -> None:
        result = self.engine.calculate(
            memory=self._memory(swings=[SwingPoint(3, 400, 130.0, "HIGH")]),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            risk_plan=self._risk(TradeDirection.LONG),
            sequence_result=self._sequence(TradeDirection.LONG),
            as_of_timestamp=500,
        )
        self.assertEqual(
            result.target_type,
            TakeProfitTargetType.MINIMUM_RR_FALLBACK,
        )

    @staticmethod
    def _memory(*, swings) -> MarketMemory:
        memory = MarketMemory("TEST")
        candles = [
            Candle(100, 100.0, 110.0, 90.0, 100.0, 1.0),
            Candle(200, 100.0, 110.0, 90.0, 100.0, 1.0),
            Candle(300, 100.0, 110.0, 90.0, 100.0, 1.0),
            Candle(400, 100.0, 110.0, 90.0, 100.0, 1.0),
            Candle(500, 100.0, 110.0, 90.0, 100.0, 1.0),
            Candle(600, 100.0, 110.0, 90.0, 100.0, 1.0),
        ]
        memory.update_timeframe("15m", candles=candles, swings=swings)
        return memory

    @staticmethod
    def _decision(direction, *, allowed):
        return DecisionResult(
            direction=direction,
            confidence=100 if allowed else 80,
            grade=SetupGrade.A_PLUS if allowed else SetupGrade.A,
            trade_allowed=allowed,
            reasons=(),
            missing_conditions=() if allowed else ("Trend fehlt.",),
        )

    @staticmethod
    def _risk(direction, *, status=RiskStatus.READY):
        return RiskPlan(
            status=status,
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
    def _sequence(direction):
        return SetupSequenceResult(
            status=SequenceStatus.VALID,
            direction=direction,
            timeframe="15m",
            sequence_valid=True,
            sweep=None,
            bos=None,
            fvg=None,
            sweep_timestamp=100,
            bos_timestamp=200,
            fvg_timestamp=300,
            missing_steps=(),
            reason="test",
        )


if __name__ == "__main__":
    unittest.main()
