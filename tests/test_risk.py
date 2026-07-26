import unittest

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.analysis.liquidity import LiquiditySweep, SweepType
from engine.decision import DecisionResult, SetupGrade, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.market.swing_detector import SwingPoint
from engine.memory.market_memory import MarketMemory
from engine.report import ReportEngine
from engine.risk import RiskEngine, RiskStatus, StopMethod
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)


class RiskEngineV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = RiskEngine(minimum_rr=2.0)

    def test_no_sequence_is_not_available(self) -> None:
        result = self.engine.calculate(
            memory=MarketMemory("TEST"),
            decision=self._decision(TradeDirection.LONG),
            sequence_result=None,
            entry_result=None,
        )

        self.assertEqual(result.status, RiskStatus.NOT_AVAILABLE)

    def test_sequence_without_entry_trigger_returns_preview(self) -> None:
        direction = TradeDirection.LONG
        result = self.engine.calculate(
            memory=MarketMemory("TEST"),
            decision=self._decision(direction),
            sequence_result=self._sequence(direction),
            entry_result=None,
        )

        self.assertEqual(result.status, RiskStatus.PREVIEW)
        self.assertEqual(result.entry, 100.0)
        self.assertEqual(result.stop_loss, 94.0)
        self.assertEqual(result.minimum_target, 112.0)
        self.assertEqual(result.risk_reward_ratio, 2.0)
        self.assertEqual(
            result.stop_method,
            StopMethod.SEQUENCE_SWEEP_EXTREME,
        )

    def test_confirmed_entry_prefers_latest_relevant_1m_swing(self) -> None:
        direction = TradeDirection.LONG
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "1m",
            swings=[
                SwingPoint(1, 100, 97.0, "LOW"),
                SwingPoint(2, 200, 98.0, "LOW"),
            ],
        )
        result = self.engine.calculate(
            memory=memory,
            decision=self._decision(direction),
            sequence_result=self._sequence(direction),
            entry_result=self._entry(direction, ready=True),
        )

        self.assertEqual(result.status, RiskStatus.READY)
        self.assertEqual(result.stop_loss, 98.0)
        self.assertEqual(result.minimum_target, 104.0)
        self.assertEqual(
            result.stop_method,
            StopMethod.LOWER_TIMEFRAME_SWING_1M,
        )

    def test_confirmed_entry_uses_5m_swing_when_1m_is_missing(self) -> None:
        direction = TradeDirection.SHORT
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "5m",
            swings=[SwingPoint(1, 100, 103.0, "HIGH")],
        )
        result = self.engine.calculate(
            memory=memory,
            decision=self._decision(direction),
            sequence_result=self._sequence(direction),
            entry_result=self._entry(direction, ready=True),
        )

        self.assertEqual(result.status, RiskStatus.READY)
        self.assertEqual(result.stop_loss, 103.0)
        self.assertEqual(result.minimum_target, 94.0)
        self.assertEqual(
            result.stop_method,
            StopMethod.LOWER_TIMEFRAME_SWING_5M,
        )

    def test_structurally_impossible_stop_returns_invalid(self) -> None:
        direction = TradeDirection.LONG
        sequence = self._sequence(direction)
        invalid_sweep = LiquiditySweep(
            SweepType.SELL_SIDE,
            106.0,
            108.0,
            105.0,
            107.0,
            100,
            "test",
        )
        invalid_fvg = FairValueGap(
            FVGType.BULLISH,
            250,
            300,
            101.0,
            103.0,
            102.0,
            2.0,
            False,
        )
        sequence = SetupSequenceResult(
            **{
                **sequence.__dict__,
                "sweep": invalid_sweep,
                "fvg": invalid_fvg,
            }
        )
        result = self.engine.calculate(
            memory=MarketMemory("TEST"),
            decision=self._decision(direction),
            sequence_result=sequence,
            entry_result=self._entry(direction, ready=True),
        )

        self.assertEqual(result.status, RiskStatus.INVALID)
        self.assertIsNone(result.stop_loss)

    def test_dynamic_target_is_attached_with_recalculated_rr(self) -> None:
        direction = TradeDirection.LONG
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "1m",
            swings=[SwingPoint(1, 100, 98.0, "LOW")],
        )
        risk = self.engine.calculate(
            memory=memory,
            decision=self._decision(direction),
            sequence_result=self._sequence(direction),
            entry_result=self._entry(direction, ready=True),
        )
        enriched = self.engine.attach_dynamic_target(
            risk,
            self._target(direction, target=110.0),
        )

        self.assertEqual(enriched.dynamic_target, 110.0)
        self.assertEqual(enriched.dynamic_reward_points, 10.0)
        self.assertEqual(enriched.dynamic_risk_reward_ratio, 5.0)

    def test_report_never_calls_preview_a_valid_tradeplan(self) -> None:
        direction = TradeDirection.SHORT
        preview = self.engine.calculate(
            memory=MarketMemory("TEST"),
            decision=self._decision(direction),
            sequence_result=self._sequence(direction),
            entry_result=self._entry(direction, ready=False),
        )
        text = ReportEngine._format_risk(preview)

        self.assertIn("Status: PREVIEW", text)
        self.assertIn("finaler Entry-Trigger fehlt", text)
        self.assertIn("Stop-Methode", text)
        self.assertIn("Mindestziel", text)
        self.assertIn("Dynamisches Ziel", text)
        self.assertIn("Geplanter Entry (Vorschau)", text)
        self.assertIn("Mindest-RR (brutto)", text)
        self.assertIn("Dynamisches RR (brutto)", text)
        self.assertNotIn("setup_sequence_sweep_extreme", text)
        self.assertNotIn("Tradeplan gültig", text)

    @staticmethod
    def _decision(direction: TradeDirection) -> DecisionResult:
        return DecisionResult(
            direction=direction,
            confidence=100,
            grade=SetupGrade.A_PLUS,
            trade_allowed=True,
            reasons=("test",),
            missing_conditions=(),
        )

    @staticmethod
    def _sequence(direction: TradeDirection) -> SetupSequenceResult:
        bullish = direction == TradeDirection.LONG
        sweep = LiquiditySweep(
            SweepType.SELL_SIDE if bullish else SweepType.BUY_SIDE,
            95.0 if bullish else 105.0,
            106.0,
            94.0,
            100.0,
            100,
            "test",
        )
        bos = BreakOfStructure(
            BOSType.BULLISH if bullish else BOSType.BEARISH,
            100.0,
            101.0,
            200,
            150,
            "test",
        )
        fvg = FairValueGap(
            FVGType.BULLISH if bullish else FVGType.BEARISH,
            250,
            300,
            99.0,
            101.0,
            100.0,
            2.0,
            False,
        )
        return SetupSequenceResult(
            status=SequenceStatus.VALID,
            direction=direction,
            timeframe="15m",
            sequence_valid=True,
            sweep=sweep,
            bos=bos,
            fvg=fvg,
            sweep_timestamp=100,
            bos_timestamp=200,
            fvg_timestamp=300,
            missing_steps=(),
            reason="test",
        )

    @staticmethod
    def _entry(
        direction: TradeDirection,
        *,
        ready: bool,
    ) -> EntryResult:
        return EntryResult(
            status=EntryStatus.READY if ready else EntryStatus.WAITING,
            direction=direction,
            timeframe="1m",
            entry_price=100.0,
            zone_lower=99.0,
            zone_upper=101.0,
            current_price=100.0,
            price_inside_zone=ready,
            confirmation_required=not ready,
            entry_ready=ready,
            reason="test",
        )

    @staticmethod
    def _target(
        direction: TradeDirection,
        *,
        target: float,
    ) -> TakeProfitResult:
        return TakeProfitResult(
            status=TakeProfitStatus.VALID,
            direction=direction,
            timeframe="15m",
            target_type=TakeProfitTargetType.SWING_LIQUIDITY,
            entry_price=100.0,
            stop_loss=98.0 if direction == TradeDirection.LONG else 102.0,
            take_profit=target,
            target_timestamp=50,
            risk_points=2.0,
            reward_points=abs(target - 100.0),
            risk_reward_ratio=abs(target - 100.0) / 2.0,
            candidate_count=1,
            target_ready=True,
            reason="test",
        )


if __name__ == "__main__":
    unittest.main()
