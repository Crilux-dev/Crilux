import unittest
from types import SimpleNamespace

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.analysis.liquidity import LiquiditySweep, SweepType
from engine.decision import (
    DecisionResult,
    SetupGrade,
    TradeDirection,
)
from engine.memory.market_memory import MarketMemory
from engine.report import ReportEngine
from engine.setup_sequence import SetupSequenceEngine


class ReportConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sequence_engine = SetupSequenceEngine()
        self.report_engine = ReportEngine()

    def test_short_report_separates_general_and_setup_events(self) -> None:
        memory = self._memory(
            sweeps=[
                self._sweep(SweepType.BUY_SIDE, 100),
                self._sweep(SweepType.SELL_SIDE, 400),
            ],
            bos_events=[
                self._bos(BOSType.BEARISH, 200),
                self._bos(BOSType.BULLISH, 500),
            ],
            fvgs=[
                self._fvg(FVGType.BEARISH, 300),
                self._fvg(FVGType.BULLISH, 600),
            ],
        )
        sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.SHORT,
        )

        report = self.report_engine.build(
            memory=memory,
            decision=self._decision(TradeDirection.SHORT),
            risk_plan=None,
            sequence_result=sequence,
        )

        self.assertTrue(sequence.sequence_valid)
        self.assertEqual(sequence.sweep.sweep_type, SweepType.BUY_SIDE)
        self.assertEqual(sequence.bos.bos_type, BOSType.BEARISH)
        self.assertEqual(sequence.fvg.fvg_type, FVGType.BEARISH)
        self.assertLess(sequence.sweep_timestamp, sequence.bos_timestamp)
        self.assertLess(sequence.bos_timestamp, sequence.fvg_timestamp)
        self.assertIn(
            "Allgemein letzter Sweep: Sell-Side Sweep",
            report,
        )
        self.assertIn(
            "Setup-relevanter Sweep: Buy-Side Sweep",
            report,
        )
        self.assertIn("Allgemein letzter BOS: Bullish BOS", report)
        self.assertIn("Setup-relevanter BOS: Bearish BOS", report)
        self.assertIn("Kein Datenkonflikt", report)
        self.assertIn("Bearish FVG der SHORT-Sequenz offen", report)
        self.assertNotIn("Bullish FVG der SHORT-Sequenz", report)

    def test_long_report_separates_general_and_setup_events(self) -> None:
        memory = self._memory(
            sweeps=[
                self._sweep(SweepType.SELL_SIDE, 100),
                self._sweep(SweepType.BUY_SIDE, 400),
            ],
            bos_events=[
                self._bos(BOSType.BULLISH, 200),
                self._bos(BOSType.BEARISH, 500),
            ],
            fvgs=[
                self._fvg(FVGType.BULLISH, 300),
                self._fvg(FVGType.BEARISH, 600),
            ],
        )
        sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.LONG,
        )

        report = self.report_engine.build(
            memory=memory,
            decision=self._decision(TradeDirection.LONG),
            risk_plan=None,
            sequence_result=sequence,
        )

        self.assertTrue(sequence.sequence_valid)
        self.assertEqual(sequence.sweep.sweep_type, SweepType.SELL_SIDE)
        self.assertEqual(sequence.bos.bos_type, BOSType.BULLISH)
        self.assertEqual(sequence.fvg.fvg_type, FVGType.BULLISH)
        self.assertLess(sequence.sweep_timestamp, sequence.bos_timestamp)
        self.assertLess(sequence.bos_timestamp, sequence.fvg_timestamp)
        self.assertIn(
            "Allgemein letzter Sweep: Buy-Side Sweep",
            report,
        )
        self.assertIn(
            "Setup-relevanter Sweep: Sell-Side Sweep",
            report,
        )
        self.assertIn("Allgemein letzter BOS: Bearish BOS", report)
        self.assertIn("Setup-relevanter BOS: Bullish BOS", report)
        self.assertIn("Kein Datenkonflikt", report)
        self.assertIn("Bullish FVG der LONG-Sequenz offen", report)
        self.assertNotIn("Bearish FVG der LONG-Sequenz", report)

    @staticmethod
    def _memory(*, sweeps, bos_events, fvgs) -> MarketMemory:
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "4H",
            bias=SimpleNamespace(bias=SimpleNamespace(value="neutral")),
        )
        memory.update_timeframe(
            "15m",
            structure=SimpleNamespace(trend=SimpleNamespace(value="neutral")),
            liquidity_sweeps=sweeps,
            structure_breaks=bos_events,
            fair_value_gaps=fvgs,
        )
        return memory

    @staticmethod
    def _decision(direction: TradeDirection) -> DecisionResult:
        return DecisionResult(
            direction=direction,
            confidence=55,
            grade=SetupGrade.C,
            trade_allowed=False,
            reasons=(),
            missing_conditions=("Trend fehlt.",),
        )

    @staticmethod
    def _sweep(
        sweep_type: SweepType,
        timestamp: int,
    ) -> LiquiditySweep:
        return LiquiditySweep(
            sweep_type=sweep_type,
            swing_price=1.0,
            candle_high=2.0,
            candle_low=0.0,
            candle_close=1.0,
            timestamp=timestamp,
            reason="test",
        )

    @staticmethod
    def _bos(
        bos_type: BOSType,
        timestamp: int,
    ) -> BreakOfStructure:
        return BreakOfStructure(
            bos_type=bos_type,
            broken_level=1.0,
            candle_close=1.0,
            timestamp=timestamp,
            swing_timestamp=timestamp - 1,
            reason="test",
        )

    @staticmethod
    def _fvg(
        fvg_type: FVGType,
        timestamp: int,
    ) -> FairValueGap:
        return FairValueGap(
            fvg_type=fvg_type,
            start_timestamp=timestamp - 2,
            confirmation_timestamp=timestamp,
            lower_bound=100.0,
            upper_bound=102.0,
            middle=101.0,
            size=2.0,
            is_filled=False,
        )


if __name__ == "__main__":
    unittest.main()
