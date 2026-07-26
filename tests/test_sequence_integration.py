import unittest
from types import SimpleNamespace

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.analysis.liquidity import LiquiditySweep, SweepType
from engine.brain import AtlasBrain
from engine.decision import DecisionEngine, TradeDirection
from engine.entry import EntryEngine, EntryStatus
from engine.market.candle import Candle
from engine.memory.market_memory import MarketMemory
from engine.report import ReportEngine
from engine.risk import RiskEngine, RiskStatus
from engine.setup_sequence import SetupSequenceEngine


class SequenceIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sequence_engine = SetupSequenceEngine()
        self.decision_engine = DecisionEngine()
        self.risk_engine = RiskEngine()
        self.entry_engine = EntryEngine()

    def test_valid_sequence_controls_decision_risk_and_entry(self) -> None:
        memory = self._base_memory(bias="bearish", trend="bearish")
        sequence_fvg = self._fvg(FVGType.BEARISH, 300)
        unrelated_bullish_fvg = self._fvg(FVGType.BULLISH, 350)
        memory.update_timeframe(
            "15m",
            liquidity_sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
            structure_breaks=[self._bos(BOSType.BEARISH, 200)],
            fair_value_gaps=[sequence_fvg, unrelated_bullish_fvg],
        )
        entry_fvg = self._fvg(FVGType.BEARISH, 400)
        memory.update_timeframe(
            "1m",
            candles=[Candle(500, 101.0, 102.0, 100.0, 101.0, 1.0)],
            fair_value_gaps=[entry_fvg],
        )

        short_sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.SHORT,
        )
        long_sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.LONG,
        )
        decision = self.decision_engine.evaluate(
            memory,
            long_sequence=long_sequence,
            short_sequence=short_sequence,
        )
        entry = self.entry_engine.evaluate(
            memory=memory,
            decision=decision,
            sequence_result=short_sequence,
        )
        risk = self.risk_engine.calculate(
            memory=memory,
            decision=decision,
            sequence_result=short_sequence,
            entry_result=entry,
        )

        self.assertTrue(decision.trade_allowed)
        self.assertEqual(decision.confidence, 100)
        self.assertEqual(risk.status, RiskStatus.READY)
        self.assertIs(short_sequence.fvg, sequence_fvg)
        self.assertEqual(entry.status, EntryStatus.READY)

        report = ReportEngine().build(
            memory=memory,
            decision=decision,
            risk_plan=risk,
            entry_result=entry,
            sequence_result=short_sequence,
        )
        self.assertIn("Bearish FVG der SHORT-Sequenz offen", report)
        self.assertNotIn("Bullish FVG als Rohsignal offen", report)

    def test_no_sequence_blocks_decision_risk_and_entry(self) -> None:
        memory = self._base_memory(bias="bearish", trend="bearish")
        memory.update_timeframe(
            "15m",
            liquidity_sweeps=[self._sweep(SweepType.SELL_SIDE, 100)],
            structure_breaks=[self._bos(BOSType.BEARISH, 200)],
            fair_value_gaps=[self._fvg(FVGType.BEARISH, 300)],
        )
        memory.update_timeframe(
            "1m",
            candles=[Candle(500, 101.0, 102.0, 100.0, 101.0, 1.0)],
            fair_value_gaps=[self._fvg(FVGType.BEARISH, 400)],
        )

        short_sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.SHORT,
        )
        long_sequence = self.sequence_engine.evaluate(
            memory=memory,
            direction=TradeDirection.LONG,
        )
        decision = self.decision_engine.evaluate(
            memory,
            long_sequence=long_sequence,
            short_sequence=short_sequence,
        )
        selected = (
            short_sequence
            if decision.direction == TradeDirection.SHORT
            else long_sequence
        )
        entry = self.entry_engine.evaluate(
            memory=memory,
            decision=decision,
            sequence_result=selected,
        )
        risk = self.risk_engine.calculate(
            memory=memory,
            decision=decision,
            sequence_result=selected,
            entry_result=entry,
        )

        self.assertFalse(short_sequence.sequence_valid)
        self.assertFalse(decision.trade_allowed)
        self.assertEqual(risk.status, RiskStatus.NOT_AVAILABLE)
        self.assertEqual(entry.status, EntryStatus.NOT_AVAILABLE)
        self.assertFalse(entry.entry_ready)

        brain = AtlasBrain().think(
            memory=memory,
            decision=decision,
            risk_plan=risk,
            entry_result=entry,
            sequence_result=selected,
        )
        report = ReportEngine().build(
            memory=memory,
            decision=decision,
            risk_plan=risk,
            entry_result=entry,
            sequence_result=selected,
        )
        self.assertTrue(
            any(
                "gehört aber zu keiner gültigen SHORT-Sequenz" in item
                for item in brain.market_summary
            )
        )
        self.assertIn("SHORT-Sequenz unvollständig", report)
        self.assertIn("Keine gültige Setup-Sequenz für den Risk-Plan", report)

    @staticmethod
    def _base_memory(*, bias: str, trend: str) -> MarketMemory:
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "4H",
            bias=SimpleNamespace(bias=SimpleNamespace(value=bias)),
        )
        memory.update_timeframe(
            "15m",
            structure=SimpleNamespace(trend=SimpleNamespace(value=trend)),
        )
        return memory

    @staticmethod
    def _sweep(sweep_type, timestamp):
        return LiquiditySweep(sweep_type, 1.0, 2.0, 0.0, 1.0, timestamp, "test")

    @staticmethod
    def _bos(bos_type, timestamp):
        return BreakOfStructure(bos_type, 1.0, 1.0, timestamp, timestamp - 1, "test")

    @staticmethod
    def _fvg(fvg_type, timestamp):
        return FairValueGap(
            fvg_type,
            timestamp - 2,
            timestamp,
            100.0,
            102.0,
            101.0,
            2.0,
            False,
        )


if __name__ == "__main__":
    unittest.main()
