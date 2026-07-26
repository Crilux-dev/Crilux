import unittest
from dataclasses import replace

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.decision import (
    DecisionResult,
    SetupGrade,
    TradeDirection,
)
from engine.entry import EntryEngine, EntryModel, EntryStatus
from engine.market.candle import Candle
from engine.memory.market_memory import MarketMemory
from engine.setup_sequence import SequenceStatus, SetupSequenceResult


class EntryEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EntryEngine()

    def test_long_is_ready_inside_bullish_zone(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(FVGType.BULLISH, close=101.0),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            sequence_result=self._sequence(TradeDirection.LONG),
        )

        self.assertEqual(result.status, EntryStatus.READY)
        self.assertTrue(result.entry_ready)
        self.assertEqual(result.entry_price, 101.0)
        self.assertEqual(result.entry_model, EntryModel.MITIGATION)
        self.assertIsNotNone(result.parent_sequence_id)

    def test_short_is_ready_inside_bearish_zone(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(FVGType.BEARISH, close=101.5),
            decision=self._decision(TradeDirection.SHORT, allowed=True),
            sequence_result=self._sequence(TradeDirection.SHORT),
        )

        self.assertEqual(result.status, EntryStatus.READY)
        self.assertTrue(result.price_inside_zone)

    def test_no_matching_zone_is_not_available(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(FVGType.BEARISH, close=101.0),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            sequence_result=self._sequence(TradeDirection.LONG),
        )

        self.assertEqual(result.status, EntryStatus.NOT_AVAILABLE)
        self.assertFalse(result.entry_ready)
        self.assertIn("warten", result.reason)

    def test_unreleased_setup_stays_waiting_inside_zone(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(FVGType.BULLISH, close=101.0),
            decision=self._decision(TradeDirection.LONG, allowed=False),
            sequence_result=self._sequence(TradeDirection.LONG),
        )

        self.assertEqual(result.status, EntryStatus.WAITING)
        self.assertTrue(result.price_inside_zone)
        self.assertTrue(result.confirmation_required)
        self.assertFalse(result.entry_ready)

    def test_open_candle_is_not_used_as_current_price(self) -> None:
        memory = self._memory(FVGType.BULLISH, close=101.0)
        timeframe = memory.get_timeframe("1m")
        timeframe.candles += (Candle(2000, 101.0, 104.0, 100.0, 103.0, 1.0, False),)

        result = self.engine.evaluate(
            memory=memory,
            decision=self._decision(TradeDirection.LONG, allowed=True),
            sequence_result=self._sequence(TradeDirection.LONG),
        )

        self.assertEqual(result.current_price, 101.0)
        self.assertEqual(result.status, EntryStatus.READY)

    def test_arbitrary_later_fvg_without_parent_link_is_rejected(self) -> None:
        sequence = self._sequence(TradeDirection.LONG)
        unrelated_parent = replace(
            sequence.fvg,
            lower_bound=90.0,
            upper_bound=92.0,
            middle=91.0,
        )
        result = self.engine.evaluate(
            memory=self._memory(FVGType.BULLISH, close=101.0),
            decision=self._decision(TradeDirection.LONG, allowed=True),
            sequence_result=replace(sequence, fvg=unrelated_parent),
        )

        self.assertEqual(result.status, EntryStatus.NOT_AVAILABLE)
        self.assertEqual(result.entry_model, EntryModel.NONE)

    def test_fvg_after_matching_1m_bos_is_continuation_entry(self) -> None:
        memory = self._memory(FVGType.BULLISH, close=101.0)
        memory.get_timeframe("1m").structure_breaks = (
            BreakOfStructure(
                bos_type=BOSType.BULLISH,
                broken_level=99.0,
                candle_close=100.0,
                timestamp=150,
                swing_timestamp=140,
                reason="test",
            ),
        )
        sequence = self._sequence(TradeDirection.LONG)
        unrelated_parent = replace(
            sequence.fvg,
            lower_bound=90.0,
            upper_bound=92.0,
            middle=91.0,
        )

        result = self.engine.evaluate(
            memory=memory,
            decision=self._decision(TradeDirection.LONG, allowed=True),
            sequence_result=replace(sequence, fvg=unrelated_parent),
        )

        self.assertEqual(result.status, EntryStatus.READY)
        self.assertEqual(result.entry_model, EntryModel.CONTINUATION)

    @staticmethod
    def _memory(fvg_type: FVGType, *, close: float) -> MarketMemory:
        memory = MarketMemory(symbol="TEST")
        fvg = FairValueGap(
            fvg_type=fvg_type,
            start_timestamp=100,
            confirmation_timestamp=200,
            lower_bound=100.0,
            upper_bound=102.0,
            middle=101.0,
            size=2.0,
            is_filled=False,
        )
        candle = Candle(1000, close, close, close, close, 1.0)
        memory.update_timeframe(
            "1m",
            candles=[candle],
            fair_value_gaps=[fvg],
        )
        return memory

    @staticmethod
    def _decision(
        direction: TradeDirection,
        *,
        allowed: bool,
    ) -> DecisionResult:
        return DecisionResult(
            direction=direction,
            confidence=100 if allowed else 80,
            grade=SetupGrade.A_PLUS if allowed else SetupGrade.A,
            trade_allowed=allowed,
            reasons=(),
            missing_conditions=() if allowed else ("Bestätigung fehlt.",),
        )

    @staticmethod
    def _sequence(direction: TradeDirection) -> SetupSequenceResult:
        fvg_type = (
            FVGType.BULLISH if direction == TradeDirection.LONG else FVGType.BEARISH
        )
        parent_fvg = FairValueGap(
            fvg_type=fvg_type,
            start_timestamp=30,
            confirmation_timestamp=50,
            lower_bound=100.0,
            upper_bound=102.0,
            middle=101.0,
            size=2.0,
            is_filled=False,
        )
        return SetupSequenceResult(
            status=SequenceStatus.VALID,
            direction=direction,
            timeframe="15m",
            sequence_valid=True,
            sweep=None,
            bos=None,
            fvg=parent_fvg,
            sweep_timestamp=10_000,
            bos_timestamp=20_000,
            fvg_timestamp=50_000,
            missing_steps=(),
            reason="test",
        )


if __name__ == "__main__":
    unittest.main()
