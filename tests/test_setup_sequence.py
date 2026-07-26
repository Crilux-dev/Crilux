import unittest
from datetime import datetime, timezone

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.analysis.liquidity import LiquiditySweep, SweepType
from engine.decision import TradeDirection
from engine.market.candle import Candle
from engine.memory.market_memory import MarketMemory
from engine.setup_sequence import SequenceStatus, SetupSequenceEngine


class SetupSequenceEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SetupSequenceEngine()

    def test_valid_short_sequence(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
                bos_events=[self._bos(BOSType.BEARISH, 200)],
                fvgs=[self._fvg(FVGType.BEARISH, 300)],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertEqual(result.status, SequenceStatus.VALID)
        self.assertTrue(result.sequence_valid)

    def test_valid_long_sequence(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.SELL_SIDE, 100)],
                bos_events=[self._bos(BOSType.BULLISH, 200)],
                fvgs=[self._fvg(FVGType.BULLISH, 300)],
            ),
            direction=TradeDirection.LONG,
        )
        self.assertTrue(result.sequence_valid)

    def test_bos_before_sweep_is_incomplete(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.BUY_SIDE, 200)],
                bos_events=[self._bos(BOSType.BEARISH, 100)],
                fvgs=[self._fvg(FVGType.BEARISH, 300)],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertEqual(result.status, SequenceStatus.INCOMPLETE)
        self.assertIsNone(result.bos)

    def test_wrong_sweep_does_not_confirm_short(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.SELL_SIDE, 100)],
                bos_events=[self._bos(BOSType.BEARISH, 200)],
                fvgs=[self._fvg(FVGType.BEARISH, 300)],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertFalse(result.sequence_valid)
        self.assertIn("Buy-Side", result.missing_steps[0])

    def test_fvg_before_bos_is_incomplete(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
                bos_events=[self._bos(BOSType.BEARISH, 300)],
                fvgs=[self._fvg(FVGType.BEARISH, 200)],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertFalse(result.sequence_valid)
        self.assertIsNone(result.fvg)

    def test_filled_fvg_is_incomplete(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
                bos_events=[self._bos(BOSType.BEARISH, 200)],
                fvgs=[self._fvg(FVGType.BEARISH, 300, filled=True)],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertFalse(result.sequence_valid)
        self.assertIn("bereits gefüllt", result.reason)

    def test_newest_complete_sequence_is_selected(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[
                    self._sweep(SweepType.BUY_SIDE, 100),
                    self._sweep(SweepType.BUY_SIDE, 400),
                ],
                bos_events=[
                    self._bos(BOSType.BEARISH, 200),
                    self._bos(BOSType.BEARISH, 500),
                ],
                fvgs=[
                    self._fvg(FVGType.BEARISH, 300),
                    self._fvg(FVGType.BEARISH, 600),
                ],
            ),
            direction=TradeDirection.SHORT,
        )
        self.assertEqual(result.sweep.timestamp, 400)
        self.assertEqual(result.bos.timestamp, 500)
        self.assertEqual(result.fvg.confirmation_timestamp, 600)

    def test_as_of_timestamp_prevents_lookahead(self) -> None:
        result = self.engine.evaluate(
            memory=self._memory(
                sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
                bos_events=[self._bos(BOSType.BEARISH, 200)],
                fvgs=[self._fvg(FVGType.BEARISH, 300)],
            ),
            direction=TradeDirection.SHORT,
            as_of_timestamp=250,
        )
        self.assertFalse(result.sequence_valid)
        self.assertIsNone(result.fvg)

    def test_datetime_timestamp_is_normalized(self) -> None:
        moment = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(
            self.engine.normalize_timestamp(moment),
            int(moment.timestamp() * 1000),
        )

    def test_future_fill_does_not_invalidate_historical_sequence(self) -> None:
        fvg = self._fvg(FVGType.BEARISH, 300, filled=True)
        memory = self._memory(
            sweeps=[self._sweep(SweepType.BUY_SIDE, 100)],
            bos_events=[self._bos(BOSType.BEARISH, 200)],
            fvgs=[fvg],
        )
        memory.update_timeframe(
            "15m",
            candles=[
                Candle(100, 98.0, 99.0, 97.0, 98.0, 1.0),
                Candle(200, 98.0, 99.0, 97.0, 98.0, 1.0),
                Candle(300, 98.0, 99.0, 97.0, 98.0, 1.0),
                Candle(400, 101.0, 103.0, 99.0, 101.0, 1.0),
            ],
        )

        before_fill = self.engine.evaluate(
            memory=memory,
            direction=TradeDirection.SHORT,
            as_of_timestamp=350,
        )
        after_fill = self.engine.evaluate(
            memory=memory,
            direction=TradeDirection.SHORT,
            as_of_timestamp=450,
        )

        self.assertTrue(before_fill.sequence_valid)
        self.assertFalse(before_fill.fvg.is_filled)
        self.assertFalse(after_fill.sequence_valid)

    @staticmethod
    def _memory(*, sweeps, bos_events, fvgs) -> MarketMemory:
        memory = MarketMemory("TEST")
        memory.update_timeframe(
            "15m",
            liquidity_sweeps=sweeps,
            structure_breaks=bos_events,
            fair_value_gaps=fvgs,
        )
        return memory

    @staticmethod
    def _sweep(sweep_type: SweepType, timestamp: int) -> LiquiditySweep:
        return LiquiditySweep(sweep_type, 1.0, 2.0, 0.0, 1.0, timestamp, "test")

    @staticmethod
    def _bos(bos_type: BOSType, timestamp: int) -> BreakOfStructure:
        return BreakOfStructure(bos_type, 1.0, 1.0, timestamp, timestamp - 1, "test")

    @staticmethod
    def _fvg(
        fvg_type: FVGType,
        timestamp: int,
        *,
        filled: bool = False,
    ) -> FairValueGap:
        return FairValueGap(
            fvg_type,
            timestamp - 2,
            timestamp,
            100.0,
            102.0,
            101.0,
            2.0,
            filled,
        )


if __name__ == "__main__":
    unittest.main()
