import unittest
from dataclasses import replace

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGType
from engine.analysis.liquidity import LiquiditySweep, SweepType
from engine.decision import DecisionResult, SetupGrade, TradeDirection
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.market.candle import Candle
from engine.memory.market_memory import MarketMemory
from engine.report import ReportEngine
from engine.risk import RiskPlan, RiskStatus, StopMethod
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateEngine
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import (
    TradePlanValidationEngine,
    ValidationConfig,
    ValidationStatus,
)


class TradePlanValidationEngineTests(unittest.TestCase):
    BASE = 1_700_000_000_000

    def setUp(self) -> None:
        self.engine = TradePlanValidationEngine(
            ValidationConfig(
                max_sweep_to_bos_bars_15m=4,
                max_bos_to_fvg_bars_15m=4,
                max_sequence_age_bars_15m=4,
                max_sequence_to_entry_bars_1m=10,
                max_entry_fvg_age_bars_1m=5,
                max_entry_age_bars_1m=2,
                atr_period=14,
                min_stop_atr_multiplier=0.5,
                fee_rate_per_side=0.0005,
                spread_rate=0.0001,
                slippage_rate_per_side=0.0002,
                minimum_net_rr=2.0,
            )
        )

    def test_valid_fresh_trade_plan(self) -> None:
        context = self._context()
        result = self._validate(context)

        self.assertTrue(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.VALID)
        self.assertEqual(result.entry_model, EntryModel.MITIGATION)
        self.assertEqual(result.sequence_id, context["sequence"].sequence_id)
        self.assertAlmostEqual(result.gross_rr, 3.0)
        self.assertGreater(result.net_rr, 2.0)
        self.assertEqual(result.execution_stop, 95.0)
        self.assertEqual(result.setup_invalidation, 90.0)
        self.assertTrue(result.passed_checks)
        self.assertFalse(result.failed_checks)

        report = ReportEngine._format_validation(result)
        self.assertIn("14.11.2023", report)
        self.assertIn("relevanter 1m-Swing", report)
        self.assertNotIn("lower_timeframe_swing_1m", report)
        for label in (
            "Status: VALID",
            "Sequence-ID:",
            "Entry-Modell: MITIGATION",
            "Signal-Alter:",
            "Brutto-RR:",
            "Netto-RR nach Kosten:",
            "Execution-Stop:",
            "Setup-Invalidation:",
            "Bestandene Prüfungen:",
            "Warnungen:",
        ):
            self.assertIn(label, report)
        self.assertNotIn("Ausstehende Prüfungen:", report)
        self.assertNotIn("Fehlgeschlagene Prüfungen:", report)

        state = self._state(context, result)
        self.assertEqual(state.status, SetupState.TRADE_READY)
        self.assertTrue(state.validation_valid)

    def test_missing_entry_is_pending_instead_of_failed(self) -> None:
        context = self._context()
        context["decision"] = replace(
            context["decision"],
            trade_allowed=False,
            missing_conditions=("15m Trend ist nicht bullish.",),
        )
        context["entry"] = replace(
            context["entry"],
            status=EntryStatus.NOT_AVAILABLE,
            entry_price=None,
            zone_lower=None,
            zone_upper=None,
            price_inside_zone=False,
            entry_ready=False,
            parent_sequence_id=None,
            entry_model=EntryModel.NONE,
            entry_fvg_timestamp=None,
            entry_timestamp=None,
        )
        context["risk"] = replace(context["risk"], status=RiskStatus.PREVIEW)
        context["target"] = replace(
            context["target"],
            status=TakeProfitStatus.PREVIEW,
            target_ready=False,
        )

        result = self._validate(context)
        report = ReportEngine._format_validation(result)

        self.assertEqual(result.status, ValidationStatus.NOT_AVAILABLE)
        self.assertFalse(result.failed_checks)
        self.assertTrue(result.pending_checks)
        self.assertEqual(len(result.pending_checks), 3)
        self.assertTrue(
            any("15m Trend ist nicht bullish" in item for item in result.pending_checks)
        )
        self.assertTrue(
            any("folgen automatisch" in item for item in result.pending_checks)
        )
        self.assertIn("Ausstehende Prüfungen:", report)
        self.assertNotIn("Pflichtbedingung:", report)
        self.assertNotIn("Fehlgeschlagene Prüfungen:", report)
        self.assertNotIn("gehört nicht zur aktiven Sequence-ID", report)
        self.assertIn("Vorschau-Netto-RR", report)
        self.assertIn("Der Trend bestätigt den bullishen BOS noch nicht.", report)

    def test_sequence_near_expiry_emits_warning_without_blocking(self) -> None:
        context = self._context()
        timeframe = context["memory"].get_timeframe("15m")
        timeframe.candles = (
            *timeframe.candles,
            Candle(
                self.BASE + 7 * 15 * 60_000,
                100.0,
                102.0,
                98.0,
                100.0,
                1.0,
            ),
        )

        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.VALID)
        self.assertTrue(result.is_valid)
        self.assertTrue(
            any("nähert sich dem Ablauf" in item for item in result.warnings)
        )
        self.assertTrue(any("ca. 15 min" in item for item in result.warnings))

    def test_stale_entry_signal_is_expired(self) -> None:
        context = self._context(extra_1m_candles=5)
        result = self._validate(context)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.EXPIRED)
        self.assertTrue(
            any("Alter des 1m-Entry-Signals" in item for item in result.failed_checks)
        )
        self.assertNotEqual(self._state(context, result).status, SetupState.TRADE_READY)

    def test_entry_fvg_not_owned_by_active_sequence(self) -> None:
        context = self._context()
        context["entry"] = replace(
            context["entry"],
            parent_sequence_id="OTHER-SEQUENCE",
        )
        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertTrue(
            any(
                "gehört nicht zur aktiven Sequence-ID" in item
                for item in result.failed_checks
            )
        )

    def test_execution_stop_already_violated(self) -> None:
        context = self._context()
        context["risk"] = replace(
            context["risk"],
            stop_loss=99.5,
            risk_points=0.5,
            take_profit=101.5,
            reward_points=1.5,
            risk_reward_ratio=3.0,
        )
        context["target"] = replace(
            context["target"],
            stop_loss=99.5,
            take_profit=101.5,
            risk_points=0.5,
            reward_points=1.5,
            risk_reward_ratio=3.0,
        )
        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertTrue(
            any(
                "Execution-Stop wurde bereits berührt" in item
                for item in result.failed_checks
            )
        )

    def test_target_already_reached(self) -> None:
        context = self._context()
        trigger = self.BASE + 62 * 60_000
        context["entry"] = replace(context["entry"], entry_timestamp=trigger)
        candles = list(context["memory"].get_timeframe("1m").candles)
        candle = candles[63]
        candles[63] = replace(candle, high=116.0)
        context["memory"].get_timeframe("1m").candles = tuple(candles)
        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertTrue(
            any("Ziel wurde bereits erreicht" in item for item in result.failed_checks)
        )

    def test_stop_is_too_tight_relative_to_atr(self) -> None:
        context = self._context()
        context["risk"] = replace(
            context["risk"],
            stop_loss=99.0,
            risk_points=1.0,
            take_profit=115.0,
            reward_points=15.0,
            risk_reward_ratio=15.0,
        )
        context["target"] = replace(
            context["target"],
            stop_loss=99.0,
            risk_points=1.0,
            risk_reward_ratio=15.0,
        )
        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertTrue(any("unter 0.50 ATR" in item for item in result.failed_checks))

    def test_net_rr_below_minimum_after_costs(self) -> None:
        context = self._context()
        expensive_engine = TradePlanValidationEngine(
            replace(
                self.engine.config,
                fee_rate_per_side=0.01,
                spread_rate=0.005,
                slippage_rate_per_side=0.005,
            )
        )
        result = expensive_engine.validate(
            memory=context["memory"],
            decision=context["decision"],
            sequence_result=context["sequence"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
        )

        self.assertGreater(result.gross_rr, 2.0)
        self.assertLess(result.net_rr, 2.0)
        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertTrue(any("Netto-RR" in item for item in result.failed_checks))

    def test_setup_invalidation_sets_invalidated_state(self) -> None:
        context = self._context()
        candles = list(context["memory"].get_timeframe("1m").candles)
        candle = candles[61]
        candles[61] = replace(candle, low=89.0)
        context["memory"].get_timeframe("1m").candles = tuple(candles)
        result = self._validate(context)

        self.assertEqual(result.status, ValidationStatus.INVALIDATED)
        self.assertFalse(result.is_valid)
        self.assertTrue(
            any("vollständig ungültig" in item for item in result.failed_checks)
        )
        state = self._state(context, result)
        self.assertEqual(state.status, SetupState.INVALIDATED)
        self.assertTrue(state.invalidation_active)
        self.assertTrue(state.reasons[0].startswith("Invalidation:"))

    def _validate(self, context):
        return self.engine.validate(
            memory=context["memory"],
            decision=context["decision"],
            sequence_result=context["sequence"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
        )

    @staticmethod
    def _state(context, validation):
        return SetupStateEngine(minimum_rr=2.0).evaluate(
            decision=context["decision"],
            sequence_result=context["sequence"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
            validation_result=validation,
        )

    def _context(self, *, extra_1m_candles: int = 0):
        direction = TradeDirection.LONG
        memory = MarketMemory("TEST-USDT")
        candles_15m = tuple(
            Candle(
                self.BASE + index * 15 * 60_000,
                100.0,
                102.0,
                98.0,
                100.0,
                1.0,
            )
            for index in range(7)
        )
        candles_5m = tuple(
            Candle(
                self.BASE + index * 5 * 60_000,
                100.0,
                102.0,
                98.0,
                100.0,
                1.0,
            )
            for index in range(15)
        )
        last_1m_index = 64 + extra_1m_candles
        candles_1m = tuple(
            Candle(
                self.BASE + index * 60_000,
                100.0,
                101.0,
                99.0,
                100.0,
                1.0,
            )
            for index in range(last_1m_index + 1)
        )
        sweep_timestamp = candles_15m[2].timestamp
        bos_timestamp = candles_15m[3].timestamp
        fvg_timestamp = candles_15m[4].timestamp
        entry_fvg_timestamp = self.BASE + 62 * 60_000
        entry_timestamp = self.BASE + 64 * 60_000

        sweep = LiquiditySweep(
            sweep_type=SweepType.SELL_SIDE,
            swing_price=92.0,
            candle_high=101.0,
            candle_low=90.0,
            candle_close=95.0,
            timestamp=sweep_timestamp,
            reason="test",
        )
        bos = BreakOfStructure(
            bos_type=BOSType.BULLISH,
            broken_level=101.0,
            candle_close=102.0,
            timestamp=bos_timestamp,
            swing_timestamp=sweep_timestamp,
            reason="test",
        )
        parent_fvg = FairValueGap(
            fvg_type=FVGType.BULLISH,
            start_timestamp=candles_15m[2].timestamp,
            confirmation_timestamp=fvg_timestamp,
            lower_bound=99.0,
            upper_bound=101.0,
            middle=100.0,
            size=2.0,
            is_filled=False,
        )
        sequence_id = SetupSequenceResult(
            status=SequenceStatus.VALID,
            direction=direction,
            timeframe="15m",
            sequence_valid=True,
            sweep=sweep,
            bos=bos,
            fvg=parent_fvg,
            sweep_timestamp=sweep_timestamp,
            bos_timestamp=bos_timestamp,
            fvg_timestamp=fvg_timestamp,
            missing_steps=(),
            reason="test",
        ).resolve_sequence_id(memory.symbol)
        sequence = SetupSequenceResult(
            status=SequenceStatus.VALID,
            direction=direction,
            timeframe="15m",
            sequence_valid=True,
            sweep=sweep,
            bos=bos,
            fvg=parent_fvg,
            sweep_timestamp=sweep_timestamp,
            bos_timestamp=bos_timestamp,
            fvg_timestamp=fvg_timestamp,
            missing_steps=(),
            reason="test",
            sequence_id=sequence_id,
        )
        entry_fvg = FairValueGap(
            fvg_type=FVGType.BULLISH,
            start_timestamp=self.BASE + 60 * 60_000,
            confirmation_timestamp=entry_fvg_timestamp,
            lower_bound=99.0,
            upper_bound=101.0,
            middle=100.0,
            size=2.0,
            is_filled=False,
        )
        memory.update_timeframe(
            "15m",
            candles=candles_15m,
            liquidity_sweeps=(sweep,),
            structure_breaks=(bos,),
            fair_value_gaps=(parent_fvg,),
        )
        memory.update_timeframe("5m", candles=candles_5m)
        memory.update_timeframe(
            "1m",
            candles=candles_1m,
            fair_value_gaps=(entry_fvg,),
        )
        decision = DecisionResult(
            direction=direction,
            confidence=100,
            grade=SetupGrade.A_PLUS,
            trade_allowed=True,
            reasons=("test",),
            missing_conditions=(),
        )
        entry = EntryResult(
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
            parent_sequence_id=sequence_id,
            entry_model=EntryModel.MITIGATION,
            entry_fvg_timestamp=entry_fvg_timestamp,
            entry_timestamp=entry_timestamp,
        )
        risk = RiskPlan(
            status=RiskStatus.READY,
            direction=direction,
            entry=100.0,
            stop_loss=95.0,
            take_profit=115.0,
            risk_points=5.0,
            reward_points=15.0,
            risk_reward_ratio=3.0,
            reason="test",
            stop_method=StopMethod.LOWER_TIMEFRAME_SWING_1M,
            dynamic_target=115.0,
            dynamic_reward_points=15.0,
            dynamic_risk_reward_ratio=3.0,
        )
        target = TakeProfitResult(
            status=TakeProfitStatus.VALID,
            direction=direction,
            timeframe="15m",
            target_type=TakeProfitTargetType.SWING_LIQUIDITY,
            entry_price=100.0,
            stop_loss=95.0,
            take_profit=115.0,
            target_timestamp=None,
            risk_points=5.0,
            reward_points=15.0,
            risk_reward_ratio=3.0,
            candidate_count=1,
            target_ready=True,
            reason="test",
        )
        return {
            "memory": memory,
            "decision": decision,
            "sequence": sequence,
            "entry": entry,
            "risk": risk,
            "target": target,
        }


if __name__ == "__main__":
    unittest.main()
