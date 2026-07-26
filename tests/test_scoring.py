import unittest
from types import SimpleNamespace

from engine.decision import (
    DecisionEngine,
    DecisionResult,
    SetupGrade,
    TradeDirection,
)
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.mentor import MentorEngine
from engine.report import ReportEngine
from engine.risk import RiskPlan, RiskStatus, StopMethod
from engine.scoring import ScoringEngine
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateEngine
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import ValidationResult, ValidationStatus


class ScoringEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scoring = ScoringEngine(minimum_rr=2.0)
        self.state_engine = SetupStateEngine(minimum_rr=2.0)

    def test_clean_trade_ready_setup_scores_all_dimensions_at_100(self) -> None:
        context = self._context(TradeDirection.SHORT, entry_ready=True)
        scorecard = self._score(context)

        self.assertEqual(scorecard.direction_confidence.points, 100)
        self.assertEqual(scorecard.setup_quality.points, 100)
        self.assertEqual(scorecard.trade_readiness.points, 100)
        self.assertEqual(scorecard.conflict_penalty.points, 0)
        for dimension in (
            scorecard.direction_confidence,
            scorecard.setup_quality,
            scorecard.trade_readiness,
            scorecard.conflict_penalty,
        ):
            self.assertGreaterEqual(dimension.points, 0)
            self.assertLessEqual(dimension.points, 100)
            self.assertTrue(dimension.explanation)

    def test_missing_entry_keeps_direction_but_strongly_reduces_readiness(self) -> None:
        ready = self._context(TradeDirection.LONG, entry_ready=True)
        armed = self._context(TradeDirection.LONG, entry_ready=False)

        ready_scores = self._score(ready)
        armed_scores = self._score(armed)

        self.assertEqual(
            ready_scores.direction_confidence.points,
            armed_scores.direction_confidence.points,
        )
        self.assertEqual(
            ready_scores.setup_quality.points,
            armed_scores.setup_quality.points,
        )
        self.assertEqual(armed["state"].status, SetupState.ARMED)
        self.assertLessEqual(armed_scores.trade_readiness.points, 25)
        self.assertGreaterEqual(
            ready_scores.trade_readiness.points - armed_scores.trade_readiness.points,
            50,
        )

    def test_neutral_15m_trend_reduces_only_setup_quality_dimension(self) -> None:
        aligned = self._context(TradeDirection.SHORT, entry_ready=False)
        neutral = self._context(
            TradeDirection.SHORT,
            entry_ready=False,
            trend="neutral",
        )

        aligned_scores = self._score(aligned)
        neutral_scores = self._score(neutral)

        self.assertEqual(aligned_scores.setup_quality.points, 100)
        self.assertEqual(neutral_scores.setup_quality.points, 90)
        self.assertTrue(
            any(
                "Neutraler 15m-Trend" in factor
                for factor in neutral_scores.setup_quality.negative_factors
            )
        )

    def test_invalid_event_order_strongly_reduces_setup_quality(self) -> None:
        clean = self._context(TradeDirection.LONG, entry_ready=False)
        invalid = self._context(
            TradeDirection.LONG,
            entry_ready=False,
            sequence_valid=False,
            timestamps=(300, 200, 100),
        )

        clean_quality = self._score(clean).setup_quality
        invalid_quality = self._score(invalid).setup_quality

        self.assertGreaterEqual(clean_quality.points - invalid_quality.points, 40)
        self.assertTrue(
            any(
                "Reihenfolge Sweep → BOS → FVG" in factor
                for factor in invalid_quality.negative_factors
            )
        )

    def test_rr_below_minimum_blocks_trade_ready_and_is_reported(self) -> None:
        context = self._context(
            TradeDirection.LONG,
            entry_ready=True,
            rr=1.5,
        )
        scorecard = self._score(context)

        self.assertEqual(context["state"].status, SetupState.ENTRY_READY)
        self.assertFalse(context["state"].minimum_rr_met)
        self.assertLess(scorecard.trade_readiness.points, 100)
        self.assertTrue(
            any(
                "TRADE_READY ist gesperrt" in factor
                for factor in scorecard.trade_readiness.negative_factors
            )
        )

    def test_direction_conflict_creates_central_penalty(self) -> None:
        context = self._context(TradeDirection.LONG, entry_ready=True)
        context["target"] = self._target(
            TradeDirection.SHORT,
            ready=True,
            rr=2.0,
        )
        context["state"] = self.state_engine.evaluate(
            decision=context["decision"],
            sequence_result=context["sequence"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
        )

        scorecard = self._score(context)

        self.assertGreaterEqual(scorecard.conflict_penalty.points, 40)
        self.assertTrue(
            any(
                "Richtungswiderspruch" in factor
                for factor in scorecard.conflict_penalty.negative_factors
            )
        )
        self.assertLess(scorecard.direction_confidence.points, 100)

    def test_scorecard_is_integrated_in_decision_state_report_and_mentor(self) -> None:
        context = self._context(TradeDirection.SHORT, entry_ready=False)
        empty_long = self._sequence(
            TradeDirection.LONG,
            valid=False,
            timestamps=(None, None, None),
            completed_steps=0,
        )
        decision = DecisionEngine().evaluate(
            context["memory"],
            long_sequence=empty_long,
            short_sequence=context["sequence"],
        )
        self.assertIsNotNone(decision.scorecard)

        context["decision"] = decision
        context["state"] = self.state_engine.evaluate(
            decision=decision,
            sequence_result=context["sequence"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
        )
        scorecard = self._score(context)
        state = self.state_engine.attach_scorecard(context["state"], scorecard)

        self.assertEqual(
            state.direction_confidence,
            scorecard.direction_confidence.points,
        )
        self.assertEqual(state.setup_quality, scorecard.setup_quality.points)
        self.assertEqual(state.trade_readiness, scorecard.trade_readiness.points)

        report = ReportEngine().build(
            memory=context["memory"],
            decision=decision,
            risk_plan=context["risk"],
            entry_result=context["entry"],
            sequence_result=context["sequence"],
            take_profit_result=context["target"],
            setup_state=state,
            scorecard=scorecard,
        )
        self.assertIn("Direction Evidence Score: 100 %", report)
        self.assertIn("Setup Quality Score: 100 %", report)
        self.assertIn("Trade Readiness Score: 25 %", report)
        self.assertIn("Positive Faktoren:", report)
        self.assertIn("Negative Faktoren:", report)
        self.assertIn("keine Gewinnwahrscheinlichkeit", report)
        self.assertNotIn("Direction Confidence:", report)
        self.assertNotIn("\nConfidence:\n", report)

        mentor = MentorEngine().explain(
            memory=context["memory"],
            decision=decision,
            sequence_result=context["sequence"],
            setup_state=state,
            entry_plan=context["entry"],
            risk_plan=context["risk"],
            target_plan=context["target"],
            scorecard=scorecard,
        )
        self.assertIn("100%", mentor.direction_confidence)
        self.assertIn("25%", mentor.trade_readiness)
        self.assertIn("Finaler 1m-Entry-Trigger fehlt", mentor.trade_readiness)

    def _score(self, context):
        return self.scoring.evaluate(
            memory=context["memory"],
            decision=context["decision"],
            sequence_result=context["sequence"],
            setup_state=context["state"],
            entry_result=context["entry"],
            risk_plan=context["risk"],
            take_profit_result=context["target"],
            validation_result=context["validation"],
        )

    def _context(
        self,
        direction: TradeDirection,
        *,
        entry_ready: bool,
        trend: str | None = None,
        sequence_valid: bool = True,
        timestamps=(100, 200, 300),
        rr: float = 2.0,
    ):
        expected = "bullish" if direction == TradeDirection.LONG else "bearish"
        memory = MarketMemory(symbol="TEST-USDT")
        memory.get_timeframe("4H").bias = SimpleNamespace(
            bias=SimpleNamespace(value=expected)
        )
        memory.get_timeframe("15m").structure = SimpleNamespace(
            trend=SimpleNamespace(value=trend or expected)
        )
        decision = DecisionResult(
            direction=direction,
            confidence=100,
            grade=SetupGrade.A_PLUS,
            trade_allowed=True,
            reasons=(
                "4H-Bias bestätigt.",
                "15m-Struktur bestätigt.",
                "Setup-Sequenz bestätigt.",
            ),
            missing_conditions=(),
        )
        sequence = self._sequence(
            direction,
            valid=sequence_valid,
            timestamps=timestamps,
        )
        entry = self._entry(direction, ready=entry_ready)
        risk = self._risk(direction, ready=entry_ready, rr=rr)
        target = self._target(direction, ready=entry_ready, rr=rr)
        state = self.state_engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=entry,
            risk_plan=risk,
            take_profit_result=target,
            validation_result=self._validation(entry_ready=entry_ready, rr=rr),
        )
        return {
            "memory": memory,
            "decision": decision,
            "sequence": sequence,
            "entry": entry,
            "risk": risk,
            "target": target,
            "state": state,
            "validation": self._validation(entry_ready=entry_ready, rr=rr),
        }

    @staticmethod
    def _validation(*, entry_ready: bool, rr: float) -> ValidationResult:
        is_valid = entry_ready and rr >= 2.0
        return ValidationResult(
            is_valid=is_valid,
            status=(ValidationStatus.VALID if is_valid else ValidationStatus.INVALID),
            passed_checks=("test",) if is_valid else (),
            failed_checks=() if is_valid else ("Validierung unvollständig.",),
            warnings=(),
            sequence_id="test-sequence",
            entry_model=EntryModel.MITIGATION if entry_ready else EntryModel.NONE,
            signal_age=None,
            gross_rr=rr,
            net_rr=rr,
            execution_stop=90.0,
            setup_invalidation=89.0,
        )

    @staticmethod
    def _sequence(
        direction: TradeDirection,
        *,
        valid: bool,
        timestamps,
        completed_steps: int = 3,
    ) -> SetupSequenceResult:
        bullish = direction == TradeDirection.LONG
        sweep = (
            SimpleNamespace(
                sweep_type=SimpleNamespace(value="sell_side" if bullish else "buy_side")
            )
            if completed_steps >= 1
            else None
        )
        bos = (
            SimpleNamespace(
                bos_type=SimpleNamespace(value="bullish" if bullish else "bearish")
            )
            if completed_steps >= 2
            else None
        )
        fvg = (
            SimpleNamespace(
                fvg_type=SimpleNamespace(value="bullish" if bullish else "bearish"),
                is_filled=False,
                lower_bound=99.0,
                upper_bound=101.0,
                middle=100.0,
            )
            if completed_steps >= 3
            else None
        )
        return SetupSequenceResult(
            status=SequenceStatus.VALID if valid else SequenceStatus.INCOMPLETE,
            direction=direction,
            timeframe="15m",
            sequence_valid=valid,
            sweep=sweep,
            bos=bos,
            fvg=fvg,
            sweep_timestamp=timestamps[0],
            bos_timestamp=timestamps[1],
            fvg_timestamp=timestamps[2],
            missing_steps=() if valid else ("Gültige Reihenfolge",),
            reason="Sequenz gültig." if valid else "Reihenfolge ungültig.",
        )

    @staticmethod
    def _entry(direction: TradeDirection, *, ready: bool) -> EntryResult:
        return EntryResult(
            status=EntryStatus.READY if ready else EntryStatus.NOT_AVAILABLE,
            direction=direction,
            timeframe="1m",
            entry_price=100.0 if ready else None,
            zone_lower=99.0 if ready else None,
            zone_upper=101.0 if ready else None,
            current_price=100.0,
            price_inside_zone=ready,
            confirmation_required=not ready,
            entry_ready=ready,
            reason="Entry bestätigt." if ready else "1m-Entry fehlt.",
        )

    @staticmethod
    def _risk(
        direction: TradeDirection,
        *,
        ready: bool,
        rr: float,
    ) -> RiskPlan:
        long_setup = direction == TradeDirection.LONG
        target = 100.0 + 10.0 * rr if long_setup else 100.0 - 10.0 * rr
        return RiskPlan(
            status=RiskStatus.READY if ready else RiskStatus.PREVIEW,
            direction=direction,
            entry=100.0,
            stop_loss=90.0 if long_setup else 110.0,
            take_profit=target,
            risk_points=10.0,
            reward_points=10.0 * rr,
            risk_reward_ratio=rr,
            reason="Risk vollständig." if ready else "Risk-Vorschau.",
            stop_method=StopMethod.SEQUENCE_SWEEP_EXTREME,
        )

    @staticmethod
    def _target(
        direction: TradeDirection,
        *,
        ready: bool,
        rr: float,
    ) -> TakeProfitResult:
        long_setup = direction == TradeDirection.LONG
        target = 100.0 + 10.0 * rr if long_setup else 100.0 - 10.0 * rr
        return TakeProfitResult(
            status=TakeProfitStatus.VALID if ready else TakeProfitStatus.PREVIEW,
            direction=direction,
            timeframe="15m",
            target_type=TakeProfitTargetType.MINIMUM_RR_FALLBACK,
            entry_price=100.0,
            stop_loss=90.0 if long_setup else 110.0,
            take_profit=target,
            target_timestamp=None,
            risk_points=10.0,
            reward_points=10.0 * rr,
            risk_reward_ratio=rr,
            candidate_count=0,
            target_ready=ready,
            reason="Target vollständig." if ready else "Target-Vorschau.",
        )


if __name__ == "__main__":
    unittest.main()
