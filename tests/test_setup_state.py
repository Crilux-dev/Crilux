import unittest
from types import SimpleNamespace

from engine.atlas_engine import AtlasEngine
from engine.brain import AtlasBrain
from engine.decision import (
    DecisionResult,
    SetupGrade,
    TradeDirection,
)
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.report import ReportEngine
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateEngine
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import ValidationResult, ValidationStatus


class SetupStateEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SetupStateEngine(minimum_rr=2.0)

    def test_no_setup(self) -> None:
        result = self.engine.evaluate(
            decision=None,
            sequence_result=None,
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )
        self.assertEqual(result.status, SetupState.NO_SETUP)
        self.assertEqual(result.direction, TradeDirection.NONE)

    def test_atlas_starts_with_an_explicit_no_setup_state(self) -> None:
        atlas = AtlasEngine("TEST-USDT")

        self.assertEqual(
            atlas.last_setup_state.status,
            SetupState.NO_SETUP,
        )

    def test_observing(self) -> None:
        result = self.engine.evaluate(
            decision=self._decision(
                TradeDirection.LONG,
                allowed=False,
            ),
            sequence_result=self._sequence(
                TradeDirection.LONG,
                valid=False,
                completed_steps=0,
            ),
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )
        self.assertEqual(result.status, SetupState.OBSERVING)

    def test_sequence_forming(self) -> None:
        result = self.engine.evaluate(
            decision=self._decision(
                TradeDirection.SHORT,
                allowed=False,
            ),
            sequence_result=self._sequence(
                TradeDirection.SHORT,
                valid=False,
                completed_steps=1,
            ),
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )
        self.assertEqual(result.status, SetupState.SEQUENCE_FORMING)

    def test_preview_risk_plan_without_entry_is_only_armed(self) -> None:
        direction = TradeDirection.SHORT
        preview_risk = self._risk(direction, valid=True)
        preview_risk = RiskPlan(
            **{
                **preview_risk.__dict__,
                "status": RiskStatus.PREVIEW,
            }
        )
        preview_target = self._take_profit(direction, valid=True)
        preview_target = TakeProfitResult(
            **{
                **preview_target.__dict__,
                "status": TakeProfitStatus.PREVIEW,
                "target_ready": False,
            }
        )
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=False),
            risk_plan=preview_risk,
            take_profit_result=preview_target,
        )
        self.assertEqual(result.status, SetupState.ARMED)
        self.assertFalse(result.risk_plan_valid)
        self.assertFalse(result.entry_confirmed)
        self.assertEqual(
            result.next_required_condition,
            "Passendes offenes bearish 1m-FVG nach der 15m-Sequenz",
        )

    def test_entry_ready(self) -> None:
        direction = TradeDirection.LONG
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=True),
            risk_plan=self._risk(direction, valid=False),
            take_profit_result=self._take_profit(
                direction,
                valid=False,
            ),
        )
        self.assertEqual(result.status, SetupState.ENTRY_READY)
        self.assertTrue(result.entry_confirmed)
        self.assertFalse(result.risk_plan_valid)

    def test_armed_reports_the_real_blocker_when_entry_zone_exists(self) -> None:
        direction = TradeDirection.SHORT
        waiting_entry = EntryResult(
            status=EntryStatus.WAITING,
            direction=direction,
            timeframe="1m",
            entry_price=100.0,
            zone_lower=99.0,
            zone_upper=101.0,
            current_price=100.0,
            price_inside_zone=True,
            confirmation_required=True,
            entry_ready=False,
            reason="Das höhere Setup ist noch nicht freigegeben.",
        )
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=False),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=waiting_entry,
            risk_plan=self._risk(direction, valid=True),
            take_profit_result=self._take_profit(direction, valid=True),
        )

        self.assertEqual(result.status, SetupState.ARMED)
        self.assertEqual(
            result.next_required_condition,
            "Bestätigung fehlt.",
        )

    def test_trade_ready(self) -> None:
        direction = TradeDirection.LONG
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=True),
            risk_plan=self._risk(direction, valid=True),
            take_profit_result=self._take_profit(
                direction,
                valid=True,
            ),
            validation_result=self._validation(direction),
        )
        self.assertEqual(result.status, SetupState.TRADE_READY)
        self.assertTrue(result.minimum_rr_met)
        self.assertEqual(result.effective_rr, 2.0)
        self.assertIsNone(result.next_required_condition)

    def test_complete_plan_without_validation_cannot_be_trade_ready(self) -> None:
        direction = TradeDirection.SHORT
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=True),
            risk_plan=self._risk(direction, valid=True),
            take_profit_result=self._take_profit(direction, valid=True),
        )

        self.assertEqual(result.status, SetupState.ENTRY_READY)
        self.assertFalse(result.validation_valid)
        self.assertIn("Gültige Tradeplan-Validierung", result.missing_conditions)

    def test_invalidated(self) -> None:
        direction = TradeDirection.SHORT
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=True),
            risk_plan=self._risk(direction, valid=True),
            take_profit_result=self._take_profit(
                direction,
                valid=True,
            ),
            invalidation_reason="Preis schloss über dem Short-Invalidationslevel.",
        )
        self.assertEqual(result.status, SetupState.INVALIDATED)
        self.assertTrue(result.invalidation_active)

    def test_entry_ready_stays_below_trade_ready_when_rr_is_too_low(self) -> None:
        direction = TradeDirection.LONG
        take_profit = self._take_profit(direction, valid=True)
        take_profit = TakeProfitResult(
            **{
                **take_profit.__dict__,
                "take_profit": 115.0,
                "reward_points": 15.0,
                "risk_reward_ratio": 1.5,
            }
        )
        result = self.engine.evaluate(
            decision=self._decision(direction, allowed=True),
            sequence_result=self._sequence(direction, valid=True),
            entry_result=self._entry(direction, ready=True),
            risk_plan=self._risk(direction, valid=True),
            take_profit_result=take_profit,
        )
        self.assertEqual(result.status, SetupState.ENTRY_READY)
        self.assertFalse(result.minimum_rr_met)

    def test_report_and_brain_use_the_central_armed_state(self) -> None:
        direction = TradeDirection.SHORT
        decision = self._decision(direction, allowed=True)
        sequence = self._sequence(direction, valid=True)
        entry = self._entry(direction, ready=False)
        risk = self._risk(direction, valid=True)
        take_profit = self._take_profit(direction, valid=True)
        state = self.engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=entry,
            risk_plan=risk,
            take_profit_result=take_profit,
        )

        report_text = ReportEngine._format_setup_state(state)
        self.assertIn("🟡 ARMED", report_text)
        self.assertIn(state.meaning, report_text)
        self.assertIn(state.next_required_condition, report_text)

        memory = MarketMemory(symbol="TEST-USDT")
        memory.get_timeframe("4H").bias = SimpleNamespace(
            bias=SimpleNamespace(value="bearish")
        )
        memory.get_timeframe("15m").structure = SimpleNamespace(
            trend=SimpleNamespace(value="bearish")
        )
        brain_result = AtlasBrain().think(
            memory=memory,
            decision=decision,
            risk_plan=risk,
            entry_result=entry,
            sequence_result=sequence,
            take_profit_result=take_profit,
            setup_state=state,
        )
        self.assertIs(brain_result.setup_state, state)
        self.assertTrue(any("ARMED" in item for item in brain_result.market_summary))
        self.assertIn(
            state.next_required_condition,
            brain_result.next_steps,
        )
        self.assertIn("gültige SHORT-Idee", brain_result.conclusion)
        self.assertIn("noch nicht tradebereit", brain_result.conclusion)
        self.assertNotIn("kein vollständiges Setup", brain_result.conclusion)

    @staticmethod
    def _decision(
        direction: TradeDirection,
        *,
        allowed: bool,
    ) -> DecisionResult:
        return DecisionResult(
            direction=direction,
            confidence=100 if allowed else 25,
            grade=SetupGrade.A_PLUS if allowed else SetupGrade.NO_TRADE,
            trade_allowed=allowed,
            reasons=("Erste Marktbedingung bestätigt.",),
            missing_conditions=() if allowed else ("Bestätigung fehlt.",),
        )

    @staticmethod
    def _sequence(
        direction: TradeDirection,
        *,
        valid: bool,
        completed_steps: int = 3,
    ) -> SetupSequenceResult:
        markers = [object() for _ in range(completed_steps)]
        return SetupSequenceResult(
            status=(SequenceStatus.VALID if valid else SequenceStatus.INCOMPLETE),
            direction=direction,
            timeframe="15m",
            sequence_valid=valid,
            sweep=markers[0] if completed_steps >= 1 else None,
            bos=markers[1] if completed_steps >= 2 else None,
            fvg=markers[2] if completed_steps >= 3 else None,
            sweep_timestamp=100 if completed_steps >= 1 else None,
            bos_timestamp=200 if completed_steps >= 2 else None,
            fvg_timestamp=300 if completed_steps >= 3 else None,
            missing_steps=("Nächster Sequenzschritt",) if not valid else (),
            reason=("Sequenz gültig." if valid else "Sequenz noch unvollständig."),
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
            entry_price=100.0 if ready else None,
            zone_lower=99.0 if ready else None,
            zone_upper=101.0 if ready else None,
            current_price=100.0,
            price_inside_zone=ready,
            confirmation_required=not ready,
            entry_ready=ready,
            reason=(
                "Entry bestätigt."
                if ready
                else "Kein passendes offenes 1m-FVG vorhanden."
            ),
        )

    @staticmethod
    def _risk(
        direction: TradeDirection,
        *,
        valid: bool,
    ) -> RiskPlan:
        return RiskPlan(
            status=RiskStatus.READY if valid else RiskStatus.NOT_AVAILABLE,
            direction=direction,
            entry=100.0 if valid else None,
            stop_loss=(
                90.0
                if valid and direction == TradeDirection.LONG
                else 110.0 if valid else None
            ),
            take_profit=(
                120.0
                if valid and direction == TradeDirection.LONG
                else 80.0 if valid else None
            ),
            risk_points=10.0 if valid else None,
            reward_points=20.0 if valid else None,
            risk_reward_ratio=2.0 if valid else None,
            reason="Risk gültig." if valid else "Risk fehlt.",
        )

    @staticmethod
    def _take_profit(
        direction: TradeDirection,
        *,
        valid: bool,
    ) -> TakeProfitResult:
        target = 120.0 if direction == TradeDirection.LONG else 80.0
        return TakeProfitResult(
            status=TakeProfitStatus.VALID if valid else TakeProfitStatus.NOT_AVAILABLE,
            direction=direction,
            timeframe="15m",
            target_type=(
                TakeProfitTargetType.SWING_LIQUIDITY
                if valid
                else TakeProfitTargetType.NONE
            ),
            entry_price=100.0 if valid else None,
            stop_loss=(
                90.0
                if valid and direction == TradeDirection.LONG
                else 110.0 if valid else None
            ),
            take_profit=target if valid else None,
            target_timestamp=50 if valid else None,
            risk_points=10.0 if valid else None,
            reward_points=20.0 if valid else None,
            risk_reward_ratio=2.0 if valid else None,
            candidate_count=1 if valid else 0,
            target_ready=valid,
            reason="TP gültig." if valid else "TP fehlt.",
        )

    @staticmethod
    def _validation(direction: TradeDirection) -> ValidationResult:
        return ValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            passed_checks=("test",),
            failed_checks=(),
            warnings=(),
            sequence_id="test-sequence",
            entry_model=EntryModel.MITIGATION,
            signal_age=None,
            gross_rr=2.0,
            net_rr=2.0,
            execution_stop=(90.0 if direction == TradeDirection.LONG else 110.0),
            setup_invalidation=(89.0 if direction == TradeDirection.LONG else 111.0),
        )


if __name__ == "__main__":
    unittest.main()
