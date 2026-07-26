import unittest
from types import SimpleNamespace

from engine.atlas_engine import AtlasEngine
from engine.decision import DecisionResult, SetupGrade, TradeDirection
from engine.entry import EntryResult, EntryStatus
from engine.memory.market_memory import MarketMemory
from engine.mentor import MentorEngine
from engine.risk import RiskPlan, RiskStatus
from engine.setup_sequence import SequenceStatus, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateEngine
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)


class MentorEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mentor = MentorEngine()
        self.state_engine = SetupStateEngine(minimum_rr=2.0)

    def test_long_setup_is_explained_without_prediction(self) -> None:
        result = self._build_directional_mentor(TradeDirection.LONG)
        report = result.render()

        self.assertIn("🟡 ARMED", result.setup_status)
        self.assertIn("Sell-Side Sweep", report)
        self.assertIn("bullish BOS", report)
        self.assertIn("Die aktuelle Evidenz bevorzugt Long", result.conclusion)
        self.assertNotIn("wird steigen", report.lower())
        self.assertFalse(result.warnings)

    def test_short_setup_is_explained_without_prediction(self) -> None:
        result = self._build_directional_mentor(TradeDirection.SHORT)
        report = result.render()

        self.assertIn("🟡 ARMED", result.setup_status)
        self.assertIn("Buy-Side Sweep", report)
        self.assertIn("bearish BOS", report)
        self.assertIn("Die aktuelle Evidenz bevorzugt Short", result.conclusion)
        self.assertNotIn("wird fallen", report.lower())
        self.assertFalse(result.warnings)

    def test_waiting_setup_emphasizes_patience(self) -> None:
        direction = TradeDirection.SHORT
        memory = self._memory(direction)
        decision = self._decision(direction, allowed=False)
        sequence = self._sequence(direction, valid=False, completed_steps=1)
        state = self.state_engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )

        result = self.mentor.explain(
            memory=memory,
            decision=decision,
            sequence_result=sequence,
            setup_state=state,
            entry_plan=None,
            risk_plan=None,
            target_plan=None,
        )

        self.assertEqual(state.status, SetupState.SEQUENCE_FORMING)
        self.assertTrue(any("abwarten" in item for item in result.user_actions))
        self.assertTrue(any("Market-Entry" in item for item in result.avoid_actions))

    def test_no_setup_recommends_observation_instead_of_action(self) -> None:
        memory = MarketMemory(symbol="TEST-USDT")
        state = self.state_engine.evaluate(
            decision=None,
            sequence_result=None,
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )
        result = self.mentor.explain(
            memory=memory,
            decision=None,
            sequence_result=None,
            setup_state=state,
            entry_plan=None,
            risk_plan=None,
            target_plan=None,
        )
        report = result.render()

        self.assertIn("NO_SETUP", result.setup_status)
        self.assertIn("kein belastbares Setup", result.conclusion)
        headings = (
            "Aktueller Setup-Status:",
            "Was Atlas gerade sieht:",
            "Warum das wichtig ist:",
            "Was noch fehlt:",
            "Was als Nächstes passieren muss:",
            "Invalidation:",
            "Was der Nutzer jetzt tun sollte:",
            "Was der Nutzer vermeiden sollte:",
            "Lernpunkt des Setups:",
            "Kurzes Fazit:",
        )
        for heading in headings:
            self.assertIn(heading, report)

    def test_atlas_exposes_an_initial_mentor_report(self) -> None:
        atlas = AtlasEngine("TEST-USDT")

        self.assertIn("ATLAS MENTOR", atlas.mentor_report())
        self.assertIn("NO_SETUP", atlas.mentor_report())

    def test_direction_contradictions_are_reported_as_warning(self) -> None:
        memory = self._memory(TradeDirection.LONG)
        decision = self._decision(TradeDirection.LONG, allowed=True)
        sequence = self._sequence(TradeDirection.SHORT, valid=True)
        entry = self._entry(TradeDirection.LONG, ready=True)
        risk = self._risk(TradeDirection.LONG)
        target = self._target(TradeDirection.SHORT)
        state = self.state_engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=entry,
            risk_plan=risk,
            take_profit_result=target,
        )
        result = self.mentor.explain(
            memory=memory,
            decision=decision,
            sequence_result=sequence,
            setup_state=state,
            entry_plan=entry,
            risk_plan=risk,
            target_plan=target,
        )
        report = result.render()

        self.assertTrue(result.warnings)
        self.assertTrue(any("Richtungswiderspruch" in item for item in result.warnings))
        self.assertIn("Warnungen:", report)
        self.assertIn("Keine Trade-Bereitschaft", result.conclusion)

    def test_invalidation_overrides_readiness_without_false_warning(self) -> None:
        direction = TradeDirection.SHORT
        memory = self._memory(direction)
        decision = self._decision(direction, allowed=True)
        sequence = self._sequence(direction, valid=True)
        entry = self._entry(direction, ready=True)
        risk = self._risk(direction)
        target = self._target(direction)
        reason = "Preis schloss über dem definierten Invalidationslevel."
        state = self.state_engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=entry,
            risk_plan=risk,
            take_profit_result=target,
            invalidation_reason=reason,
        )
        result = self.mentor.explain(
            memory=memory,
            decision=decision,
            sequence_result=sequence,
            setup_state=state,
            entry_plan=entry,
            risk_plan=risk,
            target_plan=target,
        )

        self.assertEqual(state.status, SetupState.INVALIDATED)
        self.assertIn(reason, result.invalidation)
        self.assertFalse(result.warnings)

    def _build_directional_mentor(self, direction: TradeDirection):
        memory = self._memory(direction)
        decision = self._decision(direction, allowed=True)
        sequence = self._sequence(direction, valid=True)
        entry = self._entry(direction, ready=False)
        risk = self._risk(direction, ready=False)
        target = self._target(direction, ready=False)
        state = self.state_engine.evaluate(
            decision=decision,
            sequence_result=sequence,
            entry_result=entry,
            risk_plan=risk,
            take_profit_result=target,
        )
        return self.mentor.explain(
            memory=memory,
            decision=decision,
            sequence_result=sequence,
            setup_state=state,
            entry_plan=entry,
            risk_plan=risk,
            target_plan=target,
        )

    @staticmethod
    def _memory(direction: TradeDirection) -> MarketMemory:
        trend = "bullish" if direction == TradeDirection.LONG else "bearish"
        memory = MarketMemory(symbol="TEST-USDT")
        memory.get_timeframe("4H").bias = SimpleNamespace(
            bias=SimpleNamespace(value=trend)
        )
        memory.get_timeframe("15m").structure = SimpleNamespace(
            trend=SimpleNamespace(value=trend)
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
            confidence=95 if allowed else 60,
            grade=SetupGrade.A_PLUS if allowed else SetupGrade.C,
            trade_allowed=allowed,
            reasons=("Richtungsevidenz vorhanden.",),
            missing_conditions=() if allowed else ("Bestätigung fehlt.",),
        )

    @staticmethod
    def _sequence(
        direction: TradeDirection,
        *,
        valid: bool,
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
            sweep_timestamp=100 if sweep is not None else None,
            bos_timestamp=200 if bos is not None else None,
            fvg_timestamp=300 if fvg is not None else None,
            missing_steps=() if valid else ("Nächster Sequenzschritt",),
            reason="Sequenz gültig." if valid else "Sequenz noch unvollständig.",
        )

    @staticmethod
    def _entry(
        direction: TradeDirection,
        *,
        ready: bool,
    ) -> EntryResult:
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
        ready: bool = True,
    ) -> RiskPlan:
        return RiskPlan(
            status=RiskStatus.READY if ready else RiskStatus.PREVIEW,
            direction=direction,
            entry=100.0,
            stop_loss=90.0 if direction == TradeDirection.LONG else 110.0,
            take_profit=120.0 if direction == TradeDirection.LONG else 80.0,
            risk_points=10.0,
            reward_points=20.0,
            risk_reward_ratio=2.0,
            reason="Risk-Plan gültig.",
        )

    @staticmethod
    def _target(
        direction: TradeDirection,
        *,
        ready: bool = True,
    ) -> TakeProfitResult:
        return TakeProfitResult(
            status=(TakeProfitStatus.VALID if ready else TakeProfitStatus.PREVIEW),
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
            target_ready=ready,
            reason="Target-Plan gültig.",
        )


if __name__ == "__main__":
    unittest.main()
