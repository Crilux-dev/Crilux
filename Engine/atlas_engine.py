import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Iterable

from engine.analysis.bias import BiasEngine
from engine.analysis.bos import BOSDetector
from engine.analysis.fvg import FVGDetector, FVGRole
from engine.analysis.liquidity import LiquiditySweepDetector
from engine.analysis.structure import StructureEngine
from engine.backtesting import BacktestEngine, BacktestTradeResult
from engine.brain import AtlasBrain, BrainResult
from engine.configuration import AtlasConfig
from engine.data.health import DataHealthEngine, DataHealthResult
from engine.decision import DecisionEngine, DecisionResult, TradeDirection
from engine.entry import EntryEngine, EntryResult
from engine.journal import JournalEngine, JournalEntry
from engine.lifecycle import LifecycleResult, SetupLifecycleEngine
from engine.market.candle import Candle
from engine.market.loader import CandleLoader
from engine.market.market_data import MarketData
from engine.market.swing_detector import SwingDetector
from engine.memory.market_memory import MarketMemory
from engine.mentor import MentorEngine, MentorResult
from engine.monitoring import EngineHealthEngine, EngineHealthStatus, utc_now_ms
from engine.paper_trading import PaperTrade, PaperTradeStatus, PaperTradingEngine
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingEngine, PositionSizingResult
from engine.report import ReportEngine
from engine.risk import RiskEngine, RiskPlan
from engine.scoring import AtlasScorecard, ScoringEngine
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult
from engine.setup_state import SetupState, SetupStateEngine, SetupStateResult
from engine.take_profit import TakeProfitEngine, TakeProfitResult
from engine.trade_plan_validation import (
    TradePlanValidationEngine,
    ValidationConfig,
    ValidationResult,
)


@dataclass
class AtlasEngine:
    symbol: str
    config: AtlasConfig | None = None

    def __post_init__(self) -> None:
        self.config = self.config or AtlasConfig.load()
        self.loader = CandleLoader(
            timeout_seconds=self.config.data.timeout_seconds,
            only_closed_candles=self.config.strategy.require_closed_candles,
            candle_limit=self.config.data.candle_limit,
            retries=self.config.data.retries,
            retry_backoff_seconds=self.config.data.retry_backoff_seconds,
            cache_enabled=self.config.data.cache_enabled,
            cache_max_age_seconds=self.config.data.cache_max_age_seconds,
        )
        self.data_health_engine = DataHealthEngine()
        self.swing_detector = SwingDetector(left=2, right=2)

        self.bias_engine = BiasEngine()
        self.structure_engine = StructureEngine()
        self.sweep_detector = LiquiditySweepDetector()
        self.bos_detector = BOSDetector()
        self.fvg_detector = FVGDetector()

        self.decision_engine = DecisionEngine()
        self.entry_engine = EntryEngine(require_entry_sweep=True)
        self.setup_sequence_engine = SetupSequenceEngine(
            max_bars_between_steps=max(
                self.config.freshness.max_bars_sweep_to_bos,
                self.config.freshness.max_bars_bos_to_fvg,
            )
        )
        self.setup_state_engine = SetupStateEngine(
            minimum_rr=self.config.strategy.minimum_rr
        )
        self.scoring_engine = ScoringEngine(minimum_rr=self.config.strategy.minimum_rr)
        self.validation_engine = TradePlanValidationEngine(
            ValidationConfig(
                max_sweep_to_bos_bars_15m=(self.config.freshness.max_bars_sweep_to_bos),
                max_bos_to_fvg_bars_15m=(self.config.freshness.max_bars_bos_to_fvg),
                max_sequence_age_bars_15m=max(
                    1, self.config.freshness.max_setup_age_minutes // 15
                ),
                max_sequence_to_entry_bars_1m=(
                    self.config.freshness.max_bars_fvg_to_entry
                ),
                max_entry_fvg_age_bars_1m=(self.config.freshness.max_bars_fvg_to_entry),
                max_entry_age_bars_1m=(self.config.freshness.max_entry_age_bars),
                min_stop_atr_multiplier=(self.config.risk.minimum_stop_atr_ratio),
                fee_rate_per_side=self.config.costs.taker_fee_rate,
                spread_rate=self.config.costs.spread_rate,
                slippage_rate_per_side=self.config.costs.slippage_rate,
                minimum_net_rr=self.config.strategy.minimum_rr,
            )
        )
        self.take_profit_engine = TakeProfitEngine(
            minimum_rr=self.config.strategy.minimum_rr,
            swing_confirmation_bars=2,
        )
        self.backtest_engine = BacktestEngine(
            cost_engine=self.validation_engine.cost_engine
        )
        self.lifecycle_engine = SetupLifecycleEngine()
        self.risk_engine = RiskEngine(
            minimum_rr=self.config.strategy.minimum_rr,
            minimum_stop_atr_ratio=self.config.risk.minimum_stop_atr_ratio,
        )
        self.brain = AtlasBrain()
        self.mentor = MentorEngine()
        self.report_engine = ReportEngine()
        self.repository = (
            AtlasRepository(self.config.persistence.database_path)
            if self.config.persistence.enabled
            else None
        )
        if self.repository is not None:
            self.repository.save_configuration_snapshot(self.config)
        self.position_sizing_engine = PositionSizingEngine(
            account_balance=self.config.risk.account_balance,
            risk_percent=self.config.risk.risk_percent,
            maximum_leverage=self.config.risk.maximum_leverage,
            maximum_position_notional=(self.config.risk.maximum_position_notional),
        )
        self.paper_engine = PaperTradingEngine(
            cost_engine=self.validation_engine.cost_engine,
            repository=self.repository,
            enabled=self.config.safety.paper_trading_enabled,
        )
        self.journal_engine = JournalEngine(repository=self.repository)
        self.health_engine = EngineHealthEngine()
        self.last_successful_data_fetch: int | None = None
        self.last_analysis_at: int | None = None
        self.analysis_runtimes_ms: list[int] = []
        self.error_count = 0

        self.last_decision: DecisionResult | None = None
        self.last_risk_plan: RiskPlan | None = None
        self.last_entry_result: EntryResult | None = None
        self.last_sequence_result: SetupSequenceResult | None = None
        self.last_take_profit_result: TakeProfitResult | None = None
        self.last_setup_state: SetupStateResult = self.setup_state_engine.evaluate(
            decision=None,
            sequence_result=None,
            entry_result=None,
            risk_plan=None,
            take_profit_result=None,
        )
        self.last_backtest_result: BacktestTradeResult | None = None
        self.last_brain_result: BrainResult | None = None
        self.active_invalidation_reason: str | None = None
        self.last_lifecycle_result: LifecycleResult | None = None
        self.last_persistence_error: str | None = None

        self.market: MarketData | None = None
        self.last_data_health: DataHealthResult | None = None
        self.memory = MarketMemory(symbol=self.symbol)
        self.last_validation_result: ValidationResult = (
            self.validation_engine.not_available()
        )
        self.last_scorecard: AtlasScorecard = self.scoring_engine.evaluate(
            memory=self.memory,
            decision=None,
            sequence_result=None,
            setup_state=self.last_setup_state,
        )
        self.last_setup_state = self.setup_state_engine.attach_scorecard(
            self.last_setup_state,
            self.last_scorecard,
        )
        self.last_mentor_result: MentorResult = self.mentor.explain(
            memory=self.memory,
            decision=None,
            sequence_result=None,
            setup_state=self.last_setup_state,
            entry_plan=None,
            risk_plan=None,
            target_plan=None,
            scorecard=self.last_scorecard,
        )

    def load_market(self) -> None:
        """
        Lädt alle verfügbaren Timeframes für den Markt.
        """

        self.market = self.loader.load(self.symbol)
        self.last_data_health = self.data_health_engine.evaluate_market(
            self.market,
            server_time_offset_ms=self.loader.server_time_offset_ms,
        )
        if not self.last_data_health.is_usable:
            details = "; ".join(self.last_data_health.errors)
            raise RuntimeError(
                "Marktdaten haben die Data-Health-Pflichtprüfung nicht bestanden: "
                f"{details}"
            )
        self.last_successful_data_fetch = utc_now_ms()

    def analyze_4h(self) -> None:
        """
        Analysiert 4H-Swings und den 4H-Bias.
        """

        self._ensure_market_loaded()
        assert self.market is not None

        candles_4h = sorted(
            (
                candle
                for candle in self.market.get("4H")
                if getattr(candle, "is_closed", True)
            ),
            key=lambda candle: candle.timestamp,
        )

        if not candles_4h:
            raise ValueError("Keine 4H-Kerzen gefunden.")

        swings_4h = self.swing_detector.find_all(candles_4h)
        swings_4h = sorted(
            swings_4h,
            key=lambda swing: swing.timestamp,
        )

        bias_result = self.bias_engine.analyze(swings_4h)

        self.memory.update_timeframe(
            "4H",
            candles=candles_4h,
            swings=swings_4h,
            bias=bias_result,
        )

    def analyze_15m(self) -> None:
        """
        Analysiert 15m-Struktur, Liquidity Sweeps, BOS und FVG.
        """

        self._ensure_market_loaded()
        assert self.market is not None

        candles_15m = sorted(
            (
                candle
                for candle in self.market.get("15m")
                if getattr(candle, "is_closed", True)
            ),
            key=lambda candle: candle.timestamp,
        )

        if not candles_15m:
            raise ValueError("Keine 15m-Kerzen gefunden.")

        swings_15m = self.swing_detector.find_all(candles_15m)
        swings_15m = sorted(
            swings_15m,
            key=lambda swing: swing.timestamp,
        )

        structure = self.structure_engine.analyze(swings_15m)

        sweeps = self.sweep_detector.find_all(
            candles=candles_15m,
            swings=swings_15m,
        )

        structure_breaks = self.bos_detector.find_all(
            candles=candles_15m,
            swings=swings_15m,
            prior_trend=structure.trend.value,
        )

        fair_value_gaps = self.fvg_detector.find_all(candles_15m)

        self.memory.update_timeframe(
            "15m",
            candles=candles_15m,
            swings=swings_15m,
            structure=structure,
            liquidity_sweeps=sweeps,
            structure_breaks=structure_breaks,
            fair_value_gaps=fair_value_gaps,
        )

    def analyze_1h(self) -> None:
        """Analysiert den 1H-Kontext ohne die 15m-Setup-Logik zu duplizieren."""

        self._ensure_market_loaded()
        assert self.market is not None
        candles_1h = sorted(
            (
                candle
                for candle in self.market.get("1H")
                if getattr(candle, "is_closed", True)
            ),
            key=lambda candle: candle.timestamp,
        )
        if not candles_1h:
            raise ValueError("Keine 1H-Kerzen gefunden.")
        swings_1h = self.swing_detector.find_all(candles_1h)
        structure_1h = self.structure_engine.analyze(swings_1h)
        fvg_1h = self.fvg_detector.find_all(candles_1h, role=FVGRole.TARGET)
        self.memory.update_timeframe(
            "1H",
            candles=candles_1h,
            swings=swings_1h,
            structure=structure_1h,
            fair_value_gaps=fvg_1h,
        )

    def analyze_1m(self) -> None:
        """Analysiert geschlossene 1m-Kerzen für die Entry Engine."""

        self._ensure_market_loaded()
        assert self.market is not None
        candles_1m = self.market.get("1m")

        if not candles_1m:
            raise ValueError("Keine 1m-Kerzen gefunden.")

        # FVG-Erkennung benötigt eine chronologische Folge. Eine noch
        # laufende OKX-Kerze darf weder ein FVG noch einen Entry erzeugen.
        closed_candles_1m = sorted(
            (candle for candle in candles_1m if getattr(candle, "is_closed", True)),
            key=lambda candle: candle.timestamp,
        )

        swings_1m = self.swing_detector.find_all(closed_candles_1m)
        liquidity_sweeps_1m = self.sweep_detector.find_all(
            candles=closed_candles_1m,
            swings=swings_1m,
        )
        structure_breaks_1m = self.bos_detector.find_all(
            candles=closed_candles_1m,
            swings=swings_1m,
        )
        fair_value_gaps = self.fvg_detector.find_all(
            closed_candles_1m,
            role=FVGRole.ENTRY,
        )

        self.memory.update_timeframe(
            "1m",
            candles=closed_candles_1m,
            swings=swings_1m,
            liquidity_sweeps=liquidity_sweeps_1m,
            structure_breaks=structure_breaks_1m,
            fair_value_gaps=fair_value_gaps,
        )

    def analyze_5m(self) -> None:
        """Analysiert geschlossene 5m-Kerzen für strukturelle Stops."""

        self._ensure_market_loaded()
        assert self.market is not None
        candles_5m = self.market.get("5m")
        if not candles_5m:
            raise ValueError("Keine 5m-Kerzen gefunden.")
        closed_candles_5m = sorted(
            (candle for candle in candles_5m if getattr(candle, "is_closed", True)),
            key=lambda candle: candle.timestamp,
        )
        swings_5m = self.swing_detector.find_all(closed_candles_5m)
        self.memory.update_timeframe(
            "5m",
            candles=closed_candles_5m,
            swings=swings_5m,
        )

    def analyze(self) -> MarketMemory:
        """
        Führt die komplette aktuelle Atlas-Analyse aus.
        """

        run_started_at = self._now_ms()
        if self.market is None:
            self.load_market()

        self.analyze_4h()
        self.analyze_1h()
        self.analyze_15m()

        memory_15m = self.memory.get_timeframe("15m")
        as_of_timestamp = (
            memory_15m.candles[-1].timestamp if memory_15m.candles else None
        )
        long_sequence = self.setup_sequence_engine.evaluate(
            memory=self.memory,
            direction=TradeDirection.LONG,
            timeframe="15m",
            as_of_timestamp=as_of_timestamp,
        )
        short_sequence = self.setup_sequence_engine.evaluate(
            memory=self.memory,
            direction=TradeDirection.SHORT,
            timeframe="15m",
            as_of_timestamp=as_of_timestamp,
        )

        self.last_decision = self.decision_engine.evaluate(
            self.memory,
            long_sequence=long_sequence,
            short_sequence=short_sequence,
        )

        sequence_by_direction = {
            TradeDirection.LONG: long_sequence,
            TradeDirection.SHORT: short_sequence,
        }
        self.last_sequence_result = sequence_by_direction.get(
            self.last_decision.direction,
            max(
                (long_sequence, short_sequence),
                key=lambda result: (
                    result.sequence_valid,
                    result.completed_steps,
                    result.fvg_timestamp
                    or result.bos_timestamp
                    or result.sweep_timestamp
                    or 0,
                ),
            ),
        )

        self.analyze_5m()
        self.analyze_1m()

        self.last_entry_result = self.entry_engine.evaluate(
            memory=self.memory,
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            timeframe="1m",
        )

        self.last_risk_plan = self.risk_engine.calculate(
            memory=self.memory,
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            entry_result=self.last_entry_result,
            timeframe="15m",
        )

        self.last_take_profit_result = self.take_profit_engine.calculate(
            memory=self.memory,
            decision=self.last_decision,
            risk_plan=self.last_risk_plan,
            sequence_result=self.last_sequence_result,
            timeframe="15m",
            as_of_timestamp=as_of_timestamp,
        )
        self.last_risk_plan = self.risk_engine.attach_dynamic_target(
            self.last_risk_plan,
            self.last_take_profit_result,
        )

        self.last_validation_result = self.validation_engine.validate(
            memory=self.memory,
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            entry_result=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            take_profit_result=self.last_take_profit_result,
            data_health=self.last_data_health,
        )

        self.last_setup_state = self.setup_state_engine.evaluate(
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            entry_result=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            take_profit_result=self.last_take_profit_result,
            validation_result=self.last_validation_result,
            invalidation_reason=self.active_invalidation_reason,
        )
        self._update_lifecycle()

        self.last_scorecard = self.scoring_engine.evaluate(
            memory=self.memory,
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            setup_state=self.last_setup_state,
            entry_result=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            take_profit_result=self.last_take_profit_result,
            validation_result=self.last_validation_result,
            data_health=self.last_data_health,
        )
        self.last_decision = replace(
            self.last_decision,
            confidence=self.last_scorecard.direction_evidence.points,
            scorecard=self.last_scorecard,
        )
        self.last_setup_state = self.setup_state_engine.attach_scorecard(
            self.last_setup_state,
            self.last_scorecard,
        )

        self.last_brain_result = self.brain.think(
            memory=self.memory,
            decision=self.last_decision,
            risk_plan=self.last_risk_plan,
            entry_result=self.last_entry_result,
            sequence_result=self.last_sequence_result,
            take_profit_result=self.last_take_profit_result,
            setup_state=self.last_setup_state,
            validation_result=self.last_validation_result,
            data_health=self.last_data_health,
        )

        self.last_mentor_result = self.mentor.explain(
            memory=self.memory,
            decision=self.last_decision,
            sequence_result=self.last_sequence_result,
            setup_state=self.last_setup_state,
            entry_plan=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            target_plan=self.last_take_profit_result,
            scorecard=self.last_scorecard,
            validation_result=self.last_validation_result,
            data_health=self.last_data_health,
        )

        self._persist_analysis(run_started_at=run_started_at)
        self.last_analysis_at = self._now_ms()
        self.analysis_runtimes_ms.append(self.last_analysis_at - run_started_at)

        return self.memory

    def _update_lifecycle(self) -> None:
        sequence_id = (
            self.last_sequence_result.resolve_sequence_id(self.symbol)
            if self.last_sequence_result is not None
            else None
        ) or (
            f"{self.symbol}:OBSERVATION:"
            f"{self.last_setup_state.direction.value.upper()}"
        )
        persisted_state = (
            self.repository.latest_state(sequence_id)
            if self.repository is not None
            else None
        )
        current_state = persisted_state or SetupState.NO_SETUP
        terminal_states = {
            SetupState.EXPIRED,
            SetupState.MISSED,
            SetupState.INVALIDATED,
            SetupState.STOPPED,
            SetupState.TARGET_HIT,
            SetupState.CANCELLED,
        }
        if current_state in terminal_states:
            self.last_setup_state = replace(
                self.last_setup_state,
                status=current_state,
                meaning=(
                    f"Persistierter terminaler Zustand {current_state.name}; "
                    "dieselbe Sequence-ID wird nicht erneut signalisiert."
                ),
            )
            self.last_lifecycle_result = LifecycleResult(
                sequence_id=sequence_id,
                state=current_state,
                transitions=(),
                changed=False,
            )
            return
        self.last_lifecycle_result = self.lifecycle_engine.reconcile(
            sequence_id=sequence_id,
            current_state=current_state,
            target_state=self.last_setup_state.status,
            reason=self.last_setup_state.meaning,
        )
        if self.repository is not None:
            for transition in self.last_lifecycle_result.transitions:
                self.repository.record_state_transition(transition)

    def _persist_analysis(self, *, run_started_at: int) -> None:
        if self.repository is None:
            return
        try:
            sequence_id = (
                self.last_sequence_result.resolve_sequence_id(self.symbol)
                if self.last_sequence_result is not None
                else None
            )
            if self.last_sequence_result is not None:
                self.repository.upsert_sequence(
                    self.last_sequence_result,
                    self.symbol,
                )
            if sequence_id is not None:
                plans = (
                    ("entry_plans", self.last_entry_result),
                    ("risk_plans", self.last_risk_plan),
                    ("target_plans", self.last_take_profit_result),
                    ("validation_results", self.last_validation_result),
                    ("mentor_reviews", self.last_mentor_result),
                )
                for table, result in plans:
                    if result is None:
                        continue
                    status = getattr(getattr(result, "status", None), "value", None)
                    self.repository.save_plan(
                        table,
                        sequence_id=sequence_id,
                        status=str(status or self.last_setup_state.status.value),
                        payload=result,
                    )
            completed_at = self._now_ms()
            self.repository.record_engine_run(
                symbol=self.symbol,
                status="success",
                started_at=run_started_at,
                completed_at=completed_at,
                payload={
                    "setup_state": self.last_setup_state.status.value,
                    "sequence_id": sequence_id,
                },
            )
            self.last_persistence_error = None
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            self.last_persistence_error = str(error)

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(timezone.utc).timestamp() * 1000)

    def report(self) -> str:
        """
        Erstellt den Atlas AI Report.
        """

        return self.report_engine.build(
            memory=self.memory,
            decision=self.last_decision,
            risk_plan=self.last_risk_plan,
            entry_result=self.last_entry_result,
            sequence_result=self.last_sequence_result,
            take_profit_result=self.last_take_profit_result,
            setup_state=self.last_setup_state,
            scorecard=self.last_scorecard,
            validation_result=self.last_validation_result,
            data_health=self.last_data_health,
        )

    def brain_result(self) -> BrainResult | None:
        """
        Gibt die letzte Gesamtbewertung des Atlas Brain zurück.
        """

        return self.last_brain_result

    def mentor_result(self) -> MentorResult:
        """Gibt die letzte disziplinorientierte Mentor-Bewertung zurück."""

        return self.last_mentor_result

    def scorecard(self) -> AtlasScorecard:
        """Gibt die letzte mehrdimensionale Atlas-Bewertung zurück."""

        return self.last_scorecard

    def validation_result(self) -> ValidationResult:
        """Gibt die letzte zeitliche und praktische Tradeplan-Prüfung zurück."""

        return self.last_validation_result

    def health(self) -> EngineHealthStatus:
        repository_status = (
            self.repository.status() if self.repository is not None else None
        )
        active_setup = self.last_setup_state.status in {
            SetupState.OBSERVING,
            SetupState.SEQUENCE_FORMING,
            SetupState.ARMED,
            SetupState.ENTRY_READY,
            SetupState.TRADE_READY,
            SetupState.ACTIVE,
        }
        average_runtime = (
            sum(self.analysis_runtimes_ms) / len(self.analysis_runtimes_ms)
            if self.analysis_runtimes_ms
            else None
        )
        return self.health_engine.build(
            data_health=self.last_data_health,
            repository_status=repository_status,
            last_data_fetch=self.last_successful_data_fetch,
            last_analysis=self.last_analysis_at,
            active_setups=int(active_setup),
            error_count=self.error_count,
            average_runtime_ms=average_runtime,
            api_status=(
                "healthy" if self.last_successful_data_fetch is not None else "unknown"
            ),
        )

    def position_size(self) -> PositionSizingResult:
        """Berechnet eine Positionsobergrenze; es wird keine Order erzeugt."""

        total_cost_rate = (
            2 * self.validation_engine.config.fee_rate_per_side
            + self.validation_engine.config.spread_rate
            + 2 * self.validation_engine.config.slippage_rate_per_side
        )
        return self.position_sizing_engine.calculate(
            entry=(self.last_risk_plan.entry if self.last_risk_plan else None),
            stop=(self.last_risk_plan.stop_loss if self.last_risk_plan else None),
            estimated_cost_rate=total_cost_rate,
        )

    def journal_current_setup(
        self,
        *,
        manual_notes: str | None = None,
        emotions: str | None = None,
    ) -> JournalEntry:
        required = (
            self.last_decision,
            self.last_sequence_result,
            self.last_entry_result,
            self.last_risk_plan,
            self.last_take_profit_result,
        )
        if any(item is None for item in required):
            raise RuntimeError("Die Analyse muss vor dem Journal-Eintrag laufen.")
        assert self.last_decision is not None
        assert self.last_sequence_result is not None
        assert self.last_entry_result is not None
        assert self.last_risk_plan is not None
        assert self.last_take_profit_result is not None
        return self.journal_engine.create(
            symbol=self.symbol,
            decision=self.last_decision,
            sequence=self.last_sequence_result,
            state=self.last_setup_state,
            entry=self.last_entry_result,
            risk=self.last_risk_plan,
            target=self.last_take_profit_result,
            validation=self.last_validation_result,
            scorecard=self.last_scorecard,
            mentor=self.last_mentor_result,
            manual_notes=manual_notes,
            emotions=emotions,
        )

    def open_paper_trade(self) -> PaperTrade:
        """Öffnet ausschließlich eine lokale Simulation eines validierten Plans."""

        if (
            self.last_entry_result is None
            or self.last_risk_plan is None
            or self.last_take_profit_result is None
        ):
            raise RuntimeError("Kein vollständiger analysierter Plan vorhanden.")
        sizing = self.position_size()
        if not sizing.is_valid or sizing.quantity is None:
            raise ValueError(f"Positionsgröße ist ungültig: {sizing.reason}")
        trade = self.paper_engine.open_trade(
            symbol=self.symbol,
            setup_state=self.last_setup_state,
            validation=self.last_validation_result,
            entry_plan=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            target_plan=self.last_take_profit_result,
            quantity=sizing.quantity,
        )
        transition = self.lifecycle_engine.transition(
            sequence_id=trade.sequence_id,
            current_state=SetupState.TRADE_READY,
            target_state=SetupState.ACTIVE,
            reason="Validierter Plan wurde als lokaler Paper-Trade aktiviert.",
        )
        if self.repository is not None:
            self.repository.record_state_transition(transition)
        self.last_setup_state = replace(
            self.last_setup_state,
            status=SetupState.ACTIVE,
            meaning="Der validierte Plan wird ausschließlich lokal simuliert.",
        )
        return trade

    def update_paper_trade(self, trade: PaperTrade, candle: Candle) -> PaperTrade:
        """Aktualisiert einen Paper-Trade mit genau einer abgeschlossenen Kerze."""

        updated = self.paper_engine.update(trade, candle)
        if updated.status == trade.status:
            return updated
        target_state = {
            PaperTradeStatus.STOPPED: SetupState.STOPPED,
            PaperTradeStatus.TARGET_HIT: SetupState.TARGET_HIT,
            PaperTradeStatus.CANCELLED: SetupState.CANCELLED,
        }.get(updated.status)
        if target_state is not None:
            transition = self.lifecycle_engine.transition(
                sequence_id=updated.sequence_id,
                current_state=SetupState.ACTIVE,
                target_state=target_state,
                reason=updated.reason,
                timestamp=updated.updated_at,
            )
            if self.repository is not None:
                self.repository.record_state_transition(transition)
            self.last_setup_state = replace(
                self.last_setup_state,
                status=target_state,
                meaning=updated.reason,
            )
        return updated

    def mentor_report(self) -> str:
        """Formatiert die letzte Mentor-Bewertung als Textreport."""

        return self.last_mentor_result.render()

    def backtest_last_plan(
        self,
        *,
        candles: Iterable[Candle],
        signal_timestamp: int,
    ) -> BacktestTradeResult:
        """Simuliert den letzten freigegebenen Plan auf späteren Kerzen."""

        self.last_backtest_result = self.backtest_engine.simulate_trade(
            entry_result=self.last_entry_result,
            risk_plan=self.last_risk_plan,
            take_profit_result=self.last_take_profit_result,
            candles=candles,
            signal_timestamp=signal_timestamp,
            validation_result=self.last_validation_result,
        )
        return self.last_backtest_result

    def _ensure_market_loaded(self) -> None:
        if self.market is None:
            raise RuntimeError(
                "Marktdaten wurden noch nicht geladen. "
                "Rufe zuerst load_market() auf."
            )
