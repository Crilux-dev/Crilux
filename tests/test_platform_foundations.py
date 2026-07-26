import sqlite3
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError

import pytest

from engine.analysis.bos import BOSType, BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGDetector, FVGStatus, FVGType
from engine.analysis.liquidity import (
    LiquiditySweep,
    LiquiditySweepDetector,
    SweepType,
)
from engine.configuration import AtlasConfig, SafetyConfig
from engine.costs import TradingCostConfig, TradingCostEngine
from engine.data.health import DataHealthEngine, DataHealthStatus
from engine.decision import TradeDirection
from engine.entry import EntryModel, EntryResult, EntryStatus
from engine.lifecycle import SetupLifecycleEngine
from engine.market.candle import Candle
from engine.market.loader import CandleLoader
from engine.market.swing_detector import SwingPoint
from engine.memory.market_memory import MarketMemory
from engine.paper_trading import PaperTradeStatus, PaperTradingEngine
from engine.persistence import AtlasRepository
from engine.position_sizing import PositionSizingEngine
from engine.risk import RiskPlan, RiskStatus, StopMethod
from engine.setup_sequence import SetupSequenceEngine
from engine.setup_state import SetupState, SetupStateResult
from engine.take_profit import (
    TakeProfitResult,
    TakeProfitStatus,
    TakeProfitTargetType,
)
from engine.trade_plan_validation import ValidationResult, ValidationStatus
from engine.volatility import ATREngine

BASE_TS = 1_800_000_000_000


def candle(index: int, *, timeframe_ms: int = 60_000, closed: bool = True) -> Candle:
    price = 100.0 + index
    return Candle(
        BASE_TS + index * timeframe_ms,
        price,
        price + 1.0,
        price - 1.0,
        price + 0.5,
        10.0,
        closed,
    )


def test_safety_configuration_rejects_live_trading() -> None:
    with pytest.raises(ValueError, match="Live-Trading"):
        SafetyConfig(live_trading_enabled=True)
    assert AtlasConfig().safety.live_trading_enabled is False


def test_data_health_detects_closed_sorted_healthy_series() -> None:
    candles = [candle(index) for index in range(20)]
    result = DataHealthEngine().evaluate_timeframe(
        "1m",
        reversed(candles),
        now_timestamp_ms=candles[-1].timestamp + 60_000,
    )
    assert result.status == DataHealthStatus.HEALTHY
    assert result.is_usable
    assert result.closed_candle_count == 20


def test_data_health_detects_duplicates_gaps_and_invalid_ohlc() -> None:
    candles = [candle(0), candle(0), candle(2)]
    invalid = Candle(BASE_TS + 180_000, 100.0, 99.0, 98.0, 101.0, -1.0)
    result = DataHealthEngine().evaluate_timeframe(
        "1m",
        [*candles, invalid],
        now_timestamp_ms=invalid.timestamp + 60_000,
    )
    assert result.status == DataHealthStatus.ERROR
    assert result.duplicates == 1
    assert result.missing_intervals == 1
    assert result.invalid_candles == 1


def test_data_health_blocks_unclosed_candle() -> None:
    result = DataHealthEngine().evaluate_timeframe(
        "1m",
        [candle(0, closed=False)],
        now_timestamp_ms=BASE_TS + 60_000,
    )
    assert not result.is_usable
    assert result.closed_candle_count == 0


def test_atr_uses_only_closed_candles_up_to_cutoff() -> None:
    candles = [candle(index) for index in range(20)]
    future = Candle(BASE_TS + 21 * 60_000, 100.0, 1000.0, 1.0, 500.0, 1.0)
    result = ATREngine(period=14).calculate(
        [*candles, future],
        timeframe="1m",
        as_of_timestamp=candles[-1].timestamp,
    )
    assert result.is_available
    assert result.sample_count == 20
    assert result.value == pytest.approx(2.0)


def test_costs_keep_net_rr_below_gross_rr() -> None:
    estimate = TradingCostEngine().estimate(entry=100.0, stop=98.0, target=104.0)
    assert estimate is not None
    assert estimate.gross_rr == 2.0
    assert 0 <= estimate.net_rr < estimate.gross_rr


def test_position_sizing_respects_risk_and_notional_limits() -> None:
    result = PositionSizingEngine(
        account_balance=1_000.0,
        risk_percent=1.0,
        maximum_leverage=2.0,
        maximum_position_notional=1_500.0,
    ).calculate(entry=100.0, stop=99.0)
    assert result.is_valid
    assert result.maximum_loss_with_costs <= 10.0
    assert result.nominal_position_value <= 1_500.0


def test_lifecycle_records_all_required_intermediate_states() -> None:
    result = SetupLifecycleEngine().reconcile(
        sequence_id="SEQ-1",
        current_state=SetupState.NO_SETUP,
        target_state=SetupState.TRADE_READY,
        reason="vollständig validiert",
        timestamp=BASE_TS,
    )
    assert [item.to_state for item in result.transitions] == [
        SetupState.OBSERVING,
        SetupState.SEQUENCE_FORMING,
        SetupState.ARMED,
        SetupState.ENTRY_READY,
        SetupState.TRADE_READY,
    ]


def test_lifecycle_rejects_impossible_terminal_transition() -> None:
    with pytest.raises(ValueError, match="Unerlaubter"):
        SetupLifecycleEngine().transition(
            sequence_id="SEQ-1",
            current_state=SetupState.TARGET_HIT,
            target_state=SetupState.ACTIVE,
            reason="nicht erlaubt",
        )


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (SetupState.ARMED, SetupState.EXPIRED),
        (SetupState.ENTRY_READY, SetupState.MISSED),
        (SetupState.TRADE_READY, SetupState.INVALIDATED),
        (SetupState.TRADE_READY, SetupState.ACTIVE),
        (SetupState.ACTIVE, SetupState.STOPPED),
        (SetupState.ACTIVE, SetupState.TARGET_HIT),
        (SetupState.ACTIVE, SetupState.CANCELLED),
    ],
)
def test_lifecycle_supports_every_terminal_path(
    source: SetupState,
    target: SetupState,
) -> None:
    transition = SetupLifecycleEngine().transition(
        sequence_id="SEQ-TERMINAL",
        current_state=source,
        target_state=target,
        reason="test",
    )
    assert transition.to_state == target


def test_okx_request_retries_transient_network_error(monkeypatch) -> None:
    attempts = 0

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @staticmethod
        def read() -> bytes:
            return b'{"code":"0","data":[]}'

    def fake_urlopen(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise URLError("temporarily unavailable")
        return Response()

    monkeypatch.setattr("engine.market.loader.urlopen", fake_urlopen)
    loader = CandleLoader(
        retries=3,
        retry_backoff_seconds=0,
        cache_enabled=False,
    )
    payload = loader._request_json("https://example.test/candles")
    assert payload["code"] == "0"
    assert attempts == 3


def test_okx_candles_are_closed_sorted_and_trimmed(monkeypatch) -> None:
    raw = [
        [str(BASE_TS + 120_000), "3", "4", "2", "3", "1", "0", "0", "1"],
        [str(BASE_TS + 180_000), "4", "5", "3", "4", "1", "0", "0", "0"],
        [str(BASE_TS + 60_000), "2", "3", "1", "2", "1", "0", "0", "1"],
        [str(BASE_TS), "1", "2", "0", "1", "1", "0", "0", "1"],
    ]
    loader = CandleLoader(candle_limit=2, cache_enabled=False)
    monkeypatch.setattr(loader, "_request_json", lambda url: {"code": "0", "data": raw})
    candles = loader._load_timeframe("BTC-USDT-SWAP", "1m", limit=2)
    assert [item.timestamp for item in candles] == [
        BASE_TS + 60_000,
        BASE_TS + 120_000,
    ]
    assert all(item.is_closed for item in candles)


def test_sequence_domain_events_share_id_and_parent_chain() -> None:
    memory = MarketMemory("BTC-USDT-SWAP")
    sweep = LiquiditySweep(
        SweepType.BUY_SIDE,
        105.0,
        106.0,
        100.0,
        104.0,
        BASE_TS,
        "test",
    )
    bos = BreakOfStructure(
        BOSType.BEARISH,
        100.0,
        99.0,
        BASE_TS + 15 * 60_000,
        BASE_TS - 15 * 60_000,
        "test",
    )
    fvg = FairValueGap(
        FVGType.BEARISH,
        BASE_TS + 15 * 60_000,
        BASE_TS + 30 * 60_000,
        101.0,
        102.0,
        101.5,
        1.0,
        False,
    )
    memory.update_timeframe(
        "15m",
        liquidity_sweeps=[sweep],
        structure_breaks=[bos],
        fair_value_gaps=[fvg],
    )
    sequence = SetupSequenceEngine().evaluate(
        memory=memory,
        direction=TradeDirection.SHORT,
    )
    assert sequence.sequence_valid
    assert sequence.event_sequence_consistent
    assert [event.sequence_id for event in sequence.events] == [
        sequence.sequence_id,
        sequence.sequence_id,
        sequence.sequence_id,
    ]
    assert sequence.events[1].parent_event_id == sequence.events[0].event_id
    assert sequence.events[2].parent_event_id == sequence.events[1].event_id


def test_repository_persists_state_and_avoids_duplicate_events() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "atlas.db"
        repository = AtlasRepository(path)
        transition = SetupLifecycleEngine().transition(
            sequence_id="SEQ-DB",
            current_state=SetupState.NO_SETUP,
            target_state=SetupState.OBSERVING,
            reason="test",
            timestamp=BASE_TS,
        )
        repository.record_state_transition(transition)
        repository.record_state_transition(transition)
        assert AtlasRepository(path).latest_state("SEQ-DB") == SetupState.OBSERVING
        connection = sqlite3.connect(path)
        try:
            count = connection.execute(
                "SELECT COUNT(*) FROM state_transitions WHERE sequence_id='SEQ-DB'"
            ).fetchone()[0]
        finally:
            connection.close()
        assert count == 1


def _paper_inputs(sequence_id: str = "SEQ-PAPER") -> tuple:
    entry = EntryResult(
        status=EntryStatus.READY,
        direction=TradeDirection.LONG,
        timeframe="1m",
        entry_price=100.0,
        zone_lower=99.5,
        zone_upper=100.5,
        current_price=100.0,
        price_inside_zone=True,
        confirmation_required=False,
        entry_ready=True,
        reason="test",
        parent_sequence_id=sequence_id,
        entry_model=EntryModel.CONTINUATION,
    )
    risk = RiskPlan(
        status=RiskStatus.READY,
        direction=TradeDirection.LONG,
        entry=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        risk_points=2.0,
        reward_points=4.0,
        risk_reward_ratio=2.0,
        reason="test",
        stop_method=StopMethod.LOWER_TIMEFRAME_SWING_1M,
        sequence_id=sequence_id,
    )
    target = TakeProfitResult(
        status=TakeProfitStatus.VALID,
        direction=TradeDirection.LONG,
        timeframe="15m",
        target_type=TakeProfitTargetType.SWING_LIQUIDITY,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        target_timestamp=None,
        risk_points=2.0,
        reward_points=4.0,
        risk_reward_ratio=2.0,
        candidate_count=1,
        target_ready=True,
        reason="test",
        sequence_id=sequence_id,
    )
    validation = ValidationResult(
        is_valid=True,
        status=ValidationStatus.VALID,
        passed_checks=("all",),
        failed_checks=(),
        warnings=(),
        sequence_id=sequence_id,
        entry_model=EntryModel.CONTINUATION,
        signal_age=None,
        gross_rr=2.0,
        net_rr=2.0,
        execution_stop=98.0,
        setup_invalidation=97.0,
    )
    state = SetupStateResult(
        status=SetupState.TRADE_READY,
        direction=TradeDirection.LONG,
        reasons=("test",),
        missing_conditions=(),
        next_required_condition=None,
        meaning="test",
        sequence_valid=True,
        entry_confirmed=True,
        risk_plan_valid=True,
        take_profit_valid=True,
        minimum_rr_met=True,
        effective_rr=2.0,
        invalidation_active=False,
        validation_valid=True,
    )
    return entry, risk, target, validation, state


def test_paper_trade_requires_validation_and_uses_conservative_intrabar_exit() -> None:
    entry, risk, target, validation, state = _paper_inputs()
    engine = PaperTradingEngine(
        cost_engine=TradingCostEngine(TradingCostConfig(0.0, 0.0, 0.0, 0.0))
    )
    trade = engine.open_trade(
        symbol="TEST",
        setup_state=state,
        validation=validation,
        entry_plan=entry,
        risk_plan=risk,
        target_plan=target,
        quantity=1.0,
        timestamp=BASE_TS,
    )
    both_hit = Candle(BASE_TS + 60_000, 100.0, 105.0, 97.0, 101.0, 1.0)
    closed = engine.update(trade, both_hit)
    assert closed.status == PaperTradeStatus.STOPPED
    assert closed.r_multiple == -1.0


def test_paper_trade_rejects_failed_validation() -> None:
    entry, risk, target, validation, state = _paper_inputs()
    engine = PaperTradingEngine(cost_engine=TradingCostEngine())
    with pytest.raises(ValueError, match="TRADE_READY"):
        engine.open_trade(
            symbol="TEST",
            setup_state=state,
            validation=replace(validation, is_valid=False),
            entry_plan=entry,
            risk_plan=risk,
            target_plan=target,
            quantity=1.0,
        )


def test_fvg_lifecycle_tracks_partial_and_full_mitigation() -> None:
    detector = FVGDetector()
    fvg = FairValueGap(
        FVGType.BULLISH,
        BASE_TS,
        BASE_TS + 120_000,
        100.0,
        102.0,
        101.0,
        2.0,
        False,
    )
    partial = detector._with_fill_status(
        fvg=fvg,
        later_candles=[Candle(BASE_TS + 180_000, 103, 104, 101.5, 103, 1)],
    )
    full = detector._with_fill_status(
        fvg=fvg,
        later_candles=[Candle(BASE_TS + 180_000, 103, 104, 99.5, 100, 1)],
    )
    assert partial.status == FVGStatus.PARTIALLY_FILLED
    assert partial.mitigation_percent == pytest.approx(25.0)
    assert full.status == FVGStatus.FULLY_FILLED
    assert full.is_filled


def test_liquidity_sweep_exposes_rule_quality_not_probability() -> None:
    candles = [
        Candle(BASE_TS, 100, 101, 99, 100, 1),
        Candle(BASE_TS + 60_000, 100, 103, 99, 100.5, 1),
        Candle(BASE_TS + 120_000, 100.5, 101, 97, 98, 1),
    ]
    swing = SwingPoint(0, BASE_TS, 101.0, "HIGH")
    sweeps = LiquiditySweepDetector().find_all(candles, [swing])
    assert sweeps
    assert 0 <= sweeps[0].quality_score <= 100
    assert sweeps[0].positive_factors
