from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from typing import Any, Mapping

from engine.paper_trading import OPEN_PAPER_STATUSES, PaperTrade
from engine.timezones import resolve_timezone


@dataclass(frozen=True, slots=True)
class TradeRecap:
    recap_id: str
    trade_id: str
    sequence_id: str
    strategy_id: str
    strategy_version: str
    symbol: str
    direction: str
    setup_session: str | None
    entry_session: str | None
    liquidity_type: str | None
    swept_level_ids: tuple[str, ...]
    primary_sweep_level_id: str | None
    sweep_timestamp: int | None
    mss_timestamp: int | None
    bos_timestamps: tuple[int, ...]
    poi_type: str | None
    poi_lower: float | None
    poi_upper: float | None
    reaction_timestamp: int | None
    planned_entry: float | None
    actual_entry: float
    execution_stop: float
    setup_invalidation: float
    tp1: float | None
    tp2: float | None
    original_quantity: float
    remaining_quantity: float
    gross_rr: float
    net_rr: float
    initial_risk_usdt: float
    gross_r: float
    realized_pnl_usdt: float
    realized_r: float
    fees_usdt: float
    slippage_usdt: float
    funding_usdt: float | None
    result_class: str
    close_reason: str
    opened_at: int
    closed_at: int
    execution_mode: str
    strategy_match: bool
    execution_permission: bool
    rule_violations: tuple[str, ...]
    holding_duration_ms: int
    tp1_hit: bool
    tp2_hit: bool
    break_even_after_tp1: bool
    mfe_points: float | None
    mae_points: float | None
    setup_quality: float | None
    trade_readiness: float | None
    trading_date: str
    primary_liquidity_level: str | None
    sweep_price: float | None
    sweep_kind: str | None
    mss_level: float | None
    mss_classification: str | None
    structure_mode: str | None
    poi_touch_at: int | None
    relevant_event_ids: tuple[str, ...]
    average_fill_price: float
    entry_model: str
    initial_stop: float
    stop_source: str | None
    initial_stop_distance: float
    initial_position_size: float
    initial_r: float
    tp1_liquidity_type: str | None
    tp1_size: float | None
    tp1_fill_price: float | None
    tp1_fill_time: int | None
    tp2_liquidity_type: str | None
    tp2_size: float | None
    tp2_fill_price: float | None
    tp2_fill_time: int | None
    actually_closed_quantity: float
    break_even_requested: bool
    break_even_confirmed: bool
    break_even_price: float | None
    stop_changes: tuple[dict[str, Any], ...]
    partial_fills: tuple[dict[str, Any], ...]
    cancel_events: tuple[dict[str, Any], ...]
    reconciliation_events: tuple[dict[str, Any], ...]
    gross_pnl_usdt: float
    net_pnl_usdt: float
    net_r: float
    passed_rules: tuple[str, ...]
    warnings: tuple[str, ...]
    execution_gates: tuple[str, ...]
    rule_trace: tuple[str, ...]
    mentor_summary: str
    mentor_positive: str
    mentor_observation: str
    mentor_learning_point: str

    def as_mapping(self) -> dict[str, Any]:
        return asdict(self)


class TradeRecapEngine:
    """Builds a fact-only immutable recap once a position is terminal."""

    EPSILON_R = 1e-6

    def create(
        self,
        trade: PaperTrade,
        *,
        sequence_payload: Mapping[str, Any] | None = None,
    ) -> TradeRecap:
        if trade.status in OPEN_PAPER_STATUSES:
            raise ValueError(
                "Ein TradeRecap darf nur für geschlossene Trades entstehen."
            )
        payload = sequence_payload or {}
        sweep = self._mapping(payload.get("sweep"))
        mss = self._mapping(payload.get("mss"))
        poi = self._mapping(payload.get("poi"))
        reaction = self._mapping(payload.get("reaction"))
        trade_plan = self._mapping(payload.get("trade_plan"))
        bos_items = payload.get("bos_events")
        bos = bos_items if isinstance(bos_items, list) else []
        closed_at = int(trade.closed_at or trade.updated_at)
        recap_id = sha256(
            f"recap|{trade.trade_id}|{trade.sequence_id}|{closed_at}".encode("utf-8")
        ).hexdigest()
        swept_ids = sweep.get("swept_level_ids")
        if not isinstance(swept_ids, list):
            swept_ids = [sweep.get("liquidity_level_id")] if sweep else []
        level = self._mapping(payload.get("liquidity_level"))
        actual_entry = float(trade.actual_fill or trade.entry)
        original_stop = float(trade.original_execution_stop or trade.execution_stop)
        initial_risk = abs(actual_entry - original_stop) * float(trade.quantity)
        gross_r = (
            float(trade.realized_gross_pnl) / initial_risk if initial_risk > 0 else 0.0
        )
        tp1_hit = bool(
            trade.break_even_activated
            or any(target.hit for target in trade.partial_targets[:1])
            or trade.status.value == "closed_tp2"
        )
        tp2_hit = trade.status.value == "closed_tp2"
        result_class = self.classify_result(
            float(trade.realized_r),
            trade.status.value,
            tp1_hit=tp1_hit,
        )
        tp1_target = trade.partial_targets[0] if trade.partial_targets else None
        tp1_fill_time = (
            tp1_target.hit_at if tp1_target is not None and tp1_target.hit else None
        )
        setup_timezone = resolve_timezone("America/New_York")
        trading_date = (
            datetime.fromtimestamp(int(trade.opened_at) / 1000, setup_timezone)
            .date()
            .isoformat()
        )
        event_ids = tuple(
            str(value)
            for value in (
                sweep.get("sweep_id"),
                mss.get("mss_id"),
                poi.get("poi_id"),
                reaction.get("reaction_id"),
            )
            if value
        ) + tuple(
            str(item.get("bos_id"))
            for item in bos
            if isinstance(item, dict) and item.get("bos_id")
        )
        validation_checks = payload.get("validation_checks")
        passed_rules = tuple(
            str(item) for item in validation_checks or () if isinstance(item, str)
        )
        validation_failures = payload.get("validation_failures")
        rule_violations = tuple(
            str(item) for item in validation_failures or () if isinstance(item, str)
        )
        stop_changes: tuple[dict[str, Any], ...] = (
            {"type": "INITIAL", "price": original_stop, "timestamp": trade.opened_at},
        ) + (
            (
                {
                    "type": "BREAK_EVEN",
                    "price": actual_entry,
                    "timestamp": tp1_fill_time,
                },
            )
            if trade.break_even_activated
            else ()
        )
        mentor_positive = (
            "Der Trade wurde bis zum zweiten Liquiditätsziel verwaltet."
            if tp2_hit
            else "Die gespeicherten Ausführungsschritte sind nachvollziehbar."
        )
        mentor_observation = (
            "MFE und MAE sind nicht verfügbar und werden nicht geschätzt."
            if trade.recent_candle_points == ()
            else "Kerzendaten waren vorhanden; MFE und MAE sind nicht kanonisch berechnet."
        )
        return TradeRecap(
            recap_id=recap_id,
            trade_id=trade.trade_id,
            sequence_id=trade.sequence_id,
            strategy_id=trade.strategy_id,
            strategy_version="1",
            symbol=trade.symbol,
            direction=trade.direction.value,
            setup_session=self._text(
                payload.get("setup_session") or payload.get("session")
            ),
            entry_session=self._text(payload.get("entry_session")),
            liquidity_type=self._text(level.get("level_type")),
            swept_level_ids=tuple(str(item) for item in swept_ids if item),
            primary_sweep_level_id=self._text(
                sweep.get("primary_sweep_level_id") or sweep.get("liquidity_level_id")
            ),
            sweep_timestamp=self._integer(sweep.get("sweep_timestamp")),
            mss_timestamp=self._integer(mss.get("break_timestamp")),
            bos_timestamps=tuple(
                value
                for item in bos
                if isinstance(item, dict)
                and (value := self._integer(item.get("break_timestamp"))) is not None
            ),
            poi_type=self._poi_type(poi.get("poi_types")),
            poi_lower=self._number(poi.get("lower")),
            poi_upper=self._number(poi.get("upper")),
            reaction_timestamp=self._integer(reaction.get("timestamp")),
            planned_entry=trade.planned_entry,
            actual_entry=actual_entry,
            execution_stop=float(trade.execution_stop),
            setup_invalidation=float(trade.setup_invalidation),
            tp1=trade.tp1,
            tp2=trade.tp2,
            original_quantity=float(trade.quantity),
            remaining_quantity=float(trade.remaining_quantity or 0.0),
            gross_rr=float(trade.gross_rr or 0.0),
            net_rr=float(trade.net_rr or 0.0),
            initial_risk_usdt=initial_risk,
            gross_r=gross_r,
            realized_pnl_usdt=float(trade.realized_pnl),
            realized_r=float(trade.realized_r),
            fees_usdt=float(trade.fees),
            slippage_usdt=float(trade.slippage),
            funding_usdt=None,
            result_class=result_class,
            close_reason=trade.close_reason or trade.reason,
            opened_at=int(trade.opened_at),
            closed_at=closed_at,
            execution_mode=trade.execution_mode,
            strategy_match=True,
            execution_permission=True,
            rule_violations=rule_violations,
            holding_duration_ms=max(0, closed_at - int(trade.opened_at)),
            tp1_hit=tp1_hit,
            tp2_hit=tp2_hit,
            break_even_after_tp1=bool(trade.break_even_activated and tp1_hit),
            mfe_points=None,
            mae_points=None,
            setup_quality=self._number(payload.get("setup_quality")),
            trade_readiness=self._number(payload.get("trade_readiness")),
            trading_date=trading_date,
            primary_liquidity_level=self._text(
                sweep.get("primary_sweep_level_id") or sweep.get("liquidity_level_id")
            ),
            sweep_price=self._number(sweep.get("sweep_price")),
            sweep_kind=self._text(sweep.get("sweep_kind")),
            mss_level=self._number(mss.get("structure_price")),
            mss_classification=self._text(mss.get("classification")),
            structure_mode=self._text(mss.get("structure_mode")),
            poi_touch_at=self._integer(poi.get("first_touch_at"))
            or self._integer(reaction.get("timestamp")),
            relevant_event_ids=event_ids,
            average_fill_price=actual_entry,
            entry_model=trade.entry_model.value,
            initial_stop=original_stop,
            stop_source=self._text(trade_plan.get("stop_source")),
            initial_stop_distance=abs(actual_entry - original_stop),
            initial_position_size=float(trade.quantity),
            initial_r=1.0 if initial_risk > 0 else 0.0,
            tp1_liquidity_type=None,
            tp1_size=(float(trade.quantity) * 0.5 if trade.tp1 is not None else None),
            tp1_fill_price=(
                float(tp1_target.price)
                if tp1_target is not None and tp1_target.hit
                else None
            ),
            tp1_fill_time=tp1_fill_time,
            tp2_liquidity_type=None,
            tp2_size=(float(trade.quantity) * 0.5 if trade.tp2 is not None else None),
            tp2_fill_price=(
                float(trade.exit_price)
                if tp2_hit and trade.exit_price is not None
                else None
            ),
            tp2_fill_time=closed_at if tp2_hit else None,
            actually_closed_quantity=float(trade.quantity)
            - float(trade.remaining_quantity or 0.0),
            break_even_requested=bool(trade.break_even_activated),
            break_even_confirmed=bool(trade.break_even_activated),
            break_even_price=actual_entry if trade.break_even_activated else None,
            stop_changes=stop_changes,
            partial_fills=(),
            cancel_events=(),
            reconciliation_events=(),
            gross_pnl_usdt=float(trade.realized_gross_pnl),
            net_pnl_usdt=float(trade.realized_pnl),
            net_r=float(trade.realized_r),
            passed_rules=passed_rules,
            warnings=(),
            execution_gates=passed_rules,
            rule_trace=event_ids + passed_rules,
            mentor_summary=(
                f"{trade.symbol} {trade.direction.value.upper()} endete als {result_class}."
            ),
            mentor_positive=mentor_positive,
            mentor_observation=mentor_observation,
            mentor_learning_point=(
                "Ein vollständiges Setup bleibt ein Risikoszenario; bewertet wird die Regelumsetzung."
            ),
        )

    @classmethod
    def classify_result(
        cls,
        realized_r: float,
        status: str = "",
        *,
        tp1_hit: bool = False,
    ) -> str:
        normalized = status.lower()
        if normalized in {"cancelled", "expired", "invalidated"}:
            return "NON_TRADE"
        if normalized in {"manual_close", "manually_closed"}:
            return "MANUAL_CLOSE"
        if normalized in {"system_close", "safety_close"}:
            return "SYSTEM_CLOSE"
        if normalized in {"error_close", "failed_close"}:
            return "ERROR_CLOSE"
        if abs(realized_r) <= cls.EPSILON_R:
            return "BREAKEVEN"
        if realized_r < -cls.EPSILON_R:
            return "PARTIAL_WIN_LOSS" if tp1_hit else "LOSS"
        if normalized in {"closed_tp2", "target_hit"}:
            return "FULL_WIN"
        return "PARTIAL_WIN_BE"

    @staticmethod
    def _mapping(value: object) -> Mapping[str, Any]:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _text(value: object) -> str | None:
        return str(value) if value is not None else None

    @staticmethod
    def _number(value: object) -> float | None:
        return float(value) if isinstance(value, (int, float)) else None

    @staticmethod
    def _integer(value: object) -> int | None:
        return int(value) if isinstance(value, (int, float)) else None

    @staticmethod
    def _poi_type(value: object) -> str | None:
        if isinstance(value, list) and value:
            return str(value[0])
        return None
