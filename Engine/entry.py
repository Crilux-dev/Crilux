from dataclasses import dataclass
from enum import Enum

from engine.decision import DecisionResult, TradeDirection
from engine.events import (
    DomainEvent,
    EventDirection,
    EventFactory,
    EventStatus,
    EventType,
)
from engine.memory.market_memory import MarketMemory
from engine.setup_sequence import SetupSequenceEngine, SetupSequenceResult


class EntryStatus(str, Enum):
    READY = "ready"
    WAITING = "waiting"
    INVALID = "invalid"
    NOT_AVAILABLE = "not_available"
    MISSED = "missed"
    EXPIRED = "expired"


class EntryModel(str, Enum):
    MITIGATION = "mitigation"
    CONTINUATION = "continuation"
    NONE = "none"


class EntryPhase(str, Enum):
    WAITING_FOR_ZONE = "waiting_for_zone"
    WAITING_FOR_SWEEP = "waiting_for_sweep"
    WAITING_FOR_STRUCTURE_BREAK = "waiting_for_structure_break"
    WAITING_FOR_FVG = "waiting_for_fvg"
    WAITING_FOR_MITIGATION = "waiting_for_mitigation"
    READY = "ready"
    MISSED = "missed"
    EXPIRED = "expired"
    INVALID = "invalid"
    NOT_AVAILABLE = "not_available"


@dataclass(frozen=True)
class EntryResult:
    status: EntryStatus
    direction: TradeDirection
    timeframe: str
    entry_price: float | None
    zone_lower: float | None
    zone_upper: float | None
    current_price: float | None
    price_inside_zone: bool
    confirmation_required: bool
    entry_ready: bool
    reason: str
    parent_sequence_id: str | None = None
    entry_model: EntryModel = EntryModel.NONE
    entry_fvg_timestamp: int | None = None
    entry_timestamp: int | None = None
    entry_fvg_event: DomainEvent | None = None
    entry_trigger_event: DomainEvent | None = None
    phase: EntryPhase = EntryPhase.NOT_AVAILABLE

    @property
    def sequence_id(self) -> str | None:
        return self.parent_sequence_id


class EntryEngine:
    """Prüft einen möglichen 1m-Einstieg ohne eine Order auszulösen."""

    def __init__(
        self,
        *,
        max_bars_after_sequence: int = 90,
        require_entry_sweep: bool = False,
    ) -> None:
        if max_bars_after_sequence < 1:
            raise ValueError("max_bars_after_sequence muss mindestens 1 sein.")
        self.max_bars_after_sequence = max_bars_after_sequence
        self.require_entry_sweep = require_entry_sweep

    def evaluate(
        self,
        *,
        memory: MarketMemory,
        decision: DecisionResult | None,
        sequence_result: SetupSequenceResult | None = None,
        timeframe: str = "1m",
    ) -> EntryResult:
        if decision is None:
            return self._empty(
                status=EntryStatus.NOT_AVAILABLE,
                timeframe=timeframe,
                reason="Noch keine höhere Marktentscheidung vorhanden.",
            )

        if decision.direction == TradeDirection.NONE:
            return self._empty(
                status=EntryStatus.INVALID,
                timeframe=timeframe,
                reason="Keine eindeutige Handelsrichtung vorhanden.",
            )

        if sequence_result is None or not sequence_result.sequence_valid:
            return self._empty(
                status=EntryStatus.NOT_AVAILABLE,
                direction=decision.direction,
                timeframe=timeframe,
                reason="Keine gültige 15m-Setup-Sequenz für den Entry vorhanden.",
            )

        if sequence_result.direction != decision.direction:
            return self._empty(
                status=EntryStatus.INVALID,
                direction=decision.direction,
                timeframe=timeframe,
                reason="Sequenz- und Entscheidungsrichtung stimmen nicht überein.",
            )

        timeframe_memory = memory.get_timeframe(timeframe)
        closed_candles = tuple(
            candle
            for candle in timeframe_memory.candles
            if getattr(candle, "is_closed", True)
        )

        if not closed_candles:
            return self._empty(
                status=EntryStatus.NOT_AVAILABLE,
                direction=decision.direction,
                timeframe=timeframe,
                reason="Keine geschlossene 1m-Kerze verfügbar.",
            )

        parent_sequence_id = sequence_result.resolve_sequence_id(memory.symbol)
        matching = self._find_linked_entry_fvg(
            fair_value_gaps=timeframe_memory.fair_value_gaps,
            structure_breaks=timeframe_memory.structure_breaks,
            liquidity_sweeps=timeframe_memory.liquidity_sweeps,
            closed_candles=closed_candles,
            direction=decision.direction,
            sequence_result=sequence_result,
        )

        if matching is None:
            direction_name = (
                "bullish" if decision.direction == TradeDirection.LONG else "bearish"
            )
            sweep_name = (
                "Sell-Side Sweep"
                if decision.direction == TradeDirection.LONG
                else "Buy-Side Sweep"
            )
            return self._empty(
                status=EntryStatus.NOT_AVAILABLE,
                direction=decision.direction,
                timeframe=timeframe,
                reason=(
                    "Auf folgende mit der aktiven Sequenz verknüpfte 1m-Folge "
                    f"warten: {sweep_name} → {direction_name} Strukturbruch → "
                    f"{direction_name} FVG."
                    if self.require_entry_sweep
                    else "Auf ein eindeutig mit der aktiven Sequenz verknüpftes "
                    "Mitigation- oder Continuation-FVG warten."
                ),
                phase=(
                    EntryPhase.WAITING_FOR_SWEEP
                    if self.require_entry_sweep
                    else EntryPhase.WAITING_FOR_FVG
                ),
            )
        matching_fvg, entry_model = matching

        latest_candle = max(
            closed_candles,
            key=lambda candle: candle.timestamp,
        )
        current_price = float(latest_candle.close)
        zone_lower = float(matching_fvg.lower_bound)
        zone_upper = float(matching_fvg.upper_bound)
        price_inside_zone = zone_lower <= current_price <= zone_upper
        entry_fvg_timestamp = SetupSequenceEngine.normalize_timestamp(
            matching_fvg.confirmation_timestamp
        )
        entry_fvg_event = EventFactory.from_analysis(
            matching_fvg,
            symbol=memory.symbol,
            timeframe=timeframe,
            sequence_id=parent_sequence_id,
            parent_event_id=(
                sequence_result.setup_fvg_event.event_id
                if sequence_result.setup_fvg_event is not None
                else None
            ),
            role="entry",
        )

        if not decision.trade_allowed:
            return EntryResult(
                status=EntryStatus.WAITING,
                direction=decision.direction,
                timeframe=timeframe,
                entry_price=float(matching_fvg.middle),
                zone_lower=zone_lower,
                zone_upper=zone_upper,
                current_price=current_price,
                price_inside_zone=price_inside_zone,
                confirmation_required=True,
                entry_ready=False,
                reason=(
                    "Das höhere Setup ist noch nicht freigegeben; "
                    f"der {entry_model.value.title()} Entry bleibt in Wartestellung."
                ),
                parent_sequence_id=parent_sequence_id,
                entry_model=entry_model,
                entry_fvg_timestamp=entry_fvg_timestamp,
                entry_fvg_event=entry_fvg_event,
                phase=EntryPhase.WAITING_FOR_STRUCTURE_BREAK,
            )

        if price_inside_zone:
            entry_timestamp = SetupSequenceEngine.normalize_timestamp(
                latest_candle.timestamp
            )
            entry_trigger_event = EventFactory.create(
                event_type=EventType.ENTRY_TRIGGER,
                symbol=memory.symbol,
                timeframe=timeframe,
                timestamp=entry_timestamp,
                direction=(
                    EventDirection.LONG
                    if decision.direction == TradeDirection.LONG
                    else EventDirection.SHORT
                ),
                status=EventStatus.CONFIRMED,
                source="engine.entry.EntryEngine",
                sequence_id=parent_sequence_id,
                parent_event_id=entry_fvg_event.event_id,
                metadata=(
                    ("entry_model", entry_model.value),
                    ("entry_price", str(float(matching_fvg.middle))),
                ),
            )
            return EntryResult(
                status=EntryStatus.READY,
                direction=decision.direction,
                timeframe=timeframe,
                entry_price=float(matching_fvg.middle),
                zone_lower=zone_lower,
                zone_upper=zone_upper,
                current_price=current_price,
                price_inside_zone=True,
                confirmation_required=False,
                entry_ready=True,
                reason=(
                    "Das freigegebene Setup hat die eindeutig verknüpfte "
                    f"1m-{entry_model.value.title()}-Zone erreicht."
                ),
                parent_sequence_id=parent_sequence_id,
                entry_model=entry_model,
                entry_fvg_timestamp=entry_fvg_timestamp,
                entry_timestamp=entry_timestamp,
                entry_fvg_event=entry_fvg_event,
                entry_trigger_event=entry_trigger_event,
                phase=EntryPhase.READY,
            )

        position = "oberhalb" if current_price > zone_upper else "unterhalb"
        return EntryResult(
            status=EntryStatus.WAITING,
            direction=decision.direction,
            timeframe=timeframe,
            entry_price=float(matching_fvg.middle),
            zone_lower=zone_lower,
            zone_upper=zone_upper,
            current_price=current_price,
            price_inside_zone=False,
            confirmation_required=False,
            entry_ready=False,
            reason=f"Der aktuelle Preis liegt {position} der passenden 1m-Zone.",
            parent_sequence_id=parent_sequence_id,
            entry_model=entry_model,
            entry_fvg_timestamp=entry_fvg_timestamp,
            entry_fvg_event=entry_fvg_event,
            phase=EntryPhase.WAITING_FOR_MITIGATION,
        )

    def _find_linked_entry_fvg(
        self,
        *,
        fair_value_gaps,
        structure_breaks,
        liquidity_sweeps,
        closed_candles,
        direction,
        sequence_result: SetupSequenceResult,
    ):
        expected_type = "bullish" if direction == TradeDirection.LONG else "bearish"
        confirmation_timestamp = sequence_result.confirmation_timestamp
        if confirmation_timestamp is None:
            return None
        # SetupSequenceResult speichert seine Zeitstempel bereits normalisiert.
        confirmation_timestamp = int(confirmation_timestamp)
        matching = sorted(
            (
                fvg
                for fvg in fair_value_gaps
                if not fvg.is_filled
                and fvg.fvg_type.value == expected_type
                and SetupSequenceEngine.normalize_timestamp(fvg.confirmation_timestamp)
                > confirmation_timestamp
                and self._bars_between(
                    start_timestamp=confirmation_timestamp,
                    end_timestamp=SetupSequenceEngine.normalize_timestamp(
                        fvg.confirmation_timestamp
                    ),
                    closed_candles=closed_candles,
                )
                <= self.max_bars_after_sequence
            ),
            key=lambda fvg: SetupSequenceEngine.normalize_timestamp(
                fvg.confirmation_timestamp
            ),
        )
        if not matching:
            return None

        linked: list[tuple[object, EntryModel]] = []
        parent_fvg = sequence_result.fvg
        if parent_fvg is not None and not self.require_entry_sweep:
            mitigation = next(
                (fvg for fvg in matching if self._zones_overlap(fvg, parent_fvg)),
                None,
            )
            if mitigation is not None:
                linked.append((mitigation, EntryModel.MITIGATION))

        matching_bos = sorted(
            (
                bos
                for bos in structure_breaks
                if getattr(getattr(bos, "bos_type", None), "value", None)
                == expected_type
                and SetupSequenceEngine.normalize_timestamp(bos.timestamp)
                > confirmation_timestamp
            ),
            key=lambda bos: SetupSequenceEngine.normalize_timestamp(bos.timestamp),
        )
        for bos in matching_bos:
            bos_timestamp = SetupSequenceEngine.normalize_timestamp(bos.timestamp)
            if self.require_entry_sweep:
                expected_sweep = (
                    "sell_side" if direction == TradeDirection.LONG else "buy_side"
                )
                has_prior_sweep = any(
                    getattr(getattr(sweep, "sweep_type", None), "value", None)
                    == expected_sweep
                    and confirmation_timestamp
                    < SetupSequenceEngine.normalize_timestamp(sweep.timestamp)
                    < bos_timestamp
                    for sweep in liquidity_sweeps
                )
                if not has_prior_sweep:
                    continue
            continuation = next(
                (
                    fvg
                    for fvg in matching
                    if SetupSequenceEngine.normalize_timestamp(
                        fvg.confirmation_timestamp
                    )
                    > bos_timestamp
                ),
                None,
            )
            if continuation is not None:
                model = (
                    EntryModel.MITIGATION
                    if parent_fvg is not None
                    and self._zones_overlap(continuation, parent_fvg)
                    else EntryModel.CONTINUATION
                )
                linked.append((continuation, model))

        if not linked:
            return None
        return max(
            linked,
            key=lambda item: SetupSequenceEngine.normalize_timestamp(
                getattr(item[0], "confirmation_timestamp")
            ),
        )

    @staticmethod
    def _zones_overlap(first, second) -> bool:
        return max(float(first.lower_bound), float(second.lower_bound)) <= min(
            float(first.upper_bound),
            float(second.upper_bound),
        )

    @staticmethod
    def _bars_between(
        *,
        start_timestamp: int,
        end_timestamp: int,
        closed_candles,
    ) -> int:
        timestamps = [
            SetupSequenceEngine.normalize_timestamp(candle.timestamp)
            for candle in closed_candles
        ]
        if start_timestamp in timestamps and end_timestamp in timestamps:
            return timestamps.index(end_timestamp) - timestamps.index(start_timestamp)
        # Ist die Eltern-Sequenz älter als das geladene 1m-Fenster, darf die
        # fehlende Historie den Abstand nicht künstlich verkürzen.
        minute = 60_000
        return int((end_timestamp - start_timestamp + minute - 1) // minute)

    @staticmethod
    def _empty(
        *,
        status: EntryStatus,
        timeframe: str,
        reason: str,
        direction: TradeDirection = TradeDirection.NONE,
        phase: EntryPhase = EntryPhase.NOT_AVAILABLE,
    ) -> EntryResult:
        return EntryResult(
            status=status,
            direction=direction,
            timeframe=timeframe,
            entry_price=None,
            zone_lower=None,
            zone_upper=None,
            current_price=None,
            price_inside_zone=False,
            confirmation_required=True,
            entry_ready=False,
            reason=reason,
            phase=phase,
        )
