from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable

from engine.analysis.bos import BreakOfStructure
from engine.analysis.fvg import FairValueGap, FVGRole, FVGStatus
from engine.analysis.liquidity import LiquiditySweep
from engine.events import DomainEvent, EventFactory
from engine.memory.market_memory import MarketMemory

if TYPE_CHECKING:
    from engine.decision import TradeDirection


class SequenceStatus(str, Enum):
    VALID = "valid"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    NOT_AVAILABLE = "not_available"


@dataclass(frozen=True)
class SetupSequenceResult:
    status: SequenceStatus
    direction: TradeDirection
    timeframe: str
    sequence_valid: bool
    sweep: LiquiditySweep | None
    bos: BreakOfStructure | None
    fvg: FairValueGap | None
    sweep_timestamp: int | None
    bos_timestamp: int | None
    fvg_timestamp: int | None
    missing_steps: tuple[str, ...]
    reason: str
    sequence_id: str | None = None
    events: tuple[DomainEvent, ...] = ()

    @property
    def completed_steps(self) -> int:
        return sum(item is not None for item in (self.sweep, self.bos, self.fvg))

    @property
    def confirmation_timestamp(self) -> int | None:
        return self.fvg_timestamp if self.sequence_valid else None

    def resolve_sequence_id(self, symbol: str) -> str | None:
        if self.sequence_id is not None:
            return self.sequence_id
        return SetupSequenceEngine.build_sequence_id(
            symbol=symbol,
            direction=self.direction,
            timeframe=self.timeframe,
            sweep_timestamp=self.sweep_timestamp,
            bos_timestamp=self.bos_timestamp,
            fvg_timestamp=self.fvg_timestamp,
        )

    @property
    def event_sequence_consistent(self) -> bool:
        if not self.sequence_valid or self.sequence_id is None:
            return False
        return len(self.events) == 3 and all(
            event.sequence_id == self.sequence_id for event in self.events
        )

    @property
    def sweep_event(self) -> DomainEvent | None:
        return self.events[0] if len(self.events) >= 1 else None

    @property
    def structure_event(self) -> DomainEvent | None:
        return self.events[1] if len(self.events) >= 2 else None

    @property
    def setup_fvg_event(self) -> DomainEvent | None:
        return self.events[2] if len(self.events) >= 3 else None


class SetupSequenceEngine:
    """Verknüpft Sweep, BOS und offenes FVG zu einer kausalen Sequenz."""

    def __init__(self, *, max_bars_between_steps: int | None = None) -> None:
        if max_bars_between_steps is not None and max_bars_between_steps < 1:
            raise ValueError("max_bars_between_steps muss mindestens 1 sein.")
        self.max_bars_between_steps = max_bars_between_steps

    def evaluate(
        self,
        *,
        memory: MarketMemory,
        direction: TradeDirection,
        timeframe: str = "15m",
        as_of_timestamp: Any | None = None,
    ) -> SetupSequenceResult:
        direction_value = getattr(direction, "value", str(direction)).lower()
        if direction_value not in ("long", "short"):
            return self._result(
                status=SequenceStatus.INVALID,
                direction=direction,
                timeframe=timeframe,
                reason="Die Sequenz benötigt eine eindeutige Long- oder Short-Richtung.",
                missing_steps=("Eindeutige Handelsrichtung",),
            )

        timeframe_memory = memory.get_timeframe(timeframe)
        closed_candles = sorted(
            (
                candle
                for candle in timeframe_memory.candles
                if getattr(candle, "is_closed", True)
            ),
            key=lambda candle: self.normalize_timestamp(candle.timestamp),
        )
        candle_timestamps = [
            self.normalize_timestamp(candle.timestamp) for candle in closed_candles
        ]
        cutoff = (
            self.normalize_timestamp(as_of_timestamp)
            if as_of_timestamp is not None
            else (candle_timestamps[-1] if candle_timestamps else None)
        )

        expected_sweep = "sell_side" if direction_value == "long" else "buy_side"
        expected_bos = "bullish" if direction_value == "long" else "bearish"
        expected_fvg = expected_bos

        sweeps = self._filter_and_sort(
            timeframe_memory.liquidity_sweeps,
            timestamp_field="timestamp",
            cutoff=cutoff,
            type_field="sweep_type",
            expected_type=expected_sweep,
        )
        bos_events = self._filter_and_sort(
            timeframe_memory.structure_breaks,
            timestamp_field="timestamp",
            cutoff=cutoff,
            type_field="bos_type",
            expected_type=expected_bos,
        )
        fvgs = self._filter_and_sort(
            timeframe_memory.fair_value_gaps,
            timestamp_field="confirmation_timestamp",
            cutoff=cutoff,
            type_field="fvg_type",
            expected_type=expected_fvg,
        )

        valid_candidates: list[tuple[Any, Any, Any, int, int, int]] = []
        for sweep in reversed(sweeps):
            sweep_ts = self.normalize_timestamp(sweep.timestamp)
            for bos in bos_events:
                bos_ts = self.normalize_timestamp(bos.timestamp)
                if bos_ts <= sweep_ts:
                    continue
                if not self._within_bar_limit(sweep_ts, bos_ts, candle_timestamps):
                    continue
                for fvg in fvgs:
                    fvg_ts = self.normalize_timestamp(fvg.confirmation_timestamp)
                    if fvg_ts <= bos_ts or not self._is_fvg_open_as_of(
                        fvg=fvg,
                        closed_candles=closed_candles,
                        cutoff=cutoff,
                    ):
                        continue
                    if not self._within_bar_limit(bos_ts, fvg_ts, candle_timestamps):
                        continue
                    fvg_at_cutoff = (
                        replace(
                            fvg,
                            is_filled=False,
                            status=FVGStatus.OPEN,
                            role=FVGRole.SETUP,
                        )
                        if fvg.is_filled
                        else fvg
                    )
                    valid_candidates.append(
                        (sweep, bos, fvg_at_cutoff, sweep_ts, bos_ts, fvg_ts)
                    )

        if valid_candidates:
            sweep, bos, fvg, sweep_ts, bos_ts, fvg_ts = max(
                valid_candidates,
                key=lambda item: (item[3], item[5], item[4]),
            )
            sequence_id = self.build_sequence_id(
                symbol=memory.symbol,
                direction=direction,
                timeframe=timeframe,
                sweep_timestamp=sweep_ts,
                bos_timestamp=bos_ts,
                fvg_timestamp=fvg_ts,
            )
            raw_events = (
                EventFactory.from_analysis(
                    sweep,
                    symbol=memory.symbol,
                    timeframe=timeframe,
                ),
                EventFactory.from_analysis(
                    bos,
                    symbol=memory.symbol,
                    timeframe=timeframe,
                ),
                EventFactory.from_analysis(
                    fvg,
                    symbol=memory.symbol,
                    timeframe=timeframe,
                    role="setup",
                ),
            )
            linked_events = (
                EventFactory.link_sequence(raw_events, sequence_id)
                if sequence_id is not None
                else ()
            )
            return SetupSequenceResult(
                status=SequenceStatus.VALID,
                direction=direction,
                timeframe=timeframe,
                sequence_valid=True,
                sweep=sweep,
                bos=bos,
                fvg=fvg,
                sweep_timestamp=sweep_ts,
                bos_timestamp=bos_ts,
                fvg_timestamp=fvg_ts,
                missing_steps=(),
                reason=(
                    f"Gültige {direction_value.upper()}-Sequenz: passender Sweep, "
                    "danach BOS und danach offenes FVG."
                ),
                sequence_id=sequence_id,
                events=linked_events,
            )

        return self._build_incomplete_result(
            direction=direction,
            direction_value=direction_value,
            timeframe=timeframe,
            sweeps=sweeps,
            bos_events=bos_events,
            fvgs=fvgs,
            candle_timestamps=candle_timestamps,
            has_any_events=(
                self._has_event_at_or_before(
                    timeframe_memory.liquidity_sweeps,
                    "timestamp",
                    cutoff,
                )
                or self._has_event_at_or_before(
                    timeframe_memory.structure_breaks,
                    "timestamp",
                    cutoff,
                )
                or self._has_event_at_or_before(
                    timeframe_memory.fair_value_gaps,
                    "confirmation_timestamp",
                    cutoff,
                )
            ),
        )

    def _build_incomplete_result(
        self,
        *,
        direction: TradeDirection,
        direction_value: str,
        timeframe: str,
        sweeps: list[Any],
        bos_events: list[Any],
        fvgs: list[Any],
        candle_timestamps: list[int],
        has_any_events: bool,
    ) -> SetupSequenceResult:
        sweep = sweeps[-1] if sweeps else None
        bos = None
        fvg = None
        missing: list[str] = []

        sweep_name = (
            "Sell-Side Sweep" if direction_value == "long" else "Buy-Side Sweep"
        )
        bos_name = (
            "bullish BOS nach Sweep"
            if direction_value == "long"
            else "bearish BOS nach Sweep"
        )
        fvg_name = (
            "offenes bullish FVG nach BOS"
            if direction_value == "long"
            else "offenes bearish FVG nach BOS"
        )

        if sweep is None:
            missing.extend((sweep_name, bos_name, fvg_name))
            reason = f"Passender {sweep_name} vor dem BOS fehlt."
        else:
            sweep_ts = self.normalize_timestamp(sweep.timestamp)
            bos = next(
                (
                    event
                    for event in bos_events
                    if self.normalize_timestamp(event.timestamp) > sweep_ts
                    and self._within_bar_limit(
                        sweep_ts,
                        self.normalize_timestamp(event.timestamp),
                        candle_timestamps,
                    )
                ),
                None,
            )
            if bos is None:
                missing.extend((bos_name, fvg_name))
                reason = f"Nach dem passenden {sweep_name} fehlt ein {bos_name}."
            else:
                bos_ts = self.normalize_timestamp(bos.timestamp)
                fvg = next(
                    (
                        event
                        for event in fvgs
                        if self.normalize_timestamp(event.confirmation_timestamp)
                        > bos_ts
                        and self._within_bar_limit(
                            bos_ts,
                            self.normalize_timestamp(event.confirmation_timestamp),
                            candle_timestamps,
                        )
                    ),
                    None,
                )
                missing.append(fvg_name)
                if fvg is not None and fvg.is_filled:
                    reason = f"Das passende {fvg_name} ist bereits gefüllt."
                else:
                    reason = f"Nach dem {bos_name} fehlt ein {fvg_name}."

        status = (
            SequenceStatus.INCOMPLETE
            if has_any_events
            else SequenceStatus.NOT_AVAILABLE
        )
        return SetupSequenceResult(
            status=status,
            direction=direction,
            timeframe=timeframe,
            sequence_valid=False,
            sweep=sweep,
            bos=bos,
            fvg=fvg,
            sweep_timestamp=(
                self.normalize_timestamp(sweep.timestamp) if sweep is not None else None
            ),
            bos_timestamp=(
                self.normalize_timestamp(bos.timestamp) if bos is not None else None
            ),
            fvg_timestamp=(
                self.normalize_timestamp(fvg.confirmation_timestamp)
                if fvg is not None
                else None
            ),
            missing_steps=tuple(missing),
            reason=reason,
        )

    def _within_bar_limit(
        self,
        start_timestamp: int,
        end_timestamp: int,
        candle_timestamps: list[int],
    ) -> bool:
        if self.max_bars_between_steps is None:
            return True
        if not candle_timestamps:
            return False
        start_index = bisect_left(candle_timestamps, start_timestamp)
        end_index = bisect_left(candle_timestamps, end_timestamp)
        return end_index - start_index <= self.max_bars_between_steps

    @classmethod
    def _is_fvg_open_as_of(
        cls,
        *,
        fvg: FairValueGap,
        closed_candles: list[Any],
        cutoff: int | None,
    ) -> bool:
        if cutoff is None or not closed_candles:
            return not fvg.is_filled

        confirmation = cls.normalize_timestamp(fvg.confirmation_timestamp)
        for candle in closed_candles:
            timestamp = cls.normalize_timestamp(candle.timestamp)
            if timestamp <= confirmation or timestamp > cutoff:
                continue
            if fvg.fvg_type.value == "bullish" and candle.low <= fvg.lower_bound:
                return False
            if fvg.fvg_type.value == "bearish" and candle.high >= fvg.upper_bound:
                return False
        return True

    @classmethod
    def _filter_and_sort(
        cls,
        events: Iterable[Any],
        *,
        timestamp_field: str,
        cutoff: int | None,
        type_field: str,
        expected_type: str,
    ) -> list[Any]:
        matching: list[Any] = []
        for event in events:
            timestamp = cls.normalize_timestamp(getattr(event, timestamp_field))
            event_type = getattr(getattr(event, type_field), "value", "")
            if event_type != expected_type:
                continue
            if cutoff is not None and timestamp > cutoff:
                continue
            matching.append(event)
        return sorted(
            matching,
            key=lambda event: cls.normalize_timestamp(getattr(event, timestamp_field)),
        )

    @classmethod
    def _has_event_at_or_before(
        cls,
        events: Iterable[Any],
        timestamp_field: str,
        cutoff: int | None,
    ) -> bool:
        return any(
            cutoff is None
            or cls.normalize_timestamp(getattr(event, timestamp_field)) <= cutoff
            for event in events
        )

    @staticmethod
    def normalize_timestamp(value: Any) -> int:
        if isinstance(value, datetime):
            moment = (
                value
                if value.tzinfo is not None
                else value.replace(tzinfo=timezone.utc)
            )
            return int(moment.timestamp() * 1000)
        if isinstance(value, date):
            moment = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
            return int(moment.timestamp() * 1000)
        if isinstance(value, str):
            stripped = value.strip()
            try:
                value = float(stripped)
            except ValueError:
                moment = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                return int(moment.timestamp() * 1000)
        if isinstance(value, (int, float)):
            numeric = float(value)
            # Unix-Sekunden sauber auf die im Projekt verwendeten Millisekunden bringen.
            if abs(numeric) < 100_000_000_000:
                numeric *= 1000
            return int(numeric)
        raise TypeError(f"Nicht unterstützter Zeitstempel: {value!r}")

    @classmethod
    def build_sequence_id(
        cls,
        *,
        symbol: str,
        direction: TradeDirection,
        timeframe: str,
        sweep_timestamp: Any | None,
        bos_timestamp: Any | None,
        fvg_timestamp: Any | None,
    ) -> str | None:
        if any(
            value is None for value in (sweep_timestamp, bos_timestamp, fvg_timestamp)
        ):
            return None
        direction_value = getattr(direction, "value", str(direction)).upper()
        normalized_symbol = symbol.strip().upper().replace(" ", "-")
        return (
            f"{normalized_symbol}:{timeframe}:{direction_value}:"
            f"{cls.normalize_timestamp(sweep_timestamp)}:"
            f"{cls.normalize_timestamp(bos_timestamp)}:"
            f"{cls.normalize_timestamp(fvg_timestamp)}"
        )

    @staticmethod
    def _result(
        *,
        status: SequenceStatus,
        direction: TradeDirection,
        timeframe: str,
        reason: str,
        missing_steps: tuple[str, ...],
    ) -> SetupSequenceResult:
        return SetupSequenceResult(
            status=status,
            direction=direction,
            timeframe=timeframe,
            sequence_valid=False,
            sweep=None,
            bos=None,
            fvg=None,
            sweep_timestamp=None,
            bos_timestamp=None,
            fvg_timestamp=None,
            missing_steps=missing_steps,
            reason=reason,
        )
