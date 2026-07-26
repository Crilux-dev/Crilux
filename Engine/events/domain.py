from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Iterable
from uuid import NAMESPACE_URL, uuid5


class EventType(str, Enum):
    SWING = "swing"
    LIQUIDITY_SWEEP = "liquidity_sweep"
    STRUCTURE_BREAK = "structure_break"
    BOS = "bos"
    CHOCH = "choch"
    MSS = "mss"
    FVG = "fvg"
    ENTRY_FVG = "entry_fvg"
    ENTRY_TRIGGER = "entry_trigger"
    INVALIDATION = "invalidation"
    TARGET = "target"
    TRADE_STATE = "trade_state"


class EventDirection(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class EventStatus(str, Enum):
    DETECTED = "detected"
    CONFIRMED = "confirmed"
    OPEN = "open"
    ACTIVE = "active"
    PARTIALLY_FILLED = "partially_filled"
    MITIGATED = "mitigated"
    FILLED = "filled"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class DomainEvent:
    event_id: str
    event_type: EventType
    sequence_id: str | None
    parent_event_id: str | None
    symbol: str
    timeframe: str
    timestamp: int
    detected_at: int
    direction: EventDirection
    status: EventStatus
    source: str
    metadata: tuple[tuple[str, str], ...] = ()

    def link(
        self,
        sequence_id: str,
        *,
        parent_event_id: str | None = None,
    ) -> DomainEvent:
        return replace(
            self,
            sequence_id=sequence_id,
            parent_event_id=(
                self.parent_event_id if parent_event_id is None else parent_event_id
            ),
        )


class EventFactory:
    """Normalisiert bestehende Analyseobjekte in ein gemeinsames Event-Modell."""

    @classmethod
    def from_analysis(
        cls,
        event: Any,
        *,
        symbol: str,
        timeframe: str,
        sequence_id: str | None = None,
        parent_event_id: str | None = None,
        role: str | None = None,
    ) -> DomainEvent:
        event_type, direction, status, timestamp = cls._describe(event, role=role)
        metadata = cls._metadata(event, role=role)
        event_id = cls.build_event_id(
            event_type=event_type,
            symbol=symbol,
            timeframe=timeframe,
            timestamp=timestamp,
            direction=direction,
            metadata=metadata,
        )
        return DomainEvent(
            event_id=event_id,
            event_type=event_type,
            sequence_id=sequence_id,
            parent_event_id=parent_event_id,
            symbol=symbol,
            timeframe=timeframe,
            timestamp=timestamp,
            detected_at=int(datetime.now(timezone.utc).timestamp() * 1000),
            direction=direction,
            status=status,
            source=f"{event.__class__.__module__}.{event.__class__.__name__}",
            metadata=metadata,
        )

    @classmethod
    def create(
        cls,
        *,
        event_type: EventType,
        symbol: str,
        timeframe: str,
        timestamp: Any,
        direction: EventDirection,
        status: EventStatus,
        source: str,
        sequence_id: str | None = None,
        parent_event_id: str | None = None,
        metadata: Iterable[tuple[str, str]] = (),
    ) -> DomainEvent:
        normalized_timestamp = cls._normalize_timestamp(timestamp)
        normalized_metadata = tuple(sorted(metadata))
        return DomainEvent(
            event_id=cls.build_event_id(
                event_type=event_type,
                symbol=symbol,
                timeframe=timeframe,
                timestamp=normalized_timestamp,
                direction=direction,
                metadata=normalized_metadata,
            ),
            event_type=event_type,
            sequence_id=sequence_id,
            parent_event_id=parent_event_id,
            symbol=symbol,
            timeframe=timeframe,
            timestamp=normalized_timestamp,
            detected_at=int(datetime.now(timezone.utc).timestamp() * 1000),
            direction=direction,
            status=status,
            source=source,
            metadata=normalized_metadata,
        )

    @staticmethod
    def build_event_id(
        *,
        event_type: EventType,
        symbol: str,
        timeframe: str,
        timestamp: int,
        direction: EventDirection,
        metadata: Iterable[tuple[str, str]] = (),
    ) -> str:
        canonical = "|".join(
            (
                symbol.strip().upper(),
                timeframe,
                event_type.value,
                str(timestamp),
                direction.value,
                *(f"{key}={value}" for key, value in sorted(metadata)),
            )
        )
        return str(uuid5(NAMESPACE_URL, f"atlas://event/{canonical}"))

    @staticmethod
    def link_sequence(
        events: Iterable[DomainEvent],
        sequence_id: str,
    ) -> tuple[DomainEvent, ...]:
        linked: list[DomainEvent] = []
        parent: str | None = None
        for event in events:
            current = event.link(sequence_id, parent_event_id=parent)
            linked.append(current)
            parent = current.event_id
        return tuple(linked)

    @staticmethod
    def _describe(
        event: Any,
        *,
        role: str | None,
    ) -> tuple[EventType, EventDirection, EventStatus, int]:
        if hasattr(event, "sweep_type"):
            side = event.sweep_type.value
            direction = (
                EventDirection.BEARISH if side == "buy_side" else EventDirection.BULLISH
            )
            return (
                EventType.LIQUIDITY_SWEEP,
                direction,
                EventStatus.CONFIRMED,
                EventFactory._normalize_timestamp(event.timestamp),
            )
        if hasattr(event, "bos_type"):
            return (
                EventType.BOS,
                EventDirection(event.bos_type.value),
                EventStatus.CONFIRMED,
                EventFactory._normalize_timestamp(event.timestamp),
            )
        if hasattr(event, "fvg_type"):
            event_type = EventType.ENTRY_FVG if role == "entry" else EventType.FVG
            return (
                event_type,
                EventDirection(event.fvg_type.value),
                EventStatus.FILLED if event.is_filled else EventStatus.OPEN,
                EventFactory._normalize_timestamp(event.confirmation_timestamp),
            )
        if hasattr(event, "swing_type"):
            direction = (
                EventDirection.BEARISH
                if "high" in str(event.swing_type).lower()
                else EventDirection.BULLISH
            )
            return (
                EventType.SWING,
                direction,
                EventStatus.CONFIRMED,
                EventFactory._normalize_timestamp(event.timestamp),
            )
        raise TypeError(f"Nicht unterstütztes Analyseereignis: {event!r}")

    @staticmethod
    def _metadata(
        event: Any,
        *,
        role: str | None,
    ) -> tuple[tuple[str, str], ...]:
        fields = (
            "swing_price",
            "broken_level",
            "lower_bound",
            "upper_bound",
            "middle",
            "price",
        )
        values = [
            (name, str(getattr(event, name)))
            for name in fields
            if getattr(event, name, None) is not None
        ]
        if role is not None:
            values.append(("role", role))
        return tuple(sorted(values))

    @staticmethod
    def _normalize_timestamp(value: Any) -> int:
        if isinstance(value, datetime):
            moment = (
                value
                if value.tzinfo is not None
                else value.replace(tzinfo=timezone.utc)
            )
            return int(moment.timestamp() * 1000)
        if isinstance(value, date):
            return int(
                datetime(
                    value.year,
                    value.month,
                    value.day,
                    tzinfo=timezone.utc,
                ).timestamp()
                * 1000
            )
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                return int(moment.timestamp() * 1000)
        if isinstance(value, (int, float)):
            numeric = float(value)
            if abs(numeric) < 100_000_000_000:
                numeric *= 1000
            return int(numeric)
        raise TypeError(f"Nicht unterstützter Zeitstempel: {value!r}")
