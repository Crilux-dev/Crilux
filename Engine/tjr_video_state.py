from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from engine.tjr_models import TjrStatus


@dataclass(frozen=True, slots=True)
class VideoStateTransition:
    audit_id: str
    sequence_id: str
    trade_id: str | None
    previous: TjrStatus
    current: TjrStatus
    timestamp: int
    triggering_event: str
    reason: str
    accepted: bool


class InvalidVideoStateTransition(ValueError):
    pass


class TjrVideoStateMachine:
    """Strict setup/order/position state transitions for the video strategy."""

    _ALLOWED: dict[TjrStatus, frozenset[TjrStatus]] = {
        TjrStatus.NO_SETUP: frozenset(
            {TjrStatus.WAITING_SESSION, TjrStatus.WAITING_SWEEP}
        ),
        TjrStatus.WAITING_SESSION: frozenset(
            {TjrStatus.WAITING_SWEEP, TjrStatus.BLOCKED_BY_SESSION}
        ),
        TjrStatus.WAITING_SWEEP: frozenset({TjrStatus.SWEEP_DETECTED}),
        TjrStatus.SWEEP_DETECTED: frozenset(
            {TjrStatus.WAITING_MSS, TjrStatus.SETUP_INVALIDATED}
        ),
        TjrStatus.WAITING_MSS: frozenset(
            {
                TjrStatus.MSS_CONFIRMED,
                TjrStatus.SETUP_EXPIRED,
                TjrStatus.SETUP_INVALIDATED,
            }
        ),
        TjrStatus.MSS_CONFIRMED: frozenset({TjrStatus.WAITING_POI}),
        TjrStatus.WAITING_POI: frozenset(
            {TjrStatus.POI_AVAILABLE, TjrStatus.SETUP_EXPIRED}
        ),
        TjrStatus.POI_AVAILABLE: frozenset({TjrStatus.WAITING_REACTION}),
        TjrStatus.WAITING_REACTION: frozenset(
            {
                TjrStatus.ENTRY_READY,
                TjrStatus.SETUP_EXPIRED,
                TjrStatus.SETUP_INVALIDATED,
            }
        ),
        TjrStatus.ENTRY_READY: frozenset(
            {
                TjrStatus.TRADE_READY,
                TjrStatus.BLOCKED_BY_RISK,
                TjrStatus.BLOCKED_BY_POSITION,
                TjrStatus.BLOCKED_BY_DAILY_LIMIT,
                TjrStatus.BLOCKED_BY_SESSION,
            }
        ),
        TjrStatus.TRADE_READY: frozenset({TjrStatus.ENTRY_SUBMITTING}),
        TjrStatus.ENTRY_SUBMITTING: frozenset(
            {
                TjrStatus.ENTRY_PENDING,
                TjrStatus.PARTIALLY_FILLED,
                TjrStatus.POSITION_ACTIVE,
                TjrStatus.RECONCILIATION_REQUIRED,
                TjrStatus.ERROR,
            }
        ),
        TjrStatus.ENTRY_PENDING: frozenset(
            {
                TjrStatus.PARTIALLY_FILLED,
                TjrStatus.POSITION_ACTIVE,
                TjrStatus.RECONCILIATION_REQUIRED,
            }
        ),
        TjrStatus.PARTIALLY_FILLED: frozenset(
            {TjrStatus.POSITION_ACTIVE, TjrStatus.RECONCILIATION_REQUIRED}
        ),
        TjrStatus.POSITION_ACTIVE: frozenset(
            {TjrStatus.TP1_PENDING, TjrStatus.STOPPED_OUT}
        ),
        TjrStatus.TP1_PENDING: frozenset(
            {
                TjrStatus.TP1_PARTIALLY_FILLED,
                TjrStatus.TP1_FILLED,
                TjrStatus.STOPPED_OUT,
            }
        ),
        TjrStatus.TP1_PARTIALLY_FILLED: frozenset(
            {TjrStatus.TP1_FILLED, TjrStatus.STOPPED_OUT}
        ),
        TjrStatus.TP1_FILLED: frozenset({TjrStatus.BREAK_EVEN_PENDING}),
        TjrStatus.BREAK_EVEN_PENDING: frozenset(
            {TjrStatus.BREAK_EVEN_ACTIVE, TjrStatus.RECONCILIATION_REQUIRED}
        ),
        TjrStatus.BREAK_EVEN_ACTIVE: frozenset(
            {TjrStatus.TP2_PENDING, TjrStatus.STOPPED_OUT}
        ),
        TjrStatus.TP2_PENDING: frozenset({TjrStatus.TP2_FILLED, TjrStatus.STOPPED_OUT}),
        TjrStatus.TP2_FILLED: frozenset({TjrStatus.POSITION_CLOSED}),
        TjrStatus.STOPPED_OUT: frozenset({TjrStatus.POSITION_CLOSED}),
        TjrStatus.RECONCILIATION_REQUIRED: frozenset(
            {TjrStatus.ERROR, TjrStatus.ENTRY_PENDING, TjrStatus.POSITION_ACTIVE}
        ),
    }

    def __init__(self) -> None:
        self.audit_log: list[VideoStateTransition] = []

    def transition(
        self,
        *,
        sequence_id: str,
        previous: TjrStatus,
        current: TjrStatus,
        timestamp: int,
        reason: str,
        trade_id: str | None = None,
        triggering_event: str = "DERIVED_STATE",
    ) -> VideoStateTransition:
        accepted = current in self._ALLOWED.get(previous, frozenset())
        audit_id = sha256(
            (
                f"{sequence_id}|{trade_id or '-'}|{previous.value}|{current.value}|"
                f"{timestamp}|{triggering_event}|{reason}|{accepted}"
            ).encode("utf-8")
        ).hexdigest()
        event = VideoStateTransition(
            audit_id=audit_id,
            sequence_id=sequence_id,
            trade_id=trade_id,
            previous=previous,
            current=current,
            timestamp=timestamp,
            triggering_event=triggering_event,
            reason=reason,
            accepted=accepted,
        )
        self.audit_log.append(event)
        if not accepted:
            raise InvalidVideoStateTransition(
                f"Ungültiger Statuswechsel: {previous.name} -> {current.name}"
            )
        return event
