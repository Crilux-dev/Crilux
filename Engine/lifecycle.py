from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

from engine.setup_state import SetupState


@dataclass(frozen=True, slots=True)
class StateTransition:
    sequence_id: str
    from_state: SetupState
    to_state: SetupState
    timestamp: int
    reason: str


@dataclass(frozen=True, slots=True)
class LifecycleResult:
    sequence_id: str
    state: SetupState
    transitions: tuple[StateTransition, ...]
    changed: bool


class SetupLifecycleEngine:
    """Erzwingt erlaubte, nachvollziehbare Setup-Zustandsübergänge."""

    ALLOWED_TRANSITIONS: dict[SetupState, frozenset[SetupState]] = {
        SetupState.NO_SETUP: frozenset({SetupState.OBSERVING, SetupState.CANCELLED}),
        SetupState.OBSERVING: frozenset(
            {
                SetupState.SEQUENCE_FORMING,
                SetupState.INVALIDATED,
                SetupState.CANCELLED,
            }
        ),
        SetupState.SEQUENCE_FORMING: frozenset(
            {
                SetupState.ARMED,
                SetupState.EXPIRED,
                SetupState.INVALIDATED,
                SetupState.CANCELLED,
            }
        ),
        SetupState.ARMED: frozenset(
            {
                SetupState.ENTRY_READY,
                SetupState.EXPIRED,
                SetupState.MISSED,
                SetupState.INVALIDATED,
                SetupState.CANCELLED,
            }
        ),
        SetupState.ENTRY_READY: frozenset(
            {
                SetupState.TRADE_READY,
                SetupState.EXPIRED,
                SetupState.MISSED,
                SetupState.INVALIDATED,
                SetupState.CANCELLED,
            }
        ),
        SetupState.TRADE_READY: frozenset(
            {
                SetupState.ACTIVE,
                SetupState.EXPIRED,
                SetupState.MISSED,
                SetupState.INVALIDATED,
                SetupState.CANCELLED,
            }
        ),
        SetupState.ACTIVE: frozenset(
            {
                SetupState.STOPPED,
                SetupState.TARGET_HIT,
                SetupState.CANCELLED,
            }
        ),
        SetupState.EXPIRED: frozenset(),
        SetupState.MISSED: frozenset(),
        SetupState.INVALIDATED: frozenset(),
        SetupState.STOPPED: frozenset(),
        SetupState.TARGET_HIT: frozenset(),
        SetupState.CANCELLED: frozenset(),
    }

    def transition(
        self,
        *,
        sequence_id: str,
        current_state: SetupState,
        target_state: SetupState,
        reason: str,
        timestamp: int | None = None,
    ) -> StateTransition:
        if target_state not in self.ALLOWED_TRANSITIONS[current_state]:
            raise ValueError(
                f"Unerlaubter Setup-Übergang: {current_state.name} → "
                f"{target_state.name}."
            )
        return StateTransition(
            sequence_id=sequence_id,
            from_state=current_state,
            to_state=target_state,
            timestamp=timestamp or self._now_ms(),
            reason=reason,
        )

    def reconcile(
        self,
        *,
        sequence_id: str,
        current_state: SetupState,
        target_state: SetupState,
        reason: str,
        timestamp: int | None = None,
    ) -> LifecycleResult:
        if current_state == target_state:
            return LifecycleResult(
                sequence_id=sequence_id,
                state=current_state,
                transitions=(),
                changed=False,
            )
        path = self._shortest_path(current_state, target_state)
        if path is None:
            raise ValueError(
                f"Setup-State kann nicht von {current_state.name} auf "
                f"{target_state.name} überführt werden."
            )
        transition_time = timestamp or self._now_ms()
        transitions = tuple(
            self.transition(
                sequence_id=sequence_id,
                current_state=source,
                target_state=destination,
                reason=(
                    reason
                    if index == len(path) - 2
                    else "Automatisch dokumentierter Zwischenzustand."
                ),
                timestamp=transition_time,
            )
            for index, (source, destination) in enumerate(zip(path, path[1:]))
        )
        return LifecycleResult(
            sequence_id=sequence_id,
            state=target_state,
            transitions=transitions,
            changed=True,
        )

    def _shortest_path(
        self,
        start: SetupState,
        target: SetupState,
    ) -> tuple[SetupState, ...] | None:
        queue: deque[tuple[SetupState, ...]] = deque(((start,),))
        visited = {start}
        while queue:
            path = queue.popleft()
            current = path[-1]
            for next_state in self.ALLOWED_TRANSITIONS[current]:
                if next_state == target:
                    return (*path, next_state)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((*path, next_state))
        return None

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(timezone.utc).timestamp() * 1000)
