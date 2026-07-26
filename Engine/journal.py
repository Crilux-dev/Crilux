from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256

from engine.decision import DecisionResult
from engine.entry import EntryResult
from engine.mentor import MentorResult
from engine.persistence import AtlasRepository
from engine.risk import RiskPlan
from engine.scoring import AtlasScorecard
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupStateResult
from engine.take_profit import TakeProfitResult
from engine.trade_plan_validation import ValidationResult


@dataclass(frozen=True, slots=True)
class JournalEntry:
    entry_id: str
    created_at: int
    symbol: str
    sequence_id: str | None
    direction: str
    setup_state: str
    entry_model: str
    sweep: str | None
    structure_break: str | None
    setup_fvg: str | None
    entry: float | None
    execution_stop: float | None
    setup_invalidation: float | None
    target: float | None
    gross_rr: float | None
    net_rr: float | None
    direction_evidence: int
    setup_quality: int
    trade_readiness: int
    conflict_penalty: int
    validation_status: str
    rule_violations: tuple[str, ...]
    mentor_comment: str
    result_r: float | None = None
    fees: float | None = None
    missed_setup: bool = False
    manual_notes: str | None = None
    emotions: str | None = None


class JournalEngine:
    """Journalisiert Fakten; manuelle Notizen bleiben ausdrücklich optional."""

    def __init__(self, repository: AtlasRepository | None = None) -> None:
        self.repository = repository

    def create(
        self,
        *,
        symbol: str,
        decision: DecisionResult,
        sequence: SetupSequenceResult,
        state: SetupStateResult,
        entry: EntryResult,
        risk: RiskPlan,
        target: TakeProfitResult,
        validation: ValidationResult,
        scorecard: AtlasScorecard,
        mentor: MentorResult,
        timestamp: int | None = None,
        manual_notes: str | None = None,
        emotions: str | None = None,
    ) -> JournalEntry:
        created_at = timestamp or self._now_ms()
        sequence_id = sequence.resolve_sequence_id(symbol)
        entry_id = sha256(
            f"journal|{symbol}|{sequence_id}|{created_at}".encode("utf-8")
        ).hexdigest()
        journal = JournalEntry(
            entry_id=entry_id,
            created_at=created_at,
            symbol=symbol,
            sequence_id=sequence_id,
            direction=decision.direction.value,
            setup_state=state.status.value,
            entry_model=entry.entry_model.value,
            sweep=(sequence.sweep.sweep_type.value if sequence.sweep else None),
            structure_break=(sequence.bos.bos_type.value if sequence.bos else None),
            setup_fvg=(sequence.fvg.fvg_type.value if sequence.fvg else None),
            entry=entry.entry_price,
            execution_stop=risk.stop_loss,
            setup_invalidation=validation.setup_invalidation,
            target=target.take_profit,
            gross_rr=validation.gross_rr,
            net_rr=validation.net_rr,
            direction_evidence=scorecard.direction_evidence.points,
            setup_quality=scorecard.setup_quality.points,
            trade_readiness=scorecard.trade_readiness.points,
            conflict_penalty=scorecard.conflict_penalty.points,
            validation_status=validation.status.value,
            rule_violations=validation.failed_checks,
            mentor_comment=mentor.conclusion,
            missed_setup=state.status.value == "missed",
            manual_notes=manual_notes,
            emotions=emotions,
        )
        if self.repository is not None:
            self.repository.save_journal_entry(
                entry_id=entry_id,
                sequence_id=sequence_id,
                setup_state=state.status.value,
                payload=journal,
            )
        return journal

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(timezone.utc).timestamp() * 1000)
