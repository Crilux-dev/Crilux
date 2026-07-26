from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from uuid import uuid4

from engine.events import DomainEvent
from engine.lifecycle import StateTransition
from engine.market.candle import Candle
from engine.market_state import SetupTransitionEvent
from engine.setup_sequence import SetupSequenceResult
from engine.setup_state import SetupState
from engine.tjr_models import TjrResult

SCHEMA_VERSION = 7
PROCESS_INSTANCE_ID = f"{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class RepositoryStatus:
    available: bool
    database_path: str
    schema_version: int | None
    error: str | None = None


class AtlasRepository:
    """SQLite-Repository; Analyse-Engines enthalten dadurch kein SQL."""

    PLAN_TABLES = frozenset(
        {
            "entry_plans",
            "risk_plans",
            "target_plans",
            "validation_results",
            "mentor_reviews",
        }
    )

    def __init__(self, database_path: str | Path = "data/atlas.db") -> None:
        self.database_path = Path(database_path)
        self.corrupt_backup_path: Path | None = None
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._initialize()
        except sqlite3.DatabaseError:
            self._backup_corrupt_database()
            self._initialize()

    def status(self) -> RepositoryStatus:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT MAX(version) FROM schema_version"
                ).fetchone()
            return RepositoryStatus(
                available=True,
                database_path=str(self.database_path),
                schema_version=int(row[0]) if row and row[0] is not None else None,
            )
        except sqlite3.Error as error:
            return RepositoryStatus(
                available=False,
                database_path=str(self.database_path),
                schema_version=None,
                error=str(error),
            )

    def save_candles(
        self,
        *,
        symbol: str,
        timeframe: str,
        candles: Iterable[Candle],
        keep: int = 300,
    ) -> None:
        items = tuple(candles)
        if keep < 1:
            raise ValueError("keep muss positiv sein.")
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO candles(
                    symbol, timeframe, timestamp, payload
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    (
                        symbol,
                        timeframe,
                        int(candle.timestamp),
                        self._to_json(candle),
                    )
                    for candle in items
                ),
            )
            connection.execute(
                """
                DELETE FROM candles
                WHERE symbol = ? AND timeframe = ? AND timestamp NOT IN (
                    SELECT timestamp FROM candles
                    WHERE symbol = ? AND timeframe = ?
                    ORDER BY timestamp DESC LIMIT ?
                )
                """,
                (symbol, timeframe, symbol, timeframe, keep),
            )

    def load_candles(
        self,
        *,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> tuple[Candle, ...]:
        if limit < 1:
            raise ValueError("limit muss positiv sein.")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT payload FROM candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (symbol, timeframe, limit),
            ).fetchall()
        candles: list[Candle] = []
        for row in reversed(rows):
            payload = json.loads(row[0])
            if isinstance(payload, dict):
                candles.append(Candle(**payload))
        return tuple(candles)

    def upsert_sequence(self, sequence: SetupSequenceResult, symbol: str) -> None:
        sequence_id = sequence.resolve_sequence_id(symbol)
        if sequence_id is None:
            return
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO setup_sequences (
                    sequence_id, symbol, direction, timeframe, status,
                    created_at, updated_at, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sequence_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    payload=excluded.payload
                """,
                (
                    sequence_id,
                    symbol,
                    sequence.direction.value,
                    sequence.timeframe,
                    sequence.status.value,
                    sequence.sweep_timestamp,
                    self._now_ms(),
                    self._to_json(sequence),
                ),
            )
            self._save_market_events(connection, sequence.events)

    def record_state_transition(self, transition: StateTransition) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO state_transitions (
                    transition_id, sequence_id, from_state, to_state,
                    timestamp, reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self._stable_id(
                        transition.sequence_id,
                        transition.from_state.value,
                        transition.to_state.value,
                        transition.timestamp,
                    ),
                    transition.sequence_id,
                    transition.from_state.value,
                    transition.to_state.value,
                    transition.timestamp,
                    transition.reason,
                ),
            )

    def latest_state(self, sequence_id: str) -> SetupState | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT to_state
                FROM state_transitions
                WHERE sequence_id = ?
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
                """,
                (sequence_id,),
            ).fetchone()
        return SetupState(row[0]) if row else None

    def save_plan(
        self,
        table: str,
        *,
        sequence_id: str,
        status: str,
        payload: Any,
        timestamp: int | None = None,
    ) -> str:
        if table not in self.PLAN_TABLES:
            raise ValueError(f"Nicht unterstützte Plan-Tabelle: {table}")
        created_at = timestamp or self._now_ms()
        record_id = self._stable_id(
            table,
            sequence_id,
            status,
            self._to_json(payload),
        )
        with self._connect() as connection:
            connection.execute(
                f"""
                INSERT OR REPLACE INTO {table} (
                    record_id, sequence_id, status, created_at, payload
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    sequence_id,
                    status,
                    created_at,
                    self._to_json(payload),
                ),
            )
        return record_id

    def record_engine_run(
        self,
        *,
        symbol: str,
        status: str,
        started_at: int,
        completed_at: int,
        error: str | None = None,
        payload: Any = None,
    ) -> str:
        run_id = self._stable_id(symbol, started_at, completed_at, status)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO engine_runs (
                    run_id, symbol, status, started_at, completed_at,
                    duration_ms, error, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    symbol,
                    status,
                    started_at,
                    completed_at,
                    max(0, completed_at - started_at),
                    error,
                    self._to_json(payload),
                ),
            )
        return run_id

    def save_configuration_snapshot(self, payload: Any) -> str:
        encoded = self._to_json(payload)
        snapshot_id = self._stable_id("configuration", encoded)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO configuration_snapshots (
                    snapshot_id, created_at, payload
                ) VALUES (?, ?, ?)
                """,
                (snapshot_id, self._now_ms(), encoded),
            )
        return snapshot_id

    def has_paper_trade(self, sequence_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM paper_trades WHERE sequence_id = ? LIMIT 1",
                (sequence_id,),
            ).fetchone()
        return row is not None

    def register_signal(
        self,
        *,
        signal_id: str,
        sequence_id: str,
        entry_event_id: str,
        symbol: str,
        direction: str,
        status: str,
        validation_hash: str,
        payload: Any,
    ) -> bool:
        """Registriert ein Signal atomar und meldet Duplikate als False."""

        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO signals (
                        signal_id, sequence_id, entry_event_id, symbol, direction,
                        status, validation_hash, created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        signal_id,
                        sequence_id,
                        entry_event_id,
                        symbol,
                        direction,
                        status,
                        validation_hash,
                        self._now_ms(),
                        self._now_ms(),
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def update_signal_status(self, signal_id: str, status: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE signals SET status = ?, updated_at = ? WHERE signal_id = ?",
                (status, self._now_ms(), signal_id),
            )

    def signal_exists(self, signal_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM signals WHERE signal_id = ? LIMIT 1",
                (signal_id,),
            ).fetchone()
        return row is not None

    def create_paper_trade(
        self,
        *,
        trade_id: str,
        sequence_id: str,
        status: str,
        payload: Any,
    ) -> bool:
        """Reserviert einen Trade atomar über die UNIQUE-Sequence-ID."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO paper_trades (
                    trade_id, sequence_id, status, opened_at, updated_at, payload
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_id,
                    sequence_id,
                    status,
                    self._now_ms(),
                    self._now_ms(),
                    self._to_json(payload),
                ),
            )
        return cursor.rowcount == 1

    def create_signal_and_paper_trade(
        self,
        *,
        signal_id: str,
        sequence_id: str,
        entry_event_id: str,
        symbol: str,
        direction: str,
        validation_hash: str,
        signal_payload: Any,
        trade_id: str,
        trade_status: str,
        trade_payload: Any,
    ) -> bool:
        """Atomically commits the unique signal and its paper trade."""

        now = self._now_ms()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO signals (
                        signal_id, sequence_id, entry_event_id, symbol, direction,
                        status, validation_hash, created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        signal_id,
                        sequence_id,
                        entry_event_id,
                        symbol,
                        direction,
                        "traded",
                        validation_hash,
                        now,
                        now,
                        self._to_json(signal_payload),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO paper_trades (
                        trade_id, sequence_id, status, opened_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade_id,
                        sequence_id,
                        trade_status,
                        now,
                        now,
                        self._to_json(trade_payload),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO active_positions(trade_id, updated_at, payload)
                    VALUES (?, ?, ?)
                    """,
                    (trade_id, now, self._to_json(trade_payload)),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def save_paper_trade(
        self,
        *,
        trade_id: str,
        sequence_id: str,
        status: str,
        payload: Any,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO paper_trades (
                    trade_id, sequence_id, status, opened_at, updated_at, payload
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    payload=excluded.payload
                """,
                (
                    trade_id,
                    sequence_id,
                    status,
                    self._now_ms(),
                    self._now_ms(),
                    self._to_json(payload),
                ),
            )
        self._mirror_position(
            trade_id=trade_id,
            status=status,
            payload=payload,
        )

    def load_paper_trade_payloads(
        self,
        *,
        statuses: Iterable[str] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        values = tuple(statuses or ())
        query = "SELECT payload FROM paper_trades"
        parameters: tuple[Any, ...] = ()
        if values:
            placeholders = ",".join("?" for _ in values)
            query += f" WHERE status IN ({placeholders})"
            parameters = values
        query += " ORDER BY opened_at, trade_id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        payloads: list[dict[str, Any]] = []
        for row in rows:
            decoded = json.loads(row[0])
            if isinstance(decoded, dict):
                payloads.append(decoded)
        return tuple(payloads)

    def record_paper_trade_event(
        self,
        *,
        event_id: str,
        trade_id: str,
        event_type: str,
        timestamp: int,
        payload: Any,
    ) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO paper_trade_events (
                    event_id, trade_id, event_type, timestamp, payload
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    trade_id,
                    event_type,
                    timestamp,
                    self._to_json(payload),
                ),
            )
        return cursor.rowcount == 1

    def load_paper_trade_events(
        self, *, symbol: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        query = (
            "SELECT e.event_type, e.timestamp, e.payload "
            "FROM paper_trade_events AS e "
            "JOIN paper_trades AS t ON t.trade_id = e.trade_id"
        )
        parameters: tuple[Any, ...] = ()
        if symbol is not None:
            query += " WHERE json_extract(t.payload, '$.symbol') = ?"
            parameters = (symbol,)
        query += " ORDER BY e.timestamp, e.event_id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        events: list[dict[str, Any]] = []
        for event_type, timestamp, payload in rows:
            decoded = json.loads(payload)
            events.append(
                {
                    "event_type": str(event_type),
                    "timestamp": int(timestamp),
                    "payload": decoded,
                }
            )
        return tuple(events)

    def record_partial_fill(
        self,
        *,
        fill_id: str,
        trade_id: str,
        timestamp: int,
        quantity: float,
        price: float,
        payload: Any,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO partial_fills(
                    fill_id, trade_id, timestamp, quantity, price, payload
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    fill_id,
                    trade_id,
                    timestamp,
                    quantity,
                    price,
                    self._to_json(payload),
                ),
            )

    def save_watched_markets(self, symbols: Iterable[str]) -> None:
        now = self._now_ms()
        normalized = tuple(dict.fromkeys(symbols))
        with self._connect() as connection:
            connection.execute("UPDATE watched_markets SET enabled = 0")
            connection.executemany(
                """
                INSERT INTO watched_markets(symbol, enabled, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    enabled=1, updated_at=excluded.updated_at
                """,
                ((symbol, now) for symbol in normalized),
            )

    def load_watched_markets(self) -> tuple[str, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT symbol FROM watched_markets WHERE enabled = 1 ORDER BY symbol"
            ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def load_sequence_ids(self, symbol: str) -> tuple[str, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT sequence_id FROM setup_sequences WHERE symbol = ?
                UNION
                SELECT sequence_id FROM signals WHERE symbol = ?
                UNION
                SELECT sequence_id FROM tjr_sequences WHERE symbol = ?
                ORDER BY sequence_id
                """,
                (symbol, symbol, symbol),
            ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def save_tjr_result(self, result: TjrResult) -> None:
        """Persists one coherent TJR snapshot without altering legacy tables."""

        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO liquidity_levels(
                    level_id, symbol, price, direction, level_type, timeframe,
                    created_at, touched, swept, invalidated, available_as_target,
                    payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(level_id) DO UPDATE SET
                    touched=excluded.touched,
                    swept=excluded.swept,
                    invalidated=excluded.invalidated,
                    available_as_target=excluded.available_as_target,
                    payload=excluded.payload
                """,
                (
                    (
                        level.level_id,
                        level.symbol,
                        level.price,
                        level.direction.value,
                        level.level_type.value,
                        level.timeframe,
                        level.created_at,
                        int(level.touched),
                        int(level.swept),
                        int(level.invalidated),
                        int(level.available_as_target),
                        self._to_json(level),
                    )
                    for level in result.liquidity_levels
                ),
            )
            sequence = result.sequence
            if sequence is None:
                return
            connection.execute(
                """
                INSERT INTO tjr_sequences(
                    sequence_id, strategy_id, symbol, direction, session,
                    status, created_at, updated_at, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sequence_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    payload=excluded.payload
                """,
                (
                    sequence.sequence_id,
                    result.strategy_id,
                    sequence.symbol,
                    sequence.direction.value,
                    sequence.session.value,
                    sequence.status.value,
                    sequence.created_at,
                    sequence.updated_at,
                    self._to_json(sequence),
                ),
            )
            events = (
                (
                    sequence.sweep.sweep_id,
                    "sweep",
                    sequence.sweep.sweep_timestamp,
                    sequence.sweep,
                ),
                *(
                    (
                        (
                            bos.bos_id,
                            "bos",
                            bos.break_timestamp,
                            bos,
                        )
                        for bos in sequence.bos_events
                    )
                ),
                *(
                    (
                        (
                            sequence.mss.mss_id,
                            "mss",
                            sequence.mss.break_timestamp,
                            sequence.mss,
                        ),
                    )
                    if sequence.mss is not None
                    else ()
                ),
                *(
                    (
                        (
                            sequence.poi.poi_id,
                            "poi",
                            sequence.poi.created_at,
                            sequence.poi,
                        ),
                    )
                    if sequence.poi is not None
                    else ()
                ),
                *(
                    (
                        (
                            sequence.reaction.reaction_id,
                            "reaction",
                            sequence.reaction.timestamp,
                            sequence.reaction,
                        ),
                    )
                    if sequence.reaction is not None
                    else ()
                ),
            )
            connection.executemany(
                """
                INSERT OR REPLACE INTO tjr_events(
                    event_id, sequence_id, event_type, timestamp, payload
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (
                        event_id,
                        sequence.sequence_id,
                        event_type,
                        timestamp,
                        self._to_json(payload),
                    )
                    for event_id, event_type, timestamp, payload in events
                ),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO sweeps(
                    sweep_id, sequence_id, timestamp, payload
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    sequence.sweep.sweep_id,
                    sequence.sequence_id,
                    sequence.sweep.sweep_timestamp,
                    self._to_json(sequence.sweep),
                ),
            )
            if sequence.mss is not None:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO structure_events(
                        event_id, sequence_id, event_type, timestamp, payload
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        sequence.mss.mss_id,
                        sequence.sequence_id,
                        sequence.mss.event_type,
                        sequence.mss.break_timestamp,
                        self._to_json(sequence.mss),
                    ),
                )
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO structure_events(
                        event_id, sequence_id, event_type, timestamp, payload
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        (
                            bos.bos_id,
                            sequence.sequence_id,
                            bos.event_type,
                            bos.break_timestamp,
                            self._to_json(bos),
                        )
                        for bos in sequence.bos_events
                    ),
                )
            if sequence.poi is not None:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO pois(
                        poi_id, sequence_id, created_at, payload
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        sequence.poi.poi_id,
                        sequence.sequence_id,
                        sequence.poi.created_at,
                        self._to_json(sequence.poi),
                    ),
                )
            if sequence.trade_plan is not None:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO tjr_trade_plans(
                        sequence_id, status, updated_at, payload
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        sequence.sequence_id,
                        sequence.status.value,
                        sequence.updated_at,
                        self._to_json(sequence.trade_plan),
                    ),
                )

    def load_tjr_sequence_payloads(self, symbol: str) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT payload FROM tjr_sequences
                WHERE symbol = ? ORDER BY updated_at, sequence_id
                """,
                (symbol,),
            ).fetchall()
        return tuple(
            decoded for row in rows if isinstance((decoded := json.loads(row[0])), dict)
        )

    def load_consumed_liquidity_level_ids(self, symbol: str) -> tuple[str, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT value
                FROM tjr_sequences AS t
                JOIN json_each(
                    CASE
                        WHEN json_array_length(
                            json_extract(t.payload, '$.sweep.swept_level_ids')
                        ) > 0
                        THEN json_extract(t.payload, '$.sweep.swept_level_ids')
                        ELSE json_array(
                            json_extract(t.payload, '$.liquidity_level.level_id')
                        )
                    END
                )
                WHERE t.symbol = ? AND t.sequence_id IN (
                    SELECT sequence_id FROM signals WHERE symbol = ?
                    UNION
                    SELECT sequence_id FROM paper_trades
                )
                """,
                (symbol, symbol),
            ).fetchall()
        return tuple(str(row[0]) for row in rows if row[0])

    def save_broker_order(
        self,
        *,
        client_order_id: str,
        sequence_id: str,
        broker_mode: str,
        status: str,
        payload: Any,
    ) -> bool:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO broker_orders(
                        client_order_id, sequence_id, broker_mode, status,
                        created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        client_order_id,
                        sequence_id,
                        broker_mode,
                        status,
                        self._now_ms(),
                        self._now_ms(),
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def load_broker_order(self, client_order_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM broker_orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
        if row is None:
            return None
        decoded = json.loads(row[0])
        return decoded if isinstance(decoded, dict) else None

    def update_broker_order(
        self, client_order_id: str, *, status: str, payload: Any
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE broker_orders
                SET status = ?, updated_at = ?, payload = ?
                WHERE client_order_id = ?
                """,
                (status, self._now_ms(), self._to_json(payload), client_order_id),
            )

    def transition_broker_order(
        self,
        client_order_id: str,
        *,
        from_statuses: Iterable[str],
        to_status: str,
        reason: str,
        payload: Any,
    ) -> bool:
        """Compare-and-swap an order and persist its transition atomically."""

        expected = tuple(from_statuses)
        if not expected:
            raise ValueError("Mindestens ein erwarteter Orderstatus ist erforderlich.")
        placeholders = ",".join("?" for _ in expected)
        changed_at = self._now_ms()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status FROM broker_orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            if row is None or str(row[0]) not in expected:
                return False
            cursor = connection.execute(
                f"""
                UPDATE broker_orders
                SET status = ?, updated_at = ?, payload = ?
                WHERE client_order_id = ? AND status IN ({placeholders})
                """,
                (
                    to_status,
                    changed_at,
                    self._to_json(payload),
                    client_order_id,
                    *expected,
                ),
            )
            if cursor.rowcount != 1:
                return False
            transition_id = self._stable_id(
                client_order_id,
                str(row[0]),
                to_status,
                changed_at,
                reason,
            )
            connection.execute(
                """
                INSERT INTO broker_order_transitions(
                    transition_id, client_order_id, from_status, to_status,
                    changed_at, reason, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_id,
                    client_order_id,
                    str(row[0]),
                    to_status,
                    changed_at,
                    reason,
                    self._to_json(payload),
                ),
            )
        return True

    def reserve_live_trade(
        self,
        *,
        trade_id: str,
        sequence_id: str,
        market: str,
        payload: Any,
    ) -> bool:
        """Atomically reserves a sequence/trade before any exchange request."""

        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO live_trade_reservations(
                        trade_id, sequence_id, market, status, created_at, payload
                    ) VALUES (?, ?, ?, 'RESERVED', ?, ?)
                    """,
                    (
                        trade_id,
                        sequence_id,
                        market,
                        self._now_ms(),
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def reserve_execution(
        self,
        *,
        reservation_id: str,
        sequence_id: str,
        symbol: str,
        mode: str,
        payload: Any,
    ) -> bool:
        """Atomically enforces one active reservation per symbol and sequence."""

        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    """
                    SELECT 1 FROM execution_reservations
                    WHERE (symbol = ? OR sequence_id = ?)
                      AND status IN ('RESERVED', 'ACTIVE', 'RECONCILING')
                    LIMIT 1
                    """,
                    (symbol, sequence_id),
                ).fetchone()
                if existing is not None:
                    return False
                connection.execute(
                    """
                    INSERT INTO execution_reservations(
                        reservation_id, sequence_id, symbol, mode, status,
                        created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, 'RESERVED', ?, ?, ?)
                    """,
                    (
                        reservation_id,
                        sequence_id,
                        symbol,
                        mode,
                        self._now_ms(),
                        self._now_ms(),
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def update_execution_reservation(
        self,
        reservation_id: str,
        *,
        status: str,
        payload: Any,
    ) -> None:
        allowed = {
            "RESERVED",
            "ACTIVE",
            "RECONCILING",
            "RELEASED",
            "CLOSED",
            "ERROR",
        }
        if status not in allowed:
            raise ValueError("Ungültiger Reservierungsstatus.")
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE execution_reservations
                SET status = ?, updated_at = ?, payload = ?
                WHERE reservation_id = ?
                """,
                (status, self._now_ms(), self._to_json(payload), reservation_id),
            )

    def save_trade_recap(
        self,
        *,
        recap_id: str,
        trade_id: str,
        sequence_id: str,
        symbol: str,
        closed_at: int,
        payload: Any,
    ) -> bool:
        """Inserts an immutable close recap exactly once."""

        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO trade_recaps(
                        recap_id, trade_id, sequence_id, symbol, closed_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recap_id,
                        trade_id,
                        sequence_id,
                        symbol,
                        closed_at,
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def load_trade_recaps(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM trade_recaps ORDER BY closed_at, recap_id"
            ).fetchall()
        return tuple(
            decoded for row in rows if isinstance((decoded := json.loads(row[0])), dict)
        )

    def save_statistics(
        self,
        *,
        aggregate_id: str,
        aggregate_payload: Any,
        daily_payloads: Mapping[str, Any] | None = None,
    ) -> None:
        """Persists aggregate and optional daily views in one transaction."""

        timestamp = self._now_ms()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO aggregate_statistics(
                    statistics_id, updated_at, payload
                ) VALUES (?, ?, ?)
                ON CONFLICT(statistics_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    payload=excluded.payload
                """,
                (aggregate_id, timestamp, self._to_json(aggregate_payload)),
            )
            if daily_payloads:
                connection.executemany(
                    """
                    INSERT INTO daily_statistics(day, updated_at, payload)
                    VALUES (?, ?, ?)
                    ON CONFLICT(day) DO UPDATE SET
                        updated_at=excluded.updated_at,
                        payload=excluded.payload
                    """,
                    (
                        (day, timestamp, self._to_json(payload))
                        for day, payload in daily_payloads.items()
                    ),
                )

    def list_broker_orders(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM broker_orders ORDER BY created_at"
            ).fetchall()
        return tuple(
            decoded for row in rows if isinstance((decoded := json.loads(row[0])), dict)
        )

    def append_live_audit_event(
        self,
        *,
        event_type: str,
        payload: Any,
        actor: str = "atlas",
    ) -> str:
        """Append a hash-chained audit record inside one SQLite transaction."""

        created_at = self._now_ms()
        details = self._sanitize_audit_value(self._jsonable(payload))
        detail_mapping = details if isinstance(details, dict) else {}
        envelope = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "instance_id": PROCESS_INSTANCE_ID,
            "market": detail_mapping.get("market") or detail_mapping.get("symbol"),
            "sequence_id": detail_mapping.get("sequence_id"),
            "trade_id": detail_mapping.get("trade_id"),
            "client_order_id": detail_mapping.get("client_order_id"),
            "event_type": event_type,
            "previous_state": detail_mapping.get("previous_state")
            or detail_mapping.get("from"),
            "new_state": detail_mapping.get("new_state") or detail_mapping.get("to"),
            "reason_code": detail_mapping.get("reason_code")
            or detail_mapping.get("reason"),
            "details": details,
        }
        encoded = self._to_json(envelope)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT event_hash FROM live_audit_events ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            previous_hash = str(row[0]) if row else "GENESIS"
            event_hash = sha256(
                "|".join(
                    (previous_hash, event_type, actor, str(created_at), encoded)
                ).encode("utf-8")
            ).hexdigest()
            event_id = self._stable_id(event_hash, created_at)
            connection.execute(
                """
                INSERT INTO live_audit_events(
                    event_id, event_type, actor, created_at, previous_hash,
                    event_hash, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event_type,
                    actor,
                    created_at,
                    previous_hash,
                    event_hash,
                    encoded,
                ),
            )
        return event_hash

    def verify_live_audit_chain(self) -> bool:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT event_type, actor, created_at, previous_hash,
                       event_hash, payload
                FROM live_audit_events ORDER BY rowid
                """).fetchall()
        previous_hash = "GENESIS"
        for row in rows:
            if str(row[3]) != previous_hash:
                return False
            calculated = sha256(
                "|".join(
                    (
                        previous_hash,
                        str(row[0]),
                        str(row[1]),
                        str(row[2]),
                        str(row[5]),
                    )
                ).encode("utf-8")
            ).hexdigest()
            if calculated != str(row[4]):
                return False
            previous_hash = calculated
        return True

    def load_live_audit_events(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT event_id, event_type, actor, created_at, previous_hash,
                       event_hash, payload
                FROM live_audit_events ORDER BY rowid
                """).fetchall()
        return tuple(
            {
                "event_id": str(row[0]),
                "event_type": str(row[1]),
                "actor": str(row[2]),
                "created_at": int(row[3]),
                "previous_hash": str(row[4]),
                "event_hash": str(row[5]),
                "payload": json.loads(row[6]),
            }
            for row in rows
        )

    def save_broker_reconciliation(
        self, *, state_id: str, status: str, payload: Any
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO broker_reconciliation(
                    state_id, status, updated_at, payload
                ) VALUES (?, ?, ?, ?)
                """,
                (state_id, status, self._now_ms(), self._to_json(payload)),
            )

    def record_broker_fill(
        self,
        *,
        fill_id: str,
        client_order_id: str,
        fill_type: str,
        timestamp: int,
        price: float,
        quantity: float,
        payload: Any,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO broker_fills(
                    fill_id, client_order_id, fill_type, timestamp,
                    price, quantity, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill_id,
                    client_order_id,
                    fill_type,
                    timestamp,
                    price,
                    quantity,
                    self._to_json(payload),
                ),
            )

    def record_scanner_run(
        self,
        *,
        run_id: str,
        symbol: str,
        started_at: int,
        completed_at: int,
        status: str,
        changed_timeframes: Iterable[str] = (),
        error: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO scanner_runs (
                    run_id, symbol, started_at, completed_at, status,
                    changed_timeframes, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    symbol,
                    started_at,
                    completed_at,
                    status,
                    self._to_json(tuple(changed_timeframes)),
                    error,
                ),
            )

    def save_runtime_state(self, key: str, payload: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runtime_state(key, updated_at, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    updated_at=excluded.updated_at, payload=excluded.payload
                """,
                (key, self._now_ms(), self._to_json(payload)),
            )

    def save_market_runtime_state(
        self,
        *,
        market: str,
        state_version: int,
        payload: Any,
    ) -> bool:
        """Persist a market snapshot only when it is newer than stored state."""

        key = f"market:{market}"
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT payload FROM runtime_state WHERE key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                try:
                    current = json.loads(row[0])
                    current_version = int(current.get("state_version", 0))
                except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
                    current_version = 0
                if current_version >= state_version:
                    return False
            connection.execute(
                """
                INSERT INTO runtime_state(key, updated_at, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    updated_at=excluded.updated_at, payload=excluded.payload
                """,
                (key, self._now_ms(), self._to_json(payload)),
            )
        return True

    def record_setup_transition(self, event: SetupTransitionEvent) -> bool:
        transition_id = self._stable_id(
            event.market,
            event.timestamp,
            event.old_sequence_id,
            event.new_sequence_id,
            event.reason_code.value,
        )
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO setup_transition_events(
                    transition_id, market, old_direction, new_direction,
                    old_state, new_state, old_sequence_id, new_sequence_id,
                    reason_code, human_readable_reason, timestamp, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_id,
                    event.market,
                    event.old_direction.value,
                    event.new_direction.value,
                    event.old_state,
                    event.new_state,
                    event.old_sequence_id,
                    event.new_sequence_id,
                    event.reason_code.value,
                    event.human_readable_reason,
                    event.timestamp,
                    self._to_json(event),
                ),
            )
        return cursor.rowcount == 1

    def load_setup_transitions(self, market: str) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT payload FROM setup_transition_events
                WHERE market = ? ORDER BY timestamp, transition_id
                """,
                (market,),
            ).fetchall()
        return tuple(
            decoded for row in rows if isinstance((decoded := json.loads(row[0])), dict)
        )

    def load_runtime_state(self, key: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM runtime_state WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        return value if isinstance(value, dict) else None

    def save_daily_risk_state(self, day: str, payload: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO daily_risk_state(day, updated_at, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    updated_at=excluded.updated_at, payload=excluded.payload
                """,
                (day, self._now_ms(), self._to_json(payload)),
            )

    def load_daily_risk_state(self, day: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM daily_risk_state WHERE day = ?",
                (day,),
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        return value if isinstance(value, dict) else None

    def save_portfolio_snapshot(self, payload: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO portfolio_snapshots(created_at, payload)
                VALUES (?, ?)
                """,
                (self._now_ms(), self._to_json(payload)),
            )

    def save_paper_account_snapshot(self, payload: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO paper_account_snapshots(created_at, payload)
                VALUES (?, ?)
                """,
                (self._now_ms(), self._to_json(payload)),
            )

    def load_latest_paper_account_snapshot(self) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT payload FROM paper_account_snapshots
                ORDER BY snapshot_id DESC LIMIT 1
                """).fetchone()
        if row is None:
            return None
        decoded = json.loads(row[0])
        return decoded if isinstance(decoded, dict) else None

    def save_shadow_order(
        self,
        *,
        shadow_id: str,
        sequence_id: str,
        symbol: str,
        status: str,
        payload: Any,
    ) -> bool:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO shadow_orders(
                        shadow_id, sequence_id, symbol, status,
                        created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shadow_id,
                        sequence_id,
                        symbol,
                        status,
                        self._now_ms(),
                        self._now_ms(),
                        self._to_json(payload),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def update_shadow_order(self, shadow_id: str, *, status: str, payload: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE shadow_orders
                SET status = ?, updated_at = ?, payload = ?
                WHERE shadow_id = ?
                """,
                (status, self._now_ms(), self._to_json(payload), shadow_id),
            )

    def load_shadow_order_payloads(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM shadow_orders ORDER BY created_at, shadow_id"
            ).fetchall()
        return tuple(
            decoded for row in rows if isinstance((decoded := json.loads(row[0])), dict)
        )

    def record_shadow_event(
        self,
        *,
        event_id: str,
        shadow_id: str,
        event_type: str,
        timestamp: int,
        payload: Any,
    ) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO shadow_events(
                    event_id, shadow_id, event_type, timestamp, payload
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    shadow_id,
                    event_type,
                    timestamp,
                    self._to_json(payload),
                ),
            )
        return cursor.rowcount == 1

    def _mirror_position(
        self,
        *,
        trade_id: str,
        status: str,
        payload: Any,
    ) -> None:
        open_statuses = {
            "pending_entry",
            "pending_order",
            "active",
            "partial_tp",
            "break_even",
            "trailing",
            "tp1_hit",
        }
        with self._connect() as connection:
            if status in open_statuses:
                connection.execute(
                    "DELETE FROM closed_positions WHERE trade_id = ?",
                    (trade_id,),
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO active_positions(
                        trade_id, updated_at, payload
                    ) VALUES (?, ?, ?)
                    """,
                    (trade_id, self._now_ms(), self._to_json(payload)),
                )
            else:
                connection.execute(
                    "DELETE FROM active_positions WHERE trade_id = ?",
                    (trade_id,),
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO closed_positions(
                        trade_id, closed_at, payload
                    ) VALUES (?, ?, ?)
                    """,
                    (trade_id, self._now_ms(), self._to_json(payload)),
                )

    def save_journal_entry(
        self,
        *,
        entry_id: str,
        sequence_id: str | None,
        setup_state: str,
        payload: Any,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO journal_entries (
                    entry_id, sequence_id, setup_state, created_at, payload
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    sequence_id,
                    setup_state,
                    self._now_ms(),
                    self._to_json(payload),
                ),
            )

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS candles (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(symbol, timeframe, timestamp)
                );
                CREATE TABLE IF NOT EXISTS market_events (
                    event_id TEXT PRIMARY KEY,
                    sequence_id TEXT,
                    event_type TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS setup_sequences (
                    sequence_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state_transitions (
                    transition_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_state_sequence
                    ON state_transitions(sequence_id, timestamp);
                CREATE TABLE IF NOT EXISTS setup_transition_events (
                    transition_id TEXT PRIMARY KEY,
                    market TEXT NOT NULL,
                    old_direction TEXT NOT NULL,
                    new_direction TEXT NOT NULL,
                    old_state TEXT NOT NULL,
                    new_state TEXT NOT NULL,
                    old_sequence_id TEXT,
                    new_sequence_id TEXT,
                    reason_code TEXT NOT NULL,
                    human_readable_reason TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_setup_transition_market
                    ON setup_transition_events(market, timestamp);
                CREATE TABLE IF NOT EXISTS entry_plans (
                    record_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL,
                    status TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS risk_plans (
                    record_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL,
                    status TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS target_plans (
                    record_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL,
                    status TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS validation_results (
                    record_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL,
                    status TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL, opened_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS signals (
                    signal_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    entry_event_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,
                    validation_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    UNIQUE(sequence_id, entry_event_id)
                );
                CREATE INDEX IF NOT EXISTS idx_signals_symbol_status
                    ON signals(symbol, status, created_at);
                CREATE TABLE IF NOT EXISTS paper_trade_events (
                    event_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_paper_events_trade
                    ON paper_trade_events(trade_id, timestamp);
                CREATE TABLE IF NOT EXISTS partial_fills (
                    fill_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS active_positions (
                    trade_id TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS closed_positions (
                    trade_id TEXT PRIMARY KEY,
                    closed_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS watched_markets (
                    symbol TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scanner_runs (
                    run_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    started_at INTEGER NOT NULL,
                    completed_at INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    changed_timeframes TEXT NOT NULL,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_account_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shadow_orders (
                    shadow_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL UNIQUE,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_shadow_symbol_status
                    ON shadow_orders(symbol, status, updated_at);
                CREATE TABLE IF NOT EXISTS shadow_events (
                    event_id TEXT PRIMARY KEY,
                    shadow_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS daily_risk_state (
                    day TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_state (
                    key TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS protect_versioned_market_runtime_state
                BEFORE UPDATE OF payload ON runtime_state
                WHEN OLD.key LIKE 'market:%'
                    AND json_extract(OLD.payload, '$.schema_version') IS NOT NULL
                    AND (
                        json_extract(NEW.payload, '$.schema_version') IS NULL
                        OR CAST(
                            json_extract(NEW.payload, '$.schema_version') AS INTEGER
                        ) < CAST(
                            json_extract(OLD.payload, '$.schema_version') AS INTEGER
                        )
                        OR (
                            CAST(
                                json_extract(NEW.payload, '$.schema_version') AS INTEGER
                            ) = CAST(
                                json_extract(OLD.payload, '$.schema_version') AS INTEGER
                            )
                            AND CAST(
                                COALESCE(
                                    json_extract(NEW.payload, '$.state_version'), 0
                                ) AS INTEGER
                            ) <= CAST(
                                COALESCE(
                                    json_extract(OLD.payload, '$.state_version'), 0
                                ) AS INTEGER
                            )
                        )
                    )
                BEGIN
                    SELECT RAISE(IGNORE);
                END;
                CREATE TABLE IF NOT EXISTS journal_entries (
                    entry_id TEXT PRIMARY KEY, sequence_id TEXT,
                    setup_state TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mentor_reviews (
                    record_id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL,
                    status TEXT NOT NULL, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS engine_runs (
                    run_id TEXT PRIMARY KEY, symbol TEXT NOT NULL,
                    status TEXT NOT NULL, started_at INTEGER NOT NULL,
                    completed_at INTEGER NOT NULL, duration_ms INTEGER NOT NULL,
                    error TEXT, payload TEXT
                );
                CREATE TABLE IF NOT EXISTS configuration_snapshots (
                    snapshot_id TEXT PRIMARY KEY, created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS liquidity_levels (
                    level_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    price REAL NOT NULL,
                    direction TEXT NOT NULL,
                    level_type TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    touched INTEGER NOT NULL,
                    swept INTEGER NOT NULL,
                    invalidated INTEGER NOT NULL,
                    available_as_target INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_liquidity_symbol_time
                    ON liquidity_levels(symbol, created_at);
                CREATE TABLE IF NOT EXISTS tjr_sequences (
                    sequence_id TEXT PRIMARY KEY,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    session TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tjr_sequences_symbol_status
                    ON tjr_sequences(symbol, status, updated_at);
                CREATE TABLE IF NOT EXISTS tjr_events (
                    event_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tjr_trade_plans (
                    sequence_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_orders (
                    client_order_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    broker_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_order_transitions (
                    transition_id TEXT PRIMARY KEY,
                    client_order_id TEXT NOT NULL,
                    from_status TEXT NOT NULL,
                    to_status TEXT NOT NULL,
                    changed_at INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_broker_order_transition
                    ON broker_order_transitions(client_order_id, changed_at);
                CREATE TABLE IF NOT EXISTS live_trade_reservations (
                    trade_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL UNIQUE,
                    market TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_audit_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_fills (
                    fill_id TEXT PRIMARY KEY,
                    client_order_id TEXT NOT NULL,
                    fill_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_reconciliation (
                    state_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS strategy_versions (
                    strategy_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    activated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(strategy_id, version)
                );
                CREATE TABLE IF NOT EXISTS sweeps (
                    sweep_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS structure_events (
                    event_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pois (
                    poi_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS execution_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL UNIQUE,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_execution_reservation_symbol_status
                    ON execution_reservations(symbol, status, updated_at);
                CREATE UNIQUE INDEX IF NOT EXISTS uq_active_execution_symbol
                    ON execution_reservations(symbol)
                    WHERE status IN ('RESERVED', 'ACTIVE', 'RECONCILING');
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL,
                    trade_id TEXT,
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fills (
                    fill_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    trade_id TEXT,
                    timestamp INTEGER NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS positions (
                    position_id TEXT PRIMARY KEY,
                    sequence_id TEXT NOT NULL UNIQUE,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    opened_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_positions_symbol_status
                    ON positions(symbol, status, updated_at);
                CREATE TABLE IF NOT EXISTS trade_management_events (
                    event_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trade_recaps (
                    recap_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL UNIQUE,
                    sequence_id TEXT NOT NULL UNIQUE,
                    symbol TEXT NOT NULL,
                    closed_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS immutable_trade_recaps_update
                BEFORE UPDATE ON trade_recaps
                BEGIN
                    SELECT RAISE(ABORT, 'trade_recaps are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS immutable_trade_recaps_delete
                BEFORE DELETE ON trade_recaps
                BEGIN
                    SELECT RAISE(ABORT, 'trade_recaps are immutable');
                END;
                CREATE TABLE IF NOT EXISTS daily_statistics (
                    day TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aggregate_statistics (
                    statistics_id TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reconciliation_runs (
                    run_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at INTEGER NOT NULL,
                    completed_at INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                """)
            connection.execute(
                "INSERT OR IGNORE INTO schema_version(version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, self._now_ms()),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO strategy_versions(
                    strategy_id, version, activated_at, payload
                ) VALUES ('TJR_VIDEO_EXACT_V1', '1', ?, ?)
                """,
                (
                    self._now_ms(),
                    self._to_json(
                        {
                            "strategy_id": "TJR_VIDEO_EXACT_V1",
                            "version": "1",
                            "primary_timeframe": "5m",
                        }
                    ),
                ),
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _backup_corrupt_database(self) -> None:
        if not self.database_path.exists():
            return
        timestamp = self._now_ms()
        backup = self.database_path.with_name(
            f"{self.database_path.name}.corrupt.{timestamp}.bak"
        )
        self.database_path.replace(backup)
        self.corrupt_backup_path = backup
        for suffix in ("-wal", "-shm"):
            companion = Path(f"{self.database_path}{suffix}")
            if companion.exists():
                companion.replace(Path(f"{backup}{suffix}"))

    def _save_market_events(
        self,
        connection: sqlite3.Connection,
        events: Iterable[DomainEvent],
    ) -> None:
        connection.executemany(
            """
            INSERT OR REPLACE INTO market_events (
                event_id, sequence_id, event_type, symbol, timeframe,
                timestamp, status, payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    event.event_id,
                    event.sequence_id,
                    event.event_type.value,
                    event.symbol,
                    event.timeframe,
                    event.timestamp,
                    event.status.value,
                    self._to_json(event),
                )
                for event in events
            ),
        )

    @classmethod
    def _to_json(cls, value: Any) -> str:
        return json.dumps(
            cls._jsonable(value),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return cls._jsonable(asdict(value))
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, dict):
            return {str(key): cls._jsonable(item) for key, item in value.items()}
        if isinstance(value, (tuple, list, set, frozenset)):
            return [cls._jsonable(item) for item in value]
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    @classmethod
    def _sanitize_audit_value(cls, value: Any) -> Any:
        sensitive_fragments = (
            "api_key",
            "apikey",
            "secret",
            "passphrase",
            "signature",
            "authorization",
            "access_key",
        )
        if isinstance(value, dict):
            sanitized: dict[str, Any] = {}
            for key, item in value.items():
                normalized = str(key).lower()
                sanitized[str(key)] = (
                    "[REDACTED]"
                    if any(fragment in normalized for fragment in sensitive_fragments)
                    else cls._sanitize_audit_value(item)
                )
            return sanitized
        if isinstance(value, list):
            return [cls._sanitize_audit_value(item) for item in value]
        return value

    @staticmethod
    def _stable_id(*parts: Any) -> str:
        canonical = "|".join(str(part) for part in parts)
        return sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now().timestamp() * 1000)
