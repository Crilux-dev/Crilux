from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class FreshnessStatus(str, Enum):
    RESTORED_STALE = "RESTORED_STALE"
    REFRESHING = "REFRESHING"
    FRESH = "FRESH"
    EXPIRED = "EXPIRED"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class FreshnessResult:
    status: FreshnessStatus
    analysis_timestamp: int | None
    last_candle_timestamp: int | None
    data_age_ms: int | None
    source: str
    maximum_age_ms: int
    reason: str

    @property
    def is_tradeable(self) -> bool:
        return self.status == FreshnessStatus.FRESH

    def at(self, now_ms: int) -> FreshnessResult:
        if self.status != FreshnessStatus.FRESH:
            return self
        reference = max(
            value
            for value in (self.analysis_timestamp, self.last_candle_timestamp)
            if value is not None
        )
        candle_age = (
            max(0, now_ms - self.last_candle_timestamp)
            if self.last_candle_timestamp is not None
            else None
        )
        analysis_age = max(0, now_ms - reference)
        if (
            analysis_age > self.maximum_age_ms
            or candle_age is None
            or candle_age > self.maximum_age_ms
        ):
            return replace(
                self,
                status=FreshnessStatus.EXPIRED,
                data_age_ms=candle_age,
                reason="Analyse oder letzte abgeschlossene Kerze ist abgelaufen.",
            )
        return replace(self, data_age_ms=candle_age)

    @classmethod
    def restored(
        cls,
        *,
        analysis_timestamp: int | None,
        last_candle_timestamp: int | None,
        now_ms: int,
        maximum_age_ms: int,
    ) -> FreshnessResult:
        return cls(
            FreshnessStatus.RESTORED_STALE,
            analysis_timestamp,
            last_candle_timestamp,
            (
                max(0, now_ms - last_candle_timestamp)
                if last_candle_timestamp is not None
                else None
            ),
            "DATABASE_RESTORE",
            maximum_age_ms,
            "Ein wiederhergestellter Zustand ist keine aktuelle Tradefreigabe.",
        )

    @classmethod
    def refreshing(
        cls,
        *,
        previous: FreshnessResult | None,
        timestamp: int,
        maximum_age_ms: int,
    ) -> FreshnessResult:
        return cls(
            FreshnessStatus.REFRESHING,
            timestamp,
            previous.last_candle_timestamp if previous is not None else None,
            previous.data_age_ms if previous is not None else None,
            "PUBLIC_MARKET_API",
            maximum_age_ms,
            "Öffentliche Marktdaten werden vollständig neu validiert.",
        )

    @classmethod
    def fresh(
        cls,
        *,
        analysis_timestamp: int,
        last_candle_timestamp: int | None,
        maximum_age_ms: int,
    ) -> FreshnessResult:
        if last_candle_timestamp is None or last_candle_timestamp <= 0:
            return cls.invalid(
                timestamp=analysis_timestamp,
                maximum_age_ms=maximum_age_ms,
                reason="Zeitstempel der letzten abgeschlossenen Kerze fehlt.",
            )
        data_age_ms = max(0, analysis_timestamp - last_candle_timestamp)
        status = (
            FreshnessStatus.FRESH
            if data_age_ms <= maximum_age_ms
            else FreshnessStatus.EXPIRED
        )
        return cls(
            status,
            analysis_timestamp,
            last_candle_timestamp,
            data_age_ms,
            "PUBLIC_MARKET_API",
            maximum_age_ms,
            (
                "Analyse basiert auf aktuellen abgeschlossenen öffentlichen Kerzen."
                if status == FreshnessStatus.FRESH
                else "Letzte abgeschlossene Kerze ist bereits abgelaufen."
            ),
        )

    @classmethod
    def invalid(
        cls,
        *,
        timestamp: int,
        maximum_age_ms: int,
        reason: str,
    ) -> FreshnessResult:
        return cls(
            FreshnessStatus.INVALID,
            timestamp,
            None,
            None,
            "PUBLIC_MARKET_API",
            maximum_age_ms,
            reason,
        )
