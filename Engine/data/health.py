from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from time import time
from typing import Iterable

from engine.market.candle import Candle
from engine.market.market_data import MarketData

TIMEFRAME_MILLISECONDS: dict[str, int] = {
    "1m": 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "1H": 60 * 60_000,
    "4H": 4 * 60 * 60_000,
}


class DataHealthStatus(str, Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class TimeframeDataHealth:
    timeframe: str
    status: DataHealthStatus
    candle_count: int
    closed_candle_count: int
    duplicates: int
    missing_intervals: int
    invalid_candles: int
    oldest_timestamp: int | None
    newest_timestamp: int | None
    data_age_seconds: float | None
    warnings: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def is_usable(self) -> bool:
        return (
            self.status != DataHealthStatus.ERROR
            and self.candle_count > 0
            and self.closed_candle_count == self.candle_count
            and self.invalid_candles == 0
        )


@dataclass(frozen=True, slots=True)
class DataHealthResult:
    status: DataHealthStatus
    candle_count: int
    closed_candle_count: int
    duplicates: int
    missing_intervals: int
    invalid_candles: int
    oldest_timestamp: int | None
    newest_timestamp: int | None
    data_age_seconds: float | None
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    timeframes: tuple[TimeframeDataHealth, ...] = ()

    @property
    def is_usable(self) -> bool:
        return self.status != DataHealthStatus.ERROR and all(
            item.is_usable for item in self.timeframes
        )

    def for_timeframe(self, timeframe: str) -> TimeframeDataHealth | None:
        return next(
            (item for item in self.timeframes if item.timeframe == timeframe),
            None,
        )


class DataHealthEngine:
    """Validiert OHLCV-Reihen ohne Marktanalyse oder Signalberechnung."""

    def evaluate_market(
        self,
        market: MarketData,
        *,
        now_timestamp_ms: int | None = None,
        required_timeframes: Iterable[str] = ("4H", "1H", "15m", "5m", "1m"),
        server_time_offset_ms: int = 0,
    ) -> DataHealthResult:
        now_ms = (
            int(time() * 1000) + server_time_offset_ms
            if now_timestamp_ms is None
            else int(now_timestamp_ms)
        )
        timeframe_results = tuple(
            self.evaluate_timeframe(
                timeframe,
                market.get(timeframe),
                now_timestamp_ms=now_ms,
            )
            for timeframe in required_timeframes
        )
        errors = tuple(message for item in timeframe_results for message in item.errors)
        warnings = tuple(
            message for item in timeframe_results for message in item.warnings
        )
        timestamps = [
            timestamp
            for item in timeframe_results
            for timestamp in (item.oldest_timestamp, item.newest_timestamp)
            if timestamp is not None
        ]
        ages = [
            item.data_age_seconds
            for item in timeframe_results
            if item.data_age_seconds is not None
        ]
        status = self._status(errors=errors, warnings=warnings)
        return DataHealthResult(
            status=status,
            candle_count=sum(item.candle_count for item in timeframe_results),
            closed_candle_count=sum(
                item.closed_candle_count for item in timeframe_results
            ),
            duplicates=sum(item.duplicates for item in timeframe_results),
            missing_intervals=sum(item.missing_intervals for item in timeframe_results),
            invalid_candles=sum(item.invalid_candles for item in timeframe_results),
            oldest_timestamp=min(timestamps) if timestamps else None,
            newest_timestamp=max(timestamps) if timestamps else None,
            data_age_seconds=max(ages) if ages else None,
            warnings=tuple(dict.fromkeys(warnings)),
            errors=tuple(dict.fromkeys(errors)),
            timeframes=timeframe_results,
        )

    def evaluate_timeframe(
        self,
        timeframe: str,
        candles: Iterable[Candle],
        *,
        now_timestamp_ms: int | None = None,
    ) -> TimeframeDataHealth:
        items = tuple(candles)
        now_ms = (
            int(time() * 1000) if now_timestamp_ms is None else int(now_timestamp_ms)
        )
        interval = TIMEFRAME_MILLISECONDS.get(timeframe)
        warnings: list[str] = []
        errors: list[str] = []
        if interval is None:
            errors.append(f"{timeframe}: unbekannter Kerzenabstand.")

        timestamps = [int(candle.timestamp) for candle in items]
        unique_timestamps = set(timestamps)
        duplicates = len(timestamps) - len(unique_timestamps)
        if duplicates:
            warnings.append(f"{timeframe}: {duplicates} doppelte Kerzen erkannt.")

        invalid_candles = sum(
            not self._valid_candle(candle, now_ms=now_ms, interval=interval)
            for candle in items
        )
        if invalid_candles:
            errors.append(
                f"{timeframe}: {invalid_candles} Kerzen besitzen ungültige OHLCV- "
                "oder Zeitstempelwerte."
            )

        closed_count = sum(bool(getattr(item, "is_closed", True)) for item in items)
        if closed_count != len(items):
            errors.append(
                f"{timeframe}: {len(items) - closed_count} unvollständige Kerzen "
                "dürfen nicht analysiert werden."
            )

        sorted_unique = sorted(unique_timestamps)
        missing = 0
        if interval is not None:
            for previous, current in zip(sorted_unique, sorted_unique[1:]):
                gap = current - previous
                if gap > interval:
                    missing += max(0, round(gap / interval) - 1)
                elif gap <= 0 or gap % interval != 0:
                    warnings.append(
                        f"{timeframe}: nicht ausgerichteter Zeitabstand erkannt."
                    )
        if missing:
            warnings.append(f"{timeframe}: {missing} Kerzenintervalle fehlen.")

        oldest = sorted_unique[0] if sorted_unique else None
        newest = sorted_unique[-1] if sorted_unique else None
        age = max(0.0, (now_ms - newest) / 1000) if newest is not None else None
        if not items:
            errors.append(f"{timeframe}: keine Kerzen vorhanden.")
        elif interval is not None and age is not None:
            warning_age = interval / 1000 * 3
            error_age = interval / 1000 * 10
            if age > error_age:
                errors.append(
                    f"{timeframe}: Daten sind mit {age:.0f} Sekunden stark veraltet."
                )
            elif age > warning_age:
                warnings.append(
                    f"{timeframe}: Daten sind mit {age:.0f} Sekunden älter als erwartet."
                )

        return TimeframeDataHealth(
            timeframe=timeframe,
            status=self._status(errors=errors, warnings=warnings),
            candle_count=len(items),
            closed_candle_count=closed_count,
            duplicates=duplicates,
            missing_intervals=missing,
            invalid_candles=invalid_candles,
            oldest_timestamp=oldest,
            newest_timestamp=newest,
            data_age_seconds=age,
            warnings=tuple(dict.fromkeys(warnings)),
            errors=tuple(dict.fromkeys(errors)),
        )

    @staticmethod
    def _valid_candle(
        candle: Candle,
        *,
        now_ms: int,
        interval: int | None,
    ) -> bool:
        values = (
            float(candle.open),
            float(candle.high),
            float(candle.low),
            float(candle.close),
            float(candle.volume),
        )
        if not all(isfinite(value) for value in values):
            return False
        if candle.high < max(candle.open, candle.close, candle.low):
            return False
        if candle.low > min(candle.open, candle.close, candle.high):
            return False
        if candle.volume < 0 or int(candle.timestamp) <= 0:
            return False
        future_tolerance = interval or 60_000
        return int(candle.timestamp) <= now_ms + future_tolerance

    @staticmethod
    def _status(
        *,
        errors: Iterable[str],
        warnings: Iterable[str],
    ) -> DataHealthStatus:
        if tuple(errors):
            return DataHealthStatus.ERROR
        if tuple(warnings):
            return DataHealthStatus.WARNING
        return DataHealthStatus.HEALTHY
