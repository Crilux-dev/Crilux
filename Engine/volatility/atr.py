from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable

from engine.setup_sequence import SetupSequenceEngine


@dataclass(frozen=True, slots=True)
class ATRResult:
    timeframe: str
    period: int
    value: float | None
    as_of_timestamp: int | None
    sample_count: int
    reason: str

    @property
    def is_available(self) -> bool:
        return self.value is not None and self.value > 0


class ATREngine:
    """Berechnet ATR ausschließlich aus bis zum Stichtag abgeschlossenen Kerzen."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("ATR-Periode muss mindestens 1 sein.")
        self.period = period

    def calculate(
        self,
        candles: Iterable[Any],
        *,
        timeframe: str,
        as_of_timestamp: Any | None = None,
    ) -> ATRResult:
        cutoff = (
            SetupSequenceEngine.normalize_timestamp(as_of_timestamp)
            if as_of_timestamp is not None
            else None
        )
        closed = tuple(
            sorted(
                (
                    candle
                    for candle in candles
                    if getattr(candle, "is_closed", True)
                    and (
                        cutoff is None
                        or SetupSequenceEngine.normalize_timestamp(candle.timestamp)
                        <= cutoff
                    )
                ),
                key=lambda candle: SetupSequenceEngine.normalize_timestamp(
                    candle.timestamp
                ),
            )
        )
        as_of = (
            SetupSequenceEngine.normalize_timestamp(closed[-1].timestamp)
            if closed
            else cutoff
        )
        if len(closed) < self.period:
            return ATRResult(
                timeframe=timeframe,
                period=self.period,
                value=None,
                as_of_timestamp=as_of,
                sample_count=len(closed),
                reason=(
                    f"Für ATR({self.period}) liegen nur {len(closed)} "
                    "abgeschlossene Kerzen vor."
                ),
            )

        true_ranges: list[float] = []
        previous_close: float | None = None
        for candle in closed:
            high = float(candle.high)
            low = float(candle.low)
            close = float(candle.close)
            if not all(isfinite(item) for item in (high, low, close)) or high < low:
                return ATRResult(
                    timeframe=timeframe,
                    period=self.period,
                    value=None,
                    as_of_timestamp=as_of,
                    sample_count=len(closed),
                    reason="ATR kann aus ungültigen OHLC-Werten nicht berechnet werden.",
                )
            true_range = high - low
            if previous_close is not None:
                true_range = max(
                    true_range,
                    abs(high - previous_close),
                    abs(low - previous_close),
                )
            true_ranges.append(true_range)
            previous_close = close

        value = sum(true_ranges[-self.period :]) / self.period
        return ATRResult(
            timeframe=timeframe,
            period=self.period,
            value=value,
            as_of_timestamp=as_of,
            sample_count=len(closed),
            reason=f"ATR({self.period}) aus abgeschlossenen {timeframe}-Kerzen.",
        )
