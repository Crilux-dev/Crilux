from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class StructureLabel(str, Enum):
    HH = "higher_high"
    HL = "higher_low"
    LH = "lower_high"
    LL = "lower_low"
    EH = "equal_high"
    EL = "equal_low"


class StructureTrend(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class StructurePoint:
    label: StructureLabel
    swing_type: str
    price: float
    timestamp: int
    previous_price: float


@dataclass(frozen=True)
class MarketStructure:
    points: tuple[StructurePoint, ...]
    trend: StructureTrend
    external_high: StructurePoint | None
    external_low: StructurePoint | None
    internal_high: StructurePoint | None
    internal_low: StructurePoint | None

    @property
    def last_point(self) -> StructurePoint | None:
        if not self.points:
            return None

        return self.points[-1]

    @property
    def last_high(self) -> StructurePoint | None:
        for point in reversed(self.points):
            if point.swing_type == "high":
                return point

        return None

    @property
    def last_low(self) -> StructurePoint | None:
        for point in reversed(self.points):
            if point.swing_type == "low":
                return point

        return None


class StructureEngine:
    """
    Zentrale Marktstruktur-Engine.

    Erkennt:
    - Higher High
    - Higher Low
    - Lower High
    - Lower Low
    - Equal High
    - Equal Low
    - Trend
    - externe Strukturpunkte
    - interne Strukturpunkte

    Erste Version der External/Internal-Logik:

    Bullish:
    - External High = letztes HH
    - External Low = letztes HL
    - Internal High = letztes LH
    - Internal Low = letztes LL

    Bearish:
    - External High = letztes LH
    - External Low = letztes LL
    - Internal High = letztes HH
    - Internal Low = letztes HL
    """

    def analyze(self, swings: Sequence[Any]) -> MarketStructure:
        sorted_swings = sorted(
            swings,
            key=lambda swing: self._get_timestamp(swing),
        )

        points: list[StructurePoint] = []

        previous_high: float | None = None
        previous_low: float | None = None

        for swing in sorted_swings:
            swing_type = self._get_swing_type(swing)
            price = self._get_price(swing)
            timestamp = self._get_timestamp(swing)

            if swing_type == "high":
                if previous_high is None:
                    previous_high = price
                    continue

                label = self._classify_high(
                    current=price,
                    previous=previous_high,
                )

                points.append(
                    StructurePoint(
                        label=label,
                        swing_type="high",
                        price=price,
                        timestamp=timestamp,
                        previous_price=previous_high,
                    )
                )

                previous_high = price

            elif swing_type == "low":
                if previous_low is None:
                    previous_low = price
                    continue

                label = self._classify_low(
                    current=price,
                    previous=previous_low,
                )

                points.append(
                    StructurePoint(
                        label=label,
                        swing_type="low",
                        price=price,
                        timestamp=timestamp,
                        previous_price=previous_low,
                    )
                )

                previous_low = price

        trend = self._detect_trend(points)

        external_high = self._find_external_high(points, trend)
        external_low = self._find_external_low(points, trend)
        internal_high = self._find_internal_high(points, trend)
        internal_low = self._find_internal_low(points, trend)

        return MarketStructure(
            points=tuple(points),
            trend=trend,
            external_high=external_high,
            external_low=external_low,
            internal_high=internal_high,
            internal_low=internal_low,
        )

    @staticmethod
    def _detect_trend(
        points: Sequence[StructurePoint],
    ) -> StructureTrend:
        last_high: StructurePoint | None = None
        last_low: StructurePoint | None = None

        for point in reversed(points):
            if point.swing_type == "high" and last_high is None:
                last_high = point

            if point.swing_type == "low" and last_low is None:
                last_low = point

            if last_high is not None and last_low is not None:
                break

        if last_high is None or last_low is None:
            return StructureTrend.NEUTRAL

        if last_high.label == StructureLabel.HH and last_low.label == StructureLabel.HL:
            return StructureTrend.BULLISH

        if last_high.label == StructureLabel.LH and last_low.label == StructureLabel.LL:
            return StructureTrend.BEARISH

        return StructureTrend.NEUTRAL

    @staticmethod
    def _find_last_label(
        points: Sequence[StructurePoint],
        labels: tuple[StructureLabel, ...],
    ) -> StructurePoint | None:
        for point in reversed(points):
            if point.label in labels:
                return point

        return None

    def _find_external_high(
        self,
        points: Sequence[StructurePoint],
        trend: StructureTrend,
    ) -> StructurePoint | None:
        if trend == StructureTrend.BULLISH:
            return self._find_last_label(
                points,
                (StructureLabel.HH, StructureLabel.EH),
            )

        if trend == StructureTrend.BEARISH:
            return self._find_last_label(
                points,
                (StructureLabel.LH, StructureLabel.EH),
            )

        return self._find_last_label(
            points,
            (
                StructureLabel.HH,
                StructureLabel.LH,
                StructureLabel.EH,
            ),
        )

    def _find_external_low(
        self,
        points: Sequence[StructurePoint],
        trend: StructureTrend,
    ) -> StructurePoint | None:
        if trend == StructureTrend.BULLISH:
            return self._find_last_label(
                points,
                (StructureLabel.HL, StructureLabel.EL),
            )

        if trend == StructureTrend.BEARISH:
            return self._find_last_label(
                points,
                (StructureLabel.LL, StructureLabel.EL),
            )

        return self._find_last_label(
            points,
            (
                StructureLabel.HL,
                StructureLabel.LL,
                StructureLabel.EL,
            ),
        )

    def _find_internal_high(
        self,
        points: Sequence[StructurePoint],
        trend: StructureTrend,
    ) -> StructurePoint | None:
        if trend == StructureTrend.BULLISH:
            return self._find_last_label(
                points,
                (StructureLabel.LH,),
            )

        if trend == StructureTrend.BEARISH:
            return self._find_last_label(
                points,
                (StructureLabel.HH,),
            )

        return None

    def _find_internal_low(
        self,
        points: Sequence[StructurePoint],
        trend: StructureTrend,
    ) -> StructurePoint | None:
        if trend == StructureTrend.BULLISH:
            return self._find_last_label(
                points,
                (StructureLabel.LL,),
            )

        if trend == StructureTrend.BEARISH:
            return self._find_last_label(
                points,
                (StructureLabel.HL,),
            )

        return None

    @staticmethod
    def _classify_high(
        current: float,
        previous: float,
    ) -> StructureLabel:
        if current > previous:
            return StructureLabel.HH

        if current < previous:
            return StructureLabel.LH

        return StructureLabel.EH

    @staticmethod
    def _classify_low(
        current: float,
        previous: float,
    ) -> StructureLabel:
        if current > previous:
            return StructureLabel.HL

        if current < previous:
            return StructureLabel.LL

        return StructureLabel.EL

    @staticmethod
    def _get_swing_type(swing: Any) -> str:
        value = getattr(swing, "swing_type", None)

        if value is None:
            value = getattr(swing, "type", None)

        if value is None:
            raise ValueError(f"Swing-Typ konnte nicht erkannt werden: {swing!r}")

        normalized = str(getattr(value, "value", value)).lower()

        if "high" in normalized:
            return "high"

        if "low" in normalized:
            return "low"

        raise ValueError(f"Unbekannter Swing-Typ: {value!r}")

    @staticmethod
    def _get_price(swing: Any) -> float:
        value = getattr(swing, "price", None)

        if value is None:
            raise ValueError(f"Swing-Preis konnte nicht erkannt werden: {swing!r}")

        return float(value)

    @staticmethod
    def _get_timestamp(swing: Any) -> int:
        value = getattr(swing, "timestamp", None)

        if value is None:
            raise ValueError(f"Timestamp konnte nicht erkannt werden: {swing!r}")

        return int(value)
