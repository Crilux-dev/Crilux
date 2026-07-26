from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class MarketBias(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class BiasResult:
    bias: MarketBias
    reason: str
    last_highs: tuple[float, ...]
    last_lows: tuple[float, ...]


class BiasEngine:
    """
    Bestimmt den Markt-Bias anhand der letzten bestätigten
    Swing Highs und Swing Lows.

    Bullish:
    - letztes Swing High höher als das vorherige
    - letztes Swing Low höher als das vorherige

    Bearish:
    - letztes Swing High tiefer als das vorherige
    - letztes Swing Low tiefer als das vorherige

    Sonst:
    - Neutral
    """

    def analyze(self, swings: Sequence[Any]) -> BiasResult:
        swing_highs: list[float] = []
        swing_lows: list[float] = []

        for swing in swings:
            swing_type = self._get_swing_type(swing)
            price = self._get_price(swing)

            if swing_type == "high":
                swing_highs.append(price)
            elif swing_type == "low":
                swing_lows.append(price)

        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return BiasResult(
                bias=MarketBias.NEUTRAL,
                reason="Nicht genügend bestätigte Swing Highs und Swing Lows.",
                last_highs=tuple(swing_highs[-2:]),
                last_lows=tuple(swing_lows[-2:]),
            )

        previous_high, latest_high = swing_highs[-2:]
        previous_low, latest_low = swing_lows[-2:]

        higher_high = latest_high > previous_high
        higher_low = latest_low > previous_low

        lower_high = latest_high < previous_high
        lower_low = latest_low < previous_low

        if higher_high and higher_low:
            return BiasResult(
                bias=MarketBias.BULLISH,
                reason="Higher High und Higher Low erkannt.",
                last_highs=(previous_high, latest_high),
                last_lows=(previous_low, latest_low),
            )

        if lower_high and lower_low:
            return BiasResult(
                bias=MarketBias.BEARISH,
                reason="Lower High und Lower Low erkannt.",
                last_highs=(previous_high, latest_high),
                last_lows=(previous_low, latest_low),
            )

        return BiasResult(
            bias=MarketBias.NEUTRAL,
            reason="Die Marktstruktur ist gemischt oder seitwärts.",
            last_highs=(previous_high, latest_high),
            last_lows=(previous_low, latest_low),
        )

    @staticmethod
    def _get_swing_type(swing: Any) -> str:
        """
        Unterstützt verschiedene Bezeichnungen wie:
        swing.type, swing.kind oder swing.swing_type.
        """

        for attribute in ("type", "kind", "swing_type"):
            value = getattr(swing, attribute, None)

            if value is not None:
                normalized = (
                    str(getattr(value, "value", value))
                    .lower()
                    .replace("_", " ")
                    .replace("-", " ")
                )

                if "high" in normalized:
                    return "high"

                if "low" in normalized:
                    return "low"

        raise ValueError(f"Swing-Typ konnte nicht erkannt werden: {swing!r}")

    @staticmethod
    def _get_price(swing: Any) -> float:
        """
        Unterstützt swing.price, swing.value oder swing.level.
        """

        for attribute in ("price", "value", "level"):
            value = getattr(swing, attribute, None)

            if value is not None:
                return float(value)

        raise ValueError(f"Swing-Preis konnte nicht erkannt werden: {swing!r}")
