from dataclasses import dataclass
from typing import Literal

from engine.market.candle import Candle


SwingType = Literal["HIGH", "LOW"]


@dataclass(frozen=True, slots=True)
class SwingPoint:
    index: int
    timestamp: int
    price: float
    swing_type: SwingType


class SwingDetector:
    """
    Erkennt bestätigte Swing Highs und Swing Lows.

    Standard:
    Zwei Kerzen links und zwei Kerzen rechts müssen
    niedriger beziehungsweise höher sein.
    """

    def __init__(self, left: int = 2, right: int = 2) -> None:
        if left < 1 or right < 1:
            raise ValueError("left und right müssen mindestens 1 sein.")

        self.left = left
        self.right = right

    def find_all(self, candles: list[Candle]) -> list[SwingPoint]:
        required = self.left + self.right + 1

        if len(candles) < required:
            return []

        swings: list[SwingPoint] = []

        for index in range(self.left, len(candles) - self.right):
            current = candles[index]

            left_candles = candles[index - self.left:index]
            right_candles = candles[index + 1:index + 1 + self.right]

            is_swing_high = all(
                current.high > candle.high
                for candle in left_candles + right_candles
            )

            is_swing_low = all(
                current.low < candle.low
                for candle in left_candles + right_candles
            )

            if is_swing_high:
                swings.append(
                    SwingPoint(
                        index=index,
                        timestamp=current.timestamp,
                        price=current.high,
                        swing_type="HIGH",
                    )
                )

            if is_swing_low:
                swings.append(
                    SwingPoint(
                        index=index,
                        timestamp=current.timestamp,
                        price=current.low,
                        swing_type="LOW",
                    )
                )

        return swings