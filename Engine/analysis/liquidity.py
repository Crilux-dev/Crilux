from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class SweepType(str, Enum):
    BUY_SIDE = "buy_side"
    SELL_SIDE = "sell_side"


class LiquidityType(str, Enum):
    SWING_HIGH = "swing_high"
    SWING_LOW = "swing_low"
    EQUAL_HIGHS = "equal_highs"
    EQUAL_LOWS = "equal_lows"
    PREVIOUS_DAY_HIGH = "previous_day_high"
    PREVIOUS_DAY_LOW = "previous_day_low"
    PREVIOUS_WEEK_HIGH = "previous_week_high"
    PREVIOUS_WEEK_LOW = "previous_week_low"
    SESSION_HIGH = "session_high"
    SESSION_LOW = "session_low"
    ASIA_HIGH = "asia_high"
    ASIA_LOW = "asia_low"
    LONDON_HIGH = "london_high"
    LONDON_LOW = "london_low"
    NEW_YORK_HIGH = "new_york_high"
    NEW_YORK_LOW = "new_york_low"
    INTERNAL = "internal"
    EXTERNAL = "external"


@dataclass(frozen=True)
class LiquiditySweep:
    sweep_type: SweepType
    swing_price: float
    candle_high: float
    candle_low: float
    candle_close: float
    timestamp: int
    reason: str
    liquidity_type: LiquidityType | None = None
    wick_depth: float = 0.0
    closed_back_inside: bool = True
    prior_tests: int = 0
    displacement_after: bool = False
    quality_score: int = 0
    positive_factors: tuple[str, ...] = ()
    negative_factors: tuple[str, ...] = ()


class LiquiditySweepDetector:
    """
    Erkennt einfache Liquidity Sweeps.

    Buy-Side Sweep:
    - Kerzen-High geht über ein bestätigtes Swing High
    - Kerze schließt wieder unter dem Swing High

    Sell-Side Sweep:
    - Kerzen-Low geht unter ein bestätigtes Swing Low
    - Kerze schließt wieder über dem Swing Low
    """

    def find_all(
        self,
        candles: Sequence[Any],
        swings: Sequence[Any],
    ) -> list[LiquiditySweep]:
        sweeps: list[LiquiditySweep] = []

        sorted_candles = sorted(candles, key=self._get_timestamp)
        for swing in swings:
            swing_type = self._get_swing_type(swing)
            swing_price = self._get_price(swing)
            swing_timestamp = self._get_timestamp(swing)

            for candle_index, candle in enumerate(sorted_candles):
                candle_timestamp = self._get_timestamp(candle)

                # Nur Kerzen nach dem Swing prüfen
                if candle_timestamp <= swing_timestamp:
                    continue

                high = float(candle.high)
                low = float(candle.low)
                close = float(candle.close)

                if swing_type == "high":
                    if high > swing_price and close < swing_price:
                        quality = self._quality(
                            sweep_type=SweepType.BUY_SIDE,
                            swing_price=swing_price,
                            high=high,
                            low=low,
                            close=close,
                            prior_candles=sorted_candles[:candle_index],
                            next_candle=(
                                sorted_candles[candle_index + 1]
                                if candle_index + 1 < len(sorted_candles)
                                else None
                            ),
                        )
                        sweeps.append(
                            LiquiditySweep(
                                sweep_type=SweepType.BUY_SIDE,
                                swing_price=swing_price,
                                candle_high=high,
                                candle_low=low,
                                candle_close=close,
                                timestamp=candle_timestamp,
                                reason=(
                                    "Kerzen-High über Swing High, "
                                    "Close wieder darunter."
                                ),
                                liquidity_type=LiquidityType.SWING_HIGH,
                                **quality,
                            )
                        )
                        break

                elif swing_type == "low":
                    if low < swing_price and close > swing_price:
                        quality = self._quality(
                            sweep_type=SweepType.SELL_SIDE,
                            swing_price=swing_price,
                            high=high,
                            low=low,
                            close=close,
                            prior_candles=sorted_candles[:candle_index],
                            next_candle=(
                                sorted_candles[candle_index + 1]
                                if candle_index + 1 < len(sorted_candles)
                                else None
                            ),
                        )
                        sweeps.append(
                            LiquiditySweep(
                                sweep_type=SweepType.SELL_SIDE,
                                swing_price=swing_price,
                                candle_high=high,
                                candle_low=low,
                                candle_close=close,
                                timestamp=candle_timestamp,
                                reason=(
                                    "Kerzen-Low unter Swing Low, "
                                    "Close wieder darüber."
                                ),
                                liquidity_type=LiquidityType.SWING_LOW,
                                **quality,
                            )
                        )
                        break

        return sorted(
            sweeps,
            key=lambda sweep: sweep.timestamp,
        )

    @staticmethod
    def _quality(
        *,
        sweep_type: SweepType,
        swing_price: float,
        high: float,
        low: float,
        close: float,
        prior_candles: Sequence[Any],
        next_candle: Any | None,
    ) -> dict[str, Any]:
        wick_depth = (
            high - swing_price
            if sweep_type == SweepType.BUY_SIDE
            else swing_price - low
        )
        tolerance = max(abs(swing_price) * 0.0002, 1e-9)
        prior_tests = sum(
            abs(
                float(candle.high if sweep_type == SweepType.BUY_SIDE else candle.low)
                - swing_price
            )
            <= tolerance
            for candle in prior_candles
        )
        displacement = False
        if next_candle is not None:
            displacement = (
                float(next_candle.close) < close
                if sweep_type == SweepType.BUY_SIDE
                else float(next_candle.close) > close
            )
        positive = ["Close kehrt hinter das gesweepte Level zurück (+40)."]
        negative: list[str] = []
        score = 40
        if wick_depth >= tolerance:
            score += 20
            positive.append("Sweep besitzt erkennbare Wick-Tiefe (+20).")
        else:
            negative.append("Sweep-Wick ist relativ zum Preis sehr klein.")
        if displacement:
            score += 25
            positive.append("Folgekerze bestätigt Displacement (+25).")
        else:
            negative.append("Kein bestätigtes Displacement direkt nach dem Sweep.")
        if prior_tests >= 2:
            score += 15
            positive.append("Mehrfach getestetes Liquiditätslevel (+15).")
        elif prior_tests == 1:
            score += 8
            positive.append("Liquiditätslevel wurde zuvor getestet (+8).")
        else:
            negative.append("Kein zusätzlicher vorheriger Level-Test.")
        return {
            "wick_depth": wick_depth,
            "closed_back_inside": True,
            "prior_tests": prior_tests,
            "displacement_after": displacement,
            "quality_score": max(0, min(100, score)),
            "positive_factors": tuple(positive),
            "negative_factors": tuple(negative),
        }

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
    def _get_price(item: Any) -> float:
        value = getattr(item, "price", None)

        if value is None:
            raise ValueError(f"Preis konnte nicht erkannt werden: {item!r}")

        return float(value)

    @staticmethod
    def _get_timestamp(item: Any) -> int:
        value = getattr(item, "timestamp", None)

        if value is None:
            raise ValueError(f"Timestamp konnte nicht erkannt werden: {item!r}")

        return int(value)
