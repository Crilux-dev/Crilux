from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class BOSType(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"


class StructureBreakKind(str, Enum):
    BOS = "bos"
    CHOCH = "choch"
    MSS = "mss"


class StructureScope(str, Enum):
    INTERNAL = "internal"
    EXTERNAL = "external"
    SWING = "swing"
    MICRO = "micro"


class BreakConfirmation(str, Enum):
    CLOSE = "close"
    WICK = "wick"


@dataclass(frozen=True)
class BreakOfStructure:
    bos_type: BOSType
    broken_level: float
    candle_close: float
    timestamp: int
    swing_timestamp: int
    reason: str
    break_kind: StructureBreakKind = StructureBreakKind.BOS
    structure_scope: StructureScope = StructureScope.SWING
    confirmation: BreakConfirmation = BreakConfirmation.CLOSE


class BOSDetector:
    """
    Erkennt bestätigte Breaks of Structure.

    Bullish BOS:
    - bestätigtes Swing High existiert
    - eine spätere Kerze schließt über diesem Swing High

    Bearish BOS:
    - bestätigtes Swing Low existiert
    - eine spätere Kerze schließt unter diesem Swing Low

    Wichtig:
    Ein Docht allein reicht nicht.
    Der Kerzenschluss muss das Strukturlevel brechen.
    """

    def __init__(self, *, require_close: bool = True) -> None:
        self.require_close = require_close

    def find_all(
        self,
        candles: Sequence[Any],
        swings: Sequence[Any],
        *,
        prior_trend: str | None = None,
        structure_scope: StructureScope = StructureScope.SWING,
    ) -> list[BreakOfStructure]:
        breaks: list[BreakOfStructure] = []

        sorted_candles = sorted(
            candles,
            key=lambda candle: self._get_timestamp(candle),
        )

        sorted_swings = sorted(
            swings,
            key=lambda swing: self._get_timestamp(swing),
        )

        for swing in sorted_swings:
            swing_type = self._get_swing_type(swing)
            swing_price = self._get_price(swing)
            swing_timestamp = self._get_timestamp(swing)

            for candle in sorted_candles:
                candle_timestamp = self._get_timestamp(candle)

                # Nur Kerzen nach Entstehung des Swings prüfen
                if candle_timestamp <= swing_timestamp:
                    continue

                candle_close = self._get_close(candle)
                candle_high = float(candle.high)
                candle_low = float(candle.low)
                bullish_break = (
                    candle_close > swing_price
                    if self.require_close
                    else candle_high > swing_price
                )
                bearish_break = (
                    candle_close < swing_price
                    if self.require_close
                    else candle_low < swing_price
                )
                confirmation = (
                    BreakConfirmation.CLOSE
                    if self.require_close
                    else BreakConfirmation.WICK
                )

                if swing_type == "high" and bullish_break:
                    breaks.append(
                        BreakOfStructure(
                            bos_type=BOSType.BULLISH,
                            broken_level=swing_price,
                            candle_close=candle_close,
                            timestamp=candle_timestamp,
                            swing_timestamp=swing_timestamp,
                            reason=(
                                "Kerze schließt über einem bestätigten " "Swing High."
                            ),
                            break_kind=self._break_kind(
                                direction="bullish",
                                prior_trend=prior_trend,
                            ),
                            structure_scope=structure_scope,
                            confirmation=confirmation,
                        )
                    )
                    break

                if swing_type == "low" and bearish_break:
                    breaks.append(
                        BreakOfStructure(
                            bos_type=BOSType.BEARISH,
                            broken_level=swing_price,
                            candle_close=candle_close,
                            timestamp=candle_timestamp,
                            swing_timestamp=swing_timestamp,
                            reason=(
                                "Kerze schließt unter einem bestätigten " "Swing Low."
                            ),
                            break_kind=self._break_kind(
                                direction="bearish",
                                prior_trend=prior_trend,
                            ),
                            structure_scope=structure_scope,
                            confirmation=confirmation,
                        )
                    )
                    break

        return sorted(
            breaks,
            key=lambda structure_break: structure_break.timestamp,
        )

    @staticmethod
    def _break_kind(
        *,
        direction: str,
        prior_trend: str | None,
    ) -> StructureBreakKind:
        if prior_trend is None or prior_trend == "neutral":
            return StructureBreakKind.BOS
        if direction != prior_trend:
            return StructureBreakKind.CHOCH
        return StructureBreakKind.BOS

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
    def _get_close(candle: Any) -> float:
        value = getattr(candle, "close", None)

        if value is None:
            raise ValueError(f"Kerzen-Close konnte nicht erkannt werden: {candle!r}")

        return float(value)

    @staticmethod
    def _get_timestamp(item: Any) -> int:
        value = getattr(item, "timestamp", None)

        if value is None:
            raise ValueError(f"Timestamp konnte nicht erkannt werden: {item!r}")

        return int(value)
