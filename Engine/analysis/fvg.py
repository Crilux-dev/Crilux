from dataclasses import dataclass, replace
from enum import Enum

from engine.market.candle import Candle


class FVGType(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"


class FVGStatus(str, Enum):
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    MITIGATED_50 = "mitigated_50"
    FULLY_FILLED = "fully_filled"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"


class FVGRole(str, Enum):
    SETUP = "setup"
    ENTRY = "entry"
    CONTINUATION = "continuation"
    TARGET = "target"
    UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class FairValueGap:
    fvg_type: FVGType

    start_timestamp: object
    confirmation_timestamp: object

    lower_bound: float
    upper_bound: float

    middle: float
    size: float

    is_filled: bool
    status: FVGStatus = FVGStatus.OPEN
    role: FVGRole = FVGRole.UNCLASSIFIED
    mitigation_percent: float = 0.0
    size_atr_ratio: float | None = None
    displacement_score: int = 0
    invalidation_reason: str | None = None


class FVGDetector:
    """
    Erkennt einfache 3-Candle Fair Value Gaps.

    Bullish FVG:
    Das Tief der dritten Kerze liegt über dem Hoch
    der ersten Kerze.

    Bereich:
    erste Kerze High -> dritte Kerze Low

    Bearish FVG:
    Das Hoch der dritten Kerze liegt unter dem Tief
    der ersten Kerze.

    Bereich:
    dritte Kerze High -> erste Kerze Low
    """

    def __init__(
        self,
        *,
        minimum_size: float = 0.0,
        minimum_atr_ratio: float = 0.0,
        minimum_body_to_range: float = 0.0,
    ) -> None:
        if minimum_size < 0 or minimum_atr_ratio < 0:
            raise ValueError("FVG-Mindestwerte dürfen nicht negativ sein.")
        if not 0 <= minimum_body_to_range <= 1:
            raise ValueError("Body-to-Range muss zwischen 0 und 1 liegen.")
        self.minimum_size = minimum_size
        self.minimum_atr_ratio = minimum_atr_ratio
        self.minimum_body_to_range = minimum_body_to_range

    def find_all(
        self,
        candles: list[Candle],
        *,
        atr: float | None = None,
        role: FVGRole = FVGRole.UNCLASSIFIED,
    ) -> list[FairValueGap]:
        if len(candles) < 3:
            return []

        fair_value_gaps: list[FairValueGap] = []

        for index in range(2, len(candles)):
            first_candle = candles[index - 2]
            third_candle = candles[index]

            bullish_fvg = self._detect_bullish(
                first_candle=first_candle,
                third_candle=third_candle,
            )

            if bullish_fvg is not None:
                bullish_fvg = self._enrich(
                    bullish_fvg,
                    middle_candle=candles[index - 1],
                    atr=atr,
                    role=role,
                )
            if bullish_fvg is not None:
                fair_value_gaps.append(
                    self._with_fill_status(
                        fvg=bullish_fvg,
                        later_candles=candles[index + 1 :],
                    )
                )

            bearish_fvg = self._detect_bearish(
                first_candle=first_candle,
                third_candle=third_candle,
            )

            if bearish_fvg is not None:
                bearish_fvg = self._enrich(
                    bearish_fvg,
                    middle_candle=candles[index - 1],
                    atr=atr,
                    role=role,
                )
            if bearish_fvg is not None:
                fair_value_gaps.append(
                    self._with_fill_status(
                        fvg=bearish_fvg,
                        later_candles=candles[index + 1 :],
                    )
                )

        return fair_value_gaps

    def _enrich(
        self,
        fvg: FairValueGap,
        *,
        middle_candle: Candle,
        atr: float | None,
        role: FVGRole,
    ) -> FairValueGap | None:
        if fvg.size < self.minimum_size:
            return None
        atr_ratio = fvg.size / atr if atr is not None and atr > 0 else None
        if self.minimum_atr_ratio > 0 and (
            atr_ratio is None or atr_ratio < self.minimum_atr_ratio
        ):
            return None
        body_ratio = (
            middle_candle.body_size / middle_candle.range
            if middle_candle.range > 0
            else 0.0
        )
        if body_ratio < self.minimum_body_to_range:
            return None
        displacement_score = min(100, int(round(body_ratio * 100)))
        return replace(
            fvg,
            role=role,
            size_atr_ratio=atr_ratio,
            displacement_score=displacement_score,
        )

    @staticmethod
    def _detect_bullish(
        *,
        first_candle: Candle,
        third_candle: Candle,
    ) -> FairValueGap | None:
        if third_candle.low <= first_candle.high:
            return None

        lower_bound = first_candle.high
        upper_bound = third_candle.low

        return FairValueGap(
            fvg_type=FVGType.BULLISH,
            start_timestamp=first_candle.timestamp,
            confirmation_timestamp=third_candle.timestamp,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            middle=(lower_bound + upper_bound) / 2,
            size=upper_bound - lower_bound,
            is_filled=False,
        )

    @staticmethod
    def _detect_bearish(
        *,
        first_candle: Candle,
        third_candle: Candle,
    ) -> FairValueGap | None:
        if third_candle.high >= first_candle.low:
            return None

        lower_bound = third_candle.high
        upper_bound = first_candle.low

        return FairValueGap(
            fvg_type=FVGType.BEARISH,
            start_timestamp=first_candle.timestamp,
            confirmation_timestamp=third_candle.timestamp,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            middle=(lower_bound + upper_bound) / 2,
            size=upper_bound - lower_bound,
            is_filled=False,
        )

    @staticmethod
    def _with_fill_status(
        *,
        fvg: FairValueGap,
        later_candles: list[Candle],
    ) -> FairValueGap:
        mitigation_percent = FVGDetector._mitigation_percent(
            fvg=fvg,
            later_candles=later_candles,
        )
        status = (
            FVGStatus.FULLY_FILLED
            if mitigation_percent >= 100
            else (
                FVGStatus.MITIGATED_50
                if mitigation_percent >= 50
                else (
                    FVGStatus.PARTIALLY_FILLED
                    if mitigation_percent > 0
                    else FVGStatus.OPEN
                )
            )
        )
        return replace(
            fvg,
            is_filled=status == FVGStatus.FULLY_FILLED,
            status=status,
            mitigation_percent=mitigation_percent,
        )

    @staticmethod
    def _is_filled(
        *,
        fvg: FairValueGap,
        later_candles: list[Candle],
    ) -> bool:
        return (
            FVGDetector._mitigation_percent(
                fvg=fvg,
                later_candles=later_candles,
            )
            >= 100
        )

    @staticmethod
    def _mitigation_percent(
        *,
        fvg: FairValueGap,
        later_candles: list[Candle],
    ) -> float:
        if fvg.size <= 0 or not later_candles:
            return 0.0
        if fvg.fvg_type == FVGType.BULLISH:
            deepest = min(float(candle.low) for candle in later_candles)
            penetration = fvg.upper_bound - deepest
        else:
            deepest = max(float(candle.high) for candle in later_candles)
            penetration = deepest - fvg.lower_bound
        return max(0.0, min(100.0, penetration / fvg.size * 100))
