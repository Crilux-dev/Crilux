from dataclasses import dataclass, field

from engine.market.candle import Candle


@dataclass(slots=True)
class MarketData:
    """
    Enthält alle Marktdaten für verschiedene Zeitrahmen.
    """

    candles: dict[str, list[Candle]] = field(default_factory=dict)

    def add_timeframe(
        self,
        timeframe: str,
        candles: list[Candle],
    ) -> None:
        self.candles[timeframe] = candles

    def get(self, timeframe: str) -> list[Candle]:
        return self.candles.get(timeframe, [])

    def available_timeframes(self) -> list[str]:
        return sorted(self.candles.keys())
