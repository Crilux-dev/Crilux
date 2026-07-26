from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Candle:
    """
    Eine einzelne OHLCV-Kerze.

    Diese Klasse ist bewusst unabhängig von OKX,
    damit wir später auch Binance, Bybit,
    CSV-Dateien oder Backtests verwenden können.
    """

    timestamp: int

    open: float

    high: float

    low: float

    close: float

    volume: float

    # OKX liefert mit dem letzten Feld den Abschlussstatus der Kerze.
    # Der Standardwert hält bestehende manuell erzeugte Candles kompatibel.
    is_closed: bool = True

    @property
    def time(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp / 1000)

    @property
    def bullish(self) -> bool:
        return self.close > self.open

    @property
    def bearish(self) -> bool:
        return self.close < self.open

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return self.high - self.low

    def __str__(self) -> str:
        return (
            f"Candle("
            f"{self.time}, "
            f"O={self.open}, "
            f"H={self.high}, "
            f"L={self.low}, "
            f"C={self.close})"
        )
