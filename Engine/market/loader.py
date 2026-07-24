import json
import subprocess

from engine.market.candle import Candle
from engine.market.market_data import MarketData


class CandleLoader:

    def _load_timeframe(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> list[Candle]:

        result = subprocess.run(
            [
                "powershell",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                "okx",
                "market",
                "candles",
                symbol,
                "--bar",
                timeframe,
                "--limit",
                str(limit),
                "--json",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr or result.stdout
            )

        data = json.loads(result.stdout)

        candles = []

        for c in data:

            candle = Candle(
                timestamp=int(c[0]),
                open=float(c[1]),
                high=float(c[2]),
                low=float(c[3]),
                close=float(c[4]),
                volume=float(c[5]),
            )

            candles.append(candle)

        return candles

    def load(
        self,
        symbol: str,
    ) -> MarketData:

        market = MarketData()

        for tf in [
            "4H",
            "1H",
            "15m",
            "5m",
            "1m",
        ]:

            print(f"Lade {tf}...")

            market.add_timeframe(
                tf,
                self._load_timeframe(
                    symbol,
                    tf,
                ),
            )

        return market