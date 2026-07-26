from __future__ import annotations

from core.models import TradeSignal
from core.strategy_base import Strategy


class KskStrategy(Strategy):
    name = "KSK"

    def analyze(self, market_context: dict) -> TradeSignal:
        # Platzhalter: In den nächsten Schritten ergänzen wir
        # HTF-Bias, Liquidity Sweep, BOS, FVG und Fibonacci.
        return TradeSignal(
            strategy=self.name,
            symbol=market_context["symbol"],
            side="NONE",
            score=0,
            entry=None,
            stop_loss=None,
            take_profit=None,
            reason="KSK-Regeln sind noch nicht implementiert. Kein Trade.",
            valid=False,
        )
