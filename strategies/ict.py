from __future__ import annotations

from core.models import TradeSignal
from core.strategy_base import Strategy


class IctStrategy(Strategy):
    name = "ICT"

    def analyze(self, market_context: dict) -> TradeSignal:
        return TradeSignal(
            strategy=self.name,
            symbol=market_context["symbol"],
            side="NONE",
            score=0,
            entry=None,
            stop_loss=None,
            take_profit=None,
            reason="ICT ist als spätere Strategie vorbereitet. Kein Trade.",
            valid=False,
        )
