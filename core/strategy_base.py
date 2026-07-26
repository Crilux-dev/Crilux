from __future__ import annotations

from abc import ABC, abstractmethod

from core.models import TradeSignal


class Strategy(ABC):
    name: str

    @abstractmethod
    def analyze(self, market_context: dict) -> TradeSignal:
        raise NotImplementedError
