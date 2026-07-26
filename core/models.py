from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TradeSignal:
    strategy: str
    symbol: str
    side: str
    score: int
    entry: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    reason: str
    valid: bool
