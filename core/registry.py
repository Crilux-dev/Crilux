from __future__ import annotations
from core.strategy_base import Strategy
from strategies.ksk import KskStrategy
from strategies.ict import IctStrategy

def get_strategy(name: str) -> Strategy:
    strategies = {
        "ksk": KskStrategy(),
        "ict": IctStrategy(),
    }
    try:
        return strategies[name.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unbekannte Strategie: {name}. Verfügbar: {', '.join(strategies)}"
        ) from exc
