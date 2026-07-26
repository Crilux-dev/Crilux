from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from engine.configuration import AtlasConfig

OKX_SWAP_SYMBOL = re.compile(r"^[A-Z0-9]+-[A-Z0-9]+-SWAP$")


@dataclass(frozen=True, slots=True)
class MarketSelection:
    symbols: tuple[str, ...]
    source: str


class MarketSelector:
    """Validiert und vereinheitlicht konfigurierte, CLI- und interaktive Märkte."""

    def __init__(self, config: AtlasConfig) -> None:
        self.config = config

    def resolve(
        self,
        *,
        markets: Iterable[str] | None = None,
        watchlist: str | None = None,
    ) -> MarketSelection:
        if markets is not None:
            supplied = tuple(markets)
            if supplied:
                return MarketSelection(self.normalize(supplied), "cli")
        if watchlist is not None:
            try:
                configured = self.config.watchlists.groups[watchlist]
            except KeyError as error:
                available = ", ".join(sorted(self.config.watchlists.groups)) or "keine"
                raise ValueError(
                    f"Unbekannte Watchlist '{watchlist}'. Verfügbar: {available}."
                ) from error
            return MarketSelection(self.normalize(configured), f"watchlist:{watchlist}")
        return MarketSelection(
            self.normalize(self.config.markets.enabled),
            "configuration",
        )

    def interactive(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> MarketSelection:
        available = self.available_symbols()
        output_fn("Verfügbare Atlas-Märkte:")
        for index, symbol in enumerate(available, start=1):
            output_fn(f"  {index}. {symbol}")
        raw = input_fn("Märkte als Nummern oder Symbole (Komma-getrennt): ").strip()
        if not raw:
            raise ValueError("Es wurde kein Markt ausgewählt.")
        selected: list[str] = []
        for token in (item.strip() for item in raw.split(",")):
            if token.isdigit():
                index = int(token)
                if not 1 <= index <= len(available):
                    raise ValueError(f"Ungültige Auswahlnummer: {token}.")
                selected.append(available[index - 1])
            else:
                selected.append(token)
        symbols = self.normalize(selected)
        confirmation = (
            input_fn(f"{', '.join(symbols)} überwachen? [j/N]: ").strip().lower()
        )
        if confirmation not in {"j", "ja", "y", "yes"}:
            raise ValueError("Marktauswahl wurde nicht bestätigt.")
        return MarketSelection(symbols, "interactive")

    def available_symbols(self) -> tuple[str, ...]:
        configured = list(self.config.markets.enabled)
        for symbols in self.config.watchlists.groups.values():
            configured.extend(symbols)
        return self.normalize(configured)

    @staticmethod
    def normalize(symbols: Iterable[str]) -> tuple[str, ...]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_symbol in symbols:
            symbol = raw_symbol.strip().upper()
            if not OKX_SWAP_SYMBOL.fullmatch(symbol):
                raise ValueError(
                    f"Ungültiges OKX-Swap-Symbol: '{raw_symbol}'. "
                    "Erwartet wird zum Beispiel BTC-USDT-SWAP."
                )
            if symbol not in seen:
                normalized.append(symbol)
                seen.add(symbol)
        if not normalized:
            raise ValueError("Mindestens ein Markt muss ausgewählt werden.")
        return tuple(normalized)
