from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class TimeframeMemory:
    """
    Speichert den aktuellen Analysezustand eines Timeframes.

    Beispiel:
    - 4H: langfristiger Bias und Struktur
    - 15m: Sweeps, BOS und FVG
    - 1m: später Entry und Feinstruktur
    """

    timeframe: str

    candles: tuple[Any, ...] = ()
    swings: tuple[Any, ...] = ()

    structure: Any | None = None
    bias: Any | None = None

    liquidity_sweeps: tuple[Any, ...] = ()
    structure_breaks: tuple[Any, ...] = ()
    fair_value_gaps: tuple[Any, ...] = ()

    updated_at: datetime | None = None

    def update(
        self,
        *,
        candles: list[Any] | tuple[Any, ...] | None = None,
        swings: list[Any] | tuple[Any, ...] | None = None,
        structure: Any | None = None,
        bias: Any | None = None,
        liquidity_sweeps: list[Any] | tuple[Any, ...] | None = None,
        structure_breaks: list[Any] | tuple[Any, ...] | None = None,
        fair_value_gaps: list[Any] | tuple[Any, ...] | None = None,
    ) -> None:
        """
        Aktualisiert nur die Werte, die übergeben wurden.
        Bereits gespeicherte Daten bleiben sonst erhalten.
        """

        if candles is not None:
            self.candles = tuple(candles)

        if swings is not None:
            self.swings = tuple(swings)

        if structure is not None:
            self.structure = structure

        if bias is not None:
            self.bias = bias

        if liquidity_sweeps is not None:
            self.liquidity_sweeps = tuple(liquidity_sweeps)

        if structure_breaks is not None:
            self.structure_breaks = tuple(structure_breaks)

        if fair_value_gaps is not None:
            self.fair_value_gaps = tuple(fair_value_gaps)

        self.updated_at = datetime.now()

    @property
    def latest_sweep(self) -> Any | None:
        if not self.liquidity_sweeps:
            return None

        return self.liquidity_sweeps[-1]

    @property
    def latest_bos(self) -> Any | None:
        if not self.structure_breaks:
            return None

        return self.structure_breaks[-1]

    @property
    def latest_fvg(self) -> Any | None:
        if not self.fair_value_gaps:
            return None

        return self.fair_value_gaps[-1]

    @property
    def latest_unfilled_fvg(self) -> Any | None:
        for fvg in reversed(self.fair_value_gaps):
            if not fvg.is_filled:
                return fvg

        return None

    @property
    def latest_swing(self) -> Any | None:
        if not self.swings:
            return None

        return self.swings[-1]


@dataclass
class MarketMemory:
    """
    Zentraler Marktspeicher von Atlas.

    Jeder Markt besitzt mehrere Timeframe-Speicher.
    Die Analyse-Module schreiben Fakten hinein.
    Strategien und Reporter lesen diese Fakten später aus.
    """

    symbol: str
    timeframes: dict[str, TimeframeMemory] = field(default_factory=dict)

    def get_timeframe(self, timeframe: str) -> TimeframeMemory:
        normalized = self._normalize_timeframe(timeframe)

        if normalized not in self.timeframes:
            self.timeframes[normalized] = TimeframeMemory(timeframe=normalized)

        return self.timeframes[normalized]

    def update_timeframe(
        self,
        timeframe: str,
        *,
        candles: list[Any] | tuple[Any, ...] | None = None,
        swings: list[Any] | tuple[Any, ...] | None = None,
        structure: Any | None = None,
        bias: Any | None = None,
        liquidity_sweeps: list[Any] | tuple[Any, ...] | None = None,
        structure_breaks: list[Any] | tuple[Any, ...] | None = None,
        fair_value_gaps: list[Any] | tuple[Any, ...] | None = None,
    ) -> TimeframeMemory:
        memory = self.get_timeframe(timeframe)

        memory.update(
            candles=candles,
            swings=swings,
            structure=structure,
            bias=bias,
            liquidity_sweeps=liquidity_sweeps,
            structure_breaks=structure_breaks,
            fair_value_gaps=fair_value_gaps,
        )

        return memory

    def has_timeframe(self, timeframe: str) -> bool:
        normalized = self._normalize_timeframe(timeframe)
        return normalized in self.timeframes

    @staticmethod
    def _normalize_timeframe(timeframe: str) -> str:
        value = timeframe.strip()

        aliases = {
            "4h": "4H",
            "1h": "1H",
            "15M": "15m",
            "5M": "5m",
            "1M": "1m",
        }

        return aliases.get(value, value)
