from datetime import datetime

from engine.analysis.bias import BiasEngine
from engine.analysis.bos import BOSDetector
from engine.analysis.liquidity import LiquiditySweepDetector
from engine.analysis.structure import StructureEngine
from engine.market.loader import CandleLoader
from engine.market.swing_detector import SwingDetector
from engine.memory.market_memory import MarketMemory


def main() -> None:
    symbol = "BTC-USDT-SWAP"

    loader = CandleLoader()
    market = loader.load(symbol)

    memory = MarketMemory(symbol=symbol)
    detector = SwingDetector(left=2, right=2)

    # ==========================
    # 4H Swings und Bias
    # ==========================

    candles_4h = market.get("4H")

    if not candles_4h:
        raise ValueError("Keine 4H-Kerzen gefunden.")

    swings_4h = detector.find_all(candles_4h)
    swings_4h = sorted(
        swings_4h,
        key=lambda swing: swing.timestamp,
    )

    print("\n=== ATLAS SWING TEST ===")
    print(f"4H-Kerzen geladen: {len(candles_4h)}")
    print(f"Bestätigte Swings: {len(swings_4h)}")

    print("\nLetzte 10 Swing-Punkte:")

    for swing in swings_4h[-10:]:
        time = datetime.fromtimestamp(swing.timestamp / 1000)

        print(f"{time} | " f"{str(swing.swing_type):<10} | " f"{swing.price}")

    bias_engine = BiasEngine()
    bias_result = bias_engine.analyze(swings_4h)

    memory.update_timeframe(
        "4H",
        candles=candles_4h,
        swings=swings_4h,
        bias=bias_result,
    )

    print("\n=== ATLAS BIAS ===")
    print(f"Bias: {bias_result.bias.value}")
    print(f"Grund: {bias_result.reason}")
    print(f"Letzte Highs: {bias_result.last_highs}")
    print(f"Letzte Lows: {bias_result.last_lows}")

    # ==========================
    # 15m Daten und Swings
    # ==========================

    candles_15m = market.get("15m")

    if not candles_15m:
        raise ValueError("Keine 15m-Kerzen gefunden.")

    swings_15m = detector.find_all(candles_15m)
    swings_15m = sorted(
        swings_15m,
        key=lambda swing: swing.timestamp,
    )

    # ==========================
    # 15m Market Structure
    # ==========================

    structure_engine = StructureEngine()
    structure = structure_engine.analyze(swings_15m)

    print("\n=== ATLAS STRUCTURE V2 ===")
    print(f"Trend: {structure.trend.value}")

    if structure.external_high is not None:
        print(
            "External High:",
            structure.external_high.label.value,
            structure.external_high.price,
        )
    else:
        print("External High: nicht gefunden")

    if structure.external_low is not None:
        print(
            "External Low:",
            structure.external_low.label.value,
            structure.external_low.price,
        )
    else:
        print("External Low: nicht gefunden")

    if structure.internal_high is not None:
        print(
            "Internal High:",
            structure.internal_high.label.value,
            structure.internal_high.price,
        )
    else:
        print("Internal High: nicht gefunden")

    if structure.internal_low is not None:
        print(
            "Internal Low:",
            structure.internal_low.label.value,
            structure.internal_low.price,
        )
    else:
        print("Internal Low: nicht gefunden")

    print("\n=== ATLAS MARKET STRUCTURE ===")
    print(f"Strukturpunkte: {len(structure.points)}")

    print("\nLetzte 15 Strukturpunkte:")

    for point in structure.points[-15:]:
        time = datetime.fromtimestamp(point.timestamp / 1000)

        print(
            f"{time} | "
            f"{point.label.value:<12} | "
            f"{point.swing_type:<4} | "
            f"{point.previous_price} -> {point.price}"
        )

    if structure.last_high is not None:
        print(
            "\nLetztes High:",
            structure.last_high.label.value,
            structure.last_high.price,
        )

    if structure.last_low is not None:
        print(
            "Letztes Low:",
            structure.last_low.label.value,
            structure.last_low.price,
        )

    # ==========================
    # 15m Liquidity Sweeps
    # ==========================

    sweep_detector = LiquiditySweepDetector()

    sweeps = sweep_detector.find_all(
        candles=candles_15m,
        swings=swings_15m,
    )

    print("\n=== ATLAS LIQUIDITY SWEEPS ===")
    print(f"15m-Kerzen geladen: {len(candles_15m)}")
    print(f"15m-Swings: {len(swings_15m)}")
    print(f"Gefundene Sweeps: {len(sweeps)}")

    print("\nLetzte 10 Sweeps:")

    if not sweeps:
        print("Keine Liquidity Sweeps erkannt.")

    for sweep in sweeps[-10:]:
        time = datetime.fromtimestamp(sweep.timestamp / 1000)

        print(
            f"{time} | "
            f"{sweep.sweep_type.value:<10} | "
            f"Level: {sweep.swing_price} | "
            f"High: {sweep.candle_high} | "
            f"Low: {sweep.candle_low} | "
            f"Close: {sweep.candle_close}"
        )

    # ==========================
    # 15m Break of Structure
    # ==========================

    bos_detector = BOSDetector()

    structure_breaks = bos_detector.find_all(
        candles=candles_15m,
        swings=swings_15m,
    )

    print("\n=== ATLAS BOS ===")
    print(f"Gefundene BOS: {len(structure_breaks)}")

    print("\nLetzte 10 BOS:")

    if not structure_breaks:
        print("Kein bestätigter Break of Structure erkannt.")

    for bos in structure_breaks[-10:]:
        time = datetime.fromtimestamp(bos.timestamp / 1000)

        print(
            f"{time} | "
            f"{bos.bos_type.value:<7} | "
            f"Level: {bos.broken_level} | "
            f"Close: {bos.candle_close}"
        )

    # ==========================
    # 15m Analysen speichern
    # ==========================

    memory.update_timeframe(
        "15m",
        candles=candles_15m,
        swings=swings_15m,
        structure=structure,
        liquidity_sweeps=sweeps,
        structure_breaks=structure_breaks,
    )

    # ==========================
    # Market Memory testen
    # ==========================

    memory_4h = memory.get_timeframe("4H")
    memory_15m = memory.get_timeframe("15m")

    print("\n=== ATLAS MARKET MEMORY ===")
    print(f"Symbol: {memory.symbol}")

    if memory_4h.bias is not None:
        print(f"4H Bias: {memory_4h.bias.bias.value}")

    if memory_15m.structure is not None:
        print(f"15m Trend: {memory_15m.structure.trend.value}")

    print(f"15m Kerzen gespeichert: {len(memory_15m.candles)}")
    print(f"15m Swings gespeichert: {len(memory_15m.swings)}")
    print(
        "15m Sweeps gespeichert:",
        len(memory_15m.liquidity_sweeps),
    )
    print(
        "15m BOS gespeichert:",
        len(memory_15m.structure_breaks),
    )

    if memory_15m.latest_sweep is not None:
        print(
            "Letzter Sweep:",
            memory_15m.latest_sweep.sweep_type.value,
            memory_15m.latest_sweep.swing_price,
        )
    else:
        print("Letzter Sweep: nicht gefunden")

    if memory_15m.latest_bos is not None:
        print(
            "Letzter BOS:",
            memory_15m.latest_bos.bos_type.value,
            memory_15m.latest_bos.broken_level,
        )
    else:
        print("Letzter BOS: nicht gefunden")


if __name__ == "__main__":
    main()
