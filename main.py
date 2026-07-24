from datetime import datetime

from engine.analysis.bias import BiasEngine
from engine.market.loader import CandleLoader
from engine.market.swing_detector import SwingDetector


def main() -> None:
    loader = CandleLoader()
    market = loader.load("BTC-USDT-SWAP")

    # Für den Bias benutzen wir erstmal die 4H-Kerzen.
    candles_4h = market.get("4H")

    if not candles_4h:
        raise ValueError("Keine 4H-Kerzen gefunden.")

    detector = SwingDetector(left=2, right=2)
    swings_4h = detector.find_all(candles_4h)

    print("\n=== ATLAS SWING TEST ===")
    print(f"4H-Kerzen geladen: {len(candles_4h)}")
    print(f"Bestätigte Swings: {len(swings_4h)}")

    print("\nLetzte 10 Swing-Punkte:")

    for swing in swings_4h[-10:]:
        time = datetime.fromtimestamp(swing.timestamp / 1000)

        print(
            f"{time} | "
            f"{str(swing.swing_type):<10} | "
            f"{swing.price}"
        )

    # Bias analysieren
    bias_engine = BiasEngine()
    bias_result = bias_engine.analyze(swings_4h)
    swings_4h = sorted(swings_4h, key=lambda swing: swing.timestamp)

    print("\n=== ATLAS BIAS ===")
    print(f"Bias: {bias_result.bias.value}")
    print(f"Grund: {bias_result.reason}")
    print(f"Letzte Highs: {bias_result.last_highs}")
    print(f"Letzte Lows: {bias_result.last_lows}")


if __name__ == "__main__":
    main()