from datetime import datetime

from engine.market.loader import CandleLoader
from engine.market.swing_detector import SwingDetector


loader = CandleLoader()
market = loader.load("BTC-USDT-SWAP")

candles = market.get("15m")

detector = SwingDetector(left=2, right=2)
swings = detector.find_all(candles)

print("\n=== ATLAS SWING TEST ===")
print(f"15m-Kerzen geladen: {len(candles)}")
print(f"Bestätigte Swings: {len(swings)}")

print("\nLetzte 10 Swing-Punkte:")

for swing in swings[-10:]:
    time = datetime.fromtimestamp(swing.timestamp / 1000)

    print(
        f"{time} | "
        f"{swing.swing_type:<4} | "
        f"{swing.price}"
    )