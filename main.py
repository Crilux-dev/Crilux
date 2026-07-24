from engine.market.market_data import MarketData

market = MarketData()

print("Vorhandene Timeframes:")
print(market.available_timeframes())