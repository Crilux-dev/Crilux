from __future__ import annotations

from core.config import AppConfig
from core.okx_cli import OkxCliClient
from core.registry import get_strategy


class TradingEngine:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = OkxCliClient()
        self.strategy = get_strategy(config.strategy)

    def run_once(self) -> None:
        print("=== KSK MULTI-STRATEGY AGENT ===")
        print(f"Strategie: {self.strategy.name}")
        print(f"Symbol: {self.config.symbol}")
        print(f"Demo only: {self.config.demo_only}")
        print(f"Orders aktiv: {self.config.execute_orders}")
        print()

        if not self.config.demo_only:
            raise RuntimeError("Sicherheitsstopp: demo_only muss True bleiben.")

        balance = self.client.account_balance()
        ticker = self.client.ticker(self.config.symbol)

        market_context = {
            "balance_raw": balance,
            "ticker_raw": ticker,
            "symbol": self.config.symbol,
        }

        signal = self.strategy.analyze(market_context)

        print("Kontostand:")
        print(balance)
        print()
        print("Ticker:")
        print(ticker)
        print()
        print("Analyse:")
        print(signal)

        if self.config.execute_orders:
            raise RuntimeError(
                "Orderausführung ist in Version 0.1 absichtlich gesperrt."
            )
