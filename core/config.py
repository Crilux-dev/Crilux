from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    strategy: str
    symbol: str
    demo_only: bool
    execute_orders: bool
    risk_per_trade_pct: float


def load_config(path: str = "config.json") -> AppConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return AppConfig(
        strategy=data["strategy"],
        symbol=data["symbol"],
        demo_only=bool(data.get("demo_only", True)),
        execute_orders=bool(data.get("execute_orders", False)),
        risk_per_trade_pct=float(data.get("risk_per_trade_pct", 0.25)),
    )
