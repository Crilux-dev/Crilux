from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class TradingCostConfig:
    fee_rate_per_side: float = 0.0005
    spread_rate: float = 0.0001
    slippage_rate_per_side: float = 0.0002
    funding_rate: float = 0.0

    def __post_init__(self) -> None:
        if any(
            value < 0
            for value in (
                self.fee_rate_per_side,
                self.spread_rate,
                self.slippage_rate_per_side,
                self.funding_rate,
            )
        ):
            raise ValueError("Handelskosten dürfen nicht negativ sein.")


@dataclass(frozen=True, slots=True)
class CostEstimate:
    entry: float
    stop: float
    target: float
    gross_risk_points: float
    gross_reward_points: float
    fee_points: float
    spread_points: float
    slippage_points: float
    funding_points: float
    estimated_total_cost_points: float
    gross_rr: float
    net_risk_points: float
    net_reward_points: float
    net_rr: float


class TradingCostEngine:
    """Schätzt Kosten deterministisch; es werden keine Börsenorders erzeugt."""

    def __init__(self, config: TradingCostConfig | None = None) -> None:
        self.config = config or TradingCostConfig()

    def estimate(
        self,
        *,
        entry: float,
        stop: float,
        target: float,
    ) -> CostEstimate | None:
        if not all(isfinite(item) for item in (entry, stop, target)):
            return None
        risk = abs(entry - stop)
        reward = abs(target - entry)
        if risk <= 0:
            return None
        notional_price = abs(entry)
        fees = notional_price * 2 * self.config.fee_rate_per_side
        spread = notional_price * self.config.spread_rate
        slippage = notional_price * 2 * self.config.slippage_rate_per_side
        funding = notional_price * self.config.funding_rate
        total = fees + spread + slippage + funding
        net_risk = risk + total
        net_reward = max(0.0, reward - total)
        return CostEstimate(
            entry=entry,
            stop=stop,
            target=target,
            gross_risk_points=risk,
            gross_reward_points=reward,
            fee_points=fees,
            spread_points=spread,
            slippage_points=slippage,
            funding_points=funding,
            estimated_total_cost_points=total,
            gross_rr=reward / risk,
            net_risk_points=net_risk,
            net_reward_points=net_reward,
            net_rr=net_reward / net_risk,
        )
