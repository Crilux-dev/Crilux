from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class PositionSizingResult:
    is_valid: bool
    account_balance: float
    risk_percent: float
    risk_budget: float
    entry: float | None
    stop: float | None
    quantity: float | None
    nominal_position_value: float | None
    leverage: float | None
    margin: float | None
    maximum_loss_before_costs: float | None
    maximum_loss_with_costs: float | None
    reason: str


class PositionSizingEngine:
    """Berechnet eine Obergrenze für Paper- und Backtest-Positionen."""

    def __init__(
        self,
        *,
        account_balance: float,
        risk_percent: float,
        maximum_leverage: float,
        maximum_position_notional: float,
    ) -> None:
        if account_balance <= 0 or maximum_leverage <= 0:
            raise ValueError("Kontostand und maximaler Hebel müssen positiv sein.")
        if not 0 < risk_percent <= 100:
            raise ValueError("Risiko-Prozent muss zwischen 0 und 100 liegen.")
        if maximum_position_notional <= 0:
            raise ValueError("Maximaler Positionswert muss positiv sein.")
        self.account_balance = account_balance
        self.risk_percent = risk_percent
        self.maximum_leverage = maximum_leverage
        self.maximum_position_notional = maximum_position_notional

    def calculate(
        self,
        *,
        entry: float | None,
        stop: float | None,
        estimated_cost_rate: float = 0.0,
    ) -> PositionSizingResult:
        risk_budget = self.account_balance * self.risk_percent / 100
        if (
            entry is None
            or stop is None
            or not isfinite(entry)
            or not isfinite(stop)
            or entry <= 0
            or entry == stop
            or estimated_cost_rate < 0
        ):
            return self._invalid(
                risk_budget=risk_budget,
                entry=entry,
                stop=stop,
                reason="Entry, Stop oder Kostenrate ist mathematisch ungültig.",
            )
        risk_per_unit = abs(entry - stop) + entry * estimated_cost_rate
        if risk_per_unit <= 0:
            return self._invalid(
                risk_budget=risk_budget,
                entry=entry,
                stop=stop,
                reason="Risiko pro Einheit ist nicht positiv.",
            )
        raw_quantity = risk_budget / risk_per_unit
        capital_notional_limit = self.account_balance * self.maximum_leverage
        allowed_notional = min(
            capital_notional_limit,
            self.maximum_position_notional,
        )
        quantity = min(raw_quantity, allowed_notional / entry)
        notional = quantity * entry
        leverage = notional / self.account_balance
        margin = notional / max(leverage, 1.0)
        loss_before_costs = quantity * abs(entry - stop)
        loss_with_costs = quantity * risk_per_unit
        return PositionSizingResult(
            is_valid=True,
            account_balance=self.account_balance,
            risk_percent=self.risk_percent,
            risk_budget=risk_budget,
            entry=entry,
            stop=stop,
            quantity=quantity,
            nominal_position_value=notional,
            leverage=leverage,
            margin=margin,
            maximum_loss_before_costs=loss_before_costs,
            maximum_loss_with_costs=loss_with_costs,
            reason="Positionsgröße respektiert Risiko-, Hebel- und Notional-Limit.",
        )

    def _invalid(
        self,
        *,
        risk_budget: float,
        entry: float | None,
        stop: float | None,
        reason: str,
    ) -> PositionSizingResult:
        return PositionSizingResult(
            is_valid=False,
            account_balance=self.account_balance,
            risk_percent=self.risk_percent,
            risk_budget=risk_budget,
            entry=entry,
            stop=stop,
            quantity=None,
            nominal_position_value=None,
            leverage=None,
            margin=None,
            maximum_loss_before_costs=None,
            maximum_loss_with_costs=None,
            reason=reason,
        )
