from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import StringIO
from math import sqrt
from typing import Any, Iterable, Mapping

from engine.trade_recap import TradeRecap


@dataclass(frozen=True, slots=True)
class StatisticsResult:
    closed_trades: int
    wins: int
    losses: int
    break_evens: int
    win_rate_percent: float
    win_rate_excluding_break_even_percent: float
    win_rate_including_break_even_percent: float
    full_wins: int
    partial_win_break_evens: int
    total_r: float
    total_gross_r: float
    total_net_r: float
    average_r: float
    median_r: float
    expectancy_r: float
    profit_factor: float
    max_drawdown_r: float
    max_drawdown_usdt: float
    average_win_r: float
    average_loss_r: float
    standard_deviation_r: float
    maximum_win_streak: int
    maximum_loss_streak: int
    total_fees_usdt: float
    total_slippage_usdt: float
    average_holding_duration_seconds: float
    tp1_hit_rate_percent: float
    tp2_hit_rate_percent: float
    break_even_after_tp1_percent: float
    by_symbol: dict[str, dict[str, float]]
    by_direction: dict[str, dict[str, float]]
    by_session: dict[str, dict[str, float]]
    by_liquidity_type: dict[str, dict[str, float]]
    by_poi_type: dict[str, dict[str, float]]
    by_result_class: dict[str, dict[str, float]]
    by_execution_mode: dict[str, dict[str, float]]
    by_weekday: dict[str, dict[str, float]]
    by_month: dict[str, dict[str, float]]
    by_setup_quality: dict[str, dict[str, float]]
    by_trade_readiness: dict[str, dict[str, float]]


class StatisticsEngine:
    """Aggregates immutable closed recaps; scores are never probabilities."""

    EPSILON_R = 1e-6

    def calculate(
        self,
        recaps: Iterable[TradeRecap | Mapping[str, Any]],
    ) -> StatisticsResult:
        rows = tuple(self._row(item) for item in recaps)
        rows = tuple(
            row
            for row in rows
            if row.get("closed_at") is not None
            and row.get("result_class") != "NON_TRADE"
        )
        values = tuple(float(row.get("realized_r", 0.0)) for row in rows)
        gross_values = tuple(
            float(row.get("gross_r", row.get("realized_r", 0.0))) for row in rows
        )
        pnl_values = tuple(float(row.get("realized_pnl_usdt", 0.0)) for row in rows)
        positives = tuple(value for value in values if value > self.EPSILON_R)
        negatives = tuple(value for value in values if value < -self.EPSILON_R)
        zeros = len(values) - len(positives) - len(negatives)
        total = sum(values)
        sorted_values = sorted(values)
        median = 0.0
        if sorted_values:
            middle = len(sorted_values) // 2
            median = (
                sorted_values[middle]
                if len(sorted_values) % 2
                else (sorted_values[middle - 1] + sorted_values[middle]) / 2
            )
        average = total / len(values) if values else 0.0
        variance = (
            sum((value - average) ** 2 for value in values) / len(values)
            if values
            else 0.0
        )
        equity = peak = drawdown = 0.0
        equity_usdt = peak_usdt = drawdown_usdt = 0.0
        win_streak = loss_streak = maximum_wins = maximum_losses = 0
        for value, pnl in zip(values, pnl_values):
            equity += value
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
            equity_usdt += pnl
            peak_usdt = max(peak_usdt, equity_usdt)
            drawdown_usdt = max(drawdown_usdt, peak_usdt - equity_usdt)
            if value > self.EPSILON_R:
                win_streak += 1
                loss_streak = 0
            elif value < -self.EPSILON_R:
                loss_streak += 1
                win_streak = 0
            else:
                win_streak = loss_streak = 0
            maximum_wins = max(maximum_wins, win_streak)
            maximum_losses = max(maximum_losses, loss_streak)
        decisive_count = len(positives) + len(negatives)
        tp1_hits = sum(bool(row.get("tp1_hit")) for row in rows)
        tp2_hits = sum(bool(row.get("tp2_hit")) for row in rows)
        break_even_after_tp1 = sum(
            bool(row.get("break_even_after_tp1")) for row in rows
        )
        durations = tuple(
            float(row.get("holding_duration_ms", 0.0)) / 1000 for row in rows
        )
        result_classes = tuple(str(row.get("result_class") or "") for row in rows)
        enriched_rows = tuple(self._with_calendar_fields(row) for row in rows)
        result = StatisticsResult(
            closed_trades=len(rows),
            wins=len(positives),
            losses=len(negatives),
            break_evens=zeros,
            win_rate_percent=(len(positives) / len(values) * 100 if values else 0.0),
            win_rate_excluding_break_even_percent=(
                len(positives) / decisive_count * 100 if decisive_count else 0.0
            ),
            win_rate_including_break_even_percent=(
                len(positives) / len(values) * 100 if values else 0.0
            ),
            full_wins=result_classes.count("FULL_WIN"),
            partial_win_break_evens=result_classes.count("PARTIAL_WIN_BE"),
            total_r=total,
            total_gross_r=sum(gross_values),
            total_net_r=total,
            average_r=average,
            median_r=median,
            expectancy_r=average,
            profit_factor=(
                sum(positives) / abs(sum(negatives))
                if negatives
                else float("inf") if positives else 0.0
            ),
            max_drawdown_r=drawdown,
            max_drawdown_usdt=drawdown_usdt,
            average_win_r=sum(positives) / len(positives) if positives else 0.0,
            average_loss_r=sum(negatives) / len(negatives) if negatives else 0.0,
            standard_deviation_r=sqrt(variance),
            maximum_win_streak=maximum_wins,
            maximum_loss_streak=maximum_losses,
            total_fees_usdt=sum(float(row.get("fees_usdt", 0.0)) for row in rows),
            total_slippage_usdt=sum(
                float(row.get("slippage_usdt", 0.0)) for row in rows
            ),
            average_holding_duration_seconds=(
                sum(durations) / len(durations) if durations else 0.0
            ),
            tp1_hit_rate_percent=(tp1_hits / len(rows) * 100 if rows else 0.0),
            tp2_hit_rate_percent=(tp2_hits / len(rows) * 100 if rows else 0.0),
            break_even_after_tp1_percent=(
                break_even_after_tp1 / tp1_hits * 100 if tp1_hits else 0.0
            ),
            by_symbol=self._breakdown(rows, "symbol"),
            by_direction=self._breakdown(rows, "direction"),
            by_session=self._breakdown(rows, "entry_session"),
            by_liquidity_type=self._breakdown(rows, "liquidity_type"),
            by_poi_type=self._breakdown(rows, "poi_type"),
            by_result_class=self._breakdown(rows, "result_class"),
            by_execution_mode=self._breakdown(rows, "execution_mode"),
            by_weekday=self._breakdown(enriched_rows, "weekday"),
            by_month=self._breakdown(enriched_rows, "month"),
            by_setup_quality=self._breakdown(rows, "setup_quality"),
            by_trade_readiness=self._breakdown(rows, "trade_readiness"),
        )
        return result

    @staticmethod
    def to_json(result: StatisticsResult) -> str:
        return json.dumps(asdict(result), ensure_ascii=False, indent=2, sort_keys=True)

    @staticmethod
    def to_csv(result: StatisticsResult) -> str:
        buffer = StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(("metric", "value"))
        for key, value in asdict(result).items():
            if not isinstance(value, dict):
                writer.writerow((key, value))
        return buffer.getvalue()

    @staticmethod
    def _row(item: TradeRecap | Mapping[str, Any]) -> dict[str, Any]:
        return asdict(item) if isinstance(item, TradeRecap) else dict(item)

    def _breakdown(
        self,
        rows: tuple[dict[str, Any], ...],
        field: str,
    ) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            key = str(row.get(field) or "UNKNOWN")
            grouped.setdefault(key, []).append(float(row.get("realized_r", 0.0)))
        return {
            key: {
                "trades": float(len(values)),
                "total_r": sum(values),
                "average_r": sum(values) / len(values),
                "win_rate_percent": (
                    sum(value > self.EPSILON_R for value in values) / len(values) * 100
                ),
            }
            for key, values in sorted(grouped.items())
        }

    @staticmethod
    def _with_calendar_fields(row: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(row)
        closed_at = row.get("closed_at")
        if isinstance(closed_at, (int, float)):
            closed = datetime.fromtimestamp(float(closed_at) / 1000, timezone.utc)
            enriched["weekday"] = closed.strftime("%A")
            enriched["month"] = closed.strftime("%Y-%m")
        return enriched
