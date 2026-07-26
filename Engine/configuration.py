from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from engine.timezones import resolve_timezone


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    active: str = "TJR_VIDEO_EXACT_V1"
    direction_timeframe: str = "4H"
    context_timeframe: str = "1H"
    setup_timeframe: str = "15m"
    confirmation_timeframe: str = "5m"
    entry_timeframe: str = "1m"
    minimum_rr: float = 2.0
    require_closed_candles: bool = True

    def __post_init__(self) -> None:
        if self.active not in {
            "TJR_VIDEO_EXACT_V1",
            "TJR_EXACT",
            "LEGACY_ATLAS",
        }:
            raise ValueError(
                "strategy.active muss TJR_VIDEO_EXACT_V1, TJR_EXACT oder "
                "LEGACY_ATLAS sein."
            )
        if self.minimum_rr <= 0:
            raise ValueError("strategy.minimum_rr muss positiv sein.")


@dataclass(frozen=True, slots=True)
class TjrDisplacementConfig:
    body_to_range_min: float = 0.60
    body_to_atr_min: float = 0.80
    close_beyond_structure_atr_min: float = 0.05
    atr_period: int = 14

    def __post_init__(self) -> None:
        ratios = (
            self.body_to_range_min,
            self.body_to_atr_min,
            self.close_beyond_structure_atr_min,
        )
        if any(value < 0 for value in ratios) or self.atr_period < 2:
            raise ValueError("TJR-Displacement-Konfiguration ist ungültig.")


@dataclass(frozen=True, slots=True)
class TjrExactConfig:
    primary_timeframe: str = "5m"
    timezone: str = "America/New_York"
    pivot_length: int = 3
    displacement: TjrDisplacementConfig = field(default_factory=TjrDisplacementConfig)
    reaction_body_to_range_min: float = 0.50
    minimum_weighted_net_rr: float = 1.50
    max_sweep_to_mss_bars: int = 12
    max_mss_to_retrace_bars: int = 24
    max_reaction_wait_bars: int = 12
    max_execution_delay_bars: int = 1
    orderblock_lookback: int = 3
    tp1_fraction: float = 0.50
    move_stop_to_break_even: bool = True
    enable_swing_trailing: bool = False
    equal_level_tolerance_atr: float = 0.10
    structure_mode: str = "AGGRESSIVE_VIDEO"
    analytical_structure_mode: str = "CONSERVATIVE_SWING"
    stop_buffer_ticks: int = 2
    fallback_tick_size: float = 0.1

    def __post_init__(self) -> None:
        if self.primary_timeframe != "5m":
            raise ValueError("TJR_EXACT verwendet verbindlich den 5m-Timeframe.")
        resolve_timezone(self.timezone)
        if self.pivot_length < 1 or self.orderblock_lookback < 1:
            raise ValueError("TJR Pivot- und Orderblock-Längen müssen positiv sein.")
        if not 0 < self.reaction_body_to_range_min <= 1:
            raise ValueError("TJR-Reaktionskörper-Verhältnis muss 0 bis 1 sein.")
        if self.minimum_weighted_net_rr <= 0:
            raise ValueError("TJR Mindest-RR muss positiv sein.")
        freshness = (
            self.max_sweep_to_mss_bars,
            self.max_mss_to_retrace_bars,
            self.max_reaction_wait_bars,
            self.max_execution_delay_bars,
        )
        if any(value < 1 for value in freshness):
            raise ValueError("TJR-Freshness-Grenzen müssen positiv sein.")
        if not 0 < self.tp1_fraction < 1:
            raise ValueError("TJR TP1-Anteil muss zwischen 0 und 1 liegen.")
        if self.equal_level_tolerance_atr < 0:
            raise ValueError("TJR Equal-Level-Toleranz darf nicht negativ sein.")
        if self.structure_mode != "AGGRESSIVE_VIDEO":
            raise ValueError("Die kanonische Video-Struktur ist AGGRESSIVE_VIDEO.")
        if self.analytical_structure_mode != "CONSERVATIVE_SWING":
            raise ValueError("Die analytische Struktur ist CONSERVATIVE_SWING.")
        if self.stop_buffer_ticks < 0 or self.fallback_tick_size <= 0:
            raise ValueError("Tick-Puffer und Fallback-Tickgröße sind ungültig.")


@dataclass(frozen=True, slots=True)
class SessionsConfig:
    timezone: str = "America/New_York"
    asia: str = "18:00-03:00"
    london: str = "03:00-08:00"
    new_york: str = "08:00-16:00"
    trade_london: bool = True
    trade_new_york: bool = True
    trade_asia: bool = False

    def __post_init__(self) -> None:
        resolve_timezone(self.timezone)
        for value in (self.asia, self.london, self.new_york):
            parts = value.split("-")
            if len(parts) != 2 or any(not self._valid_time(item) for item in parts):
                raise ValueError(f"Ungültiges Session-Zeitfenster: {value}")
        if self.trade_asia:
            raise ValueError("TJR_EXACT darf die Asia-Session nicht aktiv handeln.")

    @staticmethod
    def _valid_time(value: str) -> bool:
        try:
            hour, minute = (int(item) for item in value.split(":"))
        except (ValueError, TypeError):
            return False
        return 0 <= hour <= 23 and 0 <= minute <= 59


class ExecutionMode(str, Enum):
    PAPER = "PAPER"
    LOCAL_PAPER = "PAPER"
    SHADOW = "SHADOW"
    LIVE_LOCKED = "LIVE_LOCKED"
    OKX_DEMO = "OKX_DEMO"


@dataclass(frozen=True, slots=True)
class OkxDemoConfig:
    enabled: bool = False
    base_url: str = "https://eea.okx.com"
    request_timeout_seconds: int = 15

    def __post_init__(self) -> None:
        if self.request_timeout_seconds < 1:
            raise ValueError("OKX-Demo-Timeout muss positiv sein.")


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    mode: ExecutionMode = ExecutionMode.PAPER
    live_enabled: bool = False
    okx_demo: OkxDemoConfig = field(default_factory=OkxDemoConfig)

    def __post_init__(self) -> None:
        if self.live_enabled:
            raise ValueError("Produktives Live-Trading ist technisch deaktiviert.")
        if self.mode == ExecutionMode.OKX_DEMO and not self.okx_demo.enabled:
            raise ValueError("OKX_DEMO benötigt execution.okx_demo.enabled=true.")

    @property
    def effective_mode(self) -> ExecutionMode:
        """A persisted setting can never authorize live execution after restart."""

        return self.mode


@dataclass(frozen=True, slots=True)
class LiveRiskConfig:
    risk_percent_per_trade: float = 0.1
    absolute_risk_cap_usdt: float = 5.0
    maximum_concurrent_positions: int = 1
    maximum_trades_per_market_per_day: int = 1
    maximum_total_trades_per_day: int = 2
    consecutive_loss_stop: int = 2
    daily_loss_percent: float = 1.0
    daily_loss_cap_usdt: float = 20.0
    minimum_net_rr: float = 1.5

    def __post_init__(self) -> None:
        positive = (
            self.risk_percent_per_trade,
            self.absolute_risk_cap_usdt,
            self.daily_loss_percent,
            self.daily_loss_cap_usdt,
            self.minimum_net_rr,
        )
        counts = (
            self.maximum_concurrent_positions,
            self.maximum_trades_per_market_per_day,
            self.maximum_total_trades_per_day,
            self.consecutive_loss_stop,
        )
        if any(value <= 0 for value in positive) or any(value < 1 for value in counts):
            raise ValueError("Live-Risikogrenzen müssen positiv sein.")
        if self.risk_percent_per_trade > 0.1:
            raise ValueError("Live-Risiko darf 0,1 % pro Trade nicht überschreiten.")

    def trade_risk_budget(self, account_balance: float) -> float:
        if account_balance <= 0:
            return 0.0
        return min(
            account_balance * self.risk_percent_per_trade / 100,
            self.absolute_risk_cap_usdt,
        )

    def daily_loss_limit(self, account_balance: float) -> float:
        if account_balance <= 0:
            return 0.0
        return min(
            account_balance * self.daily_loss_percent / 100,
            self.daily_loss_cap_usdt,
        )

    @property
    def absolute_risk_cap_eur(self) -> float:
        """Deprecated persisted-name compatibility; the value is USDT."""

        return self.absolute_risk_cap_usdt

    @property
    def daily_loss_cap_eur(self) -> float:
        """Deprecated persisted-name compatibility; the value is USDT."""

        return self.daily_loss_cap_usdt


@dataclass(frozen=True, slots=True)
class LiveConfig:
    state_directory: str = "data/live_safety"
    base_url: str = "https://eea.okx.com"
    request_timeout_seconds: int = 10
    maximum_clock_drift_ms: int = 2_000
    required_margin_mode: str = "cross"
    maximum_leverage: float = 1.0
    maximum_spread_percent: float = 0.10
    maximum_slippage_percent: float = 0.10
    minimum_stop_atr_ratio: float = 0.70
    signal_max_age_seconds: int = 60
    reconciliation_interval_seconds: int = 15
    heartbeat_interval_seconds: int = 5
    circuit_breaker_failures: int = 3
    circuit_breaker_reset_seconds: int = 60
    protection_timeout_seconds: int = 10
    risk: LiveRiskConfig = field(default_factory=LiveRiskConfig)

    def __post_init__(self) -> None:
        positive = (
            self.request_timeout_seconds,
            self.maximum_clock_drift_ms,
            self.maximum_leverage,
            self.minimum_stop_atr_ratio,
            self.signal_max_age_seconds,
            self.reconciliation_interval_seconds,
            self.heartbeat_interval_seconds,
            self.circuit_breaker_failures,
            self.circuit_breaker_reset_seconds,
            self.protection_timeout_seconds,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Live-Sicherheitsparameter müssen positiv sein.")
        if self.maximum_spread_percent < 0 or self.maximum_slippage_percent < 0:
            raise ValueError("Live-Ausführungsgrenzen dürfen nicht negativ sein.")


@dataclass(frozen=True, slots=True)
class FreshnessConfig:
    max_bars_sweep_to_bos: int = 12
    max_bars_bos_to_fvg: int = 8
    max_bars_fvg_to_entry: int = 90
    max_entry_age_bars: int = 3
    max_setup_age_minutes: int = 480
    max_market_data_age_seconds: int = 900

    def __post_init__(self) -> None:
        if any(
            value < 1
            for value in (
                self.max_bars_sweep_to_bos,
                self.max_bars_bos_to_fvg,
                self.max_bars_fvg_to_entry,
                self.max_entry_age_bars,
                self.max_setup_age_minutes,
                self.max_market_data_age_seconds,
            )
        ):
            raise ValueError("Freshness-Grenzen müssen positiv sein.")


@dataclass(frozen=True, slots=True)
class RiskConfig:
    account_balance: float = 1_000.0
    risk_percent: float = 0.5
    minimum_stop_atr_ratio: float = 0.7
    maximum_stop_atr_ratio: float = 3.0
    maximum_leverage: float = 5.0
    maximum_position_notional: float = 5_000.0

    def __post_init__(self) -> None:
        if self.account_balance <= 0:
            raise ValueError("risk.account_balance muss positiv sein.")
        if not 0 < self.risk_percent <= 100:
            raise ValueError("risk.risk_percent muss zwischen 0 und 100 liegen.")
        if self.minimum_stop_atr_ratio <= 0:
            raise ValueError("risk.minimum_stop_atr_ratio muss positiv sein.")
        if self.maximum_stop_atr_ratio < self.minimum_stop_atr_ratio:
            raise ValueError("Der maximale ATR-Faktor darf nicht kleiner sein.")
        if self.maximum_leverage <= 0 or self.maximum_position_notional <= 0:
            raise ValueError("Leverage und Positionslimit müssen positiv sein.")


@dataclass(frozen=True, slots=True)
class CostConfig:
    maker_fee_percent: float = 0.02
    taker_fee_percent: float = 0.05
    spread_percent: float = 0.01
    slippage_percent: float = 0.02
    funding_percent: float = 0.0

    def __post_init__(self) -> None:
        if any(
            value < 0
            for value in (
                self.maker_fee_percent,
                self.taker_fee_percent,
                self.spread_percent,
                self.slippage_percent,
                self.funding_percent,
            )
        ):
            raise ValueError("Handelskosten dürfen nicht negativ sein.")

    @property
    def taker_fee_rate(self) -> float:
        return self.taker_fee_percent / 100

    @property
    def spread_rate(self) -> float:
        return self.spread_percent / 100

    @property
    def slippage_rate(self) -> float:
        return self.slippage_percent / 100


@dataclass(frozen=True, slots=True)
class DataConfig:
    candle_limit: int = 100
    timeout_seconds: int = 15
    retries: int = 3
    retry_backoff_seconds: float = 0.5
    cache_enabled: bool = True
    cache_max_age_seconds: int = 900

    def __post_init__(self) -> None:
        if not 20 <= self.candle_limit <= 299:
            raise ValueError("data.candle_limit muss zwischen 20 und 299 liegen.")
        if self.timeout_seconds < 1 or self.retries < 1:
            raise ValueError("Timeout und Retry-Anzahl müssen positiv sein.")
        if self.retry_backoff_seconds < 0 or self.cache_max_age_seconds < 0:
            raise ValueError("Backoff und Cache-Alter dürfen nicht negativ sein.")


@dataclass(frozen=True, slots=True)
class PersistenceConfig:
    enabled: bool = True
    database_path: str = "data/atlas.db"


@dataclass(frozen=True, slots=True)
class MarketsConfig:
    enabled: tuple[str, ...] = (
        "BTC-USDT-SWAP",
        "ETH-USDT-SWAP",
        "SOL-USDT-SWAP",
    )


@dataclass(frozen=True, slots=True)
class WatchlistsConfig:
    groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "majors": (
                "BTC-USDT-SWAP",
                "ETH-USDT-SWAP",
                "SOL-USDT-SWAP",
            )
        }
    )


@dataclass(frozen=True, slots=True)
class ScannerConfig:
    polling_seconds: float = 10.0
    max_parallel_markets: int = 4
    initial_candle_limit: int = 299
    incremental_candle_limit: int = 5
    scan_on_start: bool = True
    process_only_new_closed_candles: bool = True
    maximum_queue_size: int = 100
    signal_batch_window_seconds: float = 0.25
    maximum_backfill_bars: int = 1_440
    failure_pause_threshold: int = 3
    failure_cooldown_seconds: float = 60.0

    def __post_init__(self) -> None:
        if (
            self.polling_seconds <= 0
            or self.failure_cooldown_seconds < 0
            or self.signal_batch_window_seconds < 0
        ):
            raise ValueError("Scanner-Intervalle müssen positiv sein.")
        if self.max_parallel_markets < 1 or self.maximum_queue_size < 1:
            raise ValueError(
                "Scanner-Parallelität und Queue-Größe müssen positiv sein."
            )
        if not 20 <= self.initial_candle_limit <= 299:
            raise ValueError("scanner.initial_candle_limit muss 20 bis 299 sein.")
        if not 1 <= self.incremental_candle_limit <= 299:
            raise ValueError("scanner.incremental_candle_limit muss 1 bis 299 sein.")
        if self.failure_pause_threshold < 1:
            raise ValueError("Scanner-Fehlerschwelle muss positiv sein.")
        if not 1 <= self.maximum_backfill_bars <= 1_440:
            raise ValueError("scanner.maximum_backfill_bars muss 1 bis 1440 sein.")
        if not self.process_only_new_closed_candles:
            raise ValueError(
                "Atlas Scanner darf ausschließlich neue abgeschlossene Kerzen "
                "verarbeiten."
            )


@dataclass(frozen=True, slots=True)
class PaperConfig:
    entry_mode: str = "MARKET_SIMULATION"
    use_slippage: bool = True
    conservative_fill: bool = True
    pending_entry_expiry_minutes: int = 30

    def __post_init__(self) -> None:
        allowed = {
            "MARKET_SIMULATION",
            "LIMIT_AT_PREFERRED_ENTRY",
            "LIMIT_AT_FVG_MIDDLE",
            "LIMIT_AT_ZONE_EDGE",
        }
        if self.entry_mode not in allowed:
            raise ValueError(f"Unbekannter Paper-Entry-Modus: {self.entry_mode}")
        if self.pending_entry_expiry_minutes < 1:
            raise ValueError("Paper-Entry-Ablauf muss positiv sein.")


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    max_open_positions: int = 1
    max_positions_per_symbol: int = 1
    max_total_risk_percent: float = 1.5
    max_risk_per_trade_percent: float = 0.5
    max_same_direction_positions: int = 2
    max_correlated_positions: int = 2
    max_correlated_risk_percent: float = 1.0
    daily_loss_limit_percent: float = 1.0
    daily_loss_limit_amount: float = 20.0
    max_new_trades_per_day: int = 2
    max_trades_per_market_per_day: int = 1
    pause_after_consecutive_losses: int = 2

    def __post_init__(self) -> None:
        integer_values = (
            self.max_open_positions,
            self.max_positions_per_symbol,
            self.max_same_direction_positions,
            self.max_correlated_positions,
            self.max_new_trades_per_day,
            self.max_trades_per_market_per_day,
            self.pause_after_consecutive_losses,
        )
        if any(value < 1 for value in integer_values):
            raise ValueError("Portfolio-Anzahlgrenzen müssen positiv sein.")
        risk_values = (
            self.max_total_risk_percent,
            self.max_risk_per_trade_percent,
            self.max_correlated_risk_percent,
            self.daily_loss_limit_percent,
            self.daily_loss_limit_amount,
        )
        if any(value <= 0 for value in risk_values):
            raise ValueError("Portfolio-Risikogrenzen müssen positiv sein.")
        if self.max_risk_per_trade_percent > self.max_total_risk_percent:
            raise ValueError("Einzelrisiko darf Gesamtrisiko nicht überschreiten.")


@dataclass(frozen=True, slots=True)
class CorrelationGroupsConfig:
    groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "crypto_major": (
                "BTC-USDT-SWAP",
                "ETH-USDT-SWAP",
                "SOL-USDT-SWAP",
            )
        }
    )


@dataclass(frozen=True, slots=True)
class ManagementConfig:
    partial_take_profits_enabled: bool = True
    tp1_r: float = 1.0
    tp1_close_percent: float = 25.0
    tp2_r: float = 2.0
    tp2_close_percent: float = 25.0
    tp3_close_percent: float = 50.0
    break_even_enabled: bool = True
    break_even_after_r: float = 1.0
    trailing_enabled: bool = False
    time_stop_enabled: bool = True
    max_trade_duration_minutes: int = 240

    def __post_init__(self) -> None:
        if self.tp1_r <= 0 or self.tp2_r <= self.tp1_r:
            raise ValueError("Teilziel-R-Multiples müssen aufsteigend positiv sein.")
        percentages = (
            self.tp1_close_percent,
            self.tp2_close_percent,
            self.tp3_close_percent,
        )
        if any(not 0 <= value <= 100 for value in percentages):
            raise ValueError("Teilziel-Prozente müssen zwischen 0 und 100 liegen.")
        if abs(sum(percentages) - 100.0) > 1e-9:
            raise ValueError("Teilziel-Prozente müssen zusammen 100 ergeben.")
        if self.break_even_after_r <= 0 or self.max_trade_duration_minutes < 1:
            raise ValueError("Management-Zeit und Break-even-R müssen positiv sein.")


@dataclass(frozen=True, slots=True)
class NotificationConfig:
    console_enabled: bool = True
    file_enabled: bool = True
    file_path: str = "logs/atlas_notifications.log"


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    live_trading_enabled: bool = False
    paper_trading_enabled: bool = True

    def __post_init__(self) -> None:
        if self.live_trading_enabled:
            raise ValueError(
                "Live-Trading ist in dieser Atlas-Version fest deaktiviert."
            )


@dataclass(frozen=True, slots=True)
class AtlasConfig:
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    tjr_exact: TjrExactConfig = field(default_factory=TjrExactConfig)
    sessions: SessionsConfig = field(default_factory=SessionsConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    freshness: FreshnessConfig = field(default_factory=FreshnessConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    data: DataConfig = field(default_factory=DataConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    markets: MarketsConfig = field(default_factory=MarketsConfig)
    watchlists: WatchlistsConfig = field(default_factory=WatchlistsConfig)
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    correlation_groups: CorrelationGroupsConfig = field(
        default_factory=CorrelationGroupsConfig
    )
    management: ManagementConfig = field(default_factory=ManagementConfig)
    notifications: NotificationConfig = field(default_factory=NotificationConfig)

    @classmethod
    def load(cls, path: str | Path = "atlas.toml") -> AtlasConfig:
        config_path = Path(path)
        if not config_path.exists():
            return cls()
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> AtlasConfig:
        watchlists = {
            str(name): tuple(str(symbol) for symbol in symbols)
            for name, symbols in raw.get("watchlists", {}).items()
        }
        correlation_groups = {
            str(name): tuple(str(symbol) for symbol in symbols)
            for name, symbols in raw.get("correlation_groups", {}).items()
        }
        market_values = raw.get("markets", {})
        strategy_values = dict(raw.get("strategy", {}))
        tjr_values = dict(strategy_values.pop("tjr_exact", {}))
        displacement_values = dict(tjr_values.pop("displacement", {}))
        for key in (
            "body_to_range_min",
            "body_to_atr_min",
            "close_beyond_structure_atr_min",
            "atr_period",
        ):
            if key in tjr_values and key not in displacement_values:
                displacement_values[key] = tjr_values.pop(key)
        execution_values = dict(raw.get("execution", {}))
        demo_values = dict(execution_values.pop("okx_demo", {}))
        if "mode" in execution_values:
            raw_mode = str(execution_values["mode"])
            if raw_mode == "LOCAL_PAPER":
                raw_mode = "PAPER"
            if raw_mode == "LIVE_TINY":
                raw_mode = "LIVE_LOCKED"
            execution_values["mode"] = ExecutionMode(raw_mode)
        live_values = dict(raw.get("live", {}))
        live_risk_values = dict(live_values.pop("risk", {}))
        if "absolute_risk_cap_eur" in live_risk_values:
            live_risk_values.setdefault(
                "absolute_risk_cap_usdt",
                live_risk_values.pop("absolute_risk_cap_eur"),
            )
        if "daily_loss_cap_eur" in live_risk_values:
            live_risk_values.setdefault(
                "daily_loss_cap_usdt",
                live_risk_values.pop("daily_loss_cap_eur"),
            )
        return cls(
            strategy=StrategyConfig(**strategy_values),
            tjr_exact=TjrExactConfig(
                **tjr_values,
                displacement=TjrDisplacementConfig(**displacement_values),
            ),
            sessions=SessionsConfig(**raw.get("sessions", {})),
            execution=ExecutionConfig(
                **execution_values,
                okx_demo=OkxDemoConfig(**demo_values),
            ),
            live=LiveConfig(
                **live_values,
                risk=LiveRiskConfig(**live_risk_values),
            ),
            freshness=FreshnessConfig(**raw.get("freshness", {})),
            risk=RiskConfig(**raw.get("risk", {})),
            costs=CostConfig(**raw.get("costs", {})),
            data=DataConfig(**raw.get("data", {})),
            persistence=PersistenceConfig(**raw.get("persistence", {})),
            safety=SafetyConfig(**raw.get("safety", {})),
            markets=MarketsConfig(
                enabled=tuple(
                    str(symbol) for symbol in market_values.get("enabled", ())
                )
                or MarketsConfig().enabled
            ),
            watchlists=(
                WatchlistsConfig(groups=watchlists)
                if watchlists
                else WatchlistsConfig()
            ),
            scanner=ScannerConfig(**raw.get("scanner", {})),
            paper=PaperConfig(**raw.get("paper", {})),
            portfolio=PortfolioConfig(**raw.get("portfolio", {})),
            correlation_groups=(
                CorrelationGroupsConfig(groups=correlation_groups)
                if correlation_groups
                else CorrelationGroupsConfig()
            ),
            management=ManagementConfig(**raw.get("management", {})),
            notifications=NotificationConfig(**raw.get("notifications", {})),
        )
