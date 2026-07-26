# Atlas architecture and consistency audit

Audit date: 2026-07-25

## Original architecture

The repository contained two generations of code: the small `core/`/`strategies/`
starter and the newer `engine/` Atlas pipeline. The effective runtime was:

`OKX REST -> MarketData -> MarketMemory -> analysis facts -> SetupSequence ->
Decision -> Entry -> Risk -> Target -> Validation -> SetupState -> Scores ->
Report/Brain/Mentor`

This path was functional and had 79 passing tests at audit start.

## Problems found

1. `core/okx_cli.py` had invalid indentation and could not be parsed.
2. There was no package-level Data Health result or hard OHLCV validation gate.
3. The REST loader lacked retry/backoff, rate-limit retry, server-time comparison and
   cache fallback.
4. ATR and trading-cost calculations lived inside validation instead of reusable
   central engines.
5. Sweep/BOS/FVG were logically linked but had no common Domain Event representation.
6. Setup state had no full lifecycle graph or persistent transition history.
7. Restart recovery and duplicate-signal protection did not exist.
8. Paper Trading, journal persistence and engine health did not exist.
9. The backtester had conservative execution but no configurable costs and only basic
   metrics.
10. Important limits were distributed across constructors rather than one validated
    configuration.
11. The project had no reproducible formatter/linter/type-checker configuration.
12. The working tree was already dirty. Existing changes were preserved; no reset,
    checkout or destructive cleanup was performed.

## New architecture

`OKX REST + cache -> DataHealthEngine -> MarketMemory -> analysis engines ->
DomainEvent chain -> SetupSequence -> Entry -> Risk/ATR/Costs/Target ->
TradePlanValidation -> SetupState -> SetupLifecycle -> SQLite repositories ->
Report/Brain/Mentor`

The default runtime now selects a separate `TJR_EXACT` path:

`closed 5m + 1H/4H money lines -> New-York session -> liquidity sweep ->
aggressive MSS -> sequence-owned FVG/Orderblock/Fib POI -> retrace -> closed 5m
reaction -> cost-aware two-target plan -> LOCAL_PAPER or guarded OKX_DEMO`.

The former Atlas path remains available as `LEGACY_ATLAS`; its 4H bias, 15m
trend/sequence and 1m confirmation cannot block `TJR_EXACT`.

Optional local-only flows:

- `ValidationResult(valid) + TRADE_READY -> PaperTradingEngine`
- `Analysis results -> JournalEngine`
- `Validated plan + future closed candles -> BacktestEngine`

No component can submit a production/live exchange order. `SafetyConfig` and
`ExecutionConfig` reject live enablement. The optional `OkxDemoBroker` is isolated,
requires explicit demo credentials, and forces `x-simulated-trading: 1`.

## Single sources of truth

- Market facts: analysis engines and `MarketMemory`.
- Active setup: `SetupSequenceResult` with deterministic Sequence-ID and Domain Events.
- Volatility: `ATREngine`.
- Trading costs: `TradingCostEngine`.
- Trade release: `TradePlanValidationEngine` only.
- Analytical state: `SetupStateEngine`.
- Allowed state changes/history: `SetupLifecycleEngine` and the repository.
- Explanation: Report, Brain and Mentor only read structured results.

## Complete in this work cycle

- Validated TOML configuration and hard live-trading safety switch.
- Data Health for closed candles, ordering, duplicates, gaps, OHLCV, timestamps and age.
- OKX exponential retry, retryable 429/5xx handling, timeout handling, server-time offset
  and local cache fallback.
- 4H, 1H, 15m, 5m and 1m memory roles.
- Deterministic Event IDs and causal Sweep -> BOS -> setup FVG -> entry FVG -> entry
  trigger linkage.
- Strict Atlas runtime entry mode requiring a matching 1m sweep, structure break and
  later FVG. The compatibility EntryEngine default remains for older callers.
- Full setup lifecycle states and validated transition graph.
- ATR without lookahead.
- Central costs and position sizing with risk, leverage and notional limits.
- Stop candidates, ATR minimum, execution-stop metadata and separate setup invalidation.
- Validation Data Health gate and Event/Sequence-ID consistency checks.
- SQLite schema versioning, repositories, restart recovery and duplicate Paper signal
  protection.
- Local Paper Trading with conservative same-candle stop priority.
- Fact-based journal record creation.
- Console/file logging and engine health result.
- CLI commands for analyze, report, health, backtest and paper.
- Pytest, coverage, Ruff, Black and mypy configuration.

## Extended but not exhaustive

- Structure has close/wick configuration, scope and BOS/CHoCH classification. Full
  internal/external mapping and complete MSS rules remain open.
- Liquidity has a type catalog and rule-quality score. Previous-day/week/session and
  equal-high/equal-low level builders remain open.
- FVG has minimum size/ATR/body filters and OPEN/PARTIAL/50%/FULL lifecycle. Inverse FVG
  and Balanced Price Range remain open.
- Backtest has no-lookahead bar processing, conservative intrabar handling, costs,
  drawdown, profit factor, expectancy and streaks. Walk-forward, Monte-Carlo, funding,
  partial exits and portfolio controls remain open.
- Target selection retains stable 15m structure and minimum-RR fallback. The complete
  target catalog and configurable partial exits remain open.

## Not implemented in this work cycle

- PostgreSQL migration implementation.
- FastAPI and Streamlit UI.
- Walk-forward and Monte-Carlo runners.
- Full daily/weekly/monthly journal analytics and statistically gated Mentor history.
- Any production/live-order endpoint or production exchange execution. OKX demo
  execution is available only behind the explicit demo safety gate.

These areas were intentionally not represented as finished placeholders.

## Persistence schema

SQLite schema version 4 contains the legacy tables `candles`, `market_events`, `setup_sequences`,
`state_transitions`, `entry_plans`, `risk_plans`, `target_plans`,
`validation_results`, `paper_trades`, `journal_entries`, `mentor_reviews`,
`engine_runs` and `configuration_snapshots`, plus TJR liquidity, sequences, events,
trade plans, broker orders, fills, reconciliation state and explicit multi-market
setup-transition events. Versioned runtime snapshots are guarded against stale or
legacy-process overwrites.

SQL is isolated in `engine/persistence/repository.py`.

## Safety and restart behavior

- `atlas.toml` keeps live trading disabled.
- A Paper Trade requires `TRADE_READY` and `ValidationResult.is_valid`.
- `paper_trades.sequence_id` is unique.
- Terminal states are restored by Sequence-ID and are not silently reset after restart.
- Existing user changes were not discarded.

## Verification

```text
python -m pytest -q
python -m ruff check .
python -m black --check .
python -m mypy engine
python main.py
```

The live OKX result belongs in the task completion report because it changes over time.
