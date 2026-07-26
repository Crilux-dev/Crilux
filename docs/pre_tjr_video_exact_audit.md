# Atlas pre-implementation audit: TJR video exact

Date: 2026-07-26
Branch: `atlas-tjr-video-exact`
Baseline: 245 tests passed; Ruff, Mypy and Black checks passed.

## Existing architecture

Atlas already has cleanly separated market loading, analysis, persistence, paper
execution, shadow execution, OKX demo execution, reporting and recovery. The
existing `TJR_EXACT` path is coordinated by `TjrExactEngine` and is fed only
closed 5-minute candles for its setup decision. Public 1-hour and 4-hour candles
are already available for liquidity detection. Paper and demo orders share the
same immutable `TradeSignal` boundary, and productive live execution is locked.

## Rule deviations found

The existing strategy is not the requested video-exact rule set:

- A body sweep needs a later close back through the level. The video rule accepts
  wick and body sweeps without this reclaim condition.
- A market-structure shift is additionally gated by candle-body/ATR displacement.
  The video rule defines it only by the first counter-directional close break
  after the matching sweep; volume and displacement are informational.
- The POI selector prefers confluence combinations. The requested deterministic
  priority is FVG, then order block, then Fibonacci 50 percent.
- Reaction currently needs a minimum body/range ratio and midpoint close. The
  video rule needs only a closed directional reaction after touching the POI.
- Extra liquidity types (previous day, equal levels and old 5-minute swings) can
  become sweep references and targets. The canonical strategy permits confirmed
  1-hour/4-hour swings and completed Asia/London/New York session ranges.
- The strategy identifier is `TJR_EXACT`, not `TJR_VIDEO_EXACT_V1`.
- The state vocabulary is smaller than the required setup/order/position state
  machine.
- User-facing risk settings contain EUR labels although the configured OKX swap
  universe is USDT-settled.
- The main menu still advertises `LIVE_TINY`; the effective configuration locks
  that legacy value, but it must not be presented as an executable mode.
- The default paper entry is a limit simulation, while the canonical closed-
  reaction rule requires an immediate simulated market entry.

## Reuse decisions

The following components remain authoritative and are reused:

- `CandleLoader` and `MarketData` for closed-candle market input.
- `TjrSessionEngine` for DST-safe, half-open New York sessions.
- Trading-cost, position-sizing, portfolio, paper, shadow and OKX-demo adapters.
- SQLite repository and its atomic order/signal primitives.
- Scanner snapshots, restore validation, freshness barriers and data-health gate.

The new canonical strategy is implemented behind a separate strategy identifier.
The old class remains only as a compatibility surface for persisted tests and old
snapshots; configuration and normal runtime use the new identifier. No rule from
the old path is allowed to grant execution permission to the new path.

## Safety invariants before implementation

- No production order endpoint or production credential namespace is introduced.
- `execution.live_enabled=true` remains rejected at configuration load.
- OKX demo private requests must carry `x-simulated-trading: 1`.
- Any ambiguous candle, stale state, missing target, sizing mismatch, unknown
  remote order state, duplicate sequence or invalid transition fails closed.
- 1-minute data may be displayed but cannot gate or authorize this strategy.
- 1-hour/4-hour candles may create liquidity references but cannot create a bias
  gate.
