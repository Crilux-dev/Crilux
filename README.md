# Atlas – Jamies Trading Mentor

Atlas scans multiple OKX swap markets, explains rule-based setups and supports
local paper simulation, shadow observation and optional OKX demo execution. The
canonical strategy is `TJR_VIDEO_EXACT_V1`; productive trading is disabled.

## Canonical strategy

The complete decision path uses closed 5-minute candles:

`session → liquidity sweep → MSS → POI → closed reaction → market entry → TP1/BE → TP2`

- Sessions use `America/New_York` with DST-safe half-open boundaries: Asia
  18:00–03:00, London 03:00–08:00 and New York 08:00–16:00. New entries are
  allowed only in London and New York; existing positions continue afterwards.
- Liquidity is limited to completed Asia/London/New-York ranges and confirmed
  1-hour/4-hour swing highs/lows. Higher timeframes supply levels, never a bias
  gate. One-minute data is monitor-only and cannot block or authorize a setup.
- Long requires a sell-side sweep below a low; short requires a buy-side sweep
  above a high. Wick and body sweeps both count without a reclaim requirement.
  A candle sweeping both sides is ambiguous and cannot create a trade.
- The first counter-directional 5-minute close break after the sweep is MSS.
  A later continuation break is BOS. The execution mode is
  `AGGRESSIVE_VIDEO` with structure length 3; `CONSERVATIVE_SWING` remains an
  analytical label only. Volume is stored and displayed but never used as a
  filter, score, confirmation or permission.
- At least one POI is enough. Selection is deterministic: FVG, then the last
  opposite order-block candle among the three candles before MSS, then the
  50-percent level between sweep and impulse extremes.
- A POI touch is not an entry. A closed directional 5-minute reaction is
  required. Paper and demo use the immediate market-entry model; the event
  backtester uses the earliest next candle open plus configured slippage.
- The execution stop is structural and uses an instrument tick-size buffer.
  Setup invalidation is stored separately. TP1 and TP2 are the next two
  pre-existing, untouched liquidity levels. Without two targets there is no
  automatic trade.
- Position management is exactly 50/50. TP1 must be confirmed filled before
  break-even can be activated. The remaining half targets TP2.

`Strategy Match` describes whether the market sequence matches the video rules.
`Execution Permission` separately enforces targets, geometry, costs, net RR,
sizing, freshness, reservations, daily limits, data health and runtime safety.
Neither score nor label is a win probability.

## Commands

```powershell
cd C:\KSK-Agent\KSK-Agent-Starter

python main.py
python main.py strategy status
python main.py strategy explain --symbol BTC-USDT-SWAP
python main.py scan --watchlist majors --paper
python main.py scan --markets BTC-USDT-SWAP --shadow --max-cycles 1

python main.py paper status
python main.py paper positions
python main.py paper history
python main.py paper recap
python main.py paper recap TRADE_ID
python main.py paper statistics --format json
python main.py paper statistics --format csv

python main.py demo status
python main.py demo reconcile
```

When standard input is non-interactive, `python main.py` performs one safe scan
and exits. The dashboard's details and Mentor views show the same immutable
strategy result, its sequence ID, blockers and freshness state.

## Modes and safety

- `PAPER` is the default and keeps its own USDT balance and local fills.
- `SHADOW` records hypothetical signals and blockers without positions or
  exchange orders.
- `OKX_DEMO` uses only `OKX_DEMO_API_KEY`, `OKX_DEMO_API_SECRET` and
  `OKX_DEMO_PASSPHRASE`. Every private request enforces
  `x-simulated-trading: 1`. A production credential namespace in the demo
  process blocks startup.
- `LIVE_LOCKED` is the only production-related state: locked. The legacy token
  `LIVE_TINY` is accepted only by configuration migration and converted
  immediately to `LIVE_LOCKED`; it is not an executable mode or enum value.

Demo preflight checks the explicit mode, credential namespace, account access,
permissions, position mode, open orders/positions and per-symbol `tickSz`,
`lotSz`, `minSz`, `ctVal` and `ctValCcy`. Unknown order state, partial fill,
reconciliation uncertainty, duplicate client ID, duplicate sequence or an
already reserved symbol fails closed. There is no fallback to production.

## Persistence and recovery

SQLite schema version 7 preserves candles, liquidity levels, sweeps, MSS/BOS,
POIs, sequences, plans, checklist results, signals, atomic execution
reservations, orders, fills, positions, management events, immutable trade
recaps, daily/aggregate statistics, journal entries, Mentor reviews, audit
events and reconciliation state. One active reservation per symbol and one per
sequence are enforced transactionally.

Restored analysis is always `RESTORED_STALE` and cannot authorize execution.
Old `TJR_EXACT` snapshots may be displayed as stale during migration but are
replaced by a fresh `TJR_VIDEO_EXACT_V1` scan before any signal. Open demo state
must be reconciled remotely; unknown state blocks resubmission.

## Development

```powershell
python -m pytest -q
python -m ruff check .
python -m mypy engine main.py
python -m black --check .
```

All strategy tests use artificial candles and all demo-order tests use fake
transports. No test sends a real order.

Detailed documents are in [`docs/strategies/tjr_video_exact_v1.md`](docs/strategies/tjr_video_exact_v1.md),
[`docs/tjr_video_exact_rule_trace.md`](docs/tjr_video_exact_rule_trace.md), and
[`docs/tjr_video_exact_implementation_report.md`](docs/tjr_video_exact_implementation_report.md).
