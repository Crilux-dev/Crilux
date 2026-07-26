# TJR_VIDEO_EXACT_V1 implementation report

Date: 2026-07-26
Branch: `atlas-tjr-video-exact`

## 1. Summary

Atlas now uses `TJR_VIDEO_EXACT_V1` as its configured canonical strategy. The
strategy owns one closed-5-minute pipeline for analysis, paper, shadow, OKX demo
signals and event backtesting. Productive execution remains locked.

## 2. Strategy errors found

The prior `TJR_EXACT` implementation required body sweeps to reclaim a level,
gated MSS with ATR/body displacement, prioritized POI confluence, gated reaction
with body ratio/midpoint, and included non-video liquidity types. These were
incompatible with the supplied rule set.

## 3. Technical bugs found

- Persistent protection covered sequences but not a mode-independent active
  symbol reservation.
- Database schema lacked exact recap/statistics and video event tables.
- Demo size validation did not prove an exact instrument-valid 50/50 split.
- Demo break-even could be requested after sending TP1 close without first
  proving a complete TP1 fill.
- Old snapshot strategy IDs were rejected outright instead of being safely shown
  as stale during migration.
- Risk cap field names and UI labels mixed EUR with a USDT swap universe.

## 4. UI bugs found

The dashboard advertised `LIVE_TINY`, described productive authorization paths,
and did not show all swept level IDs, primary sweep, structure mode, BOS, POI
selection, stop source, Strategy Match and Execution Permission. The updated UI
shows `TJR_VIDEO_EXACT_V1`, labels volume informational and offers an OKX-DEMO
status view instead of a productive unlock action.
Statistics, current day/week/month reports and an abbreviation-free strategy
glossary are available directly from the terminal menu. PAPER hides productive
account fields; OKX_DEMO labels simulated funds separately from the paper ledger.

## 5. Old rules removed or disabled

The configured path no longer uses 4H bias, 15m trend, 1m entry, volume,
displacement thresholds, reclaim-close, equal highs/lows, old 5m pivots,
previous-day liquidity, POI confluence scoring or retroactive limit fills.
Legacy classes remain importable only for persisted compatibility and old unit
tests; they cannot authorize the canonical strategy.

## 6. Canonical rules

London/New York entry session, eligible pre-existing liquidity, unambiguous
same-side wick/body sweep, first counter-directional close break as MSS, at least
one active POI, closed directional POI reaction, structural tick stop, two
pre-existing untouched targets, costs and minimum net RR, exact 50/50 sizing,
fresh state and safety permissions are mandatory.

## 7. MSS versus BOS

MSS is exactly the first counter-directional close break after the matching
sweep. BOS is a later close through the MSS impulse extreme in the established
direction. They receive different event IDs and timestamps. BOS is recorded for
context and is not an additional entry gate.

## 8. Volume non-gate evidence

No validation field, score or branch consumes volume. Sweep, MSS, BOS, POI and
reaction models merely store it. Regression tests feed identical OHLC with very
low and very high volume and assert identical direction, event time, POI and
decision. High volume without a sweep remains no setup.

## 9. Trade lifecycle

The strict lifecycle covers observation, sweep, MSS, POI, reaction, entry
readiness, risk/session/position blocks, submit/pending/partial fill, active
position, TP1, break-even, TP2, stop, closure, expiry, invalidation,
reconciliation and error. Invalid jumps are audited and rejected.

## 10. TP1, break-even and TP2

Position size must split into two equal lot/min-size-valid halves. TP1 closes the
first half. A touch or partial close does not activate break-even. Only a complete
confirmed TP1 fill moves the remaining stop to average entry. TP2 closes the
other half. Paper/backtest intrabar uncertainty resolves adversely.

## 11. Per-symbol lock

`execution_reservations` uses a transaction, unique sequence ID and a partial
unique index for active symbol states. PAPER and OKX_DEMO reserve before broker
submission. A different sequence on an already active symbol is blocked.

## 12. TradeRecap example

```json
{
  "strategy_id": "TJR_VIDEO_EXACT_V1",
  "sequence_id": "video-seq-...",
  "symbol": "BTC-USDT-SWAP",
  "direction": "long",
  "poi_type": "fvg",
  "actual_entry": 103.0,
  "execution_stop": 101.3,
  "tp1": 106.0,
  "tp2": 110.0,
  "result_class": "PARTIAL_WIN_BE",
  "realized_pnl_usdt": 4.25,
  "realized_r": 0.88,
  "execution_mode": "PAPER"
}
```

Actual recaps retain null for unavailable upstream facts and never invent data.
Database triggers reject update and delete.

## 13. Statistics example

```json
{
  "closed_trades": 3,
  "wins": 1,
  "losses": 1,
  "break_evens": 1,
  "win_rate_percent": 33.3333333333,
  "total_r": 1.0,
  "expectancy_r": 0.3333333333
}
```

Only immutable closed recaps are included. Values do not claim future
profitability.

## 14. Paper smoke test

The deterministic paper suites cover market simulation, costs, pending/active
recovery, TP1 50 percent, confirmed break-even, TP2, stop, daily/portfolio limits,
duplicate rejection, conservative ambiguity, recap and statistics persistence.
The final local smoke command is recorded in section 20.

## 15. OKX demo status

Demo is optional and disabled in `atlas.toml`. Startup requires explicit mode,
the demo credential namespace, synchronized server time, a USDT demo balance,
account authentication, compatible permissions and position mode, instrument
metadata, order/algo-order/position queries, successful reconciliation and the
simulated-trading header. A central broker guard rechecks mode, production flags,
credentials, Kill Switch and preflight before private operations. Production
credential mixing fails before network use.

## 16. Reconciliation

Stable client order IDs make submission idempotent. Timeout triggers an order
lookup; unknown state blocks retry. Startup queries remote demo orders and
positions. Remote fills determine actual entry and quantity. Partial TP1 cannot
advance break-even. A crash/restart must reconcile position and protection before
new execution.

## 17. New files

- `engine/tjr_video_strategy.py`
- `engine/tjr_video_validation.py`
- `engine/tjr_video_state.py`
- `engine/trade_recap.py`
- `engine/statistics.py`
- `tests/test_tjr_video_exact.py`
- the strategy, rule-trace, paper, demo, management, recap, statistics, recovery,
  risk, audit and this implementation document under `docs/`.

## 18. Changed files

Core changes include `atlas.toml`, `main.py`, `README.md`, configuration, models,
scanner/runtime, market snapshots, paper coordinator/manager, OKX demo, backtest,
UI, persistence and affected tests. Unrelated modules were not redesigned.

## 19. Database migration

Schema 7 is additive and keeps existing data. It adds exact strategy versions,
sweeps, structure events, POIs, execution reservations, orders, fills, positions,
management events, immutable recaps, statistics, audit and reconciliation tables.
Old databases migrate with `CREATE TABLE/INDEX/TRIGGER IF NOT EXISTS`; no reset is
required.

## 20. Test and quality results

Final completion run:

```text
pytest -q             294 passed in 29.48s
ruff check .          All checks passed
mypy .                No issues in 76 source files
black --check .       103 files unchanged
git diff --check      Passed (line-ending notices only)
```

`python main.py`, one-cycle PAPER and one-cycle SHADOW all exited with code 0 and
completed fail-closed:
public OKX market-data access was unavailable in the sandbox, so Atlas marked the
data invalid and created no position. An OKX_DEMO status smoke with placeholder
demo credentials was startup-blocked before any order because the endpoint was
unreachable (expected exit code 1). Three focused safety tests prove that a
missing `x-simulated-trading: 1` header, a production credential namespace and
an active Kill Switch are rejected before transport. No real demo or production
order was sent.

## 21. Remaining risks

See `known_risks.md`. The important limits are candle-only intrabar ordering,
public API availability, contract-unit differences across instruments, and
unknown remote state after network failure. All fail closed.

## 22. Intentionally not implemented

No productive order path, no automatic productive credential use, no volume
signal, no 1m/15m bias gate, no profitability claim, no automatic demo test order
and no unfinished trailing strategy were added.

## 23. Exact start commands

```powershell
# PAPER
python main.py scan --watchlist majors --paper

# SHADOW
python main.py scan --watchlist majors --shadow

# OKX_DEMO read-only preflight/status
python main.py demo status

# OKX_DEMO scanner (real strategy signals only)
python main.py scan --watchlist majors --okx-demo
```

## 24. Environment variable names

```text
OKX_DEMO_API_KEY
OKX_DEMO_API_SECRET
OKX_DEMO_PASSPHRASE
```

Their values must never be committed, printed or copied into reports.

## 25. Interface example

```text
Strategie: TJR_VIDEO_EXACT_V1
Status: WAITING_REACTION
Sequence-ID: video-seq-...
Sweep: BODY | alle Level: liq-..., liq-... | Primary: liq-...
MSS: AGGRESSIVE_VIDEO | BOS: optional
POI: FVG 101.5000–101.8000
Volume: 128.4 (nur Information)
Strategy Match: JA
Execution Permission: NEIN
Nächste Bedingung: richtungsbestätigende geschlossene 5m-Reaktionskerze
Produktionshandel: DEAKTIVIERT
```
