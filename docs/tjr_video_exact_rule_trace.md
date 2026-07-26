# TJR video exact rule trace

| Rule | Implementation | Deterministic evidence |
|---|---|---|
| Closed 5m only | `TjrVideoExactEngine`, `_closed_sorted` | `test_tjr_video_exact.py` |
| NY DST sessions | `TjrSessionEngine` | session tests in `test_tjr_exact.py` |
| Eligible liquidity only | `TjrVideoLiquidityEngine.ALLOWED_TYPES` | video liquidity/sweep tests |
| Wick/body sweep, no reclaim | `TjrVideoSweepEngine` | `test_body_sweep_needs_no_reclaim` |
| Multi-level primary | `_TYPE_PRIORITY` | `test_multiple_same_side_levels_have_deterministic_primary` |
| Double-side ambiguous | `ambiguous_events` | `test_double_sided_sweep_is_ambiguous_and_not_emitted` |
| First counter break is MSS | `TjrVideoStructureEngine.detect_mss` | MSS ordering tests |
| Later continuation is BOS | `detect_bos` | `test_mss_and_later_bos_are_distinct_events` |
| Volume informational | event `volume` fields only | volume invariance tests |
| POI alternatives/priority | `TjrVideoPoiEngine` | FVG/OB/Fib tests |
| Closed reaction | `TjrVideoReactionEngine` | reaction parametrized tests |
| Structural tick stop | `TjrVideoTradePlanEngine` | tick-buffer trade-plan test |
| Two liquidity targets | trade-plan target selection | missing-target test |
| Net costs and RR | `TradingCostEngine` | net/gross assertion |
| Exact 50/50 split | plan fractions and `InstrumentRules.normalize_and_split_half` | sizing test |
| Separate match/permission | `TjrVideoValidationEngine` | checklist separation test |
| State transitions | `TjrVideoStateMachine` | full-path/rejected-jump test |
| Persistent locks | `AtlasRepository.reserve_execution` | reservation test |
| Demo boundary | `OkxDemoClient`, `OkxDemoBroker` | `test_okx_demo.py` |
| Immutable recap | SQLite triggers and `TradeRecapEngine` | persistence/recap tests |
| Closed-only statistics | `StatisticsEngine` | epsilon statistics test |
| Same-engine backtest | `TjrVideoEventBacktester` | backtest adapter tests |

The legacy `TjrExactEngine` remains importable for old snapshots/tests but is not
the configured default. It cannot grant permission to `TJR_VIDEO_EXACT_V1`.
