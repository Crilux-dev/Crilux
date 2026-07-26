# Known risks

- Candle data has no tick ordering. Same-candle stop/target ambiguity is resolved
  adversely; real fills can differ.
- Public API outages and stale caches block new execution but can delay display.
- The analysis fallback tick size exists for paper planning. OKX demo rechecks
  actual instrument metadata and blocks invalid rounding.
- Contract semantics vary by `ctValCcy`; the demo adapter stores it and the
  current supported swap universe assumes the returned `ctVal` converts contract
  size to the sizing unit. Unsupported instruments must fail preflight.
- Network timeout can leave remote state uncertain. Atlas never retries blindly.
- A small regression backtest validates mechanics, not profitability.
- Legacy `TJR_EXACT` code remains for compatibility. Only
  `TJR_VIDEO_EXACT_V1` is canonical and configured by default.
- Productive live order execution is outside this version and remains locked.
