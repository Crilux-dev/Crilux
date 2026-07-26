# Productive trading lock

Productive trading is not supported by this Atlas version. `LIVE_LOCKED` is the
only production-related mode. A legacy persisted `LIVE_TINY` token is accepted
only by configuration migration and converted immediately to `LIVE_LOCKED`.
The dashboard provides no productive authorization action.

The persistent Kill Switch remains available as an additional barrier and also
blocks OKX demo startup. Resetting it does not enable productive trading.

All configured risk budgets are USDT values:

- maximum per trade: the smaller of 0.1 percent and 5 USDT;
- maximum daily loss: the smaller of 1 percent and 20 USDT.

These limits cannot unlock execution. The former qualification and read-only
preflight components remain diagnostic compatibility code only. The scanner
uses `DisabledLiveBroker` whenever effective mode is `LIVE_LOCKED`.

For safe simulated exchange connectivity use
[`okx_demo_trading.md`](okx_demo_trading.md). There is no automatic or manual
fallback from demo to production.
