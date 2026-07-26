# OKX demo trading

Enable only with `execution.mode="OKX_DEMO"`,
`execution.okx_demo.enabled=true` and `OKX_DEMO_API_KEY`,
`OKX_DEMO_API_SECRET`, `OKX_DEMO_PASSPHRASE`. Never place secrets in TOML or
logs.

Every private broker operation checks mode, demo credentials, production flags,
Kill Switch and current preflight before its signed request. The client checks
`x-simulated-trading: 1` immediately before transport. A failed broker guard is
hash-chain audited without secrets. If a production credential namespace is
present, demo startup fails before a request.

Preflight checks server-time drift, authenticates the demo account, confirms an
available USDT balance, checks permissions and position mode, queries orders,
algo orders and positions, and validates `tickSz`, `lotSz`, `minSz`, `ctVal`,
`ctValCcy` and instrument state for enabled symbols. Entry performs another
reconciliation, then uses a market order with deterministic client ID and
attached stop. Unknown timeout state blocks retries. TP1/TP2 and stop closes are
reduce-only; break-even requires a fully confirmed TP1 fill.

The dashboard labels this mode as simulated. There is no production fallback.
