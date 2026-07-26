# Trade recap

At terminal close Atlas creates one immutable recap containing IDs, strategy
version, symbol/direction, setup and entry sessions, liquidity/sweep/MSS/BOS/POI
facts and event IDs, planned/actual/average entry, execution stop and source,
setup invalidation, initial risk, target sizes/fills, management facts,
gross/net USDT PnL and R, costs, duration, close reason, rule trace, execution
mode and validation flags. MFE, MAE, target liquidity types and other unavailable
upstream facts remain explicitly null instead of being estimated.

SQLite enforces unique trade and sequence IDs and rejects recap updates or
deletes. Missing upstream facts remain null; the recap engine never invents
them. Result classes use an epsilon rule and the terminal close facts:
`FULL_WIN`, `PARTIAL_WIN_BE`, `PARTIAL_WIN_LOSS`, `BREAKEVEN`, `LOSS`,
`MANUAL_CLOSE`, `SYSTEM_CLOSE`, `ERROR_CLOSE` or `NON_TRADE` for a setup that
never became a filled performance trade.

Use `python main.py paper recap [TRADE_ID]`.
