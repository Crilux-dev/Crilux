# Paper trading

Paper mode uses the same `TradeSignal` emitted by the canonical strategy. A
video signal is filled by local market simulation immediately after its closed
reaction and applies configured slippage. No private exchange API is called.

Before creation Atlas requires fresh data, TRADE_READY, a tradable entry
session, valid sizing, portfolio/daily limits and an atomic symbol/sequence
reservation. A second setup on the same symbol remains visible but is blocked.

TP1 and TP2 each own 50 percent. Conservative intrabar handling chooses the
adverse event when ordering is unknowable. TP1 must be filled before the
remaining stop moves to break-even. Open positions continue outside the entry
session and survive restart through SQLite.
