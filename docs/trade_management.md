# Trade management

Canonical management is fixed:

- original size must be exactly divisible into two instrument-valid halves;
- TP1 closes the first 50 percent;
- a touch is not a fill;
- after the confirmed complete TP1 fill, break-even is placed at average entry;
- TP2 closes the remaining 50 percent;
- stop and setup invalidation remain separate facts;
- position protection uses reduce-only semantics in OKX demo;
- partial or unknown remote state requires reconciliation and cannot advance the
  local lifecycle.

Paper/backtest ambiguity resolves conservatively. Demo state advances only after
broker confirmation.
