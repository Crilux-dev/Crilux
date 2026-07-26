# TJR_VIDEO_EXACT_V1

Version 1 is the sole canonical Atlas setup definition. Only closed 5-minute
candles may create sweep, MSS, BOS, POI or reaction events.

## Sequence

1. London or New York is open in `America/New_York`.
2. Price wicks or closes through a pre-existing eligible liquidity level.
3. Sell-side sweep maps to long; buy-side sweep maps to short.
4. The first close through the opposite three-candle structure is MSS.
5. A later continuation close may be stored as BOS but is not another MSS.
6. Atlas chooses one active POI by `FVG → ORDER_BLOCK → FIBONACCI_50`.
7. Price touches the POI and a closed candle confirms the setup direction.
8. Strategy Match and Execution Permission are independently validated.
9. The market model enters immediately after reaction close. Backtest execution
   uses the next candle open plus slippage.
10. TP1 closes exactly 50 percent. Only its confirmed fill authorizes moving the
    remaining stop to average entry. TP2 closes the other 50 percent.

## Liquidity

Eligible sources are completed Asia/London/New-York range highs/lows and
confirmed 1-hour/4-hour swings. Every level stores origin time, confirmation
time, status and source. It must exist before the sweep and before it can be a
target. Old 5-minute swings, equal levels and previous-day levels are not used by
this strategy.

If several same-side levels are swept in one candle, Atlas stores all IDs and
chooses the primary deterministically: 4H, 1H, Asia, London, New York, then
distance, recency and ID. If both sides are swept, the event is ambiguous and no
trade is produced.

## Structure, POI and volume

`AGGRESSIVE_VIDEO` uses length 3 and a close break. There is no volume,
body-to-range or ATR-displacement gate. Displacement and volume may be displayed
as descriptive facts only. `CONSERVATIVE_SWING` is reserved for analysis and
cannot authorize execution.

An FVG must be created in the sweep/MSS impulse and remain active until its
reaction. An order block is the last opposite candle among the three candles
before MSS; its full range is active while body bounds are retained. Fibonacci
50 percent anchors exactly from sweep extreme to impulse extreme.

## Risk and targets

The stop is behind the selected POI far edge or the relevant recent 5-minute
swing, whichever is structurally farther, plus a configurable number of
instrument ticks. Setup invalidation is separate. Entry/stop/TP geometry must be
directionally valid. TP1 and TP2 are the next two pre-existing untouched levels.
Gross and net RR include fees, spread and slippage. Missing targets, insufficient
net RR, stale reaction, invalid tick metadata or a non-divisible 50/50 size
blocks execution while preserving the Strategy Match result.

## Explicit non-rules

- no 4H or 1H directional bias gate;
- no 15-minute trend gate;
- no 1-minute entry gate;
- no volume confirmation;
- no reclaim-close requirement after a sweep;
- no invented RR target;
- no retroactive POI fill;
- no production order execution.
