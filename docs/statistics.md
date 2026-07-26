# Statistics

Statistics consume only recaps with a close timestamp. They calculate count,
wins/losses/break-evens, full and partial wins, separate win rates with and
without break-evens, gross/net total R, average/median/expectancy R, profit
factor, maximum drawdown in R and USDT, average win/loss, R standard deviation,
maximum win/loss streaks, costs, holding duration and TP1/TP2/break-even rates.

Breakdowns are available for symbol, direction, entry session, liquidity type,
POI type, result class, execution mode, weekday, month, setup quality and trade
readiness. Unknown upstream values remain in an explicit `UNKNOWN` bucket.
Aggregate and UTC-day snapshots are persisted after a new recap. The terminal
menu exposes all-time statistics and current day/week/month views.

Per-trade R is net realized PnL divided by original planned monetary risk
(`abs(actual entry - original stop) × original quantity`). Partial closes are
summed before division. The inclusive win rate divides positive-R trades by all
closed trades; the exclusive rate removes epsilon-classified break-evens from
the denominator. The statistics input is the closed-position recap set;
unfilled candidates are not performance trades.

Export with `python main.py paper statistics --format json` or `--format csv`.
The output describes historical simulated/demo results and makes no
profitability claim.
