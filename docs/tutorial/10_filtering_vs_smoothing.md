# 10. Filtering, smoothing and look-ahead

## Three different questions

| Quantity | Information used | Known on day $t$? | Use |
|---|---|---|---|
| filtered $\Pr(s_t\mid x_{1:t})$ | data up to $t$ | yes | decisions, real-time monitoring |
| fixed-lag $\Pr(s_t\mid x_{1:t+L})$ | data up to $t+L$ | $L$ days later | delayed but sharper diagnosis |
| smoothed $\Pr(s_t\mid x_{1:T})$ | the whole sample | no | describing history |

Parameters have the same issue: a model estimated on 1993-2026 "knows" that 2008 and 2020 happened even when it
filters forward. A backtest must use parameters estimated with data before each decision.

## Fixed-lag smoothing

$\Pr(s_t\mid x_{1:t+L})\propto\hat\alpha_t(i)\,\beta^{(t+L)}_t(i)$, where $\beta^{(t+L)}$ is the backward recursion
started at $t+L$ with $\beta=1$. `fixed_lag_smoother` runs it for all $t$ at once in $L$ vectorised steps. $L=0$ is the
filter and $L\ge T$ the full smoother (both checked to machine precision). The figure shows on synthetic data with
known states how much each extra day of hindsight improves the call: most of the gain comes in the first few days,
which is the delay a real-time user has to accept.

## Walk-forward estimation without look-ahead

`hmm.online.walk_forward` re-estimates the model at the first trading day of each month on rows strictly before that
day (expanding window, or a rolling window), then runs the filter from the start of the training window through the
end of the month with those fixed parameters. Every probability it returns was computable on its date.
`tests/test_online_changepoint.py::test_walk_forward_has_no_look_ahead` rewrites all data after a given day with
noise and checks that every output before that day is bit-for-bit unchanged.

## Point-in-time data

Look-ahead also hides in the data. Each series has an availability rule (`data/pit.py`): closing prices are known on
their date; Moody's spreads via FRED the next business day; the Fed's broad dollar index is released weekly on Monday
for the previous week; EIA oil spot prices and the Chicago Fed's NFCI weekly on Wednesday. The panel is an as-of join:
on each trading day it holds the latest value whose availability date has passed, and records how stale it is. After a
series' last publication its changes are *missing*, not zero - the filter marginalises them out (chapter 6) instead of
treating "not yet published" as "did not move". Finally, every trading decision in the backtests is executed one
trading day after the information date.

![What a few days of hindsight buy](figures/10_fixed_lag.png)
