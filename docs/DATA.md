# Data

All sources are free and need no API key (with a free FRED API key in `FRED_API_KEY`, FRED series come from the
official API instead of the public graph CSV). `src/regime_oracle/config/data.yaml` lists every series; edit it (or point
`REGIME_ORACLE_CONFIG` at your own copy) to add or swap series. `python scripts/fetch_data.py` downloads them into
`data/raw/<source>/<id>.csv` and records each file in `data/raw/manifest.json` (URL, UTC fetch time, rows, first and
last date, SHA-256, licence class, availability rule), then builds `data/processed/panel_daily.parquet` and
`panel_french.parquet`. The `data/` folder is git-ignored.

## Sources

| Source | Series | Licence class | How it is used |
|---|---|---|---|
| Yahoo Finance chart API | SPY, QQQ, IWM, DIA, RSP, nine Select Sector SPDRs plus XLRE and XLC, TLT, IEF, SHY, LQD, HYG, GLD, SLV, USO, DBC, UUP; S&P 500, Nasdaq Composite, Russell 2000 and ICE US Dollar indices | vendor | research only; adjusted closes are total-return prices |
| FRED (fredgraph CSV) | VIX (Cboe), Moody's Baa/Aaa spreads | vendor | research only |
| FRED | Treasury 3-month, 2-, 10-, 30-year CMT yields, 3-month bill, Fed broad dollar index, Brent (EIA), NFCI, St. Louis stress index, NBER recession dates | open | may be published |
| Kenneth French data library | daily US market and risk-free returns, 1926 onward | research | research only |

"Vendor" and "research" rows are never committed or published. The terminal and the exports carry model outputs,
aggregate statistics and strategy performance only; `regime_oracle.export.web.assert_policy` refuses a bundle with
raw series.

## Point-in-time rules

Each series has an availability rule (`data/pit.py`):

| Rule | Meaning | Series |
|---|---|---|
| `same_day` | a closing value is known at the close of its own date | ETF and index closes, VIX, Treasury CMT yields (posted by Treasury the same evening) |
| `next_day` | published the next business day | Moody's spreads |
| `weekly_mon` | weekly release on Monday for the previous week | Fed H.10 broad dollar index |
| `weekly_wed` | weekly release on Wednesday for the previous week | EIA Brent, NFCI, St. Louis stress index |
| `none` | dated after the fact | NBER recessions (descriptive only, never a model input) |

`asof_align` maps every observation to its availability date on the SPY trading calendar and keeps, for each trading
day, the latest value whose availability date has passed, with its observation date and staleness. After a series'
last published observation its changes are **missing**, not zero (on the last day in the data the 10-year yield was
not yet published); the HMM filter marginalises missing inputs out. Inside the history a missing observation (a bond
market holiday) is a zero change. Every backtest decision is executed one trading day after the information date.

These rules approximate publication times; ALFRED vintages do not exist for most daily series, so revisions of daily
market data are not modelled (they are rare).

## Panel columns

`<ID>` as-of level or price; `<ID>_ret` 100 x log return; `<ID>_dlog` 100 x change in log level; `<ID>_bp` change in
basis points; `<ID>_d` change in index units; `<ID>_stale` days since the observation in use; `cash_ret` daily T-bill
return; `rv21` 21-day realised volatility; `sector_corr63` average pairwise 63-day correlation of the nine original
sector SPDRs; `breadth200` share of those sectors above their 200-day average; `stock_bond_corr63`.

## Checks (run during development)

SPY daily returns correlate 0.979 with the Fama-French market return; SPY's total return exceeds the S&P 500 price
index by 1.77% a year (dividends); IEF moves -0.072% per basis point of the 10-year yield (duration about 7); the
Yahoo API's still-open session is dropped (`parse_yahoo_json`). A synthetic panel with known regimes
(`data/synthetic.py`) runs the whole pipeline offline.
