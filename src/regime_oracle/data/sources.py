"""Fetchers for free data sources. Each returns (DataFrame, url).

* Yahoo Finance chart API - ETF and index daily bars (adjusted close = total-return price). Vendor data: used for
  research, never re-published row by row.
* FRED - Treasury yields, T-bills, Moody's spreads, VIX, dollar index, oil, stress indices. The public graph CSV needs
  no key; with a free FRED API key in the environment variable ``FRED_API_KEY`` the official API is used instead. The
  key is read from the environment only and never stored: URLs and error messages show ``api_key=REDACTED``.
* Kenneth French data library - daily US market and risk-free returns since 1926.

Network access is isolated here so the rest of the package (and the tests) run offline on cached or synthetic data.
"""
from __future__ import annotations

import io
import os
import re
import time
import zipfile
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; regime-oracle research client)"}
FRED_KEY_ENV = "FRED_API_KEY"
RETRY_STATUS = (429, 500, 502, 503, 504)
# fred.stlouisfed.org has refused some scripted requests with HTTP 403 since December 2026 while answering the same
# request seconds later, so for FRED a 403 is retried too (after a pause, with the same honest user agent)
FRED_RETRY_STATUS = (403, *RETRY_STATUS)
_KEY_RE = re.compile(r"(api_key=)[^&\s'\"]+")

__all__ = ["fetch_yahoo", "fetch_fred", "fetch_french", "parse_french_csv", "parse_yahoo_json", "parse_fred_csv",
           "parse_fred_json", "redact"]


def redact(text, secret: str | None = None) -> str:
    """``text`` with any ``api_key=...`` value (and ``secret`` itself) replaced by REDACTED."""
    out = _KEY_RE.sub(r"\1REDACTED", str(text))
    return out.replace(secret, "REDACTED") if secret else out


def _get(url: str, timeout: float = 45.0, tries: int = 4, session=None, retry_status=RETRY_STATUS,
         secret: str | None = None) -> requests.Response:
    """GET with retries (2, 8, 18 s apart) on network errors and on the statuses in ``retry_status``. The error
    raised never contains an API key."""
    s = session or requests
    last = None
    for i in range(tries):
        if i:
            time.sleep(2.0 * i ** 2)
        try:
            r = s.get(url, headers=UA, timeout=timeout)
        except requests.RequestException as e:  # network hiccup: back off and retry
            last = e
            continue
        if r.status_code == 200:
            return r
        last = f"HTTP {r.status_code}"
        if "json" in (r.headers.get("Content-Type") or ""):
            last += " " + r.text[:200]           # an API's own error message (bad key, unknown series)
        if r.status_code not in retry_status:
            break
    raise RuntimeError(redact(f"download failed: {url}: {last}", secret))


def parse_yahoo_json(js: dict, now: float | None = None) -> pd.DataFrame:
    """Daily bars; a session that has not closed yet (``now`` before the regular-session end + 15 min) is dropped,
    because its 'close' is an intraday price."""
    res = js["chart"]["result"][0]
    ts = res.get("timestamp") or []
    if not ts:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "adjclose", "volume"])
    tz = res.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    df = _parse_bars(res, ts, tz)
    regular = (res.get("meta", {}).get("currentTradingPeriod") or {}).get("regular") or {}
    end = regular.get("end")
    now = time.time() if now is None else now
    if end and now < float(end) + 900:
        session = pd.Timestamp(int(end), unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
        df = df[df["date"] < session].reset_index(drop=True)
    return df


def _parse_bars(res: dict, ts, tz: str) -> pd.DataFrame:
    dates = pd.to_datetime(np.asarray(ts, dtype="int64"), unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    q = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    df = pd.DataFrame({"date": dates,
                       "open": pd.to_numeric(pd.Series(q.get("open")), errors="coerce").to_numpy(),
                       "high": pd.to_numeric(pd.Series(q.get("high")), errors="coerce").to_numpy(),
                       "low": pd.to_numeric(pd.Series(q.get("low")), errors="coerce").to_numpy(),
                       "close": pd.to_numeric(pd.Series(q.get("close")), errors="coerce").to_numpy(),
                       "adjclose": pd.to_numeric(pd.Series(adj if adj is not None else q.get("close")),
                                                 errors="coerce").to_numpy(),
                       "volume": pd.to_numeric(pd.Series(q.get("volume")), errors="coerce").to_numpy()})
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    # the chart API often leaves the latest session's adjclose empty: carry the last adjustment ratio forward
    if len(df) and df["adjclose"].isna().any():
        ratio = (df["adjclose"] / df["close"]).ffill().fillna(1.0)
        df["adjclose"] = df["adjclose"].fillna(df["close"] * ratio)
    return df


def fetch_yahoo(symbol: str, start: str = "1900-01-01", session=None) -> tuple[pd.DataFrame, str]:
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(time.time()) + 86400
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}?period1={p1}&period2={p2}"
           f"&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
    r = _get(url, session=session)
    return parse_yahoo_json(r.json()), url


def parse_fred_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    out = pd.DataFrame({"date": pd.to_datetime(df[date_col].to_numpy()),
                        "value": pd.to_numeric(df[val_col], errors="coerce").to_numpy()})
    return out.dropna().reset_index(drop=True)


def parse_fred_json(js: dict) -> pd.DataFrame:
    """Observations from the FRED API (a value of "." is missing)."""
    obs = js.get("observations") or []
    out = pd.DataFrame({"date": pd.to_datetime([o["date"] for o in obs]),
                        "value": pd.to_numeric(pd.Series([o.get("value") for o in obs], dtype=object),
                                               errors="coerce").to_numpy()})
    return out.dropna().reset_index(drop=True)


def fetch_fred(series_id: str, session=None, tries: int = 3) -> tuple[pd.DataFrame, str]:
    """A FRED series: the official API when ``FRED_API_KEY`` is set, else the public graph CSV. The URL returned (and
    stored in the manifest) never contains the key."""
    key = os.environ.get(FRED_KEY_ENV, "").strip()
    if key:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={quote(series_id)}"
               "&file_type=json&api_key=")
        r = _get(url + quote(key, safe=""), timeout=60, tries=tries, session=session,
                 retry_status=FRED_RETRY_STATUS, secret=key)
        return parse_fred_json(r.json()), url + "REDACTED"
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={quote(series_id)}"
    r = _get(url, timeout=60, tries=tries, session=session, retry_status=FRED_RETRY_STATUS)
    return parse_fred_csv(r.text), url


def parse_french_csv(text: str) -> pd.DataFrame:
    """First data block of a French daily CSV: rows 'YYYYMMDD, v1, v2, ...' (percent). Stops at the first blank or
    non-date line after the block starts (later blocks hold annual data or equal-weighted versions)."""
    lines = text.splitlines()
    header = None
    rows = []
    for ln in lines:
        parts = [p.strip() for p in ln.split(",")]
        if header is None:
            if len(parts) > 1 and parts[0] == "" and any(p for p in parts[1:]):
                header = parts[1:]
            continue
        if len(parts) > 1 and len(parts[0]) == 8 and parts[0].isdigit():
            rows.append(parts)
        elif rows:
            break
    if header is None or not rows:
        raise ValueError("could not find the data block in the French file")
    df = pd.DataFrame([r[1:len(header) + 1] for r in rows], columns=header)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -99.99)                       # French's missing-value code
    df.insert(0, "date", pd.to_datetime([r[0] for r in rows], format="%Y%m%d"))
    return df


def fetch_french(name: str, session=None) -> tuple[pd.DataFrame, str]:
    url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{quote(name)}_CSV.zip"
    r = _get(url, timeout=90, session=session)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        member = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        text = z.read(member).decode("latin-1")
    return parse_french_csv(text), url
