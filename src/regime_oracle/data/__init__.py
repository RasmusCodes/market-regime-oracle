"""Configurable, point-in-time market data."""
from __future__ import annotations

import time

from .panel import FEATURE_SETS, build_daily_panel, build_french_panel, column_licenses, feature_matrix
from .pit import asof_align, availability_dates
from .sources import fetch_french, fetch_fred, fetch_yahoo
from .store import DataStore, load_config, project_root
from .synthetic import synthetic_panel

__all__ = ["DataStore", "load_config", "project_root", "fetch_all", "build_daily_panel", "build_french_panel",
           "feature_matrix", "FEATURE_SETS", "asof_align", "availability_dates", "column_licenses", "synthetic_panel"]

FRED_PAUSE = 2.0           # seconds between FRED requests (0.4 s for the other sources)
FRED_RETRY_AFTER = 30.0    # pause before the second pass over FRED series that failed


def _fetch_one(sid: str, spec: dict, store: DataStore, french_cache: dict, log, fred_tries: int):
    """Download one series into the raw store; returns its manifest entry or an error string."""
    try:
        if spec["source"] == "yahoo":
            df, url = fetch_yahoo(spec["symbol"], spec.get("start", "1900-01-01"))
            df = df[["date", "open", "high", "low", "close", "adjclose", "volume"]]
        elif spec["source"] == "fred":
            df, url = fetch_fred(spec["symbol"], tries=fred_tries)
        elif spec["source"] == "french":
            if spec["symbol"] not in french_cache:
                french_cache[spec["symbol"]] = fetch_french(spec["symbol"])
            df, url = french_cache[spec["symbol"]]
        else:
            raise ValueError(f"unsupported source {spec['source']}")
        if len(df) == 0:
            raise RuntimeError("no rows returned")
        entry = store.save_raw(sid, spec, df, url)
        log(f"  {sid:10s} {entry['rows']:>6d} rows  {entry['first']} .. {entry['last']}")
        return entry
    except Exception as e:  # keep going; the caller reports failures
        log(f"  {sid:10s} FAILED {e}")
        return f"ERROR {type(e).__name__}: {e}"


def fetch_all(store: DataStore | None = None, config: dict | None = None, only=None, pause: float = 0.4,
              log=print, fred_pause: float = FRED_PAUSE, fred_retry_after: float = FRED_RETRY_AFTER) -> dict:
    """Download every configured series (or ``only`` these ids) into the raw store. Returns {id: manifest entry or
    error string}. French files are fetched once per file and shared by the series that use them. FRED series that
    fail get one more try each after ``fred_retry_after`` seconds (FRED refuses some scripted requests at times);
    a series that still fails keeps its previous file."""
    store = store or DataStore()
    cfg = config or load_config()
    results = {}
    french_cache = {}
    todo = [(sid, spec) for sid, spec in cfg["series"].items() if not only or sid in only]
    for sid, spec in todo:
        results[sid] = _fetch_one(sid, spec, store, french_cache, log, fred_tries=3)
        time.sleep(fred_pause if spec["source"] == "fred" else pause)
    again = [(sid, spec) for sid, spec in todo if spec["source"] == "fred" and isinstance(results[sid], str)]
    if again:
        log(f"  {len(again)} FRED download(s) failed: one more try each in {fred_retry_after:.0f} s")
        time.sleep(fred_retry_after)
        for sid, spec in again:
            results[sid] = _fetch_one(sid, spec, store, french_cache, log, fred_tries=1)
            time.sleep(fred_pause)
    return results
