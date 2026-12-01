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


def fetch_all(store: DataStore | None = None, config: dict | None = None, only=None, pause: float = 0.4,
              log=print) -> dict:
    """Download every configured series (or ``only`` these ids) into the raw store. Returns {id: manifest entry or
    error string}. French files are fetched once per file and shared by the series that use them."""
    store = store or DataStore()
    cfg = config or load_config()
    results = {}
    french_cache = {}
    for sid, spec in cfg["series"].items():
        if only and sid not in only:
            continue
        try:
            if spec["source"] == "yahoo":
                df, url = fetch_yahoo(spec["symbol"], spec.get("start", "1900-01-01"))
                df = df[["date", "open", "high", "low", "close", "adjclose", "volume"]]
            elif spec["source"] == "fred":
                df, url = fetch_fred(spec["symbol"])
            elif spec["source"] == "french":
                if spec["symbol"] not in french_cache:
                    french_cache[spec["symbol"]] = fetch_french(spec["symbol"])
                df, url = french_cache[spec["symbol"]]
            else:
                raise ValueError(f"unsupported source {spec['source']}")
            if len(df) == 0:
                raise RuntimeError("no rows returned")
            entry = store.save_raw(sid, spec, df, url)
            results[sid] = entry
            log(f"  {sid:10s} {entry['rows']:>6d} rows  {entry['first']} .. {entry['last']}")
        except Exception as e:  # keep going; the caller reports failures
            results[sid] = f"ERROR {type(e).__name__}: {e}"
            log(f"  {sid:10s} FAILED {e}")
        time.sleep(pause)
    return results
