"""Download every configured series into data/raw and build the processed panels.

    python scripts/fetch_data.py                 # fetch all + build panels
    python scripts/fetch_data.py --only SPY VIX  # refresh some series
    python scripts/fetch_data.py --build-only    # rebuild panels from the raw cache
"""
from __future__ import annotations

import argparse
import json
import sys

from regime_oracle.data import DataStore, build_daily_panel, build_french_panel, fetch_all, load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(argv)
    store = DataStore()
    cfg = load_config()
    if not a.build_only:
        print(f"fetching into {store.raw}")
        res = fetch_all(store, cfg, only=a.only)
        failed = {k: v for k, v in res.items() if isinstance(v, str)}
        if failed:
            print("FAILED:", json.dumps(failed, indent=1))
    panel = build_daily_panel(store, cfg)
    p = store.save_processed("panel_daily", panel)
    print(f"daily panel {panel.shape} {panel.index.min().date()}..{panel.index.max().date()} -> {p}")
    fr = build_french_panel(store, cfg)
    p = store.save_processed("panel_french", fr)
    print(f"french panel {fr.shape} {fr.index.min().date()}..{fr.index.max().date()} -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
