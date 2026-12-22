"""Command line: ``regime-oracle <command>``.

  data fetch [--only ID ...]      download configured series and build the point-in-time panels
  data build                      rebuild panels from the raw cache
  research --phase dev|final      run the experiments (see docs/PREREGISTRATION.md)
  advanced [--only ...]           descriptive analyses after the tests
  export                          standardised JSON/CSV exports, manifests, quant-terminal.yaml
  web                             build the terminal's data bundle (web/data)
  current [--spec CORE4-G6]       print today's regime probabilities from the exports
  live init                       seed the live state from the registered walk-forward (once)
  live refresh [--no-fetch] [--commit] [--push] [--log FILE]
                                  fetch new closes, continue the walk-forward, write results/live and the exports
  serve [--port 8820]             run the HTTP API
  sql "QUERY" | --list [--format table|csv|json]
                                  query the exports, live ledger and local panels with DuckDB (optional extra [sql])
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="regime-oracle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("action", choices=["fetch", "build"])
    d.add_argument("--only", nargs="*")
    r = sub.add_parser("research")
    r.add_argument("--phase", choices=["dev", "final"], required=True)
    r.add_argument("--only", nargs="*")
    a = sub.add_parser("advanced")
    a.add_argument("--only", nargs="*")
    sub.add_parser("export")
    sub.add_parser("web")
    c = sub.add_parser("current")
    c.add_argument("--spec")
    lv = sub.add_parser("live")
    lv.add_argument("action", choices=["init", "refresh"])
    lv.add_argument("--no-fetch", action="store_true", help="use the data already in data/live")
    lv.add_argument("--commit", action="store_true", help="commit the live files (only if main == origin/main)")
    lv.add_argument("--push", action="store_true", help="push that commit")
    lv.add_argument("--log", help="append progress to this file (for the scheduled task)")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8820)
    q = sub.add_parser("sql", help="query the outputs with DuckDB")
    q.add_argument("query", nargs="?")
    q.add_argument("--list", action="store_true", help="list the tables and where they come from")
    q.add_argument("--format", choices=["table", "csv", "json"], default="table")
    ns = ap.parse_args(argv)

    if ns.cmd == "data":
        import runpy
        from pathlib import Path
        args = ["--build-only"] if ns.action == "build" else (["--only", *ns.only] if ns.only else [])
        sys.argv = ["fetch_data.py", *args]
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "fetch_data.py"), run_name="__main__")
        return 0
    if ns.cmd == "research":
        from .research.run import main as run_main
        return run_main(["--phase", ns.phase] + (["--only", *ns.only] if ns.only else []))
    if ns.cmd == "advanced":
        from .research.run_advanced import main as adv_main
        return adv_main(["--only", *ns.only] if ns.only else [])
    if ns.cmd == "export":
        from .export.platform import export_all
        print(json.dumps(export_all(), indent=1))
        return 0
    if ns.cmd == "web":
        from .export.web import build_bundle
        print(json.dumps(build_bundle(), indent=1))
        return 0
    if ns.cmd == "current":
        from .api import _load
        st = _load("regime_state_latest.json")
        spec = ns.spec or st["main_spec"]
        s = st["states"][spec]
        print(f"{spec} as of {s['as_of']} (stress probability {s['stress_probability']:.1%})")
        for p in s["probabilities"]:
            print(f"  state {p['state']}: {p['probability']:6.1%}  {p['label']}  (equity vol {p['equity_vol_ann_pct']:.0f}%, "
                  f"expected duration {p['expected_duration_days']:.0f} days)")
        return 0
    if ns.cmd == "live":
        return _live(ns)
    if ns.cmd == "serve":
        import uvicorn
        uvicorn.run("regime_oracle.api:app", host=ns.host, port=ns.port)
        return 0
    if ns.cmd == "sql":
        return _sql(ns)
    return 1


def _sql(ns) -> int:
    from . import sql

    if ns.list or not ns.query:
        for name, (_, desc) in sql.tables().items():
            print(f"{name:28s} {desc}")
        return 0
    df = sql.query(ns.query)
    if ns.format == "csv":
        print(df.to_csv(index=False), end="")
    elif ns.format == "json":
        for c in df.columns:      # calendar dates print as YYYY-MM-DD, not as midnight timestamps
            if str(df[c].dtype).startswith("datetime64") and (df[c].dropna().dt.normalize() == df[c].dropna()).all():
                df[c] = df[c].dt.strftime("%Y-%m-%d")
        print(df.to_json(orient="records", date_format="iso", indent=1))
    else:
        import pandas as pd
        with pd.option_context("display.max_rows", 200, "display.max_columns", 30, "display.width", 200):
            print(df.to_string(index=False) if len(df) <= 200 else df)
    return 0


def _live(ns) -> int:
    from pathlib import Path

    from . import live

    def log(msg: str) -> None:
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        if sys.stdout is not None:
            print(line, flush=True)
        if ns.log:
            Path(ns.log).parent.mkdir(parents=True, exist_ok=True)
            with open(ns.log, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    try:
        if ns.action == "init":
            st = live.init_state()
            log("live state seeded: " + ", ".join(f"{k} (last registered fit {v['fits'][-1]['date']})"
                                                  for k, v in st["specs"].items()))
            return 0
        status = live.refresh(fetch=not ns.no_fetch, log=log)
        log(f"live refresh: as of {status['as_of']}, ledger rows added {status['ledger_rows_added']}, "
            f"stress {json.dumps({k: round(v, 3) for k, v in status['stress'].items()})}")
        if ns.commit or ns.push:
            res = live.commit_and_push(push=ns.push)
            log(f"git: {json.dumps(res)}")
        return 0
    except Exception as e:  # noqa: BLE001 - a scheduled run must leave a trace
        log(f"live {ns.action} FAILED: {type(e).__name__}: {e}")
        log(traceback.format_exc())
        try:
            from .live import _dump, _now, live_dir
            _dump(live_dir() / "last_run.json", {"ok": False, "finished_at": _now(),
                                                 "error": f"{type(e).__name__}: {e}"})
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
