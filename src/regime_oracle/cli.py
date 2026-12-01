"""Command line: ``regime-oracle <command>``.

  data fetch [--only ID ...]      download configured series and build the point-in-time panels
  data build                      rebuild panels from the raw cache
  research --phase dev|final      run the experiments (see docs/PREREGISTRATION.md)
  advanced [--only ...]           descriptive analyses after the tests
  export                          standardised JSON/CSV exports, manifests, rts.yaml
  web                             build the terminal's data bundle (web/data)
  current [--spec CORE4-G6]       print today's regime probabilities from the exports
  serve [--port 8820]             run the HTTP API
"""
from __future__ import annotations

import argparse
import json
import sys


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
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8820)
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
    if ns.cmd == "serve":
        import uvicorn
        uvicorn.run("regime_oracle.api:app", host=ns.host, port=ns.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
