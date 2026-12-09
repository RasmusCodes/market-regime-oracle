"""Re-apply the regime naming rules (hmm/labeling.py) to stored results without re-estimating anything.

Labels are descriptions attached after estimation; they enter no test. This rewrites the "labels" entries of
results/final/ADV_current.json and ADV_ksweep.json from the regime profiles stored next to them, and drops the
labels kept in results/live/state.json so the next live refresh recomputes them.

    python scripts/relabel_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

from regime_oracle.data.store import project_root
from regime_oracle.hmm import label_regimes


def _rw(path: Path, fn) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    changes = fn(d)
    path.write_text(json.dumps(d, indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    for c in changes:
        print(f"  {c}")


def main() -> int:
    root = project_root()
    final = root / "results" / "final"

    def current(d):
        out = []
        for sid, st in d["states"].items():
            new = label_regimes(st["profiles"])
            for old, nw in zip(st["labels"], new):
                if old["label"] != nw["label"]:
                    out.append(f"{sid} S{nw['state']}: {old['label']} -> {nw['label']}")
            st["labels"] = new
        d["labels_revised"] = "2026-12-07: names re-derived from the stored profiles with the revised rule table"
        return out

    def ksweep(d):
        out = []
        for fs, blk in d["specs"].items():
            for K, f in blk["fits"].items():
                new = label_regimes(f["profiles"])
                n = sum(o["label"] != x["label"] for o, x in zip(f["labels"], new))
                if n:
                    out.append(f"{fs} K={K}: {n} label(s) changed")
                f["labels"] = new
        d["labels_revised"] = "2026-12-07: names re-derived from the stored profiles with the revised rule table"
        return out

    print("ADV_current.json")
    _rw(final / "ADV_current.json", current)
    print("ADV_ksweep.json")
    _rw(final / "ADV_ksweep.json", ksweep)
    st = root / "results" / "live" / "state.json"
    if st.exists():
        def live(d):
            for sp in d["specs"].values():
                for f in sp["fits"]:
                    for k in ("labels", "rules"):
                        f.pop(k, None)
            return ["live fits: labels dropped (recomputed by the next refresh)"]
        _rw(st, live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
