"""Development-phase check of the state-count rule (validation data only).

The argmax rule picked the edge of the search range (K = 6) for every feature set. This script computes the
one-standard-error rule: the smallest K whose walk-forward out-of-sample log-likelihood is within one HAC standard
error (21 lags) of the best K's, measured on daily log-likelihood differences. Writes results/dev/E0_one_se.json.
"""
from __future__ import annotations

import json

import numpy as np

from regime_oracle.research.run import Ctx
from regime_oracle.research.stats import newey_west_se


def main():
    ctx = Ctx("dev", log=lambda m: None)
    out = {}
    for fs in ("EQ1", "CORE4", "FF1"):
        lc = {K: ctx.wf(f"{fs}-G{K}").frame["logc"] for K in range(1, 7)}
        means = {K: float(s.mean()) for K, s in lc.items()}
        best = max(means, key=means.get)
        rows = []
        chosen = None
        for K in range(1, 7):
            d = (lc[best] - lc[K]).dropna().to_numpy()
            se = newey_west_se(d, lags=21) if K != best else 0.0
            within = d.mean() <= se
            rows.append({"K": K, "ll_per_day": means[K], "gap_to_best": float(d.mean()), "se": float(se),
                         "within_one_se": bool(within)})
            if within and chosen is None:
                chosen = K
        out[fs] = {"best": best, "one_se_choice": chosen, "rows": rows}
        print(fs, "best", best, "one-SE", chosen, [(r["K"], round(r["gap_to_best"], 4), round(r["se"], 4)) for r in rows])
    with open(ctx.out / "E0_one_se.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
