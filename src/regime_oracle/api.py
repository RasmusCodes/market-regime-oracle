"""Optional HTTP API (FastAPI) over the exported results and the fitted models.

    regime-oracle serve --port 8820          # or: uvicorn regime_oracle.api:app

Endpoints (documented in docs/API.md; OpenAPI schema at /openapi.json):
  GET  /health                       liveness and data freshness
  GET  /v1/meta                      versions, specs, data provenance
  GET  /v1/regime/current            latest regime state (schema regime-oracle.regime-state/1; live once
                                     `regime-oracle live refresh` has run)
  GET  /v1/regime/registered         the state on the last day of the registered test (same schema)
  GET  /v1/regime/history            probabilities for a spec: kind=realtime|smoothed|live, start, end
  GET  /v1/live                      the live file (schema regime-oracle.live/1)
  GET  /v1/live/ledger               the append-only ledger of live readings (optional spec_id, start, end)
  GET  /v1/experiments               the pre-registered test table (schema regime-oracle.experiments/1)
  GET  /v1/models/{spec_id}          fitted parameters of a model
  POST /v1/filter                    online regime update: given observations, return filtered probabilities
The API reads files written by ``regime_oracle.export``; it does not need the market data store.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .data.store import project_root
from .hmm import HiddenMarkovModel, OnlineRegimeFilter

try:  # pragma: no cover - optional dependency
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    FastAPI = None

if FastAPI is not None:
    class FilterRequest(BaseModel):
        """Body of POST /v1/filter (module level so FastAPI can resolve the annotation)."""
        spec_id: str = Field(..., description="e.g. CORE4-G6 (see /v1/meta)")
        observations: list[list[float | None]] = Field(..., description="rows of model inputs in feature-set units; "
                                                       "null marks a missing input (marginalised out)")
        prior: list[float] | None = Field(None, description="state probabilities before the first row (default: the "
                                                            "stationary distribution of the fitted chain)")

EXPORTS = project_root() / "results" / "exports"


def _live_dir() -> Path:
    return EXPORTS.parent / "live"


def _load(name: str):
    p = EXPORTS / name
    if not p.exists():
        raise FileNotFoundError(name)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _csv_rows(p: Path, start: str | None, end: str | None, key: str = "date", **eq) -> list[dict]:
    rows = []
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (start and r[key] < start) or (end and r[key] > end):
                continue
            if any(v is not None and r.get(k) != v for k, v in eq.items()):
                continue
            rows.append(r)
    return rows


def create_app(exports_dir: Path | None = None):
    if FastAPI is None:  # pragma: no cover
        raise RuntimeError("install the api extra: pip install regime-oracle[api]")
    global EXPORTS
    if exports_dir is not None:
        EXPORTS = Path(exports_dir)
    app = FastAPI(title="Market Regime Oracle API", version="1.0.0",
                  description="Hidden-regime probabilities, experiments and online filtering. Not investment advice.")

    @app.get("/health")
    def health():
        try:
            idx = _load("index.json")
            return {"status": "ok", "generated_at": idx["generated_at"], "model_version": idx["model_version"]}
        except FileNotFoundError:
            return {"status": "no exports yet", "hint": "run `regime-oracle export`"}

    @app.get("/v1/meta")
    def meta():
        try:
            idx = _load("index.json")
        except FileNotFoundError:
            raise HTTPException(404, "no exports")
        specs = sorted(p.stem for p in (EXPORTS / "models").glob("*.json"))
        return {**idx, "specs": specs}

    @app.get("/v1/regime/current")
    def current():
        try:
            return _load("regime_state_latest.json")
        except FileNotFoundError:
            raise HTTPException(404, "no regime state exported")

    @app.get("/v1/regime/registered")
    def registered():
        try:
            return _load("regime_state_registered.json")
        except FileNotFoundError:
            raise HTTPException(404, "no registered state exported")

    @app.get("/v1/regime/history")
    def history(spec_id: str, kind: str = "realtime", start: str | None = None, end: str | None = None,
                limit: int = 5000):
        if kind not in ("realtime", "smoothed", "live"):
            raise HTTPException(400, "kind must be realtime, smoothed or live")
        p = (_live_dir() / f"realtime_{spec_id}.csv" if kind == "live"
             else EXPORTS / f"regime_history_{spec_id}_{kind}.csv")
        if not p.exists():
            raise HTTPException(404, f"no {kind} history for {spec_id}")
        rows = _csv_rows(p, start, end)
        return {"spec_id": spec_id, "kind": kind, "n": len(rows), "rows": rows[-limit:]}

    @app.get("/v1/live")
    def live_file():
        p = _live_dir() / "live.json"
        if not p.exists():
            raise HTTPException(404, "no live readings yet (regime-oracle live refresh)")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/v1/live/ledger")
    def live_ledger(spec_id: str | None = None, start: str | None = None, end: str | None = None):
        p = _live_dir() / "ledger.csv"
        if not p.exists():
            raise HTTPException(404, "no live ledger yet")
        rows = _csv_rows(p, start, end, key="as_of", spec_id=spec_id)
        return {"n": len(rows), "rows": rows}

    @app.get("/v1/experiments")
    def experiments(question: str | None = None, primary_only: bool = False):
        try:
            d = _load("experiments.json")
        except FileNotFoundError:
            raise HTTPException(404, "no experiments exported")
        rows = [r for r in d["rows"] if (not question or r["question"].lower().startswith(question.lower()))
                and (not primary_only or r["primary"])]
        return {**{k: v for k, v in d.items() if k != "rows"}, "rows": rows}

    @app.get("/v1/models/{spec_id}")
    def model(spec_id: str):
        try:
            return _load(f"models/{spec_id}.json")
        except FileNotFoundError:
            raise HTTPException(404, f"unknown spec {spec_id}")

    @app.post("/v1/filter")
    def filt(req: FilterRequest):
        try:
            d = _load(f"models/{req.spec_id}.json")
        except FileNotFoundError:
            raise HTTPException(404, f"unknown spec {req.spec_id}")
        m = HiddenMarkovModel.from_dict(d["model"])
        if req.prior is not None:
            prior = np.asarray(req.prior, float)
            if prior.shape != (m.K,) or abs(prior.sum() - 1) > 1e-6 or (prior < 0).any():
                raise HTTPException(400, "prior must be a probability vector of length K")
        else:
            prior = m.stationary()
        f = OnlineRegimeFilter(m, prior=prior)
        out = []
        for row in req.observations:
            x = np.array([np.nan if v is None else v for v in row], float)
            if x.shape != (m.emission.d,):
                raise HTTPException(400, f"each observation needs {m.emission.d} values")
            r = f.update(x)
            out.append({"filtered": r["filtered"].tolist(), "predicted_next": r["predicted_next"].tolist(),
                        "log_predictive_density": r["logc"]})
        return {"spec_id": req.spec_id, "n": len(out), "results": out, "forecast_21d": f.forecast(21)[-1].tolist()}

    return app


app = create_app() if FastAPI is not None else None
