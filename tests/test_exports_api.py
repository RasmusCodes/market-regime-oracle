"""Exports, schemas, web-bundle policy and the HTTP API (on a small synthetic export folder: no market data needed)."""
import json
from pathlib import Path

import numpy as np
import pytest

from regime_oracle.export.web import assert_policy
from regime_oracle.hmm import gaussian_hmm

ROOT = Path(__file__).resolve().parents[1]
jsonschema = pytest.importorskip("jsonschema")


def _state_doc(model, X):
    fw = model.forward(X)
    p = fw.filtered[-1]
    return {"schema": "regime-oracle.regime-state/1", "generated_at": "2026-12-01T00:00:00+00:00", "package_version": "1.0.0",
            "model_version": "regime-oracle-1.0.0", "code_commit": None, "repository": "x", "experiment_id": "test",
            "main_spec": "EQ1-G2", "as_of": "2026-11-25",
            "states": {"EQ1-G2": {"spec_id": "EQ1-G2", "as_of": "2026-11-25", "n_states": 2, "kind": "test",
                                  "probabilities": [{"state": k, "label": f"S{k}", "probability": float(p[k]),
                                                     "equity_vol_ann_pct": float(np.sqrt(model.emission.covars[k, 0, 0] * 252)),
                                                     "equity_mean_ann_pct": float(model.emission.means[k, 0] * 252),
                                                     "expected_duration_days": float(model.expected_durations()[k]),
                                                     "is_stress": bool(k == 1)} for k in range(2)],
                                  "stress_probability": float(p[1]),
                                  "forecast_state_probabilities": {"1": (p @ model.transmat_).tolist()},
                                  "transmat": model.transmat_.tolist(), "inputs_missing_on_last_day": []}},
            "data_provenance": [{"series": "SPY", "source": "yahoo", "symbol": "SPY", "license": "vendor",
                                 "availability_rule": "same_day", "first": "1993-01-29", "last": "2026-11-25",
                                 "fetched_at": "2026-11-27T14:49:19+00:00", "sha256": "0" * 64, "name": "SPY"}]}


@pytest.fixture
def exports(tmp_path, three_state_model, rng):
    X, _ = three_state_model.sample(600, rng)
    m = gaussian_hmm(2, 1, n_init=1, random_state=0).fit(X)
    (tmp_path / "models").mkdir()
    (tmp_path / "regime_state_latest.json").write_text(json.dumps(_state_doc(m, X)))
    (tmp_path / "models" / "EQ1-G2.json").write_text(json.dumps({"schema": "regime-oracle.model/1", "spec_id": "EQ1-G2",
                                                               "model": m.to_dict()}))
    (tmp_path / "experiments.json").write_text(json.dumps({
        "schema": "regime-oracle.experiments/1", "generated_at": "2026-12-01T00:00:00+00:00", "model_version": "x",
        "phase": "final", "preregistration": "docs/PREREGISTRATION.md",
        "rows": [{"experiment_id": "E1-x", "question": "Q1 persistence", "primary": True, "metric": "m", "estimate": 0.1,
                  "t_stat": 8.0, "p_value": 1e-9, "verdict": "supported", "period": "test", "oos": True}]}))
    (tmp_path / "index.json").write_text(json.dumps({"generated_at": "2026-12-01", "model_version": "x", "files": []}))
    (tmp_path / "regime_history_EQ1-G2_realtime.csv").write_text("date,spec_id,p_0,p_1\n2026-11-24,EQ1-G2,0.9,0.1\n2026-11-25,EQ1-G2,0.8,0.2\n")
    return tmp_path, m, X


def test_documents_match_schemas(exports):
    path, *_ = exports
    for doc, schema in (("regime_state_latest.json", "regime-state.schema.json"), ("experiments.json", "experiments.schema.json")):
        jsonschema.validate(json.loads((path / doc).read_text()), json.loads((ROOT / "schemas" / schema).read_text()))


def test_api_endpoints(exports):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from regime_oracle.api import create_app
    path, m, X = exports
    c = TestClient(create_app(path))
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/v1/regime/current").json()["main_spec"] == "EQ1-G2"
    h = c.get("/v1/regime/history", params={"spec_id": "EQ1-G2", "kind": "realtime", "start": "2026-11-25"}).json()
    assert h["n"] == 1 and h["rows"][0]["p_1"] == "0.2"
    assert c.get("/v1/experiments", params={"primary_only": True}).json()["rows"][0]["verdict"] == "supported"
    # online filter endpoint reproduces the batch filter from the stationary prior
    obs = X[-20:, 0].tolist()
    r = c.post("/v1/filter", json={"spec_id": "EQ1-G2", "observations": [[v] for v in obs]}).json()
    fw = m.forward(np.asarray(obs)[:, None], startprob=m.stationary())
    np.testing.assert_allclose(r["results"][-1]["filtered"], fw.filtered[-1], atol=1e-10)
    # a missing input is marginalised (prediction carried forward)
    r2 = c.post("/v1/filter", json={"spec_id": "EQ1-G2", "observations": [[obs[0]], [None]]}).json()
    np.testing.assert_allclose(r2["results"][1]["filtered"], r2["results"][0]["predicted_next"], atol=1e-12)
    assert c.post("/v1/filter", json={"spec_id": "nope", "observations": [[0.1]]}).status_code == 404
    assert c.post("/v1/filter", json={"spec_id": "EQ1-G2", "observations": [[0.1, 0.2]]}).status_code == 400


def test_web_bundle_policy_refuses_raw_series():
    assert_policy({"meta": {}, "current": {"x": {"probabilities_today": [0.5, 0.5]}}})
    with pytest.raises(ValueError):
        assert_policy({"leak": {"SPY_ret": [0.1, 0.2]}})
    with pytest.raises(ValueError):
        assert_policy({"rows": [{"close": 101.2}]})


def test_rts_manifest_and_bundle_if_built():
    """When the exports have been built locally, check the platform files are well formed (skipped in CI)."""
    rts = ROOT / "rts.yaml"
    exp = ROOT / "results" / "exports" / "experiments.json"
    if not rts.exists() or not exp.exists():
        pytest.skip("exports not built")
    import yaml
    man = yaml.safe_load(rts.read_text())
    assert man["category"] == "quant_trading" and man["name"]
    jsonschema.validate(json.loads(exp.read_text()), json.loads((ROOT / "schemas" / "experiments.schema.json").read_text()))
    state = ROOT / "results" / "exports" / "regime_state_latest.json"
    jsonschema.validate(json.loads(state.read_text()), json.loads((ROOT / "schemas" / "regime-state.schema.json").read_text()))
    bundle = ROOT / "web" / "data" / "bundle.json"
    if bundle.exists():
        assert_policy(json.loads(bundle.read_text()))
