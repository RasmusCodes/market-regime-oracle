"""The live continuation of the walk-forward: monthly refits, no look-ahead, append-only ledger, file formats."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from regime_oracle import live
from regime_oracle.data import feature_matrix, synthetic_panel
from regime_oracle.export.web import assert_policy
from regime_oracle.research.specs import get_spec

SPECS = ("CORE4-G2", "EQ1-G2")
REG_END = "2019-01-31"


def _panel():
    P, _ = synthetic_panel(1700, seed=11, start="2013-01-01")        # business days to mid-2019
    return P.loc[:"2019-03-15"]


def _seed_state(P) -> dict:
    """A state like `live init` writes: the registered run's last refit (first trading day of January 2019)."""
    st = {"schema": "regime-oracle.live-state/1", "registered_end": REG_END, "specs": {}}
    for sid in SPECS:
        spec = get_spec(sid)
        X = feature_matrix(P, spec.features)
        p = int(np.searchsorted(X.index.values, np.datetime64("2019-01-02")))
        m = spec.make(n_init=2, seed=0).fit(X.to_numpy(float)[:p])
        spec.canonical_order(m)
        st["specs"][sid] = {"fits": [{"refit_index": 10, "date": str(X.index[p].date()), "train_start": "2013-01-01",
                                      "train_end": str(X.index[p - 1].date()), "loglik": 0.0, "n_iter": 0,
                                      "converged": True, "params": m.to_dict(), "source": "test seed"}]}
    return st


def test_monthly_refits_and_segments():
    P = _panel()
    st = _seed_state(P)
    res = live.update_specs(P, st, log=lambda m: None)
    for sid in SPECS:
        fits = st["specs"][sid]["fits"]
        assert [f["date"] for f in fits] == ["2019-01-02", "2019-02-01", "2019-03-01"]
        assert [f["refit_index"] for f in fits] == [10, 11, 12]
        assert [f.get("full_restarts") for f in fits[1:]] == [False, True]      # 12 % 12 == 0
        assert all(f["train_end"] < f["date"] for f in fits)                  # trained on earlier rows only
        rows = res[sid]["rows"]
        assert str(rows[0]["date"].date()) == "2019-02-01" and str(rows[-1]["date"].date()) == "2019-03-15"
        for r in rows:
            assert r["fit_date"] == ("2019-02-01" if r["date"] < pd.Timestamp("2019-03-01") else "2019-03-01")
            assert r["filtered"].sum() == pytest.approx(1.0)
            assert 0.0 <= r["stress"] <= 1.0
        assert set(res[sid]["forecast"]) == {"1", "5", "21", "63"}
        assert all(len(f["labels"]) == 2 for f in fits)


def test_no_look_ahead():
    """Changing data after a date cannot change any reading on or before it."""
    P = _panel()
    seed = _seed_state(P)
    a = live.update_specs(P, copy.deepcopy(seed), log=lambda m: None)
    Q = P.copy()
    Q.loc["2019-02-15":, :] = Q.loc["2019-02-15":, :].to_numpy() * 3.0 + 1.0
    b = live.update_specs(Q, copy.deepcopy(seed), log=lambda m: None)
    for sid in SPECS:
        ra = [r for r in a[sid]["rows"] if r["date"] < pd.Timestamp("2019-02-15")]
        rb = [r for r in b[sid]["rows"] if r["date"] < pd.Timestamp("2019-02-15")]
        assert len(ra) == len(rb) > 5
        for x, y in zip(ra, rb):
            np.testing.assert_allclose(x["filtered"], y["filtered"], rtol=0, atol=1e-12)


def test_refresh_files_and_append_only_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("REGIME_ORACLE_LIVE_DATA", str(tmp_path / "data" / "live"))
    P = _panel()
    st = _seed_state(P)
    (tmp_path / "results" / "live").mkdir(parents=True)
    (tmp_path / "results" / "live" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    s1 = live.refresh(root=tmp_path, panel=P.loc[:"2019-02-12"], log=lambda m: None)
    assert s1["ok"] and s1["as_of"] == "2019-02-12" and s1["ledger_rows_added"] == 2 * 8
    ledger = (tmp_path / "results" / "live" / "ledger.csv").read_text(encoding="utf-8").splitlines()
    # a second run with revised history must not rewrite recorded rows, only append new closes
    Q = P.copy()
    Q.loc["2019-02-05":, "SPY_ret"] += 0.5
    s2 = live.refresh(root=tmp_path, panel=Q, log=lambda m: None)
    assert s2["ledger_rows_added"] == 2 * (len(Q.loc["2019-02-13":]))
    after = (tmp_path / "results" / "live" / "ledger.csv").read_text(encoding="utf-8").splitlines()
    assert after[:len(ledger)] == ledger
    lj = json.loads((tmp_path / "results" / "live" / "live.json").read_text(encoding="utf-8"))
    assert lj["schema"] == live.LIVE_SCHEMA and lj["registered_end"] == REG_END
    assert set(lj["specs"]) == set(SPECS) and lj["as_of"] == str(Q.index[-1].date())
    assert lj["history"]["dates"][0] == "2019-02-01"
    assert all(len(v["stress"]) == len(lj["history"]["dates"]) for v in lj["history"]["specs"].values())
    assert_policy(lj)
    state = json.loads((tmp_path / "results" / "exports" / "regime_state_latest.json").read_text(encoding="utf-8"))
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((live.project_root() / "schemas" / "regime-state.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(state, schema)
    _check_api(tmp_path, lj, state)


def _check_api(root, lj, state):
    """The HTTP API serves what the live run wrote."""
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return
    from regime_oracle.api import create_app
    reg = dict(state, as_of=REG_END, experiment_id="ADV_current-final")
    (root / "results" / "exports" / "regime_state_registered.json").write_text(json.dumps(reg), encoding="utf-8")
    c = TestClient(create_app(root / "results" / "exports"))
    assert c.get("/v1/regime/current").json()["as_of"] == lj["as_of"]
    assert c.get("/v1/regime/registered").json()["as_of"] == REG_END
    assert c.get("/v1/live").json()["schema"] == live.LIVE_SCHEMA
    led = c.get("/v1/live/ledger", params={"spec_id": "EQ1-G2", "start": "2019-03-01"}).json()
    assert led["n"] == len(lj["history"]["dates"]) - lj["history"]["dates"].index("2019-03-01")
    assert all(r["spec_id"] == "EQ1-G2" and r["as_of"] >= "2019-03-01" for r in led["rows"])
    h = c.get("/v1/regime/history", params={"spec_id": "CORE4-G2", "kind": "live", "end": "2019-02-08"}).json()
    assert h["n"] == 6 and h["rows"][-1]["date"] == "2019-02-08" and h["rows"][0]["kind"] == "filtered_live"
    assert c.get("/v1/regime/history", params={"spec_id": "CORE4-G2", "kind": "bogus"}).status_code == 400
    assert c.get("/v1/regime/history", params={"spec_id": "FF1-G2", "kind": "live"}).status_code == 404


def _sh(cwd, *args):
    import subprocess
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_commit_message_says_when_no_close_was_added(tmp_path):
    d = tmp_path / "results" / "live"
    d.mkdir(parents=True)
    (d / "live.json").write_text(json.dumps({"as_of": "2019-02-01", "main_spec": "X",
                                             "specs": {"X": {"stress_probability": 0.2}}}))
    assert live._commit_message(tmp_path) == "Live regime reading 2019-02-01 (X stress 20%)"
    (d / "last_run.json").write_text(json.dumps({"ledger_rows_added": 4}))
    assert live._commit_message(tmp_path) == "Live regime reading 2019-02-01 (X stress 20%)"
    (d / "last_run.json").write_text(json.dumps({"ledger_rows_added": 0}))
    assert live._commit_message(tmp_path) == "Live data refresh, no new close (latest reading 2019-02-01)"


def test_commit_and_push_touches_only_live_files(tmp_path):
    """The scheduled job commits only the live files, refuses to publish other local work, and recovers from a
    push that failed on an earlier day."""
    import shutil
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    _sh(tmp_path, "init", "--bare", "-b", "main", str(remote))
    _sh(tmp_path, "init", "-b", "main", str(work))
    for k, v in (("user.name", "t"), ("user.email", "t@example.invalid"), ("core.autocrlf", "false"),
                 ("commit.gpgsign", "false")):
        _sh(work, "config", k, v)
    (work / "results" / "live").mkdir(parents=True)
    (work / "notes.txt").write_text("v1\n")
    (work / "results" / "live" / "live.json").write_text(json.dumps({"as_of": "2019-01-31", "main_spec": "X",
                                                                    "specs": {"X": {"stress_probability": 0.1}}}))
    _sh(work, "add", "-A")
    _sh(work, "commit", "-m", "init")
    _sh(work, "remote", "add", "origin", str(remote))
    _sh(work, "push", "-u", "origin", "main")
    # a live update plus an unrelated uncommitted edit: only the live file is committed and pushed
    (work / "results" / "live" / "live.json").write_text(json.dumps({"as_of": "2019-02-01", "main_spec": "X",
                                                                    "specs": {"X": {"stress_probability": 0.2}}}))
    (work / "results" / "live" / "realtime_X.csv").write_text("date,stress\n2019-02-01,0.2\n")
    (work / "notes.txt").write_text("v2 (work in progress)\n")
    r = live.commit_and_push(work)
    assert r["committed"] and r["pushed"], r
    assert sorted(r["files"]) == ["results/live/live.json", "results/live/realtime_X.csv"]
    assert _sh(work, "log", "-1", "--format=%s") == "Live regime reading 2019-02-01 (X stress 20%)"
    assert _sh(work, "rev-parse", "HEAD") == _sh(remote, "rev-parse", "main")
    assert "notes.txt" in _sh(work, "status", "--porcelain")                # the user's edit is untouched
    # nothing new: no commit
    assert live.commit_and_push(work) == {"committed": False, "reason": "no changes"}
    # an earlier live commit that never reached the remote is pushed with the next one
    (work / "results" / "live" / "live.json").write_text(json.dumps({"as_of": "2019-02-04", "main_spec": "X",
                                                                    "specs": {"X": {"stress_probability": 0.3}}}))
    assert live.commit_and_push(work, push=False)["committed"]
    (work / "results" / "live" / "live.json").write_text(json.dumps({"as_of": "2019-02-05", "main_spec": "X",
                                                                    "specs": {"X": {"stress_probability": 0.4}}}))
    r = live.commit_and_push(work)
    assert r["pushed"] and _sh(remote, "rev-list", "--count", "main") == "4"
    # unrelated local commits are never published by the job
    _sh(work, "commit", "-am", "my local work")
    (work / "results" / "live" / "live.json").write_text(json.dumps({"as_of": "2019-02-06", "main_spec": "X",
                                                                    "specs": {"X": {"stress_probability": 0.5}}}))
    r = live.commit_and_push(work)
    assert not r["committed"] and "unpushed work" in r["reason"]
    assert _sh(remote, "rev-list", "--count", "main") == "4"
