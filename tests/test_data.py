import json

import numpy as np
import pandas as pd
import pytest

from regime_oracle.data import DataStore, asof_align, availability_dates, build_daily_panel, synthetic_panel
from regime_oracle.data.sources import parse_fred_csv, parse_french_csv, parse_yahoo_json


def cal(start="2026-01-01", periods=40):
    return pd.bdate_range(start, periods=periods)


def test_availability_rules():
    c = cal()
    obs = pd.DatetimeIndex(["2026-01-07", "2026-01-09"])            # Wednesday, Friday
    assert list(availability_dates(obs, "same_day", c).date.astype(str)) == ["2026-01-07", "2026-01-09"]
    assert list(availability_dates(obs, "next_day", c).date.astype(str)) == ["2026-01-08", "2026-01-12"]
    # weekly H.10-style release: Monday of the following week
    assert list(availability_dates(obs, "weekly_mon", c).date.astype(str)) == ["2026-01-12", "2026-01-12"]
    assert list(availability_dates(obs, "weekly_wed", c).date.astype(str)) == ["2026-01-14", "2026-01-14"]
    # a value dated on a non-trading day becomes available on the next trading day
    assert str(availability_dates(pd.DatetimeIndex(["2026-01-10"]), "same_day", c)[0].date()) == "2026-01-12"


def test_asof_align_weekly_release_keeps_latest_observation():
    c = cal()
    obs = pd.Series(np.arange(10.0), index=pd.bdate_range("2026-01-05", periods=10))     # two weeks of daily values
    al = asof_align(obs, "weekly_mon", c)
    # nothing known before the first release on Monday 2026-01-12, then Friday's value (4.0)
    assert np.isnan(al.loc["2026-01-09", "value"])
    assert al.loc["2026-01-12", "value"] == 4.0
    assert al.loc["2026-01-16", "value"] == 4.0                     # still last week's Friday
    assert al.loc["2026-01-19", "value"] == 9.0
    assert al.loc["2026-01-16", "stale_days"] == 7.0


def test_asof_align_never_uses_future_values():
    c = cal(periods=60)
    rng = np.random.default_rng(0)
    obs = pd.Series(rng.normal(size=60), index=c)
    for rule in ("same_day", "next_day", "weekly_mon", "weekly_wed"):
        al = asof_align(obs, rule, c)
        ok = al["obs_date"].notna()
        assert (pd.DatetimeIndex(al.loc[ok, "obs_date"]) <= al.index[ok]).all()
        if rule != "same_day":
            assert (pd.DatetimeIndex(al.loc[ok, "obs_date"]) < al.index[ok]).all()


def test_parse_yahoo_drops_open_session():
    ts = [1764167400, 1764253800, 1764340200]       # three sessions (13:30 UTC opens)
    js = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York",
                                          "currentTradingPeriod": {"regular": {"start": 1764340200, "end": 1764363600}}},
                                 "timestamp": ts,
                                 "indicators": {"quote": [{"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3],
                                                           "close": [10.0, 11.0, 12.0], "volume": [5, 5, 5]}],
                                                "adjclose": [{"adjclose": [9.0, 9.9, None]}]}}]}}
    during = parse_yahoo_json(js, now=1764345000)                   # mid-session of the third day
    assert len(during) == 2
    after = parse_yahoo_json(js, now=1764363600 + 3600)
    assert len(after) == 3
    assert after["adjclose"].iloc[-1] == pytest.approx(12.0 * 0.9)   # last adjclose filled with the ratio


def test_parse_fred_and_french():
    f = parse_fred_csv("observation_date,DGS10\n2026-01-02,4.1\n2026-01-05,\n2026-01-06,4.2\n")
    assert f["value"].tolist() == [4.1, 4.2]
    text = ("This file was created ...\n\n,Mkt-RF,SMB,HML,RF\n19260701,    0.09,   -0.25,   -0.27,    0.01\n"
            "19260702,    0.45,   -0.33,   -0.06,    0.01\n\n Copyright\n")
    fr = parse_french_csv(text)
    assert list(fr.columns) == ["date", "Mkt-RF", "SMB", "HML", "RF"]
    assert fr["Mkt-RF"].tolist() == [0.09, 0.45]


class _Resp:
    def __init__(self, status, text="", ctype="text/html"):
        self.status_code, self.text, self.headers = status, text, {"Content-Type": ctype}

    def json(self):
        return json.loads(self.text)


class _Session:
    """Answers GETs from a list (an exception in the list is raised) and records the URLs asked for."""
    def __init__(self, answers):
        self.answers, self.urls = list(answers), []

    def get(self, url, headers=None, timeout=None):
        self.urls.append(url)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def test_fred_api_key_is_used_and_never_shown(monkeypatch):
    """With FRED_API_KEY set the official API is used; the key reaches FRED and appears in no returned URL or error.
    A refusal (HTTP 403) is retried; without a key the public CSV is used."""
    import requests

    from regime_oracle.data import sources
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setenv("FRED_API_KEY", "k3y-secret")
    obs = {"observations": [{"date": "2026-12-16", "value": "20.1"}, {"date": "2026-12-17", "value": "."},
                            {"date": "2026-12-18", "value": "19.5"}]}
    s = _Session([_Resp(403), _Resp(200, json.dumps(obs), "application/json")])
    df, url = sources.fetch_fred("VIXCLS", session=s)
    assert df["value"].tolist() == [20.1, 19.5] and str(df["date"].iloc[-1].date()) == "2026-12-18"
    assert all(u.startswith("https://api.stlouisfed.org/fred/series/observations?series_id=VIXCLS&") for u in s.urls)
    assert s.urls[-1].endswith("api_key=k3y-secret") and url.endswith("api_key=REDACTED") and len(s.urls) == 2
    # an API error keeps FRED's message; a network error that quotes the URL is redacted
    msg = {"error_code": 400, "error_message": "The value for variable api_key is not registered."}
    bad = _Resp(400, json.dumps(msg), "application/json")
    with pytest.raises(RuntimeError) as e:
        sources.fetch_fred("VIXCLS", session=_Session([bad]))
    assert "HTTP 400" in str(e.value) and "not registered" in str(e.value) and "k3y-secret" not in str(e.value)
    net = requests.ConnectionError("Max retries exceeded with url: "
                                   "/fred/series/observations?series_id=X&api_key=k3y-secret")
    with pytest.raises(RuntimeError) as e:
        sources.fetch_fred("X", session=_Session([net, net, net]))
    assert "k3y-secret" not in str(e.value) and "api_key=REDACTED" in str(e.value)
    monkeypatch.delenv("FRED_API_KEY")
    s = _Session([_Resp(403), _Resp(200, "observation_date,VIXCLS\n2026-12-18,19.5\n", "text/csv")])
    df, url = sources.fetch_fred("VIXCLS", session=s)
    assert url == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS" and df["value"].tolist() == [19.5]


def test_fetch_all_gives_failed_fred_series_one_more_try(tmp_path, monkeypatch):
    import regime_oracle.data as data
    calls = []

    def fake_fred(symbol, tries=3):
        calls.append((symbol, tries))
        if symbol == "BAD" or (symbol == "FLAKY" and calls.count(("FLAKY", 3)) == 1 and tries == 3):
            raise RuntimeError(f"download failed: {symbol}: HTTP 403")
        return pd.DataFrame({"date": pd.to_datetime(["2026-12-17", "2026-12-18"]), "value": [1.0, 2.0]}), f"u/{symbol}"

    monkeypatch.setattr(data, "fetch_fred", fake_fred)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    cfg = {"series": {k: {"source": "fred", "symbol": k} for k in ("OK", "FLAKY", "BAD")}}
    res = data.fetch_all(DataStore(tmp_path), cfg, log=lambda m: None)
    assert res["OK"]["rows"] == 2 and res["FLAKY"]["last"] == "2026-12-18" and res["BAD"].startswith("ERROR")
    assert calls == [("OK", 3), ("FLAKY", 3), ("BAD", 3), ("FLAKY", 1), ("BAD", 1)]


def test_panel_marks_unpublished_changes_missing(tmp_path):
    """After a series' last observation, its changes are unknown (NaN), not zero."""
    store = DataStore(tmp_path)
    days = pd.bdate_range("2020-01-01", periods=30)
    spy = pd.DataFrame({"date": days, "open": 1, "high": 1, "low": 1, "close": np.linspace(100, 110, 30),
                        "adjclose": np.linspace(100, 110, 30), "volume": 1})
    y10 = pd.DataFrame({"date": days[:27], "value": np.linspace(4.0, 4.5, 27)})
    cfg = {"calendar_series": "SPY", "series": {
        "SPY": {"source": "yahoo", "symbol": "SPY", "field": "adjclose", "kind": "price", "license": "vendor",
                "lag": "same_day"},
        "UST10Y": {"source": "fred", "symbol": "DGS10", "kind": "level", "license": "open", "lag": "same_day",
                   "group": "rates"}}}
    store.save_raw("SPY", cfg["series"]["SPY"], spy, "x")
    store.save_raw("UST10Y", cfg["series"]["UST10Y"], y10, "x")
    P = build_daily_panel(store, cfg, start="2020-01-01")
    assert P["UST10Y_bp"].iloc[-3:].isna().all()
    assert P["UST10Y_bp"].iloc[1:27].notna().all()
    man = json.loads((tmp_path / "raw" / "manifest.json").read_text())
    assert len(man["SPY"]["sha256"]) == 64 and man["UST10Y"]["license"] == "open"


def test_breadth6_features_are_derived_from_same_day_closes():
    from regime_oracle.data import feature_matrix
    from regime_oracle.data.panel import SECTORS9
    rng = np.random.default_rng(3)
    idx = cal(periods=12)
    P = pd.DataFrame(rng.normal(0.0, 1.0, (12, 5)), index=idx,
                     columns=["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp", "RSP_ret"])
    sec = pd.DataFrame(rng.normal(0.0, 1.0, (12, 9)), index=idx, columns=[f"{s}_ret" for s in SECTORS9])
    sec.iloc[0, 3] = np.nan            # a missing sector return must drop that row, not shrink the cross-section
    sec.iloc[5, :] = 0.25              # identical sector returns: dispersion 0, clipped at 1e-3 before the log
    X = feature_matrix(pd.concat([P, sec], axis=1), "BREADTH6")
    assert list(X.columns) == ["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp", "EW_SPREAD", "SECTOR_LOGDISP"]
    assert X.index[0] == idx[1]        # leading incomplete row trimmed
    np.testing.assert_allclose(X["EW_SPREAD"], 3.0 * (P["RSP_ret"] - P["SPY_ret"]).iloc[1:])
    np.testing.assert_allclose(X["SECTOR_LOGDISP"], 2.0 * np.log(sec.std(axis=1, ddof=1).clip(lower=1e-3)).iloc[1:])
    assert X["SECTOR_LOGDISP"].loc[idx[5]] == pytest.approx(2.0 * np.log(1e-3))
    np.testing.assert_allclose(X["VIX_dlog"], 0.2 * P["VIX_dlog"].iloc[1:])


def test_synthetic_panel_shapes():
    P, s = synthetic_panel(800, seed=1)
    assert len(P) == 800 and set(np.unique(s)) <= {0, 1, 2}
    assert {"SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp", "IEF_ret", "cash_ret"} <= set(P.columns)
    # crisis days are more volatile than calm days
    assert P["SPY_ret"][s == 2].std() > 3 * P["SPY_ret"][s == 0].std()
