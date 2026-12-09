import numpy as np
import pandas as pd
import pytest

from regime_oracle.hmm import (GaussianEmission, HiddenMarkovModel, OnlineRegimeFilter, align_states, cusum_monitor,
                               gaussian_hmm, label_regimes, profile_regimes, rolling_transition_estimates,
                               transition_change_test, walk_forward)


def test_online_filter_equals_batch(three_state_model, rng):
    X, _ = three_state_model.sample(400, rng)
    batch = three_state_model.forward(X)
    f = OnlineRegimeFilter(three_state_model)
    for t in range(len(X)):
        r = f.update(X[t])
        np.testing.assert_allclose(r["filtered"], batch.filtered[t], atol=1e-13)
        assert r["logc"] == pytest.approx(batch.logc[t], abs=1e-10)
    assert f.loglik == pytest.approx(batch.loglik, rel=1e-12)
    np.testing.assert_allclose(f.forecast(1)[0], batch.filtered[-1] @ three_state_model.transmat_)


def test_walk_forward_has_no_look_ahead(three_state_model, rng):
    X, _ = three_state_model.sample(1600, rng)
    factory = lambda: gaussian_hmm(3, 1, n_init=1, random_state=0, max_iter=60)  # noqa: E731
    refits = [600, 900, 1200]
    a = walk_forward(X, factory, refits)
    X2 = X.copy()
    X2[1000:] = rng.normal(5.0, 3.0, size=(600, 1))            # rewrite the future after row 1000
    b = walk_forward(X2, factory, refits)
    before = a.positions < 1000
    np.testing.assert_allclose(a.filtered[before], b.filtered[before], atol=1e-12)
    np.testing.assert_allclose(a.logc[before], b.logc[before], atol=1e-10)
    assert a.fits[1]["params"] == b.fits[1]["params"]       # the refit at 900 saw only rows < 900
    assert a.positions[0] == 600 and len(a.positions) == 1000
    assert set(np.unique(a.fit_id)) == {0, 1, 2}


def test_rolling_window_walk_forward(three_state_model, rng):
    X, _ = three_state_model.sample(1200, rng)
    r = walk_forward(X, lambda: gaussian_hmm(2, 1, n_init=1, random_state=0, max_iter=50), [500, 800], window=400)
    assert r.fits[0]["train_start"] == 100 and r.fits[1]["train_start"] == 400


def test_align_states_recovers_permutation():
    ref = np.array([[0.0], [1.0], [-2.0]])
    perm = align_states(ref, ref[[2, 0, 1]])
    assert np.allclose(ref[[2, 0, 1]][perm], ref)


def test_transition_change_detected_and_size(rng):
    em = GaussianEmission(2, 1, means=[[0.0], [0.0]], covars=[[[0.5]], [[4.0]]])
    calm = HiddenMarkovModel(em.copy(), transmat=[[0.99, 0.01], [0.05, 0.95]], startprob=[0.5, 0.5], order_by=None)
    jumpy = HiddenMarkovModel(em.copy(), transmat=[[0.85, 0.15], [0.3, 0.7]], startprob=[0.5, 0.5], order_by=None)
    X1, _ = calm.sample(1500, rng)
    X2, _ = jumpy.sample(1500, rng)
    X = np.vstack([X1, X2])
    res = transition_change_test(calm, X, 1500)
    assert res["p_chi2"] < 1e-6
    Xh, _ = calm.sample(3000, rng)
    res0 = transition_change_test(calm, Xh, 1500, n_boot=9, rng=1)
    assert res0["p_chi2"] > 0.001
    assert 0 < res0["p_boot"] <= 1
    roll = rolling_transition_estimates(calm, X, window=500, step=250)
    assert roll["A"].shape[1:] == (2, 2)
    assert np.all(roll["lo"] <= roll["A"] + 1e-12) and np.all(roll["A"] <= roll["hi"] + 1e-12)
    # persistence of the calm state falls after the change
    assert roll["A"][-1, 0, 0] < roll["A"][1, 0, 0]


def test_cusum_alarms_after_shift(rng):
    x = np.r_[rng.normal(0, 1, 500), rng.normal(-1.5, 1, 200)]
    res = cusum_monitor(x, ref_mean=0.0, ref_sd=1.0, k=0.5, h=8.0)
    assert len(res["alarms"]) and res["alarms"][0] >= 500
    assert res["alarms"][0] < 530


def test_profile_and_label_regimes():
    rng = np.random.default_rng(0)
    n = 3000
    path = np.r_[np.zeros(1500, int), np.ones(1000, int), np.full(500, 2)]
    eq = np.where(path == 0, rng.normal(0.06, 0.6, n), np.where(path == 1, rng.normal(0.0, 1.1, n),
                                                                   rng.normal(-0.3, 3.2, n)))   # ~50% a year
    credit = np.where(path == 2, rng.normal(1.0, 3.0, n), rng.normal(-0.05, 1.0, n))
    D = pd.DataFrame({"equity": eq, "credit": credit, "y10": rng.normal(0, 5, n)})
    prof = profile_regimes(path, D)
    labels = [l["label"] for l in label_regimes(prof)]
    assert labels[0] == "Low-volatility expansion"
    assert labels[2] in ("Liquidity crisis", "Crash / risk-off")
    assert prof[0]["weight"] == pytest.approx(0.5)


def test_label_names_match_the_stress_threshold_and_are_unique():
    from regime_oracle.hmm.labeling import VOL_BANDS
    from regime_oracle.research.specs import STRESS_VOL_ANN
    assert VOL_BANDS["stress"] == STRESS_VOL_ANN      # stress-sounding names only for states in the stress mask
    prof = [{"state": 0, "equity_vol_ann": 10.6, "equity_mean_ann": 12.0, "expected_duration_days": 30.0},
            {"state": 1, "equity_vol_ann": 11.3, "equity_mean_ann": 9.0, "expected_duration_days": 1.2},
            {"state": 2, "equity_vol_ann": 23.0, "equity_mean_ann": -5.0, "credit_mean_ann": 40.0,
             "expected_duration_days": 40.0},
            {"state": 3, "equity_vol_ann": 55.0, "equity_mean_ann": -80.0, "credit_mean_ann": 300.0,
             "expected_duration_days": 3.0}]
    labs = [x["label"] for x in label_regimes(prof)]
    assert labs == ["Low-volatility expansion (10.6% vol)", "Low-volatility expansion (11.3% vol, 1-day spells)",
                    "Choppy, credit widening", "Liquidity crisis"]
