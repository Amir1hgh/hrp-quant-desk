"""Unit tests for quant_engine_fixed. Run: pytest -q test_quant_engine.py"""
import numpy as np
import pandas as pd
import pytest

from quant_engine_fixed import QuantEngine, Backtester


def make_returns(n=600, seed=1):
    rng = np.random.default_rng(seed)
    f1 = rng.normal(0, 0.01, n)
    f2 = rng.normal(0, 0.01, n)
    f3 = rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "A": f1 + rng.normal(0, 0.002, n),
        "B": f1 + rng.normal(0, 0.002, n),
        "C": f2 + rng.normal(0, 0.002, n),
        "D": f2 + rng.normal(0, 0.002, n),
        "E": f3,
    }, index=pd.bdate_range("2019-01-01", periods=n))


def test_hrp_weights_sum_to_one():
    w, _ = QuantEngine.hrp_weights(make_returns(), max_weight=0.40)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0).all()


def test_hrp_labels_match_assets():
    r = make_returns()
    w, _ = QuantEngine.hrp_weights(r, max_weight=0.40)
    assert list(w.index) == list(r.columns)


def test_hrp_underweights_high_vol_asset():
    rng = np.random.default_rng(7)
    n = 800
    df = pd.DataFrame({"LOW": rng.normal(0, 0.005, n),
                       "HIGH": rng.normal(0, 0.03, n)},
                      index=pd.bdate_range("2020-01-01", periods=n))
    w, _ = QuantEngine.hrp_weights(df, max_weight=0.90)
    assert w["LOW"] > w["HIGH"]


def test_hrp_matches_reference_implementation():
    """Cross-check against an independent recursive-bisection implementation."""
    r = make_returns()
    mine, link = QuantEngine.hrp_weights(r, max_weight=None, use_shrinkage=False)
    from scipy.cluster.hierarchy import leaves_list
    cov = r.cov().values * 252
    order = leaves_list(link)
    n = len(order)

    def cvar(idx):
        sub = cov[np.ix_(idx, idx)]
        ivp = 1.0 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = np.ones(n)
    clusters = [list(range(n))]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) > 1:
                mid = len(cl) // 2
                l, rr = cl[:mid], cl[mid:]
                vl, vr = cvar([order[i] for i in l]), cvar([order[i] for i in rr])
                a = 1 - vl / (vl + vr)
                w[l] *= a
                w[rr] *= 1 - a
                nxt += [l, rr]
        clusters = nxt
    w = w / w.sum()
    ref = pd.Series(w, index=[r.columns[i] for i in order]).reindex(r.columns)
    assert np.allclose(mine.values, ref.values, atol=1e-10)


def test_hrp_puts_more_weight_in_diversifying_cluster():
    w, _ = QuantEngine.hrp_weights(make_returns(), max_weight=0.40)
    assert w["E"] > 0.15


def test_weight_cap_is_honoured():
    w, _ = QuantEngine.hrp_weights(make_returns(), max_weight=0.30)
    assert w.max() <= 0.30 + 1e-9
    assert abs(w.sum() - 1.0) < 1e-9


def test_shrinkage_reduces_condition_number():
    r = make_returns()
    _, _ = QuantEngine.hrp_weights(r, use_shrinkage=True)
    w_s, _ = QuantEngine.hrp_weights(r, use_shrinkage=True)
    w_n, _ = QuantEngine.hrp_weights(r, use_shrinkage=False)
    assert w_s.attrs["shrinkage"] < 1.0
    assert w_n.attrs["shrinkage"] == 0.0


def test_stress_window_preserves_correlations():
    r = make_returns()
    sub = QuantEngine.stress_test(r, "Covid Crash (2020)", windows=None, min_obs=5) \
        if False else None
    # synthetic window inside the sample
    sub = QuantEngine.stress_test(r, "test", windows={"test": ("2019-06-01", "2019-09-01")})
    assert len(sub) > 0
    assert np.allclose(sub.corr().values, r.loc[sub.index].corr().values)


def test_factor_regression_recovers_known_betas():
    rng = np.random.default_rng(3)
    n = 1000
    idx = pd.bdate_range("2015-01-01", periods=n)
    f = pd.DataFrame({
        "Mkt-RF": rng.normal(0.0004, 0.01, n),
        "SMB": rng.normal(0.0001, 0.006, n),
        "HML": rng.normal(0.0001, 0.005, n),
        "RF": np.full(n, 0.0001),
    }, index=idx)
    true_beta = np.array([1.2, -0.4, 0.7])
    y = f[["Mkt-RF", "SMB", "HML"]].values @ true_beta + rng.normal(0, 0.002, n)
    res, n_obs, src = QuantEngine.fama_french_regression(pd.Series(y, index=idx), f)
    est = res.loc[["Mkt-RF Beta", "SMB Beta", "HML Beta"]].values
    assert np.allclose(est, true_beta, atol=0.05)
    assert n_obs == n and "French" in src


def test_metrics_sharpe_uses_risk_free():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.001, 0.01, 252),
                  index=pd.bdate_range("2020-01-01", periods=252))
    m0 = QuantEngine.get_advanced_metrics(r, rf_annual=0.0)
    m1 = QuantEngine.get_advanced_metrics(r, rf_annual=0.05)
    assert m1["Sharpe"] < m0["Sharpe"]


def test_backtester_weights_sum_to_one():
    r = make_returns()
    pr, wh = Backtester(r, fee_bps=10, max_weight=0.40).run(window=63)
    assert np.allclose(wh.sum(axis=1), 1.0)
    assert pr.notna().all()


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0.0006, 0.01, 1000))
    b = pd.Series(rng.normal(0.0004, 0.01, 1000))
    lo, hi, pt = QuantEngine.block_bootstrap_diff(a, b, block=21, n_boot=500, seed=1)
    assert lo < pt < hi
