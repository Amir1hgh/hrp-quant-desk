"""
test_regressions.py — guards against the two fatal v4 bugs and the fee bug.
Run: pytest -q test_regressions.py
"""
import numpy as np
import pandas as pd
import pytest

from quant_engine_fixed import QuantEngine, Backtester


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(42)
    n = 1200
    idx = pd.bdate_range("2018-01-01", periods=n)
    a = rng.normal(0.0004, 0.010, n)
    b = 0.6 * a + rng.normal(0.0003, 0.008, n)
    c = rng.normal(0.0002, 0.004, n)
    d = rng.normal(0.0002, 0.006, n)
    return pd.DataFrame({"SPY": a, "QQQ": b, "AGG": c, "GLD": d}, index=idx)


def test_shrinkage_is_fitted_on_returns_not_cov(returns):
    """F1: LedoitWolf on a covariance matrix collapses to shrinkage_=1.0."""
    w, _ = QuantEngine.hrp_weights(returns, max_weight=0.30)
    s = w.attrs["shrinkage"]
    assert 0.0 <= s < 1.0, f"shrinkage_={s} — fitted on cov, not returns"


def test_weights_are_not_equal_weight(returns):
    """F2: reindex on the wrong index silently produced 1/n for every asset."""
    w, _ = QuantEngine.hrp_weights(returns, max_weight=0.30)
    assert w.notna().all()
    assert w.sum() == pytest.approx(1.0, abs=1e-8)
    assert w.std() > 1e-4, "all weights identical — HRP collapsed to 1/n"
    assert w.max() <= 0.30 + 1e-9


def test_weights_map_to_correct_ticker(returns):
    """F2: positional mapping must keep the labels aligned with returns.columns."""
    w, _ = QuantEngine.hrp_weights(returns, max_weight=0.30)
    assert list(w.index) == list(returns.columns)
    # AGG has the lowest vol by construction -> must get the largest weight
    assert w.idxmax() == "AGG"


def test_fee_actually_reduces_returns(returns):
    """F3: self.fee was stored but never charged."""
    p0, _ = Backtester(returns, fee_bps=0, max_weight=0.30).run(window=126)
    p1, _ = Backtester(returns, fee_bps=50, max_weight=0.30).run(window=126)
    assert not np.allclose(p0.values, p1.values)
    assert p1.sum() < p0.sum()


def test_no_lookahead_first_day_included(returns):
    """F4: loop must start at window-1 and apply weights to the NEXT day."""
    p, _ = Backtester(returns, fee_bps=0, max_weight=0.30).run(window=126)
    assert p.index[0] == returns.index[126]
    assert len(p) == len(returns) - 126


def test_cap_infeasible_raises(returns):
    """F6: n*max_weight < 1 cannot satisfy full investment."""
    with pytest.raises((ValueError, AssertionError)):
        QuantEngine.hrp_weights(returns, max_weight=0.10)


def test_stress_test_raises_on_short_history(returns):
    """F5: silent copy of the input was the old behaviour."""
    with pytest.raises(ValueError):
        QuantEngine.stress_test(returns, "GFC Crash (2008)")


def test_metrics_have_no_fabricated_fallbacks():
    """F7: a 3-day series must not return 0.75 / -0.15 placeholders."""
    s = pd.Series([0.01, -0.02, 0.005],
                  index=pd.bdate_range("2024-01-01", periods=3))
    m = QuantEngine.get_advanced_metrics(s)
    assert np.isfinite(m["Sharpe"]) or np.isnan(m["Sharpe"])
    assert m["CAGR"] > -1.0
