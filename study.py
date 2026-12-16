"""
study.py — comparative study for the HRP engine.

Produces:
  1. 5-method comparison table (HRP, HRP+LW, MVO, MinVar, EW)
  2. Paired block-bootstrap 95% CI for Sharpe(method) - Sharpe(EW)
  3. Parameter sensitivity grid (window x rebalance_freq)
  4. Walk-forward out-of-sample test with in-sample parameter selection
  5. Turnover-aware cost model (fee + slippage by liquidity bucket)
  6. Diversification diagnostics (diversification ratio, effective N bets)

Run:  python study.py
Input: prices_5tickers.csv (adjusted close, 2015-01-02 .. )
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quant_engine_fixed import QuantEngine, Backtester

RF_ANNUAL = 0.04
MAX_W = 0.30
FEE_BPS = 10
WINDOW = 126
FREQ = 21

# liquidity buckets -> extra one-way slippage in bps
SLIPPAGE_BPS = {"SPY": 1, "QQQ": 1, "EFA": 2, "AGG": 1, "GLD": 2,
                "EEM": 4, "VNQ": 4, "DBC": 5, "BTC-USD": 15}


# ── optimisers ───────────────────────────────────────────────────────────────
def _bounds(n, max_w):
    return [(0.0, max_w)] * n


def _constraints():
    return [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]


def min_variance(cov, max_w=MAX_W):
    idx = cov.index if hasattr(cov, "index") else None
    n = cov.shape[0]
    w0 = np.repeat(1.0 / n, n)
    cov = np.asarray(cov, dtype=float)
    res = minimize(lambda w: w @ cov @ w, w0, method="SLSQP",
                   bounds=_bounds(n, max_w), constraints=_constraints(),
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"min_variance failed: {res.message}")
    return pd.Series(res.x, index=idx)


def mean_variance(mu, cov, max_w=MAX_W, risk_aversion=5.0):
    idx = cov.index if hasattr(cov, "index") else None
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    w0 = np.repeat(1.0 / n, n)
    obj = lambda w: -(w @ mu) + 0.5 * risk_aversion * (w @ cov @ w)
    res = minimize(obj, w0, method="SLSQP", bounds=_bounds(n, max_w),
                   constraints=_constraints(),
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"mean_variance failed: {res.message}")
    return pd.Series(res.x, index=idx)


# ── generic backtester (same timing/fee convention as Backtester) ────────────
def run_backtest(returns, weight_fn, window=WINDOW, freq=FREQ,
                 fee_bps=FEE_BPS, slippage=None, max_w=MAX_W):
    n = len(returns)
    fee = fee_bps / 10000.0
    slip = (slippage / 10000.0 if slippage is not None
            else pd.Series(0.0, index=returns.columns))
    port, dates, wlist = [], [], []
    cur, since = None, 0
    for i in range(window - 1, n - 1):
        if cur is None or since >= freq:
            hist = returns.iloc[i - window + 1: i + 1]
            new_w = weight_fn(hist)
            if cur is None:
                cost = 0.0
            else:
                turn = (new_w - cur).abs()
                cost = float((turn * (fee + slip.loc[new_w.index])).sum())
            cur, since = new_w, 0
        else:
            cost = 0.0
        port.append(float(returns.iloc[i + 1].values @ cur.values) - cost)
        dates.append(returns.index[i + 1])
        wlist.append(cur.values)
        since += 1
    return pd.Series(port, index=dates), pd.DataFrame(
        wlist, index=dates, columns=returns.columns)


def hrp_fn(use_shrinkage):
    def f(hist):
        w, _ = QuantEngine.hrp_weights(hist, max_weight=MAX_W,
                                       use_shrinkage=use_shrinkage)
        return w
    return f


def mvo_fn(hist):
    return mean_variance(hist.mean() * 252, hist.cov() * 252, MAX_W)


def minvar_fn(hist):
    return min_variance(hist.cov() * 252, MAX_W)


def ew_fn(hist):
    return pd.Series(1.0 / hist.shape[1], index=hist.columns)


# ── diversification diagnostics ──────────────────────────────────────────────
def diversification_stats(w, cov):
    w = np.asarray(w, dtype=float)
    port_vol = np.sqrt(w @ cov @ w)
    wavg_vol = float(w @ np.sqrt(np.diag(cov)))
    dr = wavg_vol / port_vol if port_vol > 0 else np.nan
    # effective number of bets: PCA of the WEIGHTED correlation matrix
    # (weights enter through the portfolio's risk contributions, not the
    #  raw correlation matrix, otherwise every method reports the same value)
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    wd = w * d
    wd = wd / wd.sum()
    # risk-contribution weights
    rc = w * (cov @ w)
    rc = rc / rc.sum()
    evals = np.sort(np.linalg.eigvalsh(corr))[::-1]
    p = evals / evals.sum()
    enb_pca = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    enb_rc = float(1.0 / np.sum(rc ** 2))
    return dr, enb_rc
    return dr, enb


def main():
    BASE = os.path.dirname(os.path.abspath(__file__))
    px = pd.read_csv(os.path.join(BASE, "data", "prices_5tickers.csv"), index_col=0, parse_dates=True)
    rets = px.pct_change().dropna()
    print(f"Universe: {list(rets.columns)}  obs={len(rets)}  "
          f"{rets.index[0].date()} -> {rets.index[-1].date()}")

    methods = {
        "HRP": hrp_fn(True),
        "HRP+LW": hrp_fn(True),
        "MVO": mvo_fn,
        "MinVar": minvar_fn,
        "EW": ew_fn,
    }
    # "HRP" = no shrinkage, "HRP+LW" = Ledoit-Wolf shrinkage
    methods["HRP"] = hrp_fn(False)

    results, series = {}, {}
    for name, fn in methods.items():
        p, wh = run_backtest(rets, fn)
        m = QuantEngine.get_advanced_metrics(p, rf_annual=RF_ANNUAL)
        # average one-way turnover per rebalance: sum|dw| / n_rebalances
        n_rebal = max(1, int(np.ceil(len(wh) / FREQ)))
        turn = wh.diff().abs().sum(axis=1).sum() / n_rebal
        results[name] = {
            "CAGR": m["CAGR"], "Vol": m["Volatility"], "Sharpe": m["Sharpe"],
            "Sortino": m["Sortino"], "MaxDD": m["Max Drawdown"],
            "Turnover": turn,
        }
        series[name] = p

    tbl = pd.DataFrame(results).T
    print("\n=== 1. METHOD COMPARISON (net of 10 bps, rf=4%) ===")
    print(tbl.round(4).to_string())

    print("\n=== 2. BLOCK BOOTSTRAP: Sharpe(method) - Sharpe(EW) ===")
    boot = {}
    for name in methods:
        if name == "EW":
            continue
        lo, hi, pt = QuantEngine.block_bootstrap_diff(
            series[name], series["EW"], block=21, n_boot=2000, seed=7)
        boot[name] = {"point": pt, "ci_lo": lo, "ci_hi": hi,
                      "significant": bool(lo > 0 or hi < 0)}
        print(f"{name:8s} point={pt:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
              f"{'SIGNIFICANT' if boot[name]['significant'] else 'not significant'}")

    print("\n=== 3. PARAMETER SENSITIVITY (Sharpe, HRP vs EW) ===")
    grid = []
    for wdw in (63, 126, 252):
        for frq in (5, 21, 63):
            row = {"window": wdw, "freq": frq}
            for name in ("HRP", "EW"):
                p, _ = run_backtest(rets, methods[name], window=wdw, freq=frq)
                row[name] = QuantEngine.get_advanced_metrics(
                    p, rf_annual=RF_ANNUAL)["Sharpe"]
            row["HRP-EW"] = row["HRP"] - row["EW"]
            grid.append(row)
    grid = pd.DataFrame(grid)
    print(grid.round(3).to_string(index=False))
    print(f"HRP beats EW in {(grid['HRP-EW'] > 0).sum()} / {len(grid)} cells")

    print("\n=== 4. WALK-FORWARD (in-sample param selection, 3y train / 1y test) ===")
    years = sorted(rets.index.year.unique())
    wf_rets = {k: [] for k in ("HRP", "EW")}
    chosen = []
    for k in range(3, len(years)):
        train_end = pd.Timestamp(f"{years[k-1]}-12-31")
        test_start = pd.Timestamp(f"{years[k]}-01-01")
        test_end = pd.Timestamp(f"{years[k]}-12-31")
        train = rets.loc[:train_end]
        if len(train) < 300:
            continue
        # pick (window, freq) on the training block only
        best, best_s = None, -np.inf
        for wdw in (63, 126, 252):
            for frq in (21, 63):
                if len(train) <= wdw + 30:
                    continue
                p, _ = run_backtest(train, methods["HRP"], window=wdw, freq=frq)
                s = QuantEngine.get_advanced_metrics(p, rf_annual=RF_ANNUAL)["Sharpe"]
                if s > best_s:
                    best, best_s = (wdw, frq), s
        if best is None:
            continue
        wdw, frq = best
        chosen.append({"year": years[k], "window": wdw, "freq": frq,
                       "in_sample_sharpe": round(best_s, 3)})
        # apply to the following year, using trailing data for the fit
        seg = rets.loc[:test_end]
        p, _ = run_backtest(seg, methods["HRP"], window=wdw, freq=frq)
        wf_rets["HRP"].append(p.loc[test_start:test_end])
        pe, _ = run_backtest(seg, methods["EW"], window=wdw, freq=frq)
        wf_rets["EW"].append(pe.loc[test_start:test_end])
    print(pd.DataFrame(chosen).to_string(index=False))
    for k in ("HRP", "EW"):
        s = pd.concat(wf_rets[k])
        m = QuantEngine.get_advanced_metrics(s, rf_annual=RF_ANNUAL)
        print(f"OOS {k:4s} CAGR={m['CAGR']:.2%} Vol={m['Volatility']:.2%} "
              f"Sharpe={m['Sharpe']:.2f} MaxDD={m['Max Drawdown']:.2%}")

    print("\n=== 5. COST MODEL: fee only vs fee+slippage ===")
    slip = pd.Series(SLIPPAGE_BPS).reindex(rets.columns).fillna(5)
    for name in ("HRP", "EW"):
        p1, _ = run_backtest(rets, methods[name], fee_bps=FEE_BPS)
        p2, _ = run_backtest(rets, methods[name], fee_bps=FEE_BPS, slippage=slip)
        m1 = QuantEngine.get_advanced_metrics(p1, rf_annual=RF_ANNUAL)
        m2 = QuantEngine.get_advanced_metrics(p2, rf_annual=RF_ANNUAL)
        print(f"{name:4s} fee-only Sharpe={m1['Sharpe']:.3f}  "
              f"fee+slip Sharpe={m2['Sharpe']:.3f}  "
              f"delta={m2['Sharpe']-m1['Sharpe']:+.3f}")

    print("\n=== 6. DIVERSIFICATION DIAGNOSTICS (full-sample weights) ===")
    cov = rets.cov().values * 252
    for name, fn in methods.items():
        w = fn(rets)
        dr, enb = diversification_stats(w.values, cov)
        print(f"{name:8s} div_ratio={dr:.3f}  eff_N_bets={enb:.2f}  "
              f"max_w={w.max():.3f}  top={w.idxmax()}")

    tbl.to_csv("study_results.csv")
    grid.to_csv("study_sensitivity.csv", index=False)
    print("\nSaved: study_results.csv, study_sensitivity.csv")


if __name__ == "__main__":
    main()
