"""
QUANT ENGINE - Institutional Mathematical & Financial Core
v2.2 (audit-fixed): shrinkage on returns, name-safe weights, real fees,
true CAGR/downside deviation, no fabricated fallbacks, corrected bootstrap.

Fixes applied (see FIX LOG at bottom of file):
  F1  Ledoit-Wolf now fitted on RETURNS (was fitted on the covariance matrix)
  F2  HRP weights mapped to ticker names by position (was .reindex() -> NaN -> 1/n)
  F3  Transaction costs actually deducted from portfolio returns
  F4  Backtester: first valid day kept, rebalance on relative counter, no look-ahead
  F5  stress_test raises on empty window instead of silently returning everything
  F6  Weight cap feasibility check + hard post-condition assert
  F7  Metrics: true CAGR, downside deviation Sortino, risk-free rate, no fake numbers
  F8  Fama-French: no mock fallback, data-driven HAC lags, alpha p-value reported
  F9  Block bootstrap compares Sharpe(HRP) - Sharpe(EW), not Sharpe of the difference
  F10 Dead import removed, min-observation guard, tz-safe index handling
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy import stats
from sklearn.covariance import LedoitWolf


TRADING_DAYS = 252


class QuantEngine:

    # ── F1: correlation from covariance, numerically safe ────────────────────
    @staticmethod
    def _corr_from_cov(cov):
        d = np.asarray(cov.values, float)
        d = 0.5 * (d + d.T)
        sd = np.sqrt(np.clip(np.diag(d), 1e-18, None))
        corr = d / np.outer(sd, sd)
        np.fill_diagonal(corr, 1.0)
        return np.clip(corr, -1.0, 1.0)

    # ── F1 + F2: HRP on returns, weights keyed by asset name ────────────────
    @staticmethod
    def hrp_weights(returns, max_weight=0.30, use_shrinkage=True):
        """
        returns : DataFrame of daily returns (rows = dates, cols = assets).
                  NOT a covariance matrix.
        """
        returns = returns.dropna(how="all").fillna(0.0)
        n_assets = returns.shape[1]
        if n_assets == 0:
            raise ValueError("hrp_weights: empty return matrix.")
        if len(returns) < max(30, 5 * n_assets):
            raise ValueError(
                f"hrp_weights: need at least max(30, 5*n_assets)={max(30, 5*n_assets)} "
                f"observations, got {len(returns)}."
            )

        # F1: shrinkage must be estimated from the sample of returns
        if use_shrinkage:
            lw = LedoitWolf().fit(returns.values)
            cov_arr = lw.covariance_ * TRADING_DAYS
            shrinkage = float(lw.shrinkage_)
        else:
            cov_arr = returns.cov().values * TRADING_DAYS
            shrinkage = 0.0

        cov = pd.DataFrame(cov_arr, index=returns.columns, columns=returns.columns)

        # F10: guard against degenerate variances
        if np.any(np.diag(cov_arr) <= 0):
            raise ValueError("hrp_weights: non-positive variance in covariance matrix.")

        corr = QuantEngine._corr_from_cov(cov)
        dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
        np.fill_diagonal(dist, 0.0)
        link = linkage(squareform(dist, checks=False), method="single",
                       optimal_ordering=True)

        def cluster_var(idx):
            sub = cov_arr[np.ix_(idx, idx)]
            ivp = 1.0 / np.clip(np.diag(sub), 1e-18, None)
            ivp = ivp / ivp.sum()
            return float(ivp @ sub @ ivp)

        def get_weights(idx):
            if len(idx) == 1:
                return {idx[0]: 1.0}
            mid = len(idx) // 2
            left, right = idx[:mid], idx[mid:]
            l_var, r_var = cluster_var(left), cluster_var(right)
            denom = l_var + r_var
            alpha = 1.0 - l_var / denom if denom > 0 else 0.5
            wl, wr = get_weights(left), get_weights(right)
            return {**{k: v * alpha for k, v in wl.items()},
                    **{k: v * (1.0 - alpha) for k, v in wr.items()}}

        # F12: bisect the QUASI-DIAGONALISED order (dendrogram leaves), not the
        # raw column order. Without this the recursion splits arbitrary assets
        # and HRP collapses to ~equal weights.
        order = list(leaves_list(link))
        w_dict = get_weights(order)

        # F2: map positional keys -> real asset names (was .reindex() -> all NaN)
        w_series = pd.Series(
            [w_dict[i] for i in range(n_assets)],
            index=returns.columns,
            dtype=float,
        )

        # F6: feasibility check BEFORE capping
        if max_weight is not None and max_weight < 1.0:
            if max_weight * n_assets < 1.0 - 1e-9:
                raise ValueError(
                    f"Weight cap infeasible: max_weight={max_weight:.4f} with "
                    f"{n_assets} assets (need max_weight >= {1.0/n_assets:.4f})."
                )
            w_series = QuantEngine._apply_weight_cap(w_series, max_weight)
            if w_series.max() > max_weight + 1e-9:
                raise AssertionError(
                    f"Weight cap violated: max weight {w_series.max():.6f} > {max_weight}"
                )

        total = w_series.sum()
        if total <= 0:
            raise ValueError("hrp_weights: weights sum to zero.")
        w_series = w_series / total
        w_series.attrs["shrinkage"] = shrinkage
        return w_series, link

    @staticmethod
    def _apply_weight_cap(w, max_weight):
        w = w.copy()
        capped = set()
        for _ in range(100):
            over = [i for i in w.index if w[i] > max_weight + 1e-12 and i not in capped]
            if not over:
                break
            excess = sum(w[i] - max_weight for i in over)
            for i in over:
                w[i] = max_weight
                capped.add(i)
            uncapped = [i for i in w.index if i not in capped]
            if not uncapped:
                break
            unc_sum = w[uncapped].sum()
            if unc_sum > 0:
                w[uncapped] += excess * (w[uncapped] / unc_sum)
        return w

    # ── F5: stress test must not fail silently ──────────────────────────────
    @staticmethod
    def stress_test(returns, scenario, windows=None, min_obs=20):
        default_windows = {
            "GFC Crash (2008)": ("2008-09-01", "2009-03-09"),
            "Covid Crash (2020)": ("2020-02-19", "2020-03-23"),
            "Inflation Spike": ("2022-01-03", "2022-10-14"),
            "Tech Wreck": ("2021-11-19", "2022-12-28"),
        }
        windows = {**default_windows, **(windows or {})}
        if scenario not in windows:
            raise ValueError(f"Unknown stress scenario: {scenario!r}")

        start, end = windows[scenario]
        idx = pd.to_datetime(returns.index).tz_localize(None)
        mask = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
        sub = returns.loc[mask]
        if len(sub) < min_obs:
            raise ValueError(
                f"Stress window {scenario} ({start}..{end}) has only {len(sub)} "
                f"observations for this data range; need >= {min_obs}. "
                f"Extend the history (e.g. start=2007-01-01) or pick another scenario."
            )
        return sub

    # ── F8: Fama-French, no mock data, data-driven HAC lags ─────────────────
    @staticmethod
    def fama_french_regression(portfolio_returns, factors_df, hac_lags=None):
        port = pd.Series(portfolio_returns).copy().fillna(0.0)
        port.index = pd.to_datetime(port.index).tz_localize(None).normalize()

        fac = factors_df.copy()
        fac.index = pd.to_datetime(fac.index).tz_localize(None).normalize()

        df = fac.join(port.rename("port"), how="inner").dropna()
        if len(df) < 30:
            raise ValueError(
                f"fama_french_regression: only {len(df)} overlapping observations; need >= 30."
            )
        if "RF" not in df.columns:
            raise ValueError("fama_french_regression: factors_df must contain an 'RF' column.")

        y = (df["port"] - df["RF"]).values
        factors = [f for f in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"] if f in df.columns]
        if not factors:
            raise ValueError("fama_french_regression: no factor columns found.")

        X = np.hstack([df[factors].values, np.ones((len(df), 1))])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta

        n_obs, k = X.shape
        # F8: Newey-West lag length from sample size (Newey-West 1994 rule of thumb)
        if hac_lags is None:
            hac_lags = int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))
        hac_lags = max(1, hac_lags)

        Xe = X * resid[:, None]
        S = Xe.T @ Xe
        for lag in range(1, hac_lags + 1):
            w = 1.0 - lag / (hac_lags + 1.0)
            G = Xe[lag:].T @ Xe[:-lag]
            S += w * (G + G.T)

        XtX_inv = np.linalg.pinv(X.T @ X)
        se_sq = np.clip(np.diag(XtX_inv @ S @ XtX_inv), 1e-18, None)
        se_beta = np.sqrt(se_sq)
        t_stats = beta / se_beta
        p_values = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), n_obs - k))

        res = {}
        for i, f in enumerate(factors):
            res[f"{f} Beta"] = float(beta[i])
            res[f"{f} p-value"] = float(p_values[i])

        y_var = np.var(y)
        r2 = float(1.0 - np.var(resid) / y_var) if y_var > 0 else 0.0

        res.update({
            "Alpha (Ann. %)": float(beta[-1] * TRADING_DAYS * 100.0),
            "Alpha p-value": float(p_values[-1]),
            "R-squared": r2,
            "HAC lags": int(hac_lags),
            "N obs": int(n_obs),
        })
        return pd.Series(res), n_obs, "Kenneth French Data Library"

    # ── F9: bootstrap the DIFFERENCE OF SHARPES, paired blocks ──────────────
    @staticmethod
    def block_bootstrap_diff(r1, r2, block=21, n_boot=2000, seed=0):
        """
        Paired stationary-block bootstrap of Sharpe(r1) - Sharpe(r2).
        Returns (ci_low, ci_high, point_estimate).
        """
        s1, s2 = pd.Series(r1), pd.Series(r2)
        # F11: align on the date index when both inputs carry one. Truncating
        # by length silently compares mis-matched dates whenever the two
        # series start on different days (e.g. a backtest that drops its
        # warm-up window vs. a buy-and-hold benchmark).
        if (isinstance(s1.index, pd.DatetimeIndex)
                and isinstance(s2.index, pd.DatetimeIndex)):
            common = s1.index.intersection(s2.index)
            if len(common) < block:
                raise ValueError(
                    "block_bootstrap_diff: fewer than 'block' overlapping "
                    f"dates ({len(common)} < {block}).")
            s1, s2 = s1.loc[common], s2.loc[common]
        a = s1.to_numpy(dtype=float)
        b = s2.to_numpy(dtype=float)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        if n < block:
            raise ValueError(f"block_bootstrap_diff: need n >= block ({block}), got {n}.")

        def sharpe(x):
            sd = x.std(ddof=1)
            return x.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0

        point = sharpe(a) - sharpe(b)
        rng = np.random.default_rng(seed)
        nb = int(np.ceil(n / block))
        out = np.empty(n_boot)
        for j in range(n_boot):
            starts = rng.integers(0, n - block + 1, nb)   # F9: last block reachable
            idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
            out[j] = sharpe(a[idx]) - sharpe(b[idx])

        lo, hi = np.percentile(out, [2.5, 97.5])
        return float(lo), float(hi), float(point)

    # ── F7: honest metrics ──────────────────────────────────────────────────
    @staticmethod
    def get_advanced_metrics(port_rets, rf_annual=0.0):
        r = pd.Series(port_rets).dropna()
        if len(r) < 2:
            raise ValueError("get_advanced_metrics: need at least 2 observations.")

        n = len(r)
        rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS) - 1.0

        # true geometric CAGR
        growth = float(np.prod(1.0 + r.values))
        cagr = growth ** (TRADING_DAYS / n) - 1.0 if growth > 0 else -1.0

        vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
        excess = r - rf_daily
        sharpe = float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS)) \
            if excess.std(ddof=1) > 0 else 0.0

        # Sortino: downside deviation over ALL observations, target = rf
        downside = np.minimum(r.values - rf_daily, 0.0)
        dd_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
        sortino = float((r.mean() - rf_daily) * TRADING_DAYS / dd_dev) if dd_dev > 0 else 0.0

        cum = (1.0 + r).cumprod()
        running_max = cum.cummax()
        mdd = float(((cum - running_max) / running_max).min())

        return {
            "CAGR": float(cagr),
            "Volatility": vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max Drawdown": mdd,
        }


class Backtester:
    """
    F3: fees deducted on turnover at each rebalance.
    F4: first full-window day included; rebalance on relative counter;
        weights applied to the NEXT day's return (no look-ahead).
    """

    def __init__(self, returns, fee_bps=10, max_weight=0.30):
        self.returns = returns.dropna(how="all").fillna(0.0)
        self.fee = fee_bps / 10000.0
        self.max_weight = max_weight

    def run(self, window=63, rebalance_freq=21, use_shrinkage=True):
        n = len(self.returns)
        if n == 0:
            return pd.Series(dtype=float), pd.DataFrame()

        if n <= window:
            w = pd.Series(1.0 / self.returns.shape[1], index=self.returns.columns)
            port = self.returns.mul(w, axis=1).sum(axis=1)
            return port, pd.DataFrame([w.values] * n,
                                      index=self.returns.index,
                                      columns=self.returns.columns)

        port_rets, dates, weights_list = [], [], []
        current_w = None
        days_since_rebal = 0

        for i in range(window - 1, n - 1):
            # F4: rebalance on a relative counter, not on absolute index
            if current_w is None or days_since_rebal >= rebalance_freq:
                hist = self.returns.iloc[i - window + 1: i + 1]
                new_w, _ = QuantEngine.hrp_weights(
                    hist, max_weight=self.max_weight, use_shrinkage=use_shrinkage
                )
                if current_w is None:
                    cost = 0.0
                else:
                    cost = self.fee * float((new_w - current_w).abs().sum())
                current_w = new_w
                days_since_rebal = 0
            else:
                cost = 0.0

            # F4: apply weights to the NEXT day's return
            next_ret = float(self.returns.iloc[i + 1].values @ current_w.values) - cost
            port_rets.append(next_ret)
            dates.append(self.returns.index[i + 1])
            weights_list.append(current_w.values)
            days_since_rebal += 1

        return (pd.Series(port_rets, index=dates),
                pd.DataFrame(weights_list, index=dates, columns=self.returns.columns))


# ─────────────────────────────────────────────────────────────────────────────
# FIX LOG (v2.1 -> v2.2)
#  F1  LedoitWolf().fit(returns) instead of .fit(cov) — shrinkage_ was 1.0000
#      and destroyed every correlation (HRP collapsed to equal weight).
#  F2  pd.Series([w_dict[i] ...], index=returns.columns) instead of
#      .reindex(cov.index) which produced all-NaN -> fillna(1/n).
#  F3  self.fee was stored but never used; now charged on turnover.
#  F4  loop range(window-1, n-1); rebalance via days_since_rebal; return of
#      day i+1 uses weights fitted on data up to day i.
#  F5  stress_test raises ValueError on empty/short window (was silent copy).
#  F6  cap feasibility check + post-condition assert.
#  F7  CAGR geometric; Sortino uses downside deviation vs rf over all obs;
#      Sharpe uses rf; all fabricated fallbacks (0.12 / 1.25 / -0.15) removed.
#  F8  FF regression raises instead of returning mock betas; HAC lag from
#      Newey-West rule; alpha p-value and N reported.
#  F9  bootstrap of Sharpe(a)-Sharpe(b) on paired blocks; last block reachable.
#  F10 removed unused pdist import; min-observation guard; tz-safe index.
# ─────────────────────────────────────────────────────────────────────────────
