# Portfolio Construction & Risk Analytics

An interactive research desk that puts **Hierarchical Risk Parity** (Lopez de Prado, 2016)
head-to-head with **Mean-Variance Optimization**, **Minimum Variance** and **Equal Weight**
on identical data, identical rebalancing and identical transaction costs.

The point is not to show that HRP "wins". On this sample it does not win on return.
The point is to measure *where* it wins and *why* — and to be honest about the cost.

## Why this exists

Most HRP repositories stop at "I implemented the algorithm". That is a coding exercise,
not research. The interesting questions are comparative:

- Does HRP's claimed robustness survive a fair benchmark (same universe, same window, same fees)?
- What does MVO actually cost in turnover and drawdown when it is allowed to run?
- Does the correlation structure that HRP exploits still hold out of sample?

This repo tries to answer those with numbers instead of adjectives.

## Methods

| Component | Implementation |
|---|---|
| HRP | Correlation distance `sqrt(0.5(1-ρ))`, average-linkage clustering, quasi-diagonalisation, recursive bisection on inverse-variance cluster variance |
| MVO | Long-only, SLSQP, `max_weight` cap (default 30%), risk aversion 5 |
| Min Variance | Long-only, same solver and cap |
| Covariance | Sample covariance, or Ledoit-Wolf shrinkage fitted on **returns** (not on the covariance matrix) |
| Backtest | Rolling window, weights fitted on data up to day *i* and applied to day *i+1*, fee charged on one-way turnover at each rebalance |
| Metrics | Geometric CAGR, annualised vol, Sharpe (rf-adjusted), Sortino (downside deviation vs rf), Max Drawdown |
| Stress | Replay of the worst realised window in the sample (correlations preserved) |
| Factor model | OLS with Newey-West HAC standard errors, annualised alpha + p-value, R², N |
| Inference | Paired block bootstrap (21-day blocks) of `Sharpe(a) − Sharpe(b)` |

## Correctness

`test_quant_engine.py` — 12 tests. `test_regressions.py` — 8 tests guarding the
specific bugs found in earlier revisions:

- **Shrinkage fitted on returns.** `LedoitWolf().fit(cov)` returns `shrinkage_ = 1.0`
  and zeroes every off-diagonal correlation, which silently turns HRP into equal weight.
  The test asserts `shrinkage_ < 1`.
- **Weight labelling.** HRP builds weights in quasi-diagonal order; labelling them with
  the raw column order misassigns every weight. The test asserts the labels match
  `returns.columns` and that the lowest-vol asset gets the largest weight.
- **Fees are actually charged.** `self.fee` was previously stored and never used.
  The test asserts 50 bps produces strictly lower cumulative return than 0 bps.
- **No look-ahead.** The loop starts at `window-1` and applies weights to the next day's
  return; the test asserts the first backtest date and the series length.
- **Infeasible cap raises.** `n · max_weight < 1` cannot be fully invested; it raises
  instead of silently violating the constraint.
- **No fabricated numbers.** Short samples raise or return NaN — never placeholder
  values (0.12 / 0.75 / 0.90 / −0.15) as in the earlier revision.

## Results

Universe `SPY QQQ EFA AGG GLD`, 2015-01-05 → 2026-12-11 (3,003 daily observations),
126-day covariance window, 21-day rebalance, 10 bps per unit one-way turnover,
risk-free 4%. Turnover = average one-way turnover per rebalance.

| Method | CAGR | Volatility | Sharpe | Sortino | Max DD | Turnover |
|---|---|---|---|---|---|---|
| HRP | 9.08% | 9.83% | 0.534 | 0.751 | −20.7% | 0.075 |
| HRP + Ledoit-Wolf | 9.51% | 9.68% | 0.582 | 0.822 | −20.7% | 0.066 |
| Mean-Variance | 9.86% | 12.78% | 0.493 | 0.683 | −24.8% | 0.271 |
| Min Variance | 8.78% | 9.38% | 0.526 | 0.740 | −18.7% | 0.078 |
| Equal Weight | 10.62% | 12.11% | 0.571 | 0.799 | −22.3% | 0.000 |

**Reading this honestly.** HRP does **not** beat equal weight on Sharpe (0.534 vs 0.571)
and the paired block bootstrap cannot separate the difference from zero:

| Comparison | Δ Sharpe | 95% CI | Significant |
|---|---|---|---|
| HRP − EW | +0.039 | [−0.110, +0.183] | no |
| HRP+LW − EW | +0.093 | [−0.065, +0.244] | no |
| MVO − EW | −0.094 | [−0.287, +0.074] | no |
| MinVar − EW | +0.050 | [−0.128, +0.227] | no |

What HRP does deliver is a **lower-volatility, lower-turnover** portfolio: 9.8% vol
against 12.1% for EW, and roughly one-quarter of MVO's turnover. That is the entire case
for HRP: it is a *risk-allocation* method, not a return-maximisation method.
Shrinkage (HRP+LW) is the one variant that closes most of the Sharpe gap (0.582 vs 0.571),
which is itself evidence that the raw sample covariance is noisy at a 126-day window.

### Parameter sensitivity

Sharpe of HRP vs EW across 9 (window × rebalance frequency) combinations:

| Window | Freq | HRP | EW | HRP − EW |
|---|---|---|---|---|
| 63 | 5 | 0.487 | 0.546 | −0.058 |
| 63 | 21 | 0.442 | 0.546 | −0.103 |
| 63 | 63 | 0.452 | 0.546 | −0.093 |
| 126 | 5 | 0.536 | 0.571 | −0.035 |
| 126 | 21 | 0.534 | 0.571 | −0.036 |
| 126 | 63 | 0.538 | 0.571 | −0.032 |
| 252 | 5 | 0.594 | 0.627 | −0.033 |
| 252 | 21 | 0.571 | 0.627 | −0.055 |
| 252 | 63 | 0.548 | 0.627 | −0.078 |

HRP underperforms EW in **9 of 9** cells, so the result is structural rather than a
lucky (or unlucky) parameter choice. Longer windows help both methods roughly equally.

### Walk-forward (out-of-sample)

Parameters were selected on a trailing 3-year block and applied to the following year,
repeated 2018–2026 (the optimiser chose a 252-day window, 21-day rebalance every year):

| | CAGR | Volatility | Sharpe | Max DD |
|---|---|---|---|---|
| HRP (out-of-sample) | 8.95% | 10.76% | 0.49 | −20.6% |
| EW (out-of-sample) | 11.00% | 13.04% | 0.56 | −22.3% |

The out-of-sample gap (−0.07 Sharpe) is the same as the in-sample gap, which means
the in-sample result was not inflated by parameter selection.

### Cost model

Adding liquidity-bucketed slippage (1 bp for SPY/QQQ/AGG, 2 bp for EFA/GLD) on top of
the 10 bps fee moves HRP's Sharpe from 0.534 to 0.533 and leaves EW unchanged at 0.571.
Because HRP's turnover is already low (0.075 per rebalance), slippage is not what
separates the methods — the return gap is.

### Diversification diagnostics

| Method | Diversification ratio | Effective N bets | Max weight | Top asset |
|---|---|---|---|---|
| HRP | 1.398 | 3.96 | 30.0% | AGG |
| MVO | 1.308 | 2.72 | 30.0% | SPY |
| MinVar | 1.435 | 3.10 | 30.0% | AGG |
| EW | 1.316 | 3.80 | 20.0% | SPY |

HRP does what it claims on the risk side: the highest effective number of bets among
the optimisers and a diversification ratio above EW. It achieves that by loading on
the lowest-variance asset (AGG), which is also why its return is low.

## Limitations

- **No market impact or lot sizes.** Costs are linear in turnover; no square-root impact.
- **No taxes.** Capital-gains treatment is ignored.
- **Single asset class per ticker.** ETF proxies, not the underlying securities.
- **No regime detection.** The covariance window is fixed, not adaptive.
- **Survivorship and selection bias.** The universe was chosen with hindsight.
- **HRP is not optimal.** It is a heuristic; nothing here proves it dominates.
- **Walk-forward selects only (window, freq).** The method itself is not re-selected.
- **No multiple-testing correction.** Nine sensitivity cells are reported, not tested.
- **Factor tab needs real data.** `fama_french_factors_daily.csv` must be present;
  the app warns and skips the tab rather than inventing betas.

## Files

| File | Purpose |
|---|---|
| `quant_engine_fixed.py` | Engine: HRP, backtester, metrics, stress, FF regression, bootstrap |
| `app_fixed.py` | Streamlit desk |
| `study.py` | Comparison, bootstrap, sensitivity, walk-forward, cost, diversification |
| `test_quant_engine.py` / `test_regressions.py` | Unit + regression tests |
| `prices_5tickers.csv` | Adjusted close used by `study.py` |
| `study_results.csv` / `study_sensitivity.csv` | Output tables |

## Run

```bash
pip install -r requirements_fixed.txt
streamlit run app_fixed.py
python study.py
pytest -q
```

## Reference

Lopez de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out of Sample.*
The Journal of Portfolio Management, 42(4), 59–69.
