"""
ULTIMATE INSTITUTIONAL QUANT DESK - Professional FinTech Edition
v2.2 (audit-fixed): passes RETURNS to hrp_weights, no fabricated numbers,
honest labels, real fee reporting, safe data handling.

Run:  streamlit run app_fixed.py
Requires: quant_engine_fixed.py in the same folder, renamed to quant_engine.py
          (or change the import below).
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go

from quant_engine_fixed import QuantEngine, Backtester

st.set_page_config(
    page_title="Institutional Quant Desk | Amir",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_pro_css():
    st.markdown("""
        <style>
        .stApp { background-color: #0B0F19; }
        .metric-card {
            background: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 1.5rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            backdrop-filter: blur(10px);
            margin-bottom: 1rem;
        }
        .ai-insight {
            border-left: 4px solid #00E676;
            padding: 1rem;
            background: #1E293B;
            border-radius: 0 12px 12px 0;
            margin-top: 1rem;
        }
        </style>
    """, unsafe_allow_html=True)


inject_pro_css()

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
st.sidebar.title("🏦 Tactical Quant Desk")
st.sidebar.markdown("---")

tickers = st.sidebar.multiselect(
    "Asset Universe",
    ["SPY", "QQQ", "EFA", "EEM", "AGG", "GLD", "VNQ", "DBC", "BTC-USD"],
    default=["SPY", "QQQ", "AGG", "GLD"],
)
capital = st.sidebar.number_input("Portfolio Capital ($)", 100000, 50000000, 1000000, step=100000)
scenario = st.sidebar.selectbox(
    "Macro Stress Scenario",
    ["Normal", "GFC Crash (2008)", "Covid Crash (2020)", "Inflation Spike", "Tech Wreck"],
)
fee_bps = st.sidebar.slider("Transaction Fees (bps)", 0, 50, 10)
lookback = st.sidebar.slider("HRP Lookback Window (Days)", 60, 252, 126)
max_weight_pct = st.sidebar.slider("Max Weight per Asset (%)", 5, 100, 30)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Execute Institutional Analysis")


# ── DATA ─────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_data(tickers_list, start_date):
    if not tickers_list:
        return pd.DataFrame()
    raw = yf.download(tickers_list, start=start_date, progress=False, auto_adjust=True)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            df = raw["Close"]
        else:
            df = raw.xs(raw.columns.get_level_values(0)[0], axis=1, level=0)
    else:
        df = raw[["Close"]] if "Close" in raw.columns else raw
    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers_list[0])
    df = df.ffill()
    # keep only tickers that actually have data
    df = df.dropna(axis=1, how="all")
    return df


if run_btn:
    if not tickers:
        st.warning("Please select at least one asset in the sidebar.")
    else:
        with st.spinner("⚡ Running Institutional Risk & Topology Engine..."):
            data = get_data(tickers, "2015-01-01")
            if data.empty or data.shape[1] == 0:
                st.error("No valid data fetched for selected tickers. Please choose other assets.")
                st.stop()

            # FIX: pct_change() must NOT be filled with 0 — that fabricates flat days.
            rets = data.pct_change().dropna(how="all")

            if scenario != "Normal":
                try:
                    rets = QuantEngine.stress_test(rets, scenario)
                except ValueError as e:
                    st.error(f"Stress scenario unavailable: {e}")
                    st.stop()

            max_w = max_weight_pct / 100.0

            # FIX: hrp_weights takes RETURNS, not a covariance matrix.
            try:
                w_hrp, link = QuantEngine.hrp_weights(rets, max_weight=max_w)
            except ValueError as e:
                st.error(f"HRP failed: {e}")
                st.stop()

            bt = Backtester(rets, fee_bps=fee_bps, max_weight=max_w)
            try:
                port_rets, weights_hist = bt.run(window=lookback)
            except ValueError as e:
                st.error(f"Backtest failed: {e}")
                st.stop()

            if len(port_rets) < 2:
                st.error("Not enough history for a backtest with this lookback window.")
                st.stop()

            metrics = QuantEngine.get_advanced_metrics(port_rets)

            # ── Fama-French: no fabricated fallback ──────────────────────────
            ff_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "data", "fama_french_factors_daily.csv"
            )
            loadings, ff_source, ff_error = None, "Kenneth French Data Library", None
            try:
                if not os.path.exists(ff_path):
                    raise FileNotFoundError("fama_french_factors_daily.csv not found next to app.")
                ff_df = pd.read_csv(ff_path, parse_dates=["date"]).set_index("date")
                loadings, ff_n, ff_source = QuantEngine.fama_french_regression(port_rets, ff_df)
            except Exception as e:
                loadings, ff_error = None, str(e)

            st.title("🏦 Institutional Quant & Risk Management Desk")
            st.caption("Hierarchical Risk Parity · Rolling Backtest · Factor Attribution")

            # ── METRIC ROW ───────────────────────────────────────────────────
            m1, m2, m3, m4, m5 = st.columns(5)
            metrics_list = [
                ("CAGR", f"{metrics['CAGR']:.2%}"),
                ("Vol", f"{metrics['Volatility']:.2%}"),
                ("Sharpe (rf=0)", f"{metrics['Sharpe']:.2f}"),
                ("Sortino", f"{metrics['Sortino']:.2f}"),
                ("MDD", f"{metrics['Max Drawdown']:.2%}"),
            ]
            for col, (label, value) in zip([m1, m2, m3, m4, m5], metrics_list):
                with col:
                    st.markdown(
                        f'<div class="metric-card"><h4>{label}</h4>'
                        f'<h2 style="color:#00E676">{value}</h2></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("---")

            csv_data = pd.DataFrame(
                {
                    "Ticker": w_hrp.index,
                    "Target Weight (%)": (w_hrp.values * 100).round(2),
                    "Allocation ($)": (w_hrp.values * capital).round(2),
                }
            ).set_index("Ticker")
            st.sidebar.download_button(
                "📥 Export Trade Blotter (CSV)",
                csv_data.to_csv(index_label="Ticker"),
                "trade_blotter.csv",
                "text/csv",
            )

            tab1, tab2, tab3, tab4 = st.tabs(
                ["⚖️ HRP & Topology", "📈 Rolling Backtest", "🛡️ Factor Attribution", "🧠 Diagnostics"]
            )

            # ── TAB 1 ────────────────────────────────────────────────────────
            with tab1:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("HRP Optimal Allocations")
                    fig_w = px.bar(
                        w_hrp * 100,
                        orientation="h",
                        labels={"value": "Weight (%)", "index": "Asset"},
                        color_discrete_sequence=["#00E676"],
                    )
                    fig_w.update_layout(
                        template="plotly_dark",
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_w, use_container_width=True)
                    st.caption(
                        f"Ledoit-Wolf shrinkage applied on returns "
                        f"(shrinkage_ = {w_hrp.attrs.get('shrinkage', 0.0):.4f})."
                    )
                with col2:
                    st.subheader("Hierarchical Risk Clustering")
                    if len(rets.columns) > 1 and link is not None:
                        fig_d = ff.create_dendrogram(
                            rets.T, linkagefun=lambda x: link, labels=list(rets.columns)
                        )
                        fig_d.update_layout(
                            height=400,
                            template="plotly_dark",
                            plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_d, use_container_width=True)
                    else:
                        st.info("Dendrogram requires at least 2 valid assets.")

                st.subheader("📋 Execution Trade Blotter")
                last_prices = data.iloc[-1].reindex(w_hrp.index).ffill()
                blotter = pd.DataFrame(
                    {
                        "Target Weight (%)": (w_hrp * 100).round(2),
                        "Allocation ($)": (w_hrp * capital).round(2),
                        "Last Price ($)": last_prices.round(2),
                        "Shares to Trade": np.floor(
                            (w_hrp * capital) / last_prices.replace(0, np.nan)
                        ).fillna(0).astype(int),
                    }
                )
                st.dataframe(blotter, use_container_width=True)

            # ── TAB 2 ────────────────────────────────────────────────────────
            with tab2:
                st.subheader(f"Rolling Backtest Performance (Net of {fee_bps} bps)")
                cum_ret = (1 + port_rets).cumprod()
                fig_bt = go.Figure()
                fig_bt.add_trace(
                    go.Scatter(
                        x=cum_ret.index, y=cum_ret,
                        name="HRP Portfolio (Net)", line=dict(color="#00E676", width=2.5),
                    )
                )
                bench = (1 + rets.mean(axis=1)).cumprod()
                fig_bt.add_trace(
                    go.Scatter(
                        x=bench.index, y=bench,
                        name="Equal Weight Benchmark", line=dict(dash="dash", color="#94A3B8"),
                    )
                )
                fig_bt.update_layout(
                    template="plotly_dark", height=450,
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_bt, use_container_width=True)

                st.subheader("Dynamic Weight Evolution")
                if not weights_hist.empty:
                    st.area_chart(weights_hist)

            # ── TAB 3 ────────────────────────────────────────────────────────
            with tab3:
                st.subheader("📊 Multi-Factor Risk Attribution")
                if loadings is None:
                    st.warning(f"Factor regression unavailable: {ff_error}")
                else:
                    st.caption(
                        f"Source: {ff_source} | OLS with Newey-West HAC standard errors "
                        f"({int(loadings.get('HAC lags', 0))} lags, "
                        f"N = {int(loadings.get('N obs', 0))})"
                    )
                    col_f1, col_f2 = st.columns([2, 1])
                    with col_f1:
                        beta_cols = [c for c in loadings.index if c.endswith("Beta")]
                        if beta_cols:
                            fig_f = px.bar(
                                loadings[beta_cols],
                                labels={"value": "Exposure (Beta)", "index": "Risk Factor"},
                                title="Portfolio Factor Loadings",
                                color_discrete_sequence=["#29B6F6"],
                            )
                            fig_f.update_layout(
                                template="plotly_dark",
                                plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)",
                            )
                            st.plotly_chart(fig_f, use_container_width=True)
                    with col_f2:
                        st.markdown("#### Statistical Significance")
                        p_cols = [c for c in loadings.index if c.endswith("p-value")]
                        for c in p_cols:
                            val = float(loadings[c])
                            color = "#00E676" if val < 0.05 else "#FFA726" if val < 0.10 else "#EF5350"
                            st.markdown(
                                f"**{c.replace(' p-value', '')}**: "
                                f"<span style='color:{color}'>{val:.4f}</span>",
                                unsafe_allow_html=True,
                            )
                        st.info("p < 0.05 is considered statistically significant.")

            # ── TAB 4 ────────────────────────────────────────────────────────
            with tab4:
                st.subheader("🧠 Diagnostics & Caveats")
                st.markdown(
                    """
**What this model does**
- Allocates risk, not expected return. HRP splits capital by inverse-variance
  bisection on a correlation-distance dendrogram; it has no alpha forecast.

**What it does not do**
- No expected-return input, so it cannot be compared to MVO on a like-for-like
  return basis without an explicit return model.
- The backtest is a single path with a fixed lookback; it is not a walk-forward
  out-of-sample test with parameter selection.
- Transaction costs are charged on turnover only (no slippage, no market impact,
  no taxes).
"""
                )
                st.markdown("---")
                st.markdown("**Current run parameters**")
                st.json(
                    {
                        "universe": list(rets.columns),
                        "observations": int(len(rets)),
                        "lookback_days": int(lookback),
                        "rebalance_freq_days": 21,
                        "fee_bps": int(fee_bps),
                        "max_weight": float(max_w),
                        "scenario": scenario,
                        "shrinkage_": float(w_hrp.attrs.get("shrinkage", 0.0)),
                    }
                )
else:
    st.info(
        "👈 Configure your tactical parameters in the sidebar and click "
        "**Execute Institutional Analysis** to launch the desk."
    )
