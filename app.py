"""
SPO-LSTM portfolio dashboard (Streamlit).

Reads ONLY the precomputed files in artifacts/ (pandas, numpy, plotly, streamlit).
No model is trained or run here, and no raw prices are used.

Run:  streamlit run app.py
"""

import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parent
except NameError:                      # pragma: no cover
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative

from dashboard import claims as C
from dashboard import data as D
from dashboard import stats as S

ART = str(ROOT / "artifacts")
REPO_URL = "https://github.com/spacedragonx/Predict-then-Optimize-for-Portfolios"
PALETTE = qualitative.Dark24

st.set_page_config(page_title="SPO-LSTM Portfolio Dashboard", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def style_fig(fig, height=420, legend_below=True, hover="x unified"):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode=hover,
        legend=dict(orientation="h", y=-0.32, x=0) if legend_below else None,
    )
    return fig


def pct(x, nd=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def num(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------
# Load artifacts
# --------------------------------------------------------------------------
try:
    art = D.get_artifacts(ART)
except FileNotFoundError:
    st.error("The artifacts/ folder was not found. Run `python build_artifacts.py` first.")
    st.stop()

meta = art["meta"]
all_dates = list(art["asset_returns"].index)
fees_trained = D.trained_fees(art)
strategy_ids = D.discover_strategies(art)

st.title("SPO-LSTM: end-to-end portfolio allocation")
st.caption(
    "A PyTorch LSTM maps 20 days of market features directly to long-only portfolio weights, "
    "trained on a fee-aware Sharpe-ratio loss. This page replays its stored out-of-sample "
    "weights against baselines, re-costing every strategy at the same trading fee."
)

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    fee = st.slider(
        "Evaluation fee (bps)", min_value=0, max_value=50, value=5, step=1,
        help="Cost charged on every unit of portfolio turnover, for ALL strategies. "
             "5 bps = 0.05% of the amount traded.",
    )

    def L(sid, f=fee):
        return D.label(art, sid, f)

    default_ids = [s for s in ["spo_matched", "equal_weight", "invvol", "twostage_tuned", "spy"]
                   if s in strategy_ids]
    selected = st.multiselect(
        "Strategies", options=strategy_ids, default=default_ids, format_func=L,
        help="'SPO matched' picks the SPO model trained at the fee closest to the evaluation fee.",
    )
    capital = st.number_input("Initial capital", min_value=1_000, max_value=10_000_000,
                              value=10_000, step=1_000)

    d_min, d_max = pd.Timestamp(all_dates[0]).date(), pd.Timestamp(all_dates[-1]).date()
    picked = st.date_input("Date range", value=(d_min, d_max), min_value=d_min, max_value=d_max)
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start, end = picked[0].isoformat(), picked[1].isoformat()
    else:
        start, end = d_min.isoformat(), d_max.isoformat()
        st.caption("Pick both a start and an end date; showing the full window meanwhile.")

    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO_URL})")

n_days = len(D.get_returns(ART, "equal_weight", fee, start, end))
if n_days < 20:
    st.warning("Select at least 20 trading days; statistics are not meaningful on fewer.")
    st.stop()

st.info(
    f"**Out-of-sample test window:** {meta['test_start']} to {meta['test_end']} "
    f"({len(all_dates)} trading days). **Selected:** {start} to {end} ({n_days} days). "
    f"Every strategy is charged **{fee} bps** on drift-aware turnover. "
    "One year of daily data is a short sample: Sharpe differences of a few tenths are usually "
    "within noise."
)

tab_perf, tab_alloc, tab_fee, tab_method = st.tabs(
    ["Performance", "Allocation", "Fee filter", "Methodology"]
)

summary = D.build_summary(ART, fee, start, end)
summary_md = C.summary_text(fee, start, end, summary["n_days"], summary["matched"],
                            summary["below"], summary["above"], summary["n_compared"])

# --------------------------------------------------------------------------
# Tab 1: Performance
# --------------------------------------------------------------------------
with tab_perf:
    with st.container(border=True):
        st.markdown("**What this shows (generated from the data at the selected fee)**")
        st.markdown(summary_md)

    if not selected:
        st.warning("Select at least one strategy in the sidebar.")
    else:
        fig = go.Figure()
        fig_dd = go.Figure()
        for i, sid in enumerate(selected):
            r = D.get_returns(ART, sid, fee, start, end)
            x = pd.to_datetime(r.index)
            eq = capital * np.cumprod(1.0 + r["net"].to_numpy())
            peak = np.maximum.accumulate(np.concatenate([[capital], eq]))[1:]
            color = PALETTE[i % len(PALETTE)]
            fig.add_trace(go.Scatter(x=x, y=eq, name=L(sid), mode="lines", line=dict(color=color)))
            fig_dd.add_trace(go.Scatter(x=x, y=(eq / peak - 1.0) * 100, name=L(sid), mode="lines",
                                        line=dict(color=color), showlegend=False))
        fig.update_yaxes(title_text="Portfolio value", tickprefix="$", separatethousands=True)
        fig_dd.update_yaxes(title_text="Drawdown (%)", ticksuffix="%")
        st.subheader("Growth of capital (net of fees)")
        st.plotly_chart(style_fig(fig, 420))
        st.subheader("Drawdown")
        st.plotly_chart(style_fig(fig_dd, 260, legend_below=False))

        tbl = D.strategy_table(ART, selected, fee, start, end, capital)
        show = pd.DataFrame({
            "Strategy": tbl["label"],
            "Ann. return": tbl["ann_return"].map(pct),
            "Ann. vol": tbl["ann_vol"].map(pct),
            "Sharpe": tbl["sharpe"].map(num),
            "Sortino": tbl["sortino"].map(num),
            "Max drawdown": tbl["max_drawdown"].map(pct),
            "Annual turnover": tbl["annual_turnover"].map(lambda v: f"{v:.1f}x"),
            "Final value": tbl["final_value"].map(lambda v: f"${v:,.0f}"),
            "Sharpe diff vs EW": tbl["diff"].map(lambda v: f"{v:+.2f}"),
            "90% interval": [C.fmt_interval(lo, hi) for lo, hi in zip(tbl["lo"], tbl["hi"])],
            "vs equal weight": tbl["status"].map(C.chip),
        })
        st.subheader(f"Metrics at {fee} bps")
        st.dataframe(show, hide_index=True)
        st.caption(
            "Sharpe and Sortino use daily net returns x sqrt(252). 'Annual turnover' sums daily "
            "L1 turnover (2.0 would replace the whole portfolio once). The interval is a paired "
            "moving-block bootstrap (block 10, 2,000 resamples, seed 42) of the Sharpe "
            "difference against equal weight."
        )

# --------------------------------------------------------------------------
# Tab 2: Allocation
# --------------------------------------------------------------------------
with tab_alloc:
    options = [s for s in selected if s != "spy"] or [s for s in strategy_ids if s != "spy"][:1]
    sid = st.selectbox("Strategy", options, format_func=L)
    w = D.get_weights(ART, sid, fee, start, end)
    x = pd.to_datetime(w.index)

    fig = go.Figure()
    for i, t in enumerate(w.columns):
        fig.add_trace(go.Scatter(
            x=x, y=w[t].to_numpy(), name=t, mode="lines", stackgroup="one", groupnorm="percent",
            line=dict(width=0.5, color=PALETTE[i % len(PALETTE)]),
        ))
    fig.update_yaxes(title_text="Weight", ticksuffix="%", range=[0, 100])
    st.subheader("Portfolio weights over time")
    st.plotly_chart(style_fig(fig, 460))

    stats_tbl = pd.DataFrame({
        "Ticker": w.columns,
        "Average weight": (w.mean() * 100).map(lambda v: f"{v:.1f}%").to_numpy(),
        "Maximum weight": (w.max() * 100).map(lambda v: f"{v:.1f}%").to_numpy(),
    })
    order = np.argsort(-w.mean().to_numpy())
    st.dataframe(stats_tbl.iloc[order], hide_index=True)

    r = D.get_returns(ART, sid, fee, start, end)
    to = r["turnover"]
    fig_to = go.Figure()
    fig_to.add_trace(go.Scatter(x=x, y=to.to_numpy(), name="Daily turnover", mode="lines",
                                line=dict(width=1)))
    fig_to.add_trace(go.Scatter(x=x, y=to.rolling(20, min_periods=1).mean().to_numpy(),
                                name="20-day average", mode="lines", line=dict(width=2.5)))
    fig_to.update_yaxes(title_text="Turnover (sum of |weight change|)")
    st.subheader("Daily turnover")
    st.plotly_chart(style_fig(fig_to, 300))
    st.caption(
        "Turnover compares today's target weights with yesterday's weights after price drift. "
        "A value of 2.0 would mean replacing the entire portfolio. "
        f"Annualised for this selection: {to.mean() * S.TRADING_DAYS:.1f}x."
    )

# --------------------------------------------------------------------------
# Tab 3: Fee filter
# --------------------------------------------------------------------------
with tab_fee:
    grid = list(D.FEE_GRID_DISPLAY)

    st.subheader("Net Sharpe ratio as the trading fee rises")
    if not selected:
        st.warning("Select at least one strategy in the sidebar.")
    else:
        fig = go.Figure()
        rows = []
        for i, sid in enumerate(selected):
            name = D.label(art, sid, None)
            ys = [D.sharpe_at_fee(ART, sid, f, start, end) for f in grid]
            fig.add_trace(go.Scatter(x=grid, y=ys, name=name, mode="lines+markers",
                                     line=dict(color=PALETTE[i % len(PALETTE)])))
            rows.append({"Strategy": name,
                         **{f"{f} bps": num(D.sharpe_at_fee(ART, sid, f, start, end))
                            for f in (0, 5, 10, 25, 50)}})
        fig.add_vline(x=fee, line_dash="dot", annotation_text=f"selected: {fee} bps")
        fig.update_xaxes(title_text="Evaluation fee (bps)")
        fig.update_yaxes(title_text="Net Sharpe ratio")
        st.plotly_chart(style_fig(fig, 420, hover="x"))
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("'SPO matched' uses, at each fee, the SPO model trained at the nearest fee.")

        st.subheader(f"Turnover and fees paid at {fee} bps")
        names, turns, paid = [], [], []
        for sid in selected:
            r = D.get_returns(ART, sid, fee, start, end)
            names.append(L(sid))
            turns.append(float(r["turnover"].mean() * S.TRADING_DAYS))
            paid.append(S.cumulative_fees(r["net"].to_numpy(), r["turnover"].to_numpy(), fee, capital))
        c1, c2 = st.columns(2)
        with c1:
            fb = go.Figure(go.Bar(x=names, y=turns, text=[f"{v:.1f}x" for v in turns],
                                  textposition="outside"))
            fb.update_yaxes(title_text="Annual turnover (x)")
            fb.update_layout(title="Annual turnover")
            st.plotly_chart(style_fig(fb, 380, legend_below=False, hover="closest"))
        with c2:
            fp = go.Figure(go.Bar(x=names, y=paid, text=[f"${v:,.0f}" for v in paid],
                                  textposition="outside"))
            fp.update_yaxes(title_text=f"Fees paid on ${capital:,.0f}", tickprefix="$")
            fp.update_layout(title="Cumulative fees paid")
            st.plotly_chart(style_fig(fp, 380, legend_below=False, hover="closest"))

    st.subheader("How each SPO model reacts to fees it was not trained for")
    if fees_trained:
        mat = D.spo_sharpe_matrix(ART, grid, start, end)
        turn = {tf: D.annual_turnover(ART, f"spo_fee{tf}", start, end) for tf in fees_trained}
        ylabels = [f"trained @ {tf} bps ({turn[tf]:.0f}x/yr)" for tf in mat.index]
        z = mat.to_numpy()
        fh = go.Figure(go.Heatmap(
            z=z, x=[str(g) for g in grid], y=ylabels, colorscale="Blues",
            text=np.round(z, 2), texttemplate="%{text}", colorbar=dict(title="Net Sharpe"),
        ))
        fh.update_xaxes(title_text="Evaluation fee (bps)")
        st.plotly_chart(style_fig(fh, 360, legend_below=False, hover="closest"))

        hi_t = max(fees_trained, key=lambda tf: turn[tf])
        lo_t = min(fees_trained, key=lambda tf: turn[tf])
        s_hi0, s_hi25 = mat.loc[hi_t, 0], mat.loc[hi_t, 25]
        s_lo0, s_lo25 = mat.loc[lo_t, 0], mat.loc[lo_t, 25]
        st.caption(
            f"Each row is one trained model; read across to see its net Sharpe as the fee changes. "
            f"The highest-turnover model (trained @ {hi_t} bps, {turn[hi_t]:.0f}x per year) goes from "
            f"{s_hi0:.2f} at 0 bps to {s_hi25:.2f} at 25 bps; the lowest-turnover model "
            f"(trained @ {lo_t} bps, {turn[lo_t]:.0f}x per year) goes from {s_lo0:.2f} to {s_lo25:.2f}. "
            "This table is for understanding fee sensitivity, not for picking a best model on "
            "the test window."
        )

# --------------------------------------------------------------------------
# Tab 4: Methodology
# --------------------------------------------------------------------------
with tab_method:
    st.subheader("What this shows")
    st.markdown(summary_md)

    st.subheader("Data and split")
    st.markdown(
        f"- **Universe:** {len(meta['tickers'])} US large-cap stocks ({', '.join(meta['tickers'])}); "
        "SPY is used only as a benchmark and as a feature source.\n"
        f"- **Data:** {meta['data_source_note']}. Returns: {meta['return_type']}.\n"
        f"- **Chronological split:** training ends {meta['train_end_date']}, validation ends "
        f"{meta['val_end_date']}, out-of-sample test {meta['test_start']} to {meta['test_end']}. "
        "Model selection and hyperparameter tuning used the validation period only.\n"
        f"- **Model:** single-layer LSTM (hidden size {meta['hidden_size']}) over a "
        f"{meta['seq_len']}-day window of per-asset features, softmax output "
        "(long-only, fully invested), trained for up to "
        f"{meta['epochs']} epochs on a negative-Sharpe loss with a turnover penalty.\n"
        f"- **Cost model:** {meta['cost_definition']}."
    )

    st.subheader("Strategies compared")
    st.markdown(
        "- **SPO LSTM (trained @ X bps):** the end-to-end policy network, trained with an X bps "
        "cost in its loss. Five models are stored, one per training fee.\n"
        "- **Equal weight:** 1/N every day, paying only for price drift.\n"
        "- **Inverse volatility / minimum variance:** classical rules using a 60-day "
        f"{meta.get('covariance_shrinkage_method', 'shrunk')} covariance estimate; no return forecasts.\n"
        "- **Two-stage (predict, then optimize):** an LSTM predicts next-day returns, then a "
        "long-only mean-variance optimizer builds weights. 'Naive' uses fixed settings; 'tuned' "
        "picks risk aversion, a weight cap and a turnover penalty on the validation period.\n"
        "- **SPY buy & hold:** market benchmark, no rebalancing."
    )
    dropped = D.degenerate_equal_weight_ids(art)
    if dropped:
        st.caption(
            "Left out of every comparison: " + ", ".join(D.label(art, k) for k in dropped)
            + ". Its stored weights are exactly 1/N on every day, so it is the same portfolio as "
            "equal weight and listing it would only inflate the strategy count."
        )

    hp = meta.get("baseline_hyperparameters", {})
    if hp:
        hp_rows = [{"Strategy": D.label(art, k), "Risk aversion": v.get("gamma"),
                    "Max weight": v.get("max_weight"), "Turnover penalty": v.get("turnover_penalty"),
                    "Covariance window (days)": v.get("window")} for k, v in hp.items()]
        st.caption("Two-stage optimizer settings (chosen on validation data only):")
        st.dataframe(pd.DataFrame(hp_rows), hide_index=True)

    st.subheader("Do the return forecasts contain signal?")
    diag = art["metrics"].get("stage1_diagnostics", {})
    names = {"lstm_ensemble": "LSTM (seed ensemble)", "train_mean": "Training-mean forecast",
             "zero": "Zero forecast"}
    drows = []
    for k, d in diag.items():
        def f(key, nd, sci=False):
            v = d.get(key)
            if not isinstance(v, (int, float)):
                return "n/a"
            return f"{v:.2e}" if sci else f"{v:.{nd}f}"
        drows.append({"Forecast": names.get(k, k), "Test MSE": f("mse", 0, True),
                      "Mean rank IC": f("mean_ic", 4), "t-stat": f("t_stat", 2),
                      "Direction accuracy": f("dir_accuracy", 3)})
    if drows:
        st.dataframe(pd.DataFrame(drows), hide_index=True)
        st.markdown(C.stage1_sentence(diag))
    st.caption(
        "Rank IC is the daily cross-sectional Spearman correlation between predicted and realised "
        "next-day returns. The two-stage pipelines are only as good as this forecast."
    )

    st.subheader("Correction log")
    st.markdown(
        "The first version of this project had three problems, found during review and fixed:\n"
        "- Each day's weights were scored against the return of the day **after** the next one "
        "(an off-by-one in the target), so the reported backtest did not match the decision.\n"
        "- The feature scaler was fitted on all rows, including the test period.\n"
        "- Transaction costs were not applied in training or in the backtest.\n\n"
        "The pipeline now uses a strict train / validation / test split, a train-only scaler, "
        "fee-aware training with turnover carried across batch boundaries, and regression tests "
        "covering each fix. Cost accounting also charges drift-aware turnover to every strategy, "
        "including the equal-weight benchmark. The original code is kept in `legacy/` for reference."
    )

    st.subheader("Limitations")
    st.markdown(
        "- **Single short window.** The test period is about one year (250 trading days). "
        "Sharpe-ratio standard errors on that length are large (roughly one unit), so most "
        "differences are within noise.\n"
        "- **Multiple comparisons.** Many strategies are compared with one benchmark, so a few "
        "intervals excluding zero are expected by chance.\n"
        "- **One training run per configuration.** Results from a single random seed vary from run to "
        "run; seed averaging and walk-forward evaluation are planned.\n"
        "- **Simplified costs.** Daily full rebalancing with a linear fee model: no slippage, "
        "market impact, borrowing or taxes. SPO training charges target-to-target turnover while "
        "evaluation charges drift-aware turnover.\n"
        "- **Universe.** 15 large US stocks selected with hindsight (survivorship bias); long-only "
        "and fully invested.\n"
        "- **Not investment advice.** This is a research and engineering project."
    )

    st.subheader("Reproducibility")
    st.markdown(
        f"Artifacts generated {meta.get('generated_at', 'n/a')} from commit "
        f"`{str(meta.get('git_commit_hash', 'n/a'))[:10]}`. Code: [{REPO_URL}]({REPO_URL})."
    )
