"""
DemandCast — Streamlit dashboard.

Loads the precomputed artifacts written by DemandCast.ipynb. It never trains a model
and never downloads the Kaggle data, so it starts quickly on Streamlit Community Cloud.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import forecasting as fc

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

NAVY, BLUE, TEAL, GREY, ORANGE = "#14213D", "#1F5FAD", "#0F8B8D", "#9AA5B8", "#E07A1F"
MODEL_COLORS = {"Naive": "#C3CAD6", "Seasonal naive": GREY, "SARIMA": ORANGE, "Prophet": TEAL, "LightGBM": BLUE}
MODEL_ORDER = ["Naive", "Seasonal naive", "SARIMA", "Prophet", "LightGBM"]
PAGES = ["Overview", "Demand Forecast", "Model Performance", "Inventory Planner", "Scenarios & Totals", "About Project"]

st.set_page_config(page_title="DemandCast", page_icon="📈", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 2rem; max-width: 1350px;}}
h1 {{font-size: 1.75rem !important; color: {NAVY}; font-weight: 700;}}
h2, h3 {{color: {NAVY};}}
.kpi {{background: #FFFFFF; border: 1px solid #E3E8F0; border-radius: 10px; padding: 14px 16px;
       box-shadow: 0 1px 2px rgba(20,33,61,0.04); min-height: 118px; margin-bottom: 8px;}}
.kpi .label {{font-size: 0.78rem; color: #5B6B84; text-transform: uppercase; letter-spacing: .04em;}}
.kpi .value {{font-size: 1.45rem; font-weight: 700; color: {NAVY}; margin-top: 2px; line-height: 1.3;}}
.kpi .sub {{font-size: 0.8rem; color: #6B7A90; margin-top: 2px;}}
.kpi.accent {{border-left: 4px solid {BLUE};}}
.kpi.teal {{border-left: 4px solid {TEAL};}}
.tag {{display:inline-block; background:#EAF1FB; color:{BLUE}; border-radius:6px; padding:2px 8px;
       font-size:0.8rem; margin-right:6px;}}
.muted {{color:#5B6B84; font-size:0.9rem;}}
[data-testid="stSidebar"] {{border-right: 1px solid #E3E8F0;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading forecasts…")
def load(key):
    df = fc.load_artifact(ART, key)
    if not isinstance(df, pd.DataFrame):
        return df
    if key == "groups":
        df = df.rename(columns={"StoreType": "store_type", "Assortment": "assortment"})
        h = fc.load_artifact(ART, "history")
        stats = h.groupby("store")["sales"].sum().rename("total_sales")
        avg = h[h["open"] == 1].groupby("store")["sales"].mean().rename("avg_open_day_sales_all")
        df = df.drop(columns=["total_sales", "avg_open_day_sales_all"], errors="ignore").merge(stats, on="store", how="left").merge(avg, on="store", how="left")
    if key == "forecasts":
        df["horizon"] = (df["date"] - df["date"].min()).dt.days + 1
        if "interval_note" not in df:
            df["interval_note"] = np.where(df["horizon"] <= 28, "calibrated", "extrapolated")
        if "schedule_source" not in df:
            df["schedule_source"] = "not recorded"
    if key == "metrics":
        baseline = df[df["model"] == "Seasonal naive"].set_index(["stage", "scope"])["WAPE_%"]
        df["improvement_vs_seasonal_naive_%"] = [100 * (1 - w / baseline.get((a,b), np.nan)) for a,b,w in zip(df.stage, df.scope, df["WAPE_%"])]
    if key == "importance" and "gain_share_%" not in df:
        df["gain_share_%"] = 100 * df["gain"] / df["gain"].sum()
    if key == "cum_calib":
        return df
    return df


@st.cache_data
def load_chain_daily():
    path = ART / "chain_daily_sales.csv"
    if not path.exists():
        return None
    chain = pd.read_csv(path, parse_dates=["date"])
    if "avg_per_open_store" not in chain:
        h = load("history")
        opened = h[h["open"] == 1].groupby("date")["sales"].agg(avg_per_open_store="mean", open_stores="size").reset_index()
        chain = chain.merge(opened, on="date", how="left")
    return chain


def kpi(col, label, value, sub="", style="accent"):
    col.markdown(f'<div class="kpi {style}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def fmt(v, dec=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:,.{dec}f}"


def style_fig(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(color=NAVY), title_font=dict(size=15), title_x=0.01,
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""))
    return fig


def require(*keys):
    """Stop the page with a clear message if an artifact is missing or malformed."""
    problems = []
    for k in keys:
        problems += fc.validate_artifact(k, load(k))
    if problems:
        st.error("Some artifacts are missing or incomplete:\n\n- " + "\n- ".join(problems) +
                 "\n\nRun `DemandCast.ipynb` from top to bottom to regenerate the `artifacts/` folder, "
                 "then restart the app.")
        st.stop()


meta = load("metadata") or {}
origin = pd.Timestamp(meta.get("forecast_origin", "2015-07-31"))

with st.sidebar:
    st.markdown("### DemandCast")
    st.markdown('<span class="muted">Sales & demand forecasting</span>', unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown(f'<span class="muted">Data: Rossmann Store Sales<br>History to <b>{origin.date()}</b><br>'
                f'Forecasts: {meta.get("forecast_start", "–")} → {meta.get("forecast_end", "–")}<br>'
                f'Model: <b>{meta.get("production_model", "–")}</b></span>', unsafe_allow_html=True)


def store_selector(key, label="Store", default=None):
    groups = load("groups")
    stores = sorted(load("forecasts")["store"].unique())
    default = default if default in stores else (meta.get("evaluation_scope", {}).get("common_benchmark_stores") or stores)[0]
    s = st.selectbox(label, stores, index=stores.index(default), key=key)
    if groups is not None:
        g = groups.set_index("store").loc[s]
        st.caption(f"Type {g['store_type']} · {g['assortment']} assortment · {g['demand_group']}")
    return s


# =========================================================================== Overview
if page == "Overview":
    require("forecasts", "history", "metrics")
    st.title("DemandCast — Sales & Demand Forecasting")
    st.markdown('<p class="muted">Daily store-level demand forecasts for 1,115 Rossmann drugstores, '
                'with uncertainty ranges and inventory recommendations. Built so a store manager can see what '
                'demand to expect over the next 4–12 weeks and how much stock to order to cover it.</p>',
                unsafe_allow_html=True)

    chain = load_chain_daily()
    groups = load("groups")
    metrics = load("metrics")
    bt = metrics[(metrics["stage"] == "backtest") & (metrics["scope"] == "common benchmark")]
    best = meta.get("best_benchmark_model", bt.sort_values("WAPE_%").iloc[0]["model"])
    best_wape = bt.set_index("model").loc[best, "WAPE_%"]

    c = st.columns(6)
    kpi(c[0], "Stores", fmt(meta.get("n_stores", len(groups))), "one forecast series each")
    kpi(c[1], "Store types", fmt(groups["store_type"].nunique() if groups is not None else np.nan),
        f"{groups['assortment'].nunique() if groups is not None else '–'} assortment levels")
    total = chain["total_sales"].sum() if chain is not None else np.nan
    kpi(c[2], "Historical sales", f"{total / 1e9:,.2f} bn", "total revenue in the data", "teal")
    rng = meta.get("dataset_date_range", ["–", "–"])
    kpi(c[3], "Data coverage", f"{len(chain):,} days" if chain is not None else "–", f"{chain.date.min().date()} → {chain.date.max().date()}" if chain is not None else "–", "teal")
    kpi(c[4], "Best benchmark model", best, f"WAPE {best_wape:.1f}% on backtests")
    kpi(c[5], "Deployed model", meta.get("production_model", "–"), "forecasts all stores")
    st.write("")

    if chain is not None:
        ch = chain.set_index("date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ch.index, y=ch["avg_per_open_store"], name="Daily", line=dict(color="#C9D6EA", width=1)))
        fig.add_trace(go.Scatter(x=ch.index, y=ch["avg_per_open_store"].rolling(28, min_periods=7).mean(),
                                 name="28-day average", line=dict(color=BLUE, width=2.5)))
        fig.update_layout(title="Overall demand trend: average sales per open store", xaxis_title="Date",
                          yaxis_title="Sales per open store")
        st.plotly_chart(style_fig(fig), width="stretch")
        st.caption("Per-open-store averages are used because 180 stores have no records for July–December 2014; "
                   "chain totals would show a false drop.")

    col1, col2 = st.columns(2)
    if groups is not None:
        top = groups.nlargest(20, "total_sales").sort_values("total_sales")
        fig = px.bar(top, x="total_sales", y=top["store"].astype(str), orientation="h",
                     labels={"x": "Total sales", "y": "Store", "total_sales": "Total sales"},
                     color_discrete_sequence=[BLUE], title="Sales by store: top 20 stores (exported history)")
        col1.plotly_chart(style_fig(fig, 430), width="stretch")
        seg = groups.groupby(["store_type", "assortment"])["avg_open_day_sales_all"].mean().reset_index()
        fig = px.bar(seg, x="store_type", y="avg_open_day_sales_all", color="assortment", barmode="group",
                     labels={"store_type": "Store type", "avg_open_day_sales_all": "Avg sales per open day",
                             "assortment": "Assortment"},
                     color_discrete_sequence=[BLUE, TEAL, ORANGE],
                     title="Sales by store type and assortment (exported history)")
        col2.plotly_chart(style_fig(fig, 430), width="stretch")
        st.caption("Rossmann reports store-level sales without product detail, so assortment level is the closest product dimension.")

    if chain is not None:
        col1, col2 = st.columns(2)
        ch = chain.assign(month=chain["date"].dt.month, dow=chain["date"].dt.day_name().str[:3],
                          year=chain["date"].dt.year.astype(str))
        m = ch.groupby(["year", "month"])["avg_per_open_store"].mean().reset_index()
        fig = px.line(m, x="month", y="avg_per_open_store", color="year", markers=True,
                      labels={"month": "Month", "avg_per_open_store": "Avg sales per open store", "year": "Year"},
                      title="Seasonal pattern by month", color_discrete_sequence=["#9DB4D1", TEAL, BLUE])
        col1.plotly_chart(style_fig(fig), width="stretch")
        order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        d = ch.groupby("dow").agg(sales=("avg_per_open_store", "mean"), open_stores=("open_stores", "mean")).reindex(order).reset_index()
        fig = px.bar(d, x="dow", y="sales", labels={"dow": "Day of week", "sales": "Avg sales per open store"},
                     title="Weekly pattern (Sunday: very few stores open)", color_discrete_sequence=[TEAL])
        col2.plotly_chart(style_fig(fig), width="stretch")

# =========================================================================== Forecast
elif page == "Demand Forecast":
    require("forecasts", "history")
    st.title("Demand forecast")
    fcst, hist = load("forecasts"), load("history")
    st.markdown(f'<span class="tag">Forecast origin: {origin.date()}</span>'
                f'<span class="tag">Model: {meta.get("production_model", "–")}</span>'
                f'<span class="tag">{int(meta.get("interval_level", 0.9) * 100)}% prediction interval</span>',
                unsafe_allow_html=True)
    st.caption("Forecasts start the day after the last date in the dataset (31 July 2015). They are not live forecasts for today's date.")

    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1, 1])
    with c1:
        store = store_selector("fc_store")
    weeks = c2.slider("Forecast horizon (weeks)", 4, 12, 8)
    hist_weeks = c3.selectbox("History shown", [4, 8, 13, 26, 52], index=2, format_func=lambda w: f"{w} weeks")
    gran = c4.radio("View", ["Daily", "Weekly"], horizontal=True)

    days = weeks * 7
    f = fcst[(fcst["store"] == store) & (fcst["horizon"] <= days)].sort_values("date")
    h = hist[hist["store"] == store].sort_values("date")
    h_show = h[h["date"] > origin - pd.Timedelta(weeks=hist_weeks)]

    total = f["predicted_sales"].sum()
    peak = f.loc[f["predicted_sales"].idxmax()]
    width = (f["upper_bound"] - f["lower_bound"]).sum()
    open_f = f[f["open"] == 1]
    unc = ((open_f["upper_bound"] - open_f["lower_bound"]) / open_f["predicted_sales"]).mean() * 100
    ly = h[(h["date"] >= f["date"].min() - pd.Timedelta(days=364)) & (h["date"] <= f["date"].max() - pd.Timedelta(days=364))]
    if len(ly) == days:
        base, base_label = ly["sales"].sum(), "vs same weeks last year"
    else:
        prev = h[h["date"] > origin - pd.Timedelta(days=days)]
        base, base_label = prev["sales"].sum(), f"vs previous {weeks} weeks"
    change = (total / base - 1) * 100 if base > 0 else np.nan

    k = st.columns(5)
    kpi(k[0], "Total forecast demand", fmt(total), f"next {weeks} weeks")
    kpi(k[1], "Average weekly demand", fmt(total / weeks), "sales per week")
    kpi(k[2], "Expected peak day", fmt(peak["predicted_sales"]), pd.Timestamp(peak["date"]).strftime("%a %d %b %Y"), "teal")
    kpi(k[3], "Forecast uncertainty", f"±{unc / 2:.0f}%", "avg half-width of daily interval", "teal")
    kpi(k[4], "Expected change", f"{change:+.1f}%" if not np.isnan(change) else "–", base_label)
    st.write("")

    if gran == "Weekly":
        hw = h_show.set_index("date")["sales"].resample("W-FRI").sum()
        hw = hw[hw.index > h_show["date"].min() + pd.Timedelta(days=6)]
        fw = f.assign(week=(f["horizon"] - 1) // 7).groupby("week").agg(
            date=("date", "max"), predicted_sales=("predicted_sales", "sum"),
            lower_bound=("lower_bound", "sum"), upper_bound=("upper_bound", "sum")).set_index("date")
        hx, hy = hw.index, hw.values
        fx, fy, flo, fhi = fw.index, fw["predicted_sales"], fw["lower_bound"], fw["upper_bound"]
        band_name = "Approximate envelope (sum of daily bounds)"
    else:
        hx, hy = h_show["date"], h_show["sales"]
        fx, fy, flo, fhi = f["date"], f["predicted_sales"], f["lower_bound"], f["upper_bound"]
        band_name = f"{int(meta.get('interval_level', 0.9) * 100)}% prediction interval"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(fx) + list(fx)[::-1], y=list(fhi) + list(flo)[::-1], fill="toself",
                             fillcolor="rgba(31,95,173,0.15)", line=dict(width=0), name=band_name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx, y=fhi, line=dict(color="rgba(31,95,173,0.45)", width=1, dash="dot"), name="Upper bound"))
    fig.add_trace(go.Scatter(x=fx, y=flo, line=dict(color="rgba(31,95,173,0.45)", width=1, dash="dot"), name="Lower bound"))
    fig.add_trace(go.Scatter(x=hx, y=hy, name="Actual sales", line=dict(color=NAVY, width=1.8)))
    fig.add_trace(go.Scatter(x=fx, y=fy, name="Forecast", line=dict(color=BLUE, width=2.4)))
    fig.add_vline(x=origin, line=dict(color=GREY, dash="dash"))
    fig.add_annotation(x=origin, y=1.0, yref="paper", text="Forecast origin", showarrow=False, xanchor="right",
                       font=dict(color="#5B6B84", size=11))
    fig.update_layout(title=f"Store {store}: {gran.lower()} sales, history and forecast", xaxis_title="Date",
                      yaxis_title="Sales")
    st.plotly_chart(style_fig(fig, 460), width="stretch")
    notes = []
    if gran == "Weekly":
        notes.append("Weekly bounds add up daily bounds, so they are an approximate envelope, not a calibrated weekly interval.")
    if (f["interval_note"] != "calibrated").any():
        notes.append(f"Bounds beyond day {meta.get('interval_calibrated_max_horizon', 28)} reuse the last calibrated "
                     "week and are approximate.")
    if f["schedule_source"].isin(["rule", "not recorded"]).any():
        notes.append("Future opening/promotion schedules may use weekly assumptions; per-day provenance was not exported.")
    notes.append("Closed days are forecast as 0.")
    st.caption(" ".join(notes))

    table = f[["date", "open", "promo", "predicted_sales", "lower_bound", "upper_bound", "schedule_source", "interval_note"]].copy()
    table["date"] = table["date"].dt.date
    with st.expander("Forecast table", expanded=False):
        st.dataframe(table.round(0), width="stretch", hide_index=True)
    st.download_button("Download forecast as CSV", table.to_csv(index=False).encode(),
                       file_name=f"demandcast_store_{store}_{weeks}w.csv", mime="text/csv")

# =========================================================================== Performance
elif page == "Model Performance":
    require("metrics")
    st.title("Model performance")
    metrics, cats = load("metrics"), load("category_metrics")
    bt_cfg = meta.get("backtest", {})
    scope = meta.get("evaluation_scope", {})

    c = st.columns(4)
    kpi(c[0], "Backtest folds", f"{bt_cfg.get('folds', '–')} × {bt_cfg.get('horizon_days', '–')} days",
        f"{bt_cfg.get('window', '')} window")
    kpi(c[1], "Final holdout", f"{bt_cfg.get('holdout_days', '–')} days", f"after {bt_cfg.get('holdout_origin', '–')}")
    kpi(c[2], "Benchmark stores", fmt(len(scope.get("common_benchmark_stores", [])) or load("benchmark")["store"].nunique()), "all five models", "teal")
    kpi(c[3], "Selection metric", "WAPE", "lower is better", "teal")
    st.write("")

    stage = st.radio("Evaluation period", ["Backtest (model selection)", "Final holdout (untouched test)"], horizontal=True)
    stg = "backtest" if stage.startswith("Backtest") else "holdout"
    cols = [c for c in ["model", "n_obs", "MAE", "MAPE_%", "sMAPE_%", "WAPE_%", "bias_%", "improvement_vs_seasonal_naive_%", "train_time_s"] if c in metrics]
    bench = metrics[(metrics["stage"] == stg) & (metrics["scope"] == "common benchmark")]
    full = metrics[(metrics["stage"] == stg) & (metrics["scope"] == "all stores")]

    st.subheader("Common benchmark: all five models, same stores and days")
    st.caption(f"Representative stores {scope.get('common_benchmark_stores', [])}, chosen from training data "
               "(two per demand group). Scored on open days only.")
    st.dataframe(bench[cols].rename(columns={"improvement_vs_seasonal_naive_%": "vs seasonal naive %",
                                             "train_time_s": "train time (s)"}).round(2),
                 width="stretch", hide_index=True)

    long = bench.melt(id_vars="model", value_vars=["MAE", "MAPE_%", "sMAPE_%", "WAPE_%"], var_name="metric")
    fig = px.bar(long, x="model", y="value", color="model", facet_col="metric", facet_col_wrap=4,
                 category_orders={"model": MODEL_ORDER}, color_discrete_map=MODEL_COLORS,
                 title="MAE, MAPE, sMAPE and WAPE by model (common benchmark)")
    fig.update_yaxes(matches=None, showticklabels=True, title="")
    fig.update_xaxes(title="", tickangle=-40)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(showlegend=False)
    fig = style_fig(fig, 400)
    fig.update_layout(margin=dict(b=40))
    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)
    imp = bench[bench["model"] != "Seasonal naive"]
    fig = px.bar(imp, x="model", y="improvement_vs_seasonal_naive_%", color="model", color_discrete_map=MODEL_COLORS,
                 category_orders={"model": MODEL_ORDER}, title="WAPE improvement over seasonal naive (%)",
                 labels={"improvement_vs_seasonal_naive_%": "Improvement (%)", "model": "Model"})
    fig.add_hline(y=0, line_color=GREY)
    fig.update_layout(showlegend=False)
    col1.plotly_chart(style_fig(fig), width="stretch")
    if cats is not None:
        cs = cats[(cats["stage"] == stg) & (cats["scope"] == "all stores")]
        fig = px.bar(cs, x="demand_group", y="WAPE_%", color="model", barmode="group",
                     category_orders={"demand_group": fc.DEMAND_GROUPS, "model": MODEL_ORDER},
                     color_discrete_map=MODEL_COLORS, title="WAPE by store demand group (all stores)",
                     labels={"demand_group": "Demand group", "WAPE_%": "WAPE (%)"})
        col2.plotly_chart(style_fig(fig), width="stretch")

    st.subheader(f"All {meta.get('n_stores', 1115)} stores: models that scale")
    st.caption("SARIMA and Prophet fit one model per store and were only run on the benchmark stores, so they "
               "don't appear here. Don't compare these numbers directly with the table above: different stores.")
    st.dataframe(full[cols].rename(columns={"improvement_vs_seasonal_naive_%": "vs seasonal naive %",
                                            "train_time_s": "train time (s)"}).round(2),
                 width="stretch", hide_index=True)

    if stg == "holdout" and {"holdout_interval_coverage_%", "holdout_avg_interval_width"}.issubset(metrics.columns):
        cov = metrics[(metrics["stage"] == "holdout") & metrics["holdout_interval_coverage_%"].notna()]
        st.subheader("Prediction-interval coverage on the holdout")
        st.dataframe(cov[["model", "scope", "holdout_interval_coverage_%", "holdout_avg_interval_width"]].round(1),
                     width="stretch", hide_index=True)
        st.caption(f"Nominal level {int(meta.get('interval_level', 0.9) * 100)}%. Coverage below nominal means the "
                   "intervals were too narrow for this period; the deployed intervals were recalibrated with holdout errors.")

    bm = load("benchmark")
    if bm is not None:
        st.subheader("Actual vs predicted")
        c1, c2 = st.columns(2)
        s = c1.selectbox("Benchmark store", sorted(bm["store"].unique()))
        bm_stage = bm[bm["stage"] == stg]
        folds = sorted(bm_stage["fold"].dropna().unique().tolist(), key=str)
        fold = c2.selectbox("Fold", folds) if stg == "backtest" else None
        g = bm_stage[bm_stage["store"] == s]
        if fold is not None:
            g = g[g["fold"].astype(str) == str(fold)]
        fig = go.Figure()
        a = g[g["model"] == "LightGBM"].sort_values("date")
        fig.add_trace(go.Scatter(x=a["date"], y=a["actual"], name="Actual", line=dict(color=NAVY, width=2.5)))
        for m in ["Seasonal naive", "SARIMA", "Prophet", "LightGBM"]:
            gm = g[g["model"] == m].sort_values("date")
            fig.add_trace(go.Scatter(x=gm["date"], y=gm["pred"], name=m, line=dict(color=MODEL_COLORS[m], width=1.6)))
        fig.update_layout(title=f"Store {s}", xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    imp_df = load("importance")
    with st.expander("Why LightGBM was selected, and what it relies on"):
        st.markdown(f"- **Best benchmark model:** {meta.get('best_benchmark_model', '–')}\n"
                    f"- **Production model:** {meta.get('production_model', '–')}\n"
                    f"- **Reason:** {meta.get('production_reason', '–')}\n"
                    "- SARIMA and Prophet are reasonable per-store models but need one fit per store and were "
                    "clearly less accurate on the benchmark.")
        if imp_df is not None:
            top = imp_df.head(15).sort_values("gain_share_%")
            fig = px.bar(top, x="gain_share_%", y="feature", orientation="h", color_discrete_sequence=[BLUE],
                         labels={"gain_share_%": "Share of total gain (%)", "feature": ""},
                         title="LightGBM feature importance (final model)")
            st.plotly_chart(style_fig(fig, 430), width="stretch")
        abl = meta.get("islamic_feature_ablation")
        if abl:
            st.markdown("**Ramadan / Eid feature test** (experimental features, stores are in Germany):")
            st.dataframe(pd.DataFrame(abl), width="stretch", hide_index=True)

# =========================================================================== Inventory
elif page == "Inventory Planner":
    require("forecasts")
    st.title("Inventory planner")
    cum = load("cum_calib")
    if cum is None:
        bm = load("benchmark")
        b = bm[(bm["stage"] == "backtest") & (bm["model"] == meta.get("production_model", "LightGBM"))].sort_values("horizon").copy()
        keys = ["store", "fold"]
        b["a"] = b.groupby(keys)["actual"].cumsum()
        b["p"] = b.groupby(keys)["pred"].cumsum()
        b["ratio"] = b["a"] / b["p"].replace(0, np.nan)
        cum = b.groupby("horizon")["ratio"].quantile([.8,.9,.95]).unstack().dropna().reset_index()
        cum.columns = ["days", "q80", "q90", "q95"]
        cum = cum.set_index("days").reindex(range(1, int(cum.days.max()) + 1)).bfill().reset_index()
        st.warning("Safety stock is estimated from representative-store backtests, not all stores. Coverage is not guaranteed; longer horizons reuse the last available calibration.")
    fcst = load("forecasts")
    st.markdown('<p class="muted">Order-up-to recommendation based on the forecast and its measured error. '
                'Rossmann reports revenue, not units: leave the unit price at 1 to plan in sales value, or enter '
                'an average price per unit to convert.</p>', unsafe_allow_html=True)

    left, right = st.columns([1, 2.2])
    with left:
        store = store_selector("inv_store")
        unit_price = st.number_input("Average price per unit", min_value=0.01, value=1.0, step=0.5)
        current = st.number_input("Current inventory", min_value=0.0, value=20000.0, step=1000.0)
        incoming = st.number_input("Incoming inventory (on order)", min_value=0.0, value=5000.0, step=1000.0)
        backorders = st.number_input("Backorders", min_value=0.0, value=0.0, step=500.0)
        lead = st.slider("Supplier lead time (days)", 1, 28, 5)
        review = st.slider("Review period (days)", 1, 28, 7)
        levels = [int(c[1:]) / 100 for c in cum.columns if c.startswith("q") and int(c[1:]) >= 80]
        service = st.select_slider("Service level", options=levels, value=0.95 if 0.95 in levels else levels[-1],
                                   format_func=lambda v: f"{v:.0%}")

    daily = fcst[fcst["store"] == store].sort_values("horizon")["predicted_sales"].to_numpy()
    rec = fc.recommend_order(daily, lead, review, current, incoming, backorders, service, cum, unit_price)

    with right:
        k = st.columns(3)
        kpi(k[0], "Expected demand", fmt(rec["expected_demand"]), f"next {rec['protection_period_days']} days")
        kpi(k[1], "Inventory position", fmt(rec["inventory_position"]), "current + incoming − backorders", "teal")
        kpi(k[2], "Safety stock", fmt(rec["safety_stock"]), f"{service:.0%} service level", "teal")
        st.write("")
        k = st.columns(2)
        kpi(k[0], "Target stock", fmt(rec["target_stock"]), "expected demand + safety stock")
        kpi(k[1], "Suggested order quantity", fmt(rec["order_quantity"]), "rounded up to whole units")
        st.write("")
        if rec["warnings"]:
            for w in rec["warnings"]:
                st.warning(w)
        else:
            st.success("Stock covers expected demand plus safety stock for the protection period.")

        P = min(rec["protection_period_days"], len(daily))
        cumf = np.cumsum(daily[:P] / unit_price)
        x = np.arange(1, P + 1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=cumf, name="Cumulative expected demand", line=dict(color=BLUE, width=2.5)))
        fig.add_hline(y=rec["inventory_position"], line=dict(color=ORANGE, dash="dash"),
                      annotation_text="Inventory position", annotation_position="top left")
        fig.add_hline(y=rec["target_stock"], line=dict(color=TEAL, dash="dot"),
                      annotation_text="Target stock", annotation_position="bottom right")
        fig.add_vline(x=lead, line=dict(color=GREY, dash="dot"))
        fig.update_layout(title="Demand over the protection period", xaxis_title="Days after forecast origin", yaxis_title="Units (sales ÷ unit price)")
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    with st.expander("How the order quantity is calculated", expanded=True):
        st.markdown(f"""
| Step | Value |
|---|---|
| Protection period = lead time + review period | {lead} + {review} = **{rec['protection_period_days']} days** |
| Expected demand = sum of daily forecasts | **{fmt(rec['expected_demand'])}** |
| Safety stock = expected demand × (calibrated ratio − 1) | {fmt(rec['expected_demand'])} × ({rec['calibration_ratio']:.3f} − 1) = **{fmt(rec['safety_stock'])}** |
| Target stock = expected demand + safety stock | **{fmt(rec['target_stock'])}** |
| Inventory position = current + incoming − backorders | {fmt(current)} + {fmt(incoming)} − {fmt(backorders)} = **{fmt(rec['inventory_position'])}** |
| Order = ceil(max(0, target − position)) | **{fmt(rec['order_quantity'])}** |

The calibrated ratio is the {service:.0%} quantile of *actual ÷ forecast* demand summed over
{min(rec['protection_period_days'], int(cum['days'].max()))} days, measured on past out-of-sample forecasts.
That's more honest than adding up daily upper bounds. Assumptions: lead time is fixed, demand is in sales value
divided by your unit price, and stock arriving within the lead time is already counted as incoming.
This is decision support, not a guaranteed optimal order.
""")

# =========================================================================== Scenarios
elif page == "Scenarios & Totals":
    require("forecasts")
    st.title("Scenarios & totals")
    fcst, groups = load("forecasts"), load("groups")
    tab1, tab2 = st.tabs(["Hierarchical totals", "Promotion what-if"])

    with tab1:
        st.markdown('<p class="muted">Store forecasts added up bottom-up, so store, store-type and chain totals always '
                    'agree. Store types are real Rossmann attributes, not invented regions.</p>', unsafe_allow_html=True)
        weeks = st.slider("Horizon (weeks)", 4, 12, 12, key="h_weeks")
        f = fcst[fcst["horizon"] <= weeks * 7].merge(groups[["store", "store_type"]], on="store", how="left")
        chain = f.groupby("date")[["predicted_sales", "lower_bound", "upper_bound"]].sum().reset_index()
        k = st.columns(3)
        kpi(k[0], "Chain forecast", f"{chain['predicted_sales'].sum() / 1e6:,.1f} m", f"next {weeks} weeks")
        kpi(k[1], "Average per day", f"{chain['predicted_sales'].mean() / 1e6:,.2f} m", "all stores", "teal")
        kpi(k[2], "Stores", fmt(f["store"].nunique()), "bottom-up", "teal")
        st.write("")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(chain["date"]) + list(chain["date"])[::-1],
                                 y=list(chain["upper_bound"]) + list(chain["lower_bound"])[::-1],
                                 fill="toself", fillcolor="rgba(31,95,173,0.12)", line=dict(width=0),
                                 name="Approximate envelope"))
        fig.add_trace(go.Scatter(x=chain["date"], y=chain["predicted_sales"], name="Chain forecast", line=dict(color=BLUE, width=2)))
        fig.update_layout(title="Chain-level daily forecast", xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(style_fig(fig), width="stretch")
        st.caption("The shaded band adds up store-level bounds. Store errors partly cancel, so the true chain-level "
                   "interval may differ; this band is not a calibrated aggregate interval.")
        t = (f.groupby("store_type")["predicted_sales"].agg(["sum", "count"]).rename(columns={"sum": "forecast", "count": "store_days"})
             .assign(stores=f.groupby("store_type")["store"].nunique()))
        t["share_%"] = 100 * t["forecast"] / t["forecast"].sum()
        wk = f.assign(week=(f["horizon"] - 1) // 7 + 1).groupby(["week", "store_type"])["predicted_sales"].sum().reset_index()
        col1, col2 = st.columns([1, 1.6])
        col1.dataframe(t.reset_index().rename(columns={"store_type": "Store type"}).round(1), width="stretch", hide_index=True)
        fig = px.bar(wk, x="week", y="predicted_sales", color="store_type",
                     labels={"week": "Forecast week", "predicted_sales": "Forecast sales", "store_type": "Store type"},
                     color_discrete_sequence=[BLUE, ORANGE, TEAL, GREY], title="Weekly forecast by store type")
        col2.plotly_chart(style_fig(fig, 360), width="stretch")

    with tab2:
        st.info("Hypothetical scenario analysis. The custom uplift below is entirely your assumption, not a measured causal effect.")
        c1, c2 = st.columns([1, 1])
        with c1:
            store = store_selector("promo_store")
        uplift = c2.slider("Assumed promotion uplift (%)", 0, 50, 15)
        f = fcst[fcst["store"] == store].sort_values("date")
        if "predicted_sales_no_promo" not in f:
            st.info("A separate no-promotion model forecast was not exported. The scenario uses the existing forecast as its reference, including any planned promotions.")
        base = f.get("predicted_sales_no_promo", f["predicted_sales"])
        scen = np.where(f["open"] == 1, base * (1 + uplift / 100), 0)
        k = st.columns(3)
        kpi(k[0], "Reference forecast", fmt(base.sum()), "next 12 weeks")
        kpi(k[1], "Planned promo calendar (model)", fmt(f["predicted_sales"].sum()),
            f"{(f['predicted_sales'].sum() / base.sum() - 1) * 100:+.1f}% vs baseline", "teal")
        kpi(k[2], f"Your scenario (+{uplift}% every open day)", fmt(scen.sum()),
            f"{(scen.sum() / base.sum() - 1) * 100:+.1f}% vs baseline", "teal")
        st.write("")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f["date"], y=base, name="Reference forecast", line=dict(color=GREY, width=2)))
        fig.add_trace(go.Scatter(x=f["date"], y=f["predicted_sales"], name="Model: planned promo calendar", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=f["date"], y=scen, name=f"Scenario: +{uplift}% uplift", line=dict(color=ORANGE, width=2, dash="dash")))
        fig.update_layout(title=f"Store {store}: promotion scenarios", xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(style_fig(fig, 420), width="stretch")

# =========================================================================== About
else:
    st.title("About DemandCast")
    bt_cfg = meta.get("backtest", {})
    st.markdown(f"""
**Objective.** Help retail managers avoid both overstock and stockouts by forecasting store demand 4–12 weeks
ahead, showing how uncertain that forecast is, and turning it into an order quantity.

**Dataset.** [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data) (Kaggle):
daily sales for 1,115 German drugstores, {meta.get('dataset_date_range', ['', ''])[0]} to
{meta.get('dataset_date_range', ['', ''])[1]}, with opening status, promotions, holidays and store attributes.
The data has no product level, so each forecast series is one store, and sales are revenue, not units.

**Models**
- Naive and seasonal naive (weekly) baselines
- SARIMA with known open / promo / holiday inputs (statsmodels), one model per store
- Prophet with promo, holiday and Ramadan / Eid regressors, one model per store
- LightGBM: one global model for all stores, recursive multi-step forecasting

**Validation.** Expanding-window walk-forward backtest: {bt_cfg.get('folds', 3)} folds of
{bt_cfg.get('horizon_days', 28)} days for model selection, then an untouched {bt_cfg.get('holdout_days', 42)}-day holdout.
No random splits. All five models are compared on the same representative stores; scalable models are also
scored on all stores and reported separately.

**Features.** Lags (1, 7, 14, 28, 56, 364 days), rolling mean / std / min / max on open-day sales (shifted, per store),
same-weekday average, calendar and cyclical encodings, public holidays, promo flags, store attributes, and
experimental Ramadan / Eid indicators.

**Holiday assumptions.** Historical holidays come from Rossmann's own data. Future holidays come from `test.csv`
where available, otherwise nationwide German holidays. Eid dates come from the `holidays` package (Pakistan
calendar) and Ramadan is approximated as the 30 days before Eid-ul-Fitr. The stores are in Germany, so
these Islamic-calendar features are experimental, and their incremental accuracy gain is not recorded in these artifacts.

**Forecasting method.** The final LightGBM model is trained on historical data and forecasts 84 days from
{origin.date()}. It uses the planned opening and promotion calendar (test.csv for the first 48 days,
store-specific weekly patterns after that). Intervals come from out-of-sample actual / forecast ratios by forecast week.

**Limitations**
- Revenue, not units; no product-level detail.
- Future opening / promo plan beyond test.csv is rule-based.
- SARIMA and Prophet were benchmarked on 6 stores only.
- Holdout interval coverage is not recorded in these artifacts.
- Forecasts start at the dataset's end date and are not live.

**Technology.** Python, pandas, NumPy, statsmodels, Prophet, LightGBM, holidays, scikit-learn, Matplotlib,
Seaborn, Plotly, Streamlit.

**Links.** GitHub repository: [ADD_ACTUAL_GITHUB_REPOSITORY_URL] · Author:
[GitHub](https://github.com/zillerehman-dev) · [LinkedIn](https://www.linkedin.com/in/zillerehman05/)
""")
    st.caption(f"Artifacts generated {meta.get('generated_at', '–')} in {meta.get('mode', '–')} mode.")
