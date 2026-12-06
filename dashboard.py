"""
Adaptive Outlier Detection in Electricity Demand — project dashboard.

Run (after `python run_all.py` has produced the results):
    streamlit run dashboard.py
or double-click run_dashboard.bat.

Every number on every page is read from the files the pipeline writes
(results/tables, results/figures, data/processed). Nothing is hard-coded,
so the dashboard always shows YOUR latest run.
"""
from pathlib import Path
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
PROC = ROOT / "data" / "processed"

st.set_page_config(page_title="Adaptive Outlier Detection", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def load_csv(path: str, parse=None) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=parse or [])


def table(name: str) -> pd.DataFrame | None:
    return load_csv(str(TAB / name))


def missing(what: str, step: str) -> None:
    st.info(f"**{what}** not found yet. Run `{step}` (or `python run_all.py`) and refresh this page.")


def fmt(v, nd=1):
    try:
        return f"{float(v):,.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def sig(p) -> str:
    try:
        return "significant (p < 0.05)" if float(p) < 0.05 else f"not significant (p = {float(p):.2f})"
    except (TypeError, ValueError):
        return ""


def show_fig(name: str, caption: str = "") -> None:
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


def line_chart(df: pd.DataFrame, x: str, cols: list[str], title: str, colors=None, height=320):
    long = df[[x] + cols].melt(x, var_name="series", value_name="MW")
    enc_color = alt.Color("series:N", legend=alt.Legend(orient="top", title=None))
    if colors:
        enc_color = alt.Color("series:N", scale=alt.Scale(domain=cols, range=colors),
                              legend=alt.Legend(orient="top", title=None))
    ch = (alt.Chart(long).mark_line(strokeWidth=1.3)
          .encode(x=alt.X(f"{x}:T", title=None), y=alt.Y("MW:Q", title="MW", scale=alt.Scale(zero=False)),
                  color=enc_color, tooltip=[f"{x}:T", "series:N", alt.Tooltip("MW:Q", format=",.0f")])
          .properties(title=title, height=height))
    st.altair_chart(ch, width="stretch")


# ---------------------------------------------------------------- sidebar
PAGES = [
    "Overview",
    "Forecasting",
    "Outlier detection (live)",
    "Synthetic anomaly benchmark",
    "Topology extension (what's new)",
    "Drift & retraining",
    "Weather",
    "Early warning",
    "Data & leakage checks",
    "All figures",
]
st.sidebar.title("⚡ Adaptive Outlier Detection")
st.sidebar.caption("PJM East hourly electricity demand, 2002–2018")
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Team: Mohit Jain, Aadyant Gupta, Ayushi Solanki, Parth Bhadola  \nGuide: Dr. Gouranga Duari  \nUPES, B.Tech CSE (Data Science)")
if st.sidebar.button("Reload results"):
    st.cache_data.clear()
    st.rerun()


# ================================================================ OVERVIEW
if page == "Overview":
    st.title("Adaptive Outlier Detection for Early Warning of Extreme Events")
    st.markdown(
        "Fixed thresholds fail on electricity demand because its level and spread change with the hour, "
        "the weekday and the season. This project forecasts each hour **one day ahead**, studies the gap "
        "between actual and forecast load (the **residual**) and compares outlier detectors on it. "
        "On top of that adaptive outlier-detection pipeline we added a **topology (TDA) layer** and tested "
        "whether it improves forecasting, detection, drift detection and early warning."
    )

    sel = TAB / "model_selection.json"
    frz = table("phase5_frozen_test_evaluation.csv")
    syn = table("topology_anomaly_results.csv")
    abl = table("topology_ablation.csv")
    c1, c2, c3, c4 = st.columns(4)
    if frz is not None:
        te = frz[frz["split"].str.contains("test", case=False)].iloc[0]
        va = frz[frz["split"].str.contains("val", case=False)].iloc[0]
        c1.metric("Day-ahead forecast error (test)", f"{fmt(te['MAE'], 0)} MW",
                  f"{fmt(te['MAE'] - va['MAE'], 0)} MW vs validation", delta_color="inverse")
        c2.metric("Variance explained (test R²)", fmt(te["R2"], 3))
    else:
        c1.info("Run 05_residual_analysis.py")
    if syn is not None:
        ov = syn[syn["scope"] == "overall"].sort_values("pr_auc_mean", ascending=False)
        best = ov.iloc[0]
        c3.metric("Best outlier detector (synthetic PR-AUC)", fmt(best["pr_auc_mean"], 2))
        c3.caption(f"**{best['detector']}**")
    if abl is not None:
        full = abl[abl["ablation"].str.startswith("Full Hybrid")].iloc[0]
        c4.metric("Topology effect on forecast error", f"{full['delta_MAE_vs_conv']:+.1f} MW")
        c4.caption(sig(full["p_value_vs_conv"]))

    st.subheader("Pipeline")
    st.code(
        "Raw hourly load ─► Audit & cleaning (Phase 0) ─► EDA (1) ─► Features, leakage-checked (2)\n"
        "      ─► Time-ordered split (3) ─► Day-ahead forecast, frozen model (4–5)\n"
        "      ─► Residual = actual − forecast ─► Outlier detectors (6) ─► Synthetic anomaly test (7)\n"
        "      ─► Drift tests (8) ─► Weather (9) ─► Retraining strategies (10) ─► Early warning (11) ─► PJM West (12)\n"
        "NEW: topology features / scores tested in Phases 4B–4E, 6, 7, 8, 9, 10, 11, 12",
        language=None)

    st.subheader("What the pipeline has produced so far")
    checks = [
        ("Forecast baselines", "forecast_results.csv", "04_forecasting_baselines.py"),
        ("Topology forecasting ablation", "topology_ablation.csv", "04e_topological_forecasting.py"),
        ("Frozen test evaluation", "phase5_frozen_test_evaluation.csv", "05_residual_analysis.py"),
        ("Detector comparison", "phase6_detector_comparison.csv", "06_anomaly_detection.py"),
        ("Synthetic anomaly benchmark", "topology_anomaly_results.csv", "07_synthetic_anomaly_evaluation.py"),
        ("Drift analysis", "topology_drift_results.csv", "08_drift_topology_analysis.py"),
        ("Weather ablation", "phase9_weather_ablation.csv", "09_weather_integration.py"),
        ("Retraining strategies", "phase10_drift_adaptation_results.csv", "10_drift_adaptation.py"),
        ("Early warning", "phase11_early_warning_results.csv", "11_topological_early_warning.py"),
        ("PJM West generalisation", "phase12_pjmw_generalization.csv", "12_generalization_ablation.py"),
    ]
    st.dataframe(pd.DataFrame([{"Step": n, "Script": s, "Status": "✅ done" if (TAB / f).exists() else "⏳ not run"}
                               for n, f, s in checks]), hide_index=True, width="stretch")
    if sel.exists():
        ms = json.load(open(sel))
        st.caption(f"Selected forecasting model: **{ms['selected_model']}** "
                   f"({ms.get('gbm_backend', '')}), validation MAE {fmt(ms['val_MAE'])} MW. Rule: {ms['selection_rule']}")


# ================================================================ FORECASTING
elif page == "Forecasting":
    st.title("Day-ahead forecasting (H24)")
    st.caption("Every input is at least 24 hours old, so an anomaly cannot leak into its own forecast.")
    fr = table("forecast_results.csv")
    if fr is None:
        missing("forecast_results.csv", "04_forecasting_baselines.py")
    else:
        h24 = fr[fr["horizon"] == "H24"] if "horizon" in fr else fr
        st.subheader("Validation 2015–2016")
        st.dataframe(h24[["model", "MAE", "RMSE", "MAPE_%", "R2", "MAE_peak_hours", "skill_vs_naive_24h_%"]]
                     .sort_values("MAE").round(2), hide_index=True, width="stretch")
        ch = (alt.Chart(h24).mark_bar().encode(
            x=alt.X("MAE:Q", title="MAE (MW, lower is better)"), y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.condition(alt.datum.model == "gbm_h24_compact", alt.value("#2a78d6"), alt.value("#9aa5b1")),
            tooltip=["model", alt.Tooltip("MAE:Q", format=",.1f")]).properties(height=220))
        st.altair_chart(ch, width="stretch")

    wf = table("forecast_walkforward.csv")
    if wf is not None:
        st.subheader("Walk-forward backtest (train on all earlier years, test on the next)")
        st.altair_chart(alt.Chart(wf).mark_line(point=True).encode(
            x=alt.X("test_year:O", title="Test year"), y=alt.Y("MAE:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["test_year", "model", alt.Tooltip("MAE:Q", format=",.0f")]).properties(height=280),
            width="stretch")

    res = load_csv(str(PROC / "residuals_h24.csv.gz"), parse=["period_start"])
    if res is not None:
        st.subheader("Explore actual vs forecast")
        oos = res[res["split"].isin(["val", "test"])]
        lo, hi = oos["period_start"].min().date(), oos["period_start"].max().date()
        c1, c2 = st.columns([1, 3])
        start = c1.date_input("Start date", value=pd.Timestamp("2016-07-11").date(), min_value=lo, max_value=hi)
        days = c1.slider("Days", 1, 31, 7)
        win = oos[(oos["period_start"] >= pd.Timestamp(start)) &
                  (oos["period_start"] < pd.Timestamp(start) + pd.Timedelta(days=days))]
        with c2:
            if len(win):
                line_chart(win.rename(columns={"PJME_MW": "actual", "predicted": "forecast"}),
                           "period_start", ["actual", "forecast"], f"{start} + {days} days",
                           colors=["#222222", "#eb6834"])
        if len(win):
            ok = win[win["eval_ok"]]
            c1.metric("MAE in window", f"{fmt(ok['abs_error'].mean(), 0)} MW")
            c1.metric("Largest miss", f"{fmt(ok['residual'].abs().max(), 0)} MW")

    frz = table("phase5_frozen_test_evaluation.csv")
    if frz is not None:
        st.subheader("Frozen model: validation vs held-out test (2017–2018)")
        st.dataframe(frz.round(2), hide_index=True, width="stretch")
    show_fig("phase5_residual_diagnostics.png", "Residual diagnostics")


# ================================================================ LIVE DETECTION
elif page == "Outlier detection (live)":
    st.title("Outlier detection on forecast residuals")
    st.caption("Thresholds are the 99th percentile of each score on 2015–2016 validation; the same thresholds are "
               "applied to 2017–2018. Real data has no labels, so flagged hours are **candidates**, not confirmed anomalies.")
    sc = load_csv(str(PROC / "phase6_anomaly_scores.csv.gz"), parse=["period_start"])
    comp = table("phase6_detector_comparison.csv")
    if sc is None or comp is None:
        missing("Phase 6 scores", "06_anomaly_detection.py")
    else:
        det_map = dict(zip(comp["detector"], comp["column"]))
        thr_map = dict(zip(comp["detector"], comp["val_P99_threshold"]))
        c1, c2 = st.columns([1, 3])
        det = c1.selectbox("Detector", list(det_map))
        col = det_map[det]
        sc = sc[sc["split"].isin(["val", "test"])]
        lo, hi = sc["period_start"].min().date(), sc["period_start"].max().date()
        start = c1.date_input("Start date", value=pd.Timestamp("2016-06-01").date(), min_value=lo, max_value=hi)
        days = c1.slider("Days", 3, 60, 21)
        w = sc[(sc["period_start"] >= pd.Timestamp(start)) &
               (sc["period_start"] < pd.Timestamp(start) + pd.Timedelta(days=days))].copy()
        thr = float(thr_map[det])
        w["flag"] = (w[col] >= thr) & w["eval_ok"]
        c1.metric("Flagged hours in window", int(w["flag"].sum()))
        c1.metric("Threshold", fmt(thr, 3))
        with c2:
            base = alt.Chart(w).encode(x=alt.X("period_start:T", title=None))
            load = base.mark_line(color="#222222", strokeWidth=1.1).encode(
                y=alt.Y("PJME_MW:Q", title="Load (MW)", scale=alt.Scale(zero=False)))
            fc = base.mark_line(color="#eb6834", strokeWidth=1.0, opacity=0.8).encode(y="predicted:Q")
            pts = alt.Chart(w[w["flag"]]).mark_circle(color="#d62728", size=60).encode(
                x="period_start:T", y="PJME_MW:Q", tooltip=["period_start:T", alt.Tooltip("PJME_MW:Q", format=",.0f"),
                                                            alt.Tooltip("residual:Q", format=",.0f")])
            st.altair_chart((load + fc + pts).properties(height=260, title="Load (black), forecast (orange), flagged hours (red)"),
                            width="stretch")
            score = base.mark_line(color="#2a78d6", strokeWidth=1.0).encode(y=alt.Y(f"{col}:Q", title=f"{det} score"))
            rule = alt.Chart(pd.DataFrame({"thr": [thr]})).mark_rule(color="#d62728", strokeDash=[4, 3]).encode(y="thr:Q")
            st.altair_chart((score + rule).properties(height=200), width="stretch")
        fl = w[w["flag"]][["period_start", "PJME_MW", "predicted", "residual", col]].rename(
            columns={"period_start": "hour start", "PJME_MW": "actual MW", col: "score"})
        if len(fl):
            st.subheader("Flagged hours (candidates)")
            st.dataframe(fl.round(1), hide_index=True, width="stretch")
        st.subheader("Alert rates per detector")
        st.dataframe(comp[["detector", "val_P99_threshold", "val_alert_pct", "test_alert_pct"]].round(4),
                     hide_index=True, width="stretch")
    show_fig("topology_change_score.png", "Topology change scores (Phase 6)")


# ================================================================ SYNTHETIC
elif page == "Synthetic anomaly benchmark":
    st.title("Controlled synthetic anomaly benchmark (Phase 7)")
    st.caption("Known faults (spikes, drops, level shifts, ramps, variance bursts) are injected into a copy of "
               "2015–2016. Detectors are calibrated on the clean other year, and knock-on forecast errors are "
               "excluded. Synthetic results are never mixed with real data.")
    syn = table("topology_anomaly_results.csv")
    if syn is None:
        missing("topology_anomaly_results.csv", "07_synthetic_anomaly_evaluation.py")
    else:
        ov = syn[syn["scope"] == "overall"].sort_values("pr_auc_mean", ascending=False)
        n_runs = int(ov["n_runs"].iloc[0]) if "n_runs" in ov else None
        if n_runs:
            st.caption(f"{n_runs} out-of-sample runs; {int(ov['n_episodes'].iloc[0])} injected episodes per detector.")
        ov["kind"] = np.where(ov["detector"].str.contains("Topology"), "topology (new)",
                              np.where(ov["detector"].str.contains("Combined"), "combined (new)", "residual (baseline)"))
        bars = alt.Chart(ov).mark_bar().encode(
            x=alt.X("pr_auc_mean:Q", title="PR-AUC (higher is better)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("detector:N", sort="-x", title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["residual (baseline)", "topology (new)", "combined (new)"],
                                                      range=["#2a78d6", "#eb6834", "#1baf7a"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["detector", alt.Tooltip("pr_auc_mean:Q", format=".3f"), alt.Tooltip("pr_auc_std:Q", format=".3f")])
        err = alt.Chart(ov).mark_errorbar().encode(
            x=alt.X("lo:Q"), x2="hi:Q", y=alt.Y("detector:N", sort="-x")).transform_calculate(
            lo="datum.pr_auc_mean - datum.pr_auc_std", hi="datum.pr_auc_mean + datum.pr_auc_std")
        st.altair_chart((bars + err).properties(height=320), width="stretch")
        cols = ["detector", "precision_mean", "recall_mean", "f1_mean", "pr_auc_mean", "false_alarms_per_month_mean",
                "event_recall_mean", "event_recall_ci_low", "event_recall_ci_high", "mean_delay_h_mean"]
        st.dataframe(ov[[c for c in cols if c in ov]].round(3), hide_index=True, width="stretch")
        bt = syn[syn["scope"] == "by_type"]
        if len(bt):
            st.subheader("Event recall by anomaly type")
            st.altair_chart(alt.Chart(bt).mark_rect().encode(
                x=alt.X("subset:N", title=None), y=alt.Y("detector:N", title=None),
                color=alt.Color("event_recall_mean:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="recall"),
                tooltip=["detector", "subset", alt.Tooltip("event_recall_mean:Q", format=".2f")]).properties(height=300),
                width="stretch")
    show_fig("phase7_synthetic_anomaly_evaluation.png")


# ================================================================ TOPOLOGY
elif page == "Topology extension (what's new)":
    st.title("What we added: the topology (TDA) layer")
    st.markdown(
        "Compared with the MID-term pipeline, we added persistent-homology features computed from the shape of the "
        "last two weeks of load (window 336 h, delay 14 h, dimension 5, z-scored, every value at least 24 h old) "
        "and topology change scores. Each use is tested against the same pipeline **without** topology."
    )
    rows = []
    abl = table("topology_ablation.csv")
    if abl is not None:
        f = abl[abl["ablation"].str.startswith("Full Hybrid")].iloc[0]
        rows.append({"Task": "Day-ahead forecasting (val MAE, MW)",
                     "Without topology": fmt(abl.iloc[0]["MAE"]), "With topology": fmt(f["MAE"]),
                     "Effect": f"{f['delta_MAE_vs_conv']:+.1f} MW, {sig(f['p_value_vs_conv'])}"})
    syn = table("topology_anomaly_results.csv")
    if syn is not None:
        ov = syn[syn["scope"] == "overall"].set_index("detector")
        if {"Rolling MAD", "Combined (MAD + Topo)"} <= set(ov.index):
            rows.append({"Task": "Outlier detection (synthetic PR-AUC)",
                         "Without topology": fmt(ov.loc["Rolling MAD", "pr_auc_mean"], 3),
                         "With topology": fmt(ov.loc["Combined (MAD + Topo)", "pr_auc_mean"], 3),
                         "Effect": f"false alarms/month {fmt(ov.loc['Rolling MAD', 'false_alarms_per_month_mean'])} → "
                                   f"{fmt(ov.loc['Combined (MAD + Topo)', 'false_alarms_per_month_mean'])}"})
    w9 = table("phase9_weather_dm_tests.csv")
    if w9 is not None:
        r = w9[w9["split"].str.startswith("test") & w9["model_1"].str.contains("Simulated")
               & w9["model_1"].str.contains("TDA")]
        if len(r):
            r = r.iloc[0]
            rows.append({"Task": "Forecasting with weather (test MAE, MW)", "Without topology": fmt(r["MAE_2"]),
                         "With topology": fmt(r["MAE_1"]), "Effect": f"{r['delta_MAE']:+.1f} MW, {sig(r['p_value'])}"})
    bt = table("phase11_tda_gain_bootstrap.csv")
    if bt is not None:
        r = bt[(bt["horizon_h"] == bt["horizon_h"].max()) & (bt["model"] == "logreg")].iloc[0]
        rows.append({"Task": f"Early warning {int(r['horizon_h'])} h ahead (test PR-AUC)",
                     "Without topology": fmt(r["test_pr_auc_conv"], 3), "With topology": fmt(r["test_pr_auc_conv_tda"], 3),
                     "Effect": f"95% CI of gain [{r['diff_ci95_low']:+.3f}, {r['diff_ci95_high']:+.3f}]"})
    pj = table("phase12_pjmw_generalization.csv")
    if pj is not None:
        t = pj[pj["task"].str.startswith("H24_forecast") & pj["split"].str.contains("test")
               & pj["model"].str.contains("gbm")]
        if len(t) == 2:
            conv = t[t["model"].str.contains("conv")].iloc[0]
            hyb = t[t["model"].str.contains("hybrid")].iloc[0]
            rows.append({"Task": "PJM West forecasting (test MAE, MW)", "Without topology": fmt(conv["MAE"]),
                         "With topology": fmt(hyb["MAE"]),
                         "Effect": f"{hyb['MAE'] - conv['MAE']:+.1f} MW, {sig(hyb['DM_p_hyb_vs_conv'])}"})
    dr = table("topology_drift_results.csv")
    if dr is not None:
        det = dr[dr["method"] != "none"]
        n_pelt = int(det["method"].str.contains("PELT").sum())
        ph = det[det["method"].str.contains("Page-Hinkley")]
        n_topo = int((ph["representation"] == "topology").sum())
        n_conv = int((ph["representation"] != "topology").sum())
        rows.append({"Task": "Drift (deseasonalised): Page-Hinkley alarms", "Without topology": f"{n_conv} (load / errors)",
                     "With topology": f"{n_topo} (topology series)",
                     "Effect": f"PELT persistent change points across all series: {n_pelt}"})
    if rows:
        st.subheader("Verdict per task (computed from your latest run)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        missing("Topology results", "04e / 07 / 09 / 11 / 12")

    c1, c2 = st.columns(2)
    if abl is not None:
        c1.subheader("Forecasting ablation by topology group")
        c1.altair_chart(alt.Chart(abl).mark_bar().encode(
            x=alt.X("delta_MAE_vs_conv:Q", title="Change in MAE vs no topology (MW)"),
            y=alt.Y("ablation:N", sort=None, title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.condition(alt.datum.delta_MAE_vs_conv > 0, alt.value("#eb6834"), alt.value("#1baf7a")),
            tooltip=["ablation", alt.Tooltip("delta_MAE_vs_conv:Q", format="+.1f"), alt.Tooltip("p_value_vs_conv:Q", format=".4f")]
        ).properties(height=240), width="stretch")
    sens = table("tda_parameter_sensitivity.csv")
    if sens is not None:
        c2.subheader("Sensitivity to TDA settings")
        c2.dataframe(sens[["config", "MAE", "delta_MAE_vs_conv", "p_value_vs_conv"]].round(4),
                     hide_index=True, width="stretch")
    imp = table("topological_feature_importance.csv")
    if imp is not None:
        st.subheader("Permutation importance by feature group")
        g = imp.groupby("group")["mae_importance_mean"].sum().clip(lower=0)
        st.altair_chart(alt.Chart((g / g.sum() * 100).rename("share_%").reset_index()).mark_bar().encode(
            x=alt.X("share_%:Q", title="Share of importance (%)"), y=alt.Y("group:N", sort="-x", title=None, axis=alt.Axis(labelLimit=340)),
            tooltip=[alt.Tooltip("share_%:Q", format=".2f")]).properties(height=160), width="stretch")
    show_fig("topological_feature_importance.png")


# ================================================================ DRIFT
elif page == "Drift & retraining":
    st.title("Drift and retraining")
    dr = table("topology_drift_results.csv")
    if dr is None:
        missing("topology_drift_results.csv", "08_drift_topology_analysis.py")
    else:
        st.caption("All daily series are deseasonalised before change-point detection; PELT is offline, "
                   "Page-Hinkley is online with a threshold that gives zero alarms in 2011–2014.")
        cnt = (dr[dr["method"] != "none"].groupby(["series", "method"]).size().unstack(fill_value=0)
               .reindex(dr["series"].unique(), fill_value=0))
        st.subheader("Change points / alarms per series")
        st.dataframe(cnt, width="stretch")
        st.dataframe(dr.round(3), hide_index=True, width="stretch")
    show_fig("phase8_drift_topology_comparison.png")
    ad = table("phase10_drift_adaptation_results.csv")
    if ad is not None:
        st.subheader("Retraining strategies on 2017–2018 test")
        st.altair_chart(alt.Chart(ad).mark_bar().encode(
            x=alt.X("delta_test_MAE_vs_static:Q", title="Change in test MAE vs frozen model (MW)"),
            y=alt.Y("strategy:N", sort="x", title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.condition(alt.datum.delta_test_MAE_vs_static < 0, alt.value("#1baf7a"), alt.value("#eb6834")),
            tooltip=["strategy", "n_retrains", alt.Tooltip("delta_test_MAE_vs_static:Q", format="+.1f"),
                     alt.Tooltip("DM_p_vs_static:Q", format=".3f")]).properties(height=300), width="stretch")
        st.dataframe(ad.round(3), hide_index=True, width="stretch")
    show_fig("phase10_drift_adaptation.png")


# ================================================================ WEATHER
elif page == "Weather":
    st.title("Weather integration (Phase 9)")
    st.warning("ORACLE rows use the observed weather at the forecast hour, i.e. a perfect forecast. They are an "
               "upper bound only. The simulated-forecast rows add a realistic 2 °C error.")
    wa = table("phase9_weather_ablation.csv")
    if wa is None:
        missing("phase9_weather_ablation.csv", "09_weather_integration.py")
    else:
        split = st.radio("Split", ["val", "test"], horizontal=True)
        d = wa[wa["split"].str.startswith(split)]
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("MAE:Q", title="MAE (MW)"), y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.Color("weather_mode:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["model", alt.Tooltip("MAE:Q", format=",.1f")]).properties(height=300), width="stretch")
        st.dataframe(d.round(3), hide_index=True, width="stretch")
    dm = table("phase9_weather_dm_tests.csv")
    if dm is not None:
        st.subheader("Significance tests")
        st.dataframe(dm.round(4), hide_index=True, width="stretch")
    show_fig("phase9_weather_integration.png")


# ================================================================ EARLY WARNING
elif page == "Early warning":
    st.title("Early warning of extreme hours (Phase 11)")
    st.caption("Target: load above the training 99th percentile, h hours ahead. Lead time is measured to the start "
               "of each extreme episode. Only a small number of episodes fall in the test period.")
    ew = table("phase11_early_warning_results.csv")
    if ew is None:
        missing("phase11_early_warning_results.csv", "11_topological_early_warning.py")
    else:
        te = ew[ew["split"] == "test"].copy()
        te["setup"] = te["model"] + " · " + te["features"]
        st.altair_chart(alt.Chart(te).mark_line(point=True).encode(
            x=alt.X("horizon_h:O", title="Horizon (hours ahead)"), y=alt.Y("pr_auc:Q", title="Test PR-AUC"),
            color=alt.Color("setup:N", legend=alt.Legend(orient="right", title=None)),
            tooltip=["setup", "horizon_h", alt.Tooltip("pr_auc:Q", format=".3f")]).properties(height=320),
            width="stretch")
        st.dataframe(te[["horizon_h", "model", "features", "pr_auc", "f1", "event_recall_timely",
                         "mean_lead_to_onset_h", "false_warn_per_mo"]].round(3), hide_index=True, width="stretch")
    bt = table("phase11_tda_gain_bootstrap.csv")
    if bt is not None:
        st.subheader("Does topology add anything? (bootstrap 95% CI of PR-AUC gain)")
        st.dataframe(bt, hide_index=True, width="stretch")
    show_fig("phase11_early_warning.png")


# ================================================================ DATA
elif page == "Data & leakage checks":
    st.title("Data, split and leakage checks")
    sp = table("split_summary.csv")
    if sp is not None:
        st.subheader("Time-ordered split (never random)")
        st.dataframe(sp, hide_index=True, width="stretch")
    la = table("tda_leakage_audit.csv")
    if la is not None:
        st.subheader("Topology feature leakage audit")
        st.dataframe(la, hide_index=True, width="stretch")
    rs = table("residual_summary_stats.csv")
    if rs is not None:
        st.subheader("Residual summary (validation)")
        st.dataframe(rs, hide_index=True, width="stretch")
    clean = load_csv(str(PROC / "pjme_clean.csv"), parse=["Datetime"])
    if clean is not None:
        st.subheader("Cleaned series (daily mean)")
        d = clean.set_index("Datetime")["PJME_MW"].resample("D").mean().reset_index()
        line_chart(d, "Datetime", ["PJME_MW"], "PJM East daily mean load", colors=["#2a78d6"], height=260)
        c1, c2, c3 = st.columns(3)
        c1.metric("Hours", f"{len(clean):,}")
        c2.metric("Imputed hours (flagged)", int(clean["is_imputed"].sum()))
        c3.metric("Duplicate hours averaged", int(clean["is_dup_averaged"].sum()))


# ================================================================ FIGURES
elif page == "All figures":
    st.title("All generated figures")
    figs = sorted(FIG.glob("*.png")) if FIG.exists() else []
    figs += sorted((ROOT / "fig_04").glob("*.png")) if (ROOT / "fig_04").exists() else []   # Phase 4 figures
    if not figs:
        missing("Figures", "run_all.py")
    q = st.text_input("Filter by name", "")
    for p in figs:
        if q.lower() in p.name.lower():
            st.markdown(f"**{p.stem}**")
            st.image(str(p), width="stretch")
