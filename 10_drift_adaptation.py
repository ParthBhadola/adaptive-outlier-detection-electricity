# %% [markdown]
# # 10 — Drift Adaptation: Static vs. Periodic vs. Drift-Triggered Retraining (FINAL)
#
# **Goal:** Evaluate whether selective retraining triggered by residual drift
# (Page-Hinkley on OOS error) or topological structural drift (Page-Hinkley on
# `tda_h1_landscape_l1`) improves 24h-ahead forecasting over the static frozen model
# (`2002–2014`) across `2015–2018`, compared against periodic expanding/sliding baselines.
#
# **Causality guarantee (revised):** a model that starts forecasting day $D$ is fitted only on
# targets with `period_start < D - 24h`. Day-ahead forecasts for the first hours of $D$ are
# issued during $D-1$, so the old cutoff (`< D`) used up to 23 h of targets the forecaster
# would not yet have had.
#
# **Fair comparison (revised):** every drift-triggered strategy is run with BOTH training-memory
# options (expanding and 5-year sliding), so the effect of the trigger is no longer confounded
# with the effect of throwing away old data. Page-Hinkley inputs are deseasonalised with
# month-of-year means/stds from 2011–2014 (raw daily MAE and topology follow the seasons, which
# made the detector fire every spring and autumn).

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import os
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import joblib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
try:
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
TDA_PATH       = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
WF_PRED_PATH   = PROJECT_ROOT / "data" / "processed" / "walkforward_predictions.csv.gz"
MODEL_SEL_PATH = PROJECT_ROOT / "results" / "tables" / "model_selection.json"
FROZEN_PATH    = PROJECT_ROOT / "models" / "gbm_h24_compact_frozen.joblib"
FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"

TIME_COL       = "Datetime"
TARGET         = "PJME_MW"
RANDOM_SEED    = 42
FIG_DPI        = 300
VAL_START      = pd.Timestamp("2015-01-01")
TEST_START     = pd.Timestamp("2017-01-01")
OOS_CAL_START  = pd.Timestamp("2011-01-01")

SLIDING_YEARS  = 5
COOLDOWN_DAYS  = 60
PH_DELTA       = 0.25
PH_LAMBDA      = 15.0
DM_LAG         = 24
FORECAST_HORIZON = 24

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
)

for d in (FIG_DIR, TABLE_DIR, EXP_DIR):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": .6,
    "axes.edgecolor": "#9a9a95", "axes.titlesize": 10.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.frameon": False,
})


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=FIG_DPI, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)
    print(f"  [saved figure] results/figures/{name}")


def savetable(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(TABLE_DIR / name, index=index)
    print(f"  [saved table]  results/tables/{name}")


def dm_test(e1, e2, lag: int = DM_LAG):
    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), float(np.mean(d))
    dc = d - dbar
    gamma = [float(np.dot(dc[k:], dc[:n - k]) / n) for k in range(lag + 1)]
    var = gamma[0] + 2.0 * sum((1.0 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return 0.0, 1.0
    stat = dbar / np.sqrt(var / n)
    return float(stat), float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))


# %% ------------------------------------------------------------------
# 1. LOAD DATA & FROZEN BASELINE
# ---------------------------------------------------------------------
section("1. LOAD DATA & FROZEN MODEL")
df = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda = pd.read_csv(TDA_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
wf = pd.read_csv(WF_PRED_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
ms = json.load(open(MODEL_SEL_PATH))
frozen = joblib.load(FROZEN_PATH)

cols = frozen["cols"]
depth = int(frozen["depth"])
n_trees = int(frozen["n_trees"])
frozen_model = frozen["model"]

df = df.join(tda[["tda_h1_landscape_l1", "tda_h1_total_persistence"]], how="inner")
warm = df[cols + ["tda_h1_landscape_l1"]].isna().any(axis=1)
df = df[~warm].copy()
df["eval_ok"] = ~(df["is_imputed"].astype(bool) | df["is_dup_averaged"].astype(bool))
df["split"] = np.where(df["period_start"] < VAL_START, "train",
                       np.where(df["period_start"] < TEST_START, "val", "test"))

PEAK_THR = float(df.loc[df["split"] == "train", TARGET].quantile(0.95))
eval_df = df[df["period_start"] >= VAL_START].copy()
dates_daily = pd.date_range(VAL_START, eval_df["period_start"].max().normalize(), freq="D")


def fit_on_window(end_dt: pd.Timestamp, sliding_years: int | None = None):
    """Model used from day `end_dt` on. Training targets stop 24 h before `end_dt` (H24 causality)."""
    cutoff = end_dt - pd.Timedelta(hours=FORECAST_HORIZON)
    if sliding_years is None:
        sub_tr = df[df["period_start"] < cutoff]
    else:
        start_dt = cutoff - pd.DateOffset(years=sliding_years)
        sub_tr = df[(df["period_start"] >= start_dt) & (df["period_start"] < cutoff)]
    m = HistGradientBoostingRegressor(
        max_iter=n_trees, learning_rate=0.05, max_depth=depth, early_stopping=False,
        random_state=RANDOM_SEED
    ).fit(sub_tr[cols], sub_tr[TARGET])
    return m


def run_schedule(schedule_dates: list[pd.Timestamp], sliding_years: int | None = None) -> tuple[np.ndarray, float]:
    """Run causal retraining schedule: model fitted before d predicts [d, next_d)."""
    t0 = time.time()
    preds = np.empty(len(eval_df), dtype=float)
    boundaries = sorted(d for d in schedule_dates if d > VAL_START)
    pts = [VAL_START] + boundaries + [eval_df["period_start"].max() + pd.Timedelta(hours=1)]
    # Before the first retrain every strategy uses the same frozen Phase 4 model, so all
    # strategies start from an identical state on 2015-01-01.
    cur_model = frozen_model
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if i > 0:
            cur_model = fit_on_window(a, sliding_years)
        msk = (eval_df["period_start"] >= a) & (eval_df["period_start"] < b)
        if msk.any():
            preds[msk.to_numpy()] = cur_model.predict(eval_df.loc[msk, cols])
    return preds, time.time() - t0


# %% ------------------------------------------------------------------
# 2. SEQUENTIAL DRIFT TRIGGERS (ONLINE, NO FUTURE LEAKAGE)
# ---------------------------------------------------------------------
section("2. BUILD ONLINE DRIFT RETRAINING SCHEDULES")

def monthly_z(series_daily: pd.Series, cal: pd.Series) -> pd.Series:
    """Standardise with month-of-year mean/std from the calibration period (removes seasonality)."""
    mu_m = cal.groupby(cal.index.month).mean()
    sd_m = cal.groupby(cal.index.month).std().clip(lower=1e-8)
    mon = series_daily.index.month
    return (series_daily - mu_m.reindex(mon).to_numpy()) / sd_m.reindex(mon).to_numpy()


def sequential_ph_triggers(series_daily: pd.Series, cal_end: pd.Timestamp,
                           delta: float, threshold: float, cooldown_days: int) -> list[pd.Timestamp]:
    cal = series_daily[series_daily.index < cal_end]
    z = monthly_z(series_daily, cal)
    z = z[z.index >= cal_end]            # detector starts after calibration (no carried-over state)

    triggers = []
    last_trig = None
    mp, mn, min_p, max_n = 0.0, 0.0, 0.0, 0.0
    rsum, rn = 0.0, 0
    for dt, zt in z.items():
        rn += 1
        rsum += float(zt)
        mt = rsum / rn
        mp += float(zt) - mt - delta
        mn += float(zt) - mt + delta
        min_p = min(min_p, mp)
        max_n = max(max_n, mn)
        stat = max(mp - min_p, max_n - mn)
        if dt >= cal_end and stat > threshold:
            if last_trig is None or (dt - last_trig).days >= cooldown_days:
                triggers.append(dt + pd.Timedelta(days=1))  # retrain effective next day (causal!)
                last_trig = dt
            mp, mn, min_p, max_n = 0.0, 0.0, 0.0, 0.0
            rsum, rn = 0.0, 0
    return triggers


# 1) Static Frozen
sched_static = []

# 2) Periodic Yearly (expanding)
sched_yearly = [pd.Timestamp(f"{y}-01-01") for y in [2016, 2017, 2018]]

# 3) Periodic Quarterly (sliding 5y and expanding)
sched_quarterly = list(pd.date_range("2015-04-01", "2018-07-01", freq="90D"))

# 4) Residual-triggered selective retraining (sequentially monitoring OOS daily MAE)
# Calibration baseline: 2011-2014 walk-forward OOS daily MAE, standardised per calendar month.
wf_d = wf.copy()
wf_d["period_start"] = wf_d.index - pd.Timedelta(hours=1)
wf_d["ae"] = (wf_d["actual"] - wf_d["gbm_h24_compact"]).abs()
cal_mae = wf_d[wf_d["period_start"] < VAL_START].set_index("period_start")["ae"].resample("D").mean()
mu_m = cal_mae.groupby(cal_mae.index.month).mean()
sd_m = cal_mae.groupby(cal_mae.index.month).std().clip(lower=1e-8)


def residual_ph_simulation(sliding_years: int | None):
    """Truly sequential: predict day dt, observe its MAE, update PH, retrain from dt+1 if triggered."""
    t0 = time.time()
    cur_m = frozen_model
    mp, mn, min_p, max_n = 0.0, 0.0, 0.0, 0.0
    rsum, rn = 0.0, 0
    last_trig = None
    sched = []
    preds = np.empty(len(eval_df), dtype=float)
    for dt in dates_daily:
        msk_d = (eval_df["period_start"] >= dt) & (eval_df["period_start"] < dt + pd.Timedelta(days=1))
        if not msk_d.any():
            continue
        p_d = cur_m.predict(eval_df.loc[msk_d, cols])
        preds[msk_d.to_numpy()] = p_d
        ok_d = eval_df.loc[msk_d, "eval_ok"].to_numpy()
        if ok_d.any():
            mae_d = float(np.mean(np.abs(eval_df.loc[msk_d, TARGET].to_numpy()[ok_d] - p_d[ok_d])))
            zt = (mae_d - mu_m[dt.month]) / sd_m[dt.month]
            rn += 1
            rsum += zt
            mt = rsum / rn
            mp += zt - mt - PH_DELTA
            mn += zt - mt + PH_DELTA
            min_p = min(min_p, mp)
            max_n = max(max_n, mn)
            if max(mp - min_p, max_n - mn) > PH_LAMBDA:
                if last_trig is None or (dt - last_trig).days >= COOLDOWN_DAYS:
                    retrain_dt = dt + pd.Timedelta(days=1)
                    sched.append(retrain_dt)
                    cur_m = fit_on_window(retrain_dt, sliding_years=sliding_years)
                    last_trig = dt
                mp, mn, min_p, max_n = 0.0, 0.0, 0.0, 0.0
                rsum, rn = 0.0, 0
    return preds, sched, time.time() - t0


preds_resid_ph_exp, sched_resid_ph_exp, t_resid_exp = residual_ph_simulation(None)
preds_resid_ph, sched_resid_ph, t_resid_sim = residual_ph_simulation(SLIDING_YEARS)

# 5) Topology-triggered selective retraining (Page-Hinkley on daily tda_h1_landscape_l1)
tda_daily = (
    df.loc[df["period_start"] >= OOS_CAL_START, ["period_start", "tda_h1_landscape_l1"]]
    .set_index("period_start")["tda_h1_landscape_l1"]
    .resample("D").mean().dropna()
)
sched_topo_ph = sequential_ph_triggers(tda_daily, VAL_START, PH_DELTA, PH_LAMBDA, COOLDOWN_DAYS)
sched_topo_ph = [d for d in sched_topo_ph if d <= eval_df["period_start"].max()]

print(f"  Yearly expanding retrains   : {len(sched_yearly)}  {[d.strftime('%Y-%m-%d') for d in sched_yearly]}")
print(f"  Quarterly sliding retrains  : {len(sched_quarterly)}")
print(f"  Residual PH retrains (exp.) : {len(sched_resid_ph_exp)}  {[d.strftime('%Y-%m-%d') for d in sched_resid_ph_exp]}")
print(f"  Residual PH retrains (5y)   : {len(sched_resid_ph)}  {[d.strftime('%Y-%m-%d') for d in sched_resid_ph]}")
print(f"  Topology PH retrains        : {len(sched_topo_ph)}  {[d.strftime('%Y-%m-%d') for d in sched_topo_ph]}")


# %% ------------------------------------------------------------------
# 3. EVALUATE ALL ADAPTATION STRATEGIES (VAL 2015–2016 & TEST 2017–2018)
# ---------------------------------------------------------------------
section("3. ADAPTATION RESULTS (2015–2016 VAL & 2017–2018 HELD-OUT TEST)")
pred_static, t_stat = run_schedule(sched_static, sliding_years=None)
pred_yearly, t_yr = run_schedule(sched_yearly, sliding_years=None)
pred_quart, t_qt = run_schedule(sched_quarterly, sliding_years=SLIDING_YEARS)
pred_quart_exp, t_qt_exp = run_schedule(sched_quarterly, sliding_years=None)
pred_topo, t_topo = run_schedule(sched_topo_ph, sliding_years=SLIDING_YEARS)
pred_topo_exp, t_topo_exp = run_schedule(sched_topo_ph, sliding_years=None)

strategies = [
    ("Static Frozen (train 2002-2014)", pred_static, 0, t_stat),
    ("Periodic Yearly (expanding)", pred_yearly, len(sched_yearly), t_yr),
    ("Periodic Quarterly (expanding)", pred_quart_exp, len(sched_quarterly), t_qt_exp),
    ("Periodic Quarterly (5y sliding)", pred_quart, len(sched_quarterly), t_qt),
    ("Residual PH Selective (expanding)", preds_resid_ph_exp, len(sched_resid_ph_exp), t_resid_exp),
    ("Residual PH Selective (5y sliding)", preds_resid_ph, len(sched_resid_ph), t_resid_sim),
    ("Topology PH Selective (expanding)", pred_topo_exp, len(sched_topo_ph), t_topo_exp),
    ("Topology PH Selective (5y sliding)", pred_topo, len(sched_topo_ph), t_topo),
]

val_m = (eval_df["split"] == "val").to_numpy() & eval_df["eval_ok"].to_numpy()
test_m = (eval_df["split"] == "test").to_numpy() & eval_df["eval_ok"].to_numpy()
y_val = eval_df.loc[val_m, TARGET].to_numpy()
y_test = eval_df.loc[test_m, TARGET].to_numpy()
e_static_test = y_test - pred_static[test_m]

rows = []
for name, pr, n_ret, rt in strategies:
    ev = y_val - pr[val_m]
    et = y_test - pr[test_m]
    pk_t = y_test >= PEAK_THR
    dm_s, dm_p = (0.0, 1.0) if name.startswith("Static") else dm_test(et, e_static_test, lag=DM_LAG)
    rows.append({
        "strategy": name,
        "n_retrains": n_ret,
        "val_MAE": round(float(np.mean(np.abs(ev))), 2),
        "val_RMSE": round(float(np.sqrt(np.mean(ev ** 2))), 2),
        "test_MAE": round(float(np.mean(np.abs(et))), 2),
        "test_RMSE": round(float(np.sqrt(np.mean(et ** 2))), 2),
        "test_R2": round(float(1.0 - np.sum(et ** 2) / np.sum((y_test - y_test.mean()) ** 2)), 4),
        "test_MAE_peak": round(float(np.mean(np.abs(et[pk_t]))), 2),
        "delta_test_MAE_vs_static": round(float(np.mean(np.abs(et)) - np.mean(np.abs(e_static_test))), 2),
        "DM_stat_vs_static": round(dm_s, 3),
        "DM_p_vs_static": dm_p,
        "runtime_s": round(rt, 2),
    })

adapt_tbl = pd.DataFrame(rows)
print(adapt_tbl.to_string(index=False))
savetable(adapt_tbl, "phase10_drift_adaptation_results.csv")


# %% ------------------------------------------------------------------
# 4. VISUALIZE ROLLING 30-DAY MAE ACROSS STRATEGIES
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 4.4))
ps_idx = eval_df.loc[eval_df["eval_ok"], "period_start"]
ok_arr = eval_df["eval_ok"].to_numpy()
y_ok = eval_df.loc[ok_arr, TARGET].to_numpy()

for (name, pr, _, _), c, ls in zip(
    strategies, [GREY, BLUE, AQUA, AQUA, DARK, DARK, ORANGE, ORANGE],
    ["-", "--", "-", ":", "-", ":", "-", ":"]
):
    ae_d = pd.Series(np.abs(y_ok - pr[ok_arr]), index=ps_idx).resample("D").mean()
    ax.plot(ae_d.index, ae_d.rolling(30, min_periods=7).mean(), color=c, ls=ls, lw=1.35, label=name)

ax.axvline(TEST_START, color=DARK, ls="--", lw=0.9, alpha=0.6)
ax.set_ylabel("30-day rolling MAE (MW)")
ax.set_title("Drift adaptation: 30-day rolling MAE across static, periodic, and drift-triggered retraining (2015–2018)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.legend(loc="upper left", ncol=2)
savefig(fig, "phase10_drift_adaptation.png")

with open(EXP_DIR / "phase10_drift_adaptation.json", "w") as fh:
    json.dump({
        "experiment_id": "phase10_drift_adaptation",
        "timestamp": pd.Timestamp.now().isoformat(),
        "yearly_retrains": [d.strftime("%Y-%m-%d") for d in sched_yearly],
        "residual_ph_retrains_expanding": [d.strftime("%Y-%m-%d") for d in sched_resid_ph_exp],
        "residual_ph_retrains_sliding5y": [d.strftime("%Y-%m-%d") for d in sched_resid_ph],
        "train_cutoff_rule": "period_start < D - 24h for a model used from day D",
        "ph_input": "month-of-year standardised (2011-2014 calibration)",
        "topology_ph_retrains": [d.strftime("%Y-%m-%d") for d in sched_topo_ph],
        "random_seed": RANDOM_SEED,
    }, fh, indent=2)
print("  [saved json]   results/experiments/phase10_drift_adaptation.json")
