# %% [markdown]
# # 08 — Drift & Topological Structural-Change Analysis (Phase 8)
#
# **Goal:** Investigate persistent structural changes across `2011–2018` using:
#   1. **PELT** (Killick et al., 2012) — **OFFLINE** exact penalized changepoint detection
#      (never described as an online real-time detector).
#   2. **Page-Hinkley** — **ONLINE** sequential drift detector (calibrated on 2011–2014).
#   3. **Topological change statistics** — applied to causal daily topology series.
#
# Applied uniformly to three representations:
#   - `raw_load`: daily mean PJME load
#   - `oos_forecast_residuals`: out-of-sample daily mean residual & daily MAE, ALL from the
#     same yearly expanding walk-forward protocol (2011–2016 from Phase 4; 2017 and 2018 refit
#     here on data before each year). Mixing in the 2014-frozen test model would confound
#     "drift" with model staleness.
#
# **Seasonality is removed before change-point detection.** Raw daily load, MAE and the TDA
# summaries all follow the annual cycle, so PELT/Page-Hinkley on raw series simply marked every
# season change (~4 change points a year). Each daily series is now deseasonalised with a
# calendar regression (annual Fourier terms + weekday + holiday) fitted on 2011–2014 only.
# The PELT penalty is BIC-type and inflated for day-to-day autocorrelation.
#   - `topology_features`: daily `tda_h1_max_persistence`, `tda_h1_total_persistence`,
#     `tda_h1_landscape_l1`, `tda_h1_persistence_entropy`

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import numpy as np
import pandas as pd
import matplotlib
try:
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
WF_PRED_PATH = PROJECT_ROOT / "data" / "processed" / "walkforward_predictions.csv.gz"
RESID_PATH   = PROJECT_ROOT / "data" / "processed" / "residuals_h24.csv.gz"
TDA_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
EXP_DIR      = PROJECT_ROOT / "results" / "experiments"

TIME_COL     = "Datetime"
TARGET       = "PJME_MW"
RANDOM_SEED  = 42
FIG_DPI      = 300
OOS_START    = pd.Timestamp("2011-01-01")
CAL_END      = pd.Timestamp("2015-01-01")  # Page-Hinkley reference mean/std from 2011-2014
TEST_START   = pd.Timestamp("2017-01-01")

# PELT (OFFLINE) settings on z-standardized daily series
PELT_MIN_SEG = 90       # minimum 90-day regime (persistent change, not a weather spell)
PELT_BIC_MULT = 2.0     # penalty = 2 * log(n) * long-run variance factor (set per series below)
FOURIER_K    = 3        # annual harmonics in the deseasonalising regression
GBM_DEPTH    = 4        # walk-forward refits for 2017 and 2018 (same as Phase 4 selection)
GBM_TREES    = 1000

# Page-Hinkley (ONLINE) settings on z-standardized daily series
PH_DELTA     = 0.25
PH_LAMBDA    = 15.0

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


# %% ------------------------------------------------------------------
# 1. ALGORITHMS: OFFLINE PELT & ONLINE PAGE-HINKLEY
# ---------------------------------------------------------------------
def pelt_l2_offline(x: np.ndarray, penalty: float, min_size: int = 30) -> list[int]:
    """
    Exact PELT (Killick et al., 2012) for piecewise-constant mean shifts with L2 cost.
    NOTE: Strictly an OFFLINE retrospective method over the complete series `x`.
    Returns 0-based changepoint indices where new segments start.
    """
    n = len(x)
    s1 = np.concatenate(([0.0], np.cumsum(x)))
    s2 = np.concatenate(([0.0], np.cumsum(x * x)))

    def seg_cost(a: int, b: int) -> float:
        m = b - a
        ss1 = s1[b] - s1[a]
        return (s2[b] - s2[a]) - (ss1 * ss1) / m

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    prev = np.full(n + 1, -1, dtype=int)
    R = [0]

    for t in range(min_size, n + 1):
        cands = [r for r in R if t - r >= min_size]
        costs = [F[r] + seg_cost(r, t) + penalty for r in cands]
        best_i = int(np.argmin(costs))
        F[t] = costs[best_i]
        prev[t] = cands[best_i]

        # PELT exact pruning (K = 0 for L2 sum-of-squares cost)
        new_R = [r for r, c in zip(cands, costs) if (c - penalty) <= F[t]]
        for r in R:
            if t - r < min_size and r not in new_R:
                new_R.append(r)
        if (t - min_size + 1) >= 0 and (t - min_size + 1) not in new_R:
            pass
        # Allow t itself to enter candidate pool once t >= min_size
        new_R.append(t)
        R = new_R

    # Backtrack changepoints
    cps = []
    cur = prev[n]
    while cur > 0:
        cps.append(cur)
        cur = prev[cur]
    return sorted(cps)


def page_hinkley_online(x: np.ndarray, delta: float, threshold: float,
                        cal_len: int) -> tuple[list[int], np.ndarray]:
    """
    Sequential two-sided Page-Hinkley online drift detector.
    Reference mean/std calibrated only on `x[:cal_len]`; the detector STARTS at cal_len
    (previously its statistic accumulated through the calibration years and fired on the
    first allowed day, 2015-01-01). Runs one point at a time with reset upon trigger.
    """
    mu0 = float(np.mean(x[:cal_len]))
    sd0 = max(float(np.std(x[:cal_len])), 1e-8)
    z = (x - mu0) / sd0

    # Threshold calibration: daily series are strongly autocorrelated, so a fixed lambda fires on
    # ordinary weather spells. Run the same recursion over the calibration years (no resets) and
    # raise lambda to the largest statistic seen there, i.e. zero alarms in 2011-2014.
    mp_c = mn_c = mnp_c = mxn_c = rs_c = 0.0
    cal_max = 0.0
    for k, zc in enumerate(z[:cal_len], start=1):
        rs_c += zc
        mt_c = rs_c / k
        mp_c += zc - mt_c - delta
        mn_c += zc - mt_c + delta
        mnp_c, mxn_c = min(mnp_c, mp_c), max(mxn_c, mn_c)
        cal_max = max(cal_max, mp_c - mnp_c, mxn_c - mn_c)
    threshold = max(threshold, cal_max)
    page_hinkley_online.last_threshold = threshold

    triggers = []
    ph_stat = np.zeros(len(z))
    m_pos = 0.0
    m_neg = 0.0
    min_pos = 0.0
    max_neg = 0.0
    run_sum = 0.0
    run_n = 0

    for t, zt in enumerate(z):
        if t < cal_len:
            continue
        run_n += 1
        run_sum += zt
        mean_t = run_sum / run_n
        m_pos += (zt - mean_t - delta)
        m_neg += (zt - mean_t + delta)
        min_pos = min(min_pos, m_pos)
        max_neg = max(max_neg, m_neg)
        stat = max(m_pos - min_pos, max_neg - m_neg)
        ph_stat[t] = stat
        if stat > threshold:
            triggers.append(t)
            m_pos, m_neg, min_pos, max_neg = 0.0, 0.0, 0.0, 0.0
            run_sum, run_n = 0.0, 0
    return triggers, ph_stat


# %% ------------------------------------------------------------------
# 2. ASSEMBLE DAILY SERIES (2011–2018 OOS RESIDUALS + LOAD + TOPOLOGY)
# ---------------------------------------------------------------------
section("1. ASSEMBLE OUT-OF-SAMPLE DAILY SERIES (2011–2018)")
clean = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
clean["period_start"] = clean.index - pd.Timedelta(hours=1)
clean["eval_ok"] = ~(clean["is_imputed"].astype(bool) | clean["is_dup_averaged"].astype(bool))

wf = pd.read_csv(WF_PRED_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
res = pd.read_csv(RESID_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda = pd.read_csv(TDA_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)

# Out-of-sample residuals: 2011-2016 from walkforward gbm_h24_compact; 2017-2018 from frozen test
wf_sub = wf[["actual", "gbm_h24_compact"]].rename(columns={"gbm_h24_compact": "predicted"})
wf_sub["residual"] = wf_sub["actual"] - wf_sub["predicted"]
wf_sub = wf_sub.join(clean[["period_start", "eval_ok"]], how="inner")

# 2017 and 2018: same expanding walk-forward protocol (train on everything before the year).
# NOTE: this reads test-period targets for a DESCRIPTIVE drift analysis only; nothing here is
# tuned and no model choice depends on it.
from sklearn.ensemble import HistGradientBoostingRegressor
feat = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz",
                   parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
sel = json.load(open(PROJECT_ROOT / "results" / "tables" / "model_selection.json"))
wf_cols = sel["hyperparameters"]["cols"]
feat = feat.dropna(subset=wf_cols)
wf_new = []
for yr in (2017, 2018):
    trn = feat[feat["period_start"].dt.year < yr]
    tst = feat[feat["period_start"].dt.year == yr]
    mdl = HistGradientBoostingRegressor(max_iter=GBM_TREES, learning_rate=0.05, max_depth=GBM_DEPTH,
                                        early_stopping=False, random_state=RANDOM_SEED)
    mdl.fit(trn[wf_cols], trn[TARGET])
    p_yr = pd.DataFrame({"actual": tst[TARGET], "predicted": mdl.predict(tst[wf_cols])}, index=tst.index)
    p_yr["residual"] = p_yr["actual"] - p_yr["predicted"]
    wf_new.append(p_yr.join(clean[["period_start", "eval_ok"]], how="inner"))
    print(f"  walk-forward {yr}: trained on {len(trn):,} rows before {yr}")
te_sub = pd.concat(wf_new)
oos = pd.concat([wf_sub, te_sub]).sort_index()
oos["abs_error"] = oos["residual"].abs()

# Join causal topology features
oos = oos.join(tda[["tda_h1_max_persistence", "tda_h1_total_persistence",
                    "tda_h1_landscape_l1", "tda_h1_persistence_entropy"]], how="inner")
oos = oos.loc[(oos["period_start"] >= OOS_START) & oos["eval_ok"]].copy()

daily = oos.set_index("period_start").resample("D").mean(numeric_only=True).dropna()
print(f"Daily OOS aligned series: {len(daily):,} days ({daily.index.min().date()} -> {daily.index.max().date()})")
cal_n = int((daily.index < CAL_END).sum())
print(f"Page-Hinkley calibration prefix (2011–2014): {cal_n} days")

# Calendar design for deseasonalising (fitted on 2011–2014 only, applied to all days)
from pandas.tseries.holiday import USFederalHolidayCalendar
_hol = USFederalHolidayCalendar().holidays(daily.index.min(), daily.index.max())
doy = daily.index.day_of_year.to_numpy()
X_cal = [np.ones(len(daily))]
for k in range(1, FOURIER_K + 1):
    X_cal += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
for dw in range(1, 7):
    X_cal.append((daily.index.day_of_week == dw).astype(float))
X_cal.append(daily.index.isin(_hol).astype(float))
X_cal = np.column_stack(X_cal)


def deseasonalise(values: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X_cal[:cal_n], values[:cal_n], rcond=None)
    return values - X_cal @ beta


# %% ------------------------------------------------------------------
# 3. RUN OFFLINE PELT & ONLINE PAGE-HINKLEY ACROSS REPRESENTATIONS
# ---------------------------------------------------------------------
section("2. DETECT STRUCTURAL CHANGES & DRIFT ACROSS REPRESENTATIONS")
SERIES_SPECS = [
    ("raw_load", "actual", "Raw daily load (MW)"),
    ("oos_residuals", "residual", "OOS daily mean residual (MW)"),
    ("oos_abs_error", "abs_error", "OOS daily MAE (MW)"),
    ("topology", "tda_h1_max_persistence", "TDA H1 max persistence"),
    ("topology", "tda_h1_total_persistence", "TDA H1 total persistence"),
    ("topology", "tda_h1_landscape_l1", "TDA H1 landscape L1"),
    ("topology", "tda_h1_persistence_entropy", "TDA H1 persistence entropy"),
]

drift_rows = []
cp_store = {}
ph_store = {}

for rep, col, desc in SERIES_SPECS:
    arr_raw = daily[col].to_numpy(dtype=float)
    arr = deseasonalise(arr_raw)                    # remove the annual/weekly calendar cycle
    z_arr = (arr - np.mean(arr[:cal_n])) / max(np.std(arr[:cal_n]), 1e-8)
    rho = float(np.corrcoef(z_arr[:cal_n - 1], z_arr[1:cal_n])[0, 1])
    lrv = (1 + max(rho, 0.0)) / (1 - min(max(rho, 0.0), 0.95))   # long-run variance factor
    pen = PELT_BIC_MULT * np.log(len(z_arr)) * lrv

    # 1) OFFLINE PELT
    pelt_idx = pelt_l2_offline(z_arr, penalty=pen, min_size=PELT_MIN_SEG)
    pelt_dates = [daily.index[i] for i in pelt_idx]
    cp_store[col] = pelt_dates

    # 2) ONLINE Page-Hinkley
    ph_idx, ph_stat = page_hinkley_online(arr, delta=PH_DELTA, threshold=PH_LAMBDA, cal_len=cal_n)
    ph_dates = [daily.index[i] for i in ph_idx]
    ph_store[col] = (ph_dates, ph_stat)

    # Record each detection plus summary shift metrics (2011-2014 vs 2015-2016 vs 2017-2018)
    m_11_14 = float(daily.loc[daily.index < CAL_END, col].mean())
    m_15_16 = float(daily.loc[(daily.index >= CAL_END) & (daily.index < TEST_START), col].mean())
    m_17_18 = float(daily.loc[daily.index >= TEST_START, col].mean())

    for dt_cp in pelt_dates:
        drift_rows.append({
            "representation": rep, "series": col, "description": desc,
            "method": "PELT (OFFLINE)", "detection_date": dt_cp.strftime("%Y-%m-%d"),
            "in_test_2017_2018": dt_cp >= TEST_START,
            "mean_2011_2014": round(m_11_14, 4), "mean_2015_2016": round(m_15_16, 4),
            "mean_2017_2018": round(m_17_18, 4), "pelt_penalty": round(pen, 2),
        })
    for dt_ph in ph_dates:
        drift_rows.append({
            "representation": rep, "series": col, "description": desc,
            "method": "Page-Hinkley (ONLINE)", "detection_date": dt_ph.strftime("%Y-%m-%d"),
            "in_test_2017_2018": dt_ph >= TEST_START,
            "mean_2011_2014": round(m_11_14, 4), "mean_2015_2016": round(m_15_16, 4),
            "mean_2017_2018": round(m_17_18, 4),
        })
    if not pelt_dates and not ph_dates:
        drift_rows.append({
            "representation": rep, "series": col, "description": desc,
            "method": "none", "detection_date": "none", "in_test_2017_2018": False,
            "mean_2011_2014": round(m_11_14, 4), "mean_2015_2016": round(m_15_16, 4),
            "mean_2017_2018": round(m_17_18, 4),
        })

    print(f"  {col:26s} | 11-14={m_11_14:8.3f}  15-16={m_15_16:8.3f}  17-18={m_17_18:8.3f}"
          f"  | AR(1)={rho:.2f}  PELT penalty={pen:.1f}  PH lambda={page_hinkley_online.last_threshold:.1f}")
    daily[f"{col}_deseason"] = arr
    print(f"    PELT (OFFLINE, n={len(pelt_dates):2d})       : {[d.strftime('%Y-%m-%d') for d in pelt_dates]}")
    print(f"    Page-Hinkley (ONLINE, n={len(ph_dates):2d}): {[d.strftime('%Y-%m-%d') for d in ph_dates]}")

drift_tbl = pd.DataFrame(drift_rows)
savetable(drift_tbl, "topology_drift_results.csv")


# %% ------------------------------------------------------------------
# 4. VISUALIZATION: LOAD vs RESIDUALS vs TOPOLOGY DRIFT
# ---------------------------------------------------------------------
section("3. PLOT DRIFT & CHANGEPOINTS ACROSS REPRESENTATIONS")
fig, axes = plt.subplots(4, 1, figsize=(13.5, 9.8), sharex=True)

panels = [
    (axes[0], "actual", "Raw daily mean load (MW)", BLUE),
    (axes[1], "abs_error", "OOS daily MAE (MW)", DARK),
    (axes[2], "tda_h1_max_persistence", "Causal TDA H1 max persistence", ORANGE),
    (axes[3], "tda_h1_total_persistence", "Causal TDA H1 total persistence", AQUA),
]

for ax, col, title, c in panels:
    ax.plot(daily.index, daily[f"{col}_deseason"], color=c, lw=0.75)
    for d in cp_store[col]:
        ax.axvline(d, color="#c0392b", ls="--", lw=1.0, alpha=0.85)
    for d in ph_store[col][0]:
        ax.axvline(d, color="#6c3483", ls=":", lw=1.2, alpha=0.9)
    ax.axvline(TEST_START, color=GREY, ls="-", lw=1.0, alpha=0.6)
    ax.set_ylabel(title.split("(")[0].strip(), fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=9.5)

axes[0].plot([], [], color="#c0392b", ls="--", lw=1.0, label="PELT changepoint (OFFLINE)")
axes[0].plot([], [], color="#6c3483", ls=":", lw=1.2, label="Page-Hinkley trigger (ONLINE)")
axes[0].plot([], [], color=GREY, ls="-", lw=1.0, label="Test start (2017-01-01)")
axes[0].legend(loc="upper right", ncol=3)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("Structural change on DESEASONALISED daily series: Load vs OOS Forecast Error vs Topology (2011–2018)",
             fontsize=11, y=1.01)
savefig(fig, "phase8_drift_topology_comparison.png")

with open(EXP_DIR / "phase8_drift_topology.json", "w") as fh:
    json.dump({
        "experiment_id": "phase8_drift_topology_analysis",
        "timestamp": pd.Timestamp.now().isoformat(),
        "pelt_penalty_rule": "2*log(n)*(1+rho)/(1-rho) on deseasonalised z-series",
        "deseasonalising": f"OLS on {FOURIER_K} annual harmonics + weekday + holiday, fitted 2011-2014",
        "oos_2017_2018": "yearly expanding walk-forward refits (not the 2014-frozen model)",
        "pelt_min_segment_days": PELT_MIN_SEG,
        "page_hinkley_delta": PH_DELTA,
        "page_hinkley_lambda": f"max({PH_LAMBDA}, largest PH statistic in 2011-2014 calibration)",
        "n_days": len(daily),
        "random_seed": RANDOM_SEED,
    }, fh, indent=2)
print("  [saved json]   results/experiments/phase8_drift_topology.json")
