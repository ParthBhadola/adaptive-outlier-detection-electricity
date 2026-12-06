# %% [markdown]
# # 05 — Residual Analysis (Phase 5)
#
# **Goal:** Compute and thoroughly diagnose day-ahead (H24) forecast residuals
# $e_t = y_t - \hat{y}_t$ from the frozen `gbm_h24_compact` model (selected in
# Phase 4 and confirmed in Phase 4E over TDA-augmented variants).
#
# **Important distinction:**
# A large residual is a *forecasting error*, NOT automatically an anomaly.
# Threshold calibration happens in Phase 6 on validation residuals only.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import os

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
from statsmodels.tsa.stattools import acf

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
FSETS_PATH     = PROJECT_ROOT / "data" / "processed" / "feature_sets.json"
SPLITS_PATH    = PROJECT_ROOT / "data" / "processed" / "splits.json"
MODEL_SEL_PATH = PROJECT_ROOT / "results" / "tables" / "model_selection.json"
FROZEN_PATH    = PROJECT_ROOT / "models" / "gbm_h24_compact_frozen.joblib"
RESID_PATH     = PROJECT_ROOT / "data" / "processed" / "residuals_h24.csv.gz"

FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"

TIME_COL       = "Datetime"
TARGET         = "PJME_MW"
RANDOM_SEED    = 42
FIG_DPI        = 300
VAL_START      = pd.Timestamp("2015-01-01")
TEST_START     = pd.Timestamp("2017-01-01")
ACF_MAX_LAG    = 168
TOP_N_RESID    = 25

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


def rolling_mad(s: pd.Series, w: int) -> pd.Series:
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    win = np.lib.stride_tricks.sliding_window_view(vals, w)
    med = np.nanmedian(win, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(win - med), axis=1)
    out[w - 1 :] = mad
    return pd.Series(out, index=s.index)


# %% ------------------------------------------------------------------
# 1. LOAD FEATURES & FIT/VERIFY FROZEN BASELINE MODEL ON TRAIN ONLY
# ---------------------------------------------------------------------
section("1. FROZEN MODEL & RESIDUAL GENERATION")
df = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
fsets = json.load(open(FSETS_PATH))["feature_sets"]
ms = json.load(open(MODEL_SEL_PATH))
cols = ms["hyperparameters"]["cols"]
depth = int(ms["hyperparameters"]["depth"])
n_trees = int(ms["hyperparameters"]["n_trees"])

warm = df[sorted(set(fsets["H24"]) | set(fsets["H1"]))].isna().any(axis=1)
df = df[~warm].copy()
df["split"] = np.where(df["period_start"] < VAL_START, "train",
                       np.where(df["period_start"] < TEST_START, "val", "test"))
df["eval_ok"] = ~(df["is_imputed"].astype(bool) | df["is_dup_averaged"].astype(bool))

TR = df[df["split"] == "train"]
VA = df[df["split"] == "val"]
TE = df[df["split"] == "test"]
PEAK_THR = float(TR[TARGET].quantile(0.95))

# Use the EXACT model selected and saved in Phase 4 (fitted on train only). Refitting here
# gave a different "frozen" model (val MAE 1650.6 vs 1643.2 in Phase 4) because of sklearn's
# random early-stopping holdout. Loading guarantees one frozen model across Phases 4-10.
PHASE4_MODEL_PATH = PROJECT_ROOT / "models" / f"{ms['selected_model']}.joblib"
if not PHASE4_MODEL_PATH.exists():
    raise FileNotFoundError(f"{PHASE4_MODEL_PATH} missing: run 04_forecasting_baselines.py first.")
p4 = joblib.load(PHASE4_MODEL_PATH)
model = p4["model"]
assert list(p4["cols"]) == list(cols), "Phase 4 model columns differ from model_selection.json"
p4_val_pred = model.predict(VA[cols])
p4_val_mae = float(np.mean(np.abs(VA[TARGET].values - p4_val_pred)[VA["eval_ok"].values]))
assert abs(p4_val_mae - ms["val_MAE"]) < 0.5, (
    f"Loaded model val MAE {p4_val_mae:.2f} != Phase 4 val MAE {ms['val_MAE']:.2f}")
joblib.dump({"model": model, "cols": cols, "depth": depth, "n_trees": n_trees}, FROZEN_PATH)
print(f"  [loaded model] models/{PHASE4_MODEL_PATH.name} (Phase 4 selection, val MAE {p4_val_mae:.2f})")
print(f"  [saved model]  models/{FROZEN_PATH.name} (identical copy used by Phases 7 and 10)")

df["predicted"] = model.predict(df[cols])
df["residual"] = df[TARGET] - df["predicted"]
df["abs_error"] = df["residual"].abs()

VA = df[df["split"] == "val"]
TE = df[df["split"] == "test"]

# Evaluate frozen model once on val and held-out test
def summarize_split(sub: pd.DataFrame, name: str) -> dict:
    m = sub["eval_ok"].to_numpy()
    y_t = sub.loc[m, TARGET].to_numpy()
    y_p = sub.loc[m, "predicted"].to_numpy()
    e = y_t - y_p
    pk = y_t >= PEAK_THR
    return {
        "split": name,
        "n_eval": int(m.sum()),
        "MAE": round(float(np.mean(np.abs(e))), 2),
        "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 2),
        "MAPE_%": round(float(100.0 * np.mean(np.abs(e) / y_t)), 3),
        "R2": round(float(1.0 - np.sum(e ** 2) / np.sum((y_t - y_t.mean()) ** 2)), 4),
        "bias_MW": round(float(np.mean(e)), 2),
        "MAE_peak_hours": round(float(np.mean(np.abs(e[pk]))), 2),
    }

split_perf = pd.DataFrame([
    summarize_split(VA, "validation (2015-2016)"),
    summarize_split(TE, "held_out_test (2017-2018)"),
])
print("\nFrozen gbm_h24_compact performance (train-fitted, evaluated on eval_ok hours):")
print(split_perf.to_string(index=False))
savetable(split_perf, "phase5_frozen_test_evaluation.csv")

# Train-period residuals are IN-SAMPLE (the model was fitted on them). They are saved only for
# completeness and flagged so later phases never treat them as out-of-sample errors.
df["is_in_sample"] = df["split"] == "train"
out_cols = [
    "period_start", "split", "is_in_sample", TARGET, "predicted", "residual", "abs_error",
    "eval_ok", "is_imputed", "is_dup_averaged", "is_suspicious_spike",
    "hour", "day_of_week", "month",
]
df[out_cols].reset_index().to_csv(RESID_PATH, index=False, float_format="%.3f", compression="gzip")
print(f"  [saved data]   {RESID_PATH.relative_to(PROJECT_ROOT)}  {df[out_cols].shape}")


# %% ------------------------------------------------------------------
# 2. RESIDUAL DIAGNOSTICS ON VALIDATION (NO TEST PEEKING IN CALIBRATION)
# ---------------------------------------------------------------------
section("2. VALIDATION RESIDUAL DIAGNOSTICS (2015–2016, eval_ok)")
va_res = df.loc[(df["split"] == "val") & df["eval_ok"]].copy()
e = va_res["residual"]
e_vals = e.to_numpy()

# Summary statistics
q01, q05, q25, q50, q75, q95, q99 = np.percentile(e_vals, [1, 5, 25, 50, 75, 95, 99])
mad_val = float(np.median(np.abs(e_vals - q50)))
acf_e = acf(e_vals, nlags=ACF_MAX_LAG, fft=True)

res_summary = pd.DataFrame([
    ("count", len(e_vals)),
    ("mean_MW", round(float(e.mean()), 2)),
    ("std_MW", round(float(e.std()), 2)),
    ("median_MW", round(float(q50), 2)),
    ("MAD_MW", round(mad_val, 2)),
    ("scaled_MAD_MW", round(1.4826 * mad_val, 2)),
    ("skewness", round(float(stats.skew(e_vals)), 3)),
    ("excess_kurtosis", round(float(stats.kurtosis(e_vals)), 3)),
    ("P1_MW", round(float(q01), 2)),
    ("P5_MW", round(float(q05), 2)),
    ("P95_MW", round(float(q95), 2)),
    ("P99_MW", round(float(q99), 2)),
    ("min_MW", round(float(e.min()), 2)),
    ("max_MW", round(float(e.max()), 2)),
    ("acf_lag1", round(float(acf_e[1]), 4)),
    ("acf_lag24", round(float(acf_e[24]), 4)),
    ("acf_lag168", round(float(acf_e[168]), 4)),
], columns=["metric", "value"])
print(res_summary.to_string(index=False))
savetable(res_summary, "residual_summary_stats.csv")

# Largest positive and negative residuals (forecast errors, not necessarily anomalies)
cols_ext = ["period_start", TARGET, "predicted", "residual", "abs_error", "hour", "day_of_week", "month"]
top_pos = va_res.nlargest(TOP_N_RESID, "residual")[cols_ext].reset_index()
top_neg = va_res.nsmallest(TOP_N_RESID, "residual")[cols_ext].reset_index()
savetable(top_pos.assign(**top_pos.select_dtypes("number").round(2)), "residual_largest_positive.csv")
savetable(top_neg.assign(**top_neg.select_dtypes("number").round(2)), "residual_largest_negative.csv")
print("\nTop 5 positive validation residuals (actual > predicted):")
print(top_pos.head(5)[["period_start", TARGET, "predicted", "residual"]].to_string(index=False))
print("\nTop 5 negative validation residuals (actual < predicted):")
print(top_neg.head(5)[["period_start", TARGET, "predicted", "residual"]].to_string(index=False))


# %% ------------------------------------------------------------------
# 3. DIAGNOSTIC FIGURES
# ---------------------------------------------------------------------
section("3. RESIDUAL FIGURES")

# Figure 1: Time series, Histogram, Q-Q, Residual vs Predicted, Residual ACF
fig = plt.figure(figsize=(14, 9.5))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])

ax0 = fig.add_subplot(gs[0, :])
ax0.plot(va_res["period_start"], e_vals, color=BLUE, lw=0.35)
ax0.axhline(0.0, color=DARK, lw=0.8)
ax0.set_title("Validation residuals e_t = actual - predicted (2015–2016, eval_ok hours)")
ax0.set_ylabel("Residual (MW)")
ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

ax1 = fig.add_subplot(gs[1, 0])
ax1.hist(e_vals, bins=120, density=True, color=BLUE, alpha=0.7, label="Empirical residuals")
xg = np.linspace(e_vals.min(), e_vals.max(), 300)
ax1.plot(xg, stats.norm.pdf(xg, e.mean(), e.std()), color=ORANGE, lw=1.5, label="Normal fit")
ax1.set_title(f"Histogram (skew={stats.skew(e_vals):.2f}, kurt={stats.kurtosis(e_vals):.2f})")
ax1.set_xlabel("Residual (MW)")
ax1.set_ylabel("Density")
ax1.legend()

ax2 = fig.add_subplot(gs[1, 1])
(osm, osr), (slope, intercept, _) = stats.probplot(e_vals, dist="norm")
ax2.scatter(osm[::10], osr[::10], s=4, alpha=0.5, color=BLUE)
ax2.plot(osm, slope * osm + intercept, color=ORANGE, lw=1.3)
ax2.set_title("Normal Q-Q plot of validation residuals")
ax2.set_xlabel("Theoretical quantiles")
ax2.set_ylabel("Ordered residuals (MW)")

ax3 = fig.add_subplot(gs[2, 0])
ax3.hexbin(va_res["predicted"], e_vals, gridsize=55, cmap="Blues", mincnt=1, bins="log")
ax3.axhline(0.0, color=ORANGE, lw=1.0)
ax3.set_title("Residual vs predicted load")
ax3.set_xlabel("Predicted load (MW)")
ax3.set_ylabel("Residual (MW)")

ax4 = fig.add_subplot(gs[2, 1])
ax4.vlines(range(len(acf_e)), 0, acf_e, color=BLUE, lw=0.9)
ax4.axhline(0.0, color=DARK, lw=0.8)
for L in (24, 48, 168):
    ax4.axvline(L, color=ORANGE, ls=":", lw=0.9)
ax4.set_title(f"Residual ACF (lag1={acf_e[1]:.2f}, lag24={acf_e[24]:.2f})")
ax4.set_xlabel("Lag (hours)")
ax4.set_ylabel("Autocorrelation")
savefig(fig, "phase5_residual_diagnostics.png")

# Figure 2: Rolling location/scale + breakdowns by hour, weekday, month
va_full_v = df[df["split"] == "val"]["residual"]
roll_df = pd.DataFrame({
    "period_start": df[df["split"] == "val"]["period_start"],
    "roll_mean_168": va_full_v.rolling(168, min_periods=168).mean(),
    "roll_median_168": va_full_v.rolling(168, min_periods=168).median(),
    "roll_std_168": va_full_v.rolling(168, min_periods=168).std(),
    "roll_mad_168": 1.4826 * rolling_mad(va_full_v, 168),
}).iloc[::6]

fig = plt.figure(figsize=(14, 9.5))
gs = fig.add_gridspec(3, 3)

ax_loc = fig.add_subplot(gs[0, :])
ax_loc.plot(roll_df["period_start"], roll_df["roll_mean_168"], color=BLUE, lw=1.1, label="168h rolling mean")
ax_loc.plot(roll_df["period_start"], roll_df["roll_median_168"], color=ORANGE, lw=1.1, ls="--", label="168h rolling median")
ax_loc.axhline(0.0, color=DARK, lw=0.8)
ax_loc.set_title("168-hour rolling location of validation residuals")
ax_loc.set_ylabel("MW")
ax_loc.legend(loc="upper right")

ax_scl = fig.add_subplot(gs[1, :])
ax_scl.plot(roll_df["period_start"], roll_df["roll_std_168"], color=BLUE, lw=1.1, label="168h rolling std")
ax_scl.plot(roll_df["period_start"], roll_df["roll_mad_168"], color=AQUA, lw=1.1, ls="--", label="168h rolling scaled MAD")
ax_scl.set_title("168-hour rolling dispersion of validation residuals")
ax_scl.set_ylabel("MW")
ax_scl.legend(loc="upper right")

for ax, col, labels, title in [
    (fig.add_subplot(gs[2, 0]), "hour", [str(h) for h in range(24)], "Residual by hour of day"),
    (fig.add_subplot(gs[2, 1]), "day_of_week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "Residual by weekday"),
    (fig.add_subplot(gs[2, 2]), "month", ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], "Residual by month"),
]:
    grp = va_res.groupby(col)["residual"].agg(["mean", "std"])
    ax.bar(range(len(grp)), grp["mean"], color=BLUE, alpha=0.85, width=0.7)
    ax.axhline(0.0, color=DARK, lw=0.8)
    step = 3 if col == "hour" else 1
    ax.set_xticks(range(0, len(labels), step), labels[::step])
    ax.set_title(title)
    ax.set_ylabel("Mean residual (MW)")

savefig(fig, "phase5_residual_rolling_and_calendar.png")
print("\nPhase 5 complete.")
