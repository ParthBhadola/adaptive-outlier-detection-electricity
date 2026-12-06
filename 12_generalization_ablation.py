# %% [markdown]
# # 12 — Generalization Ablation on PJMW (FINAL)
#
# **Goal:** Apply the frozen PJME methodology (exact same cleaning rules, H24
# conventional features, frozen TDA parameters `W=336, tau=14, m=5, zscore, stride=6h`,
# chronological splits, and `HistGradientBoostingRegressor` depth=4) to **PJMW**
# (`PJMW_hourly.csv`) WITHOUT redesigning parameters to chase better scores.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import os
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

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
from joblib import Parallel, delayed
from pandas.tseries.holiday import USFederalHolidayCalendar
from ripser import ripser
from persim.landscapes import PersLandscapeApprox
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PJMW_RAW     = PROJECT_ROOT / "PJMW_hourly.csv"
TDA_CFG_PATH = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
EXP_DIR      = PROJECT_ROOT / "results" / "experiments"

TIME_COL     = "Datetime"
TARGET       = "PJMW_MW"
RANDOM_SEED  = 42
FIG_DPI      = 300
VAL_START    = pd.Timestamp("2015-01-01")
TEST_START   = pd.Timestamp("2017-01-01")
FORECAST_HORIZON = 24
DM_LAG       = 24
LANDSCAPE_STEPS = 250

MAJOR_HOLIDAYS = ["New Year's Day", "Memorial Day", "Independence Day", "Labor Day",
                  "Thanksgiving Day", "Christmas Day"]
COMPACT_LOAD = ["lag_24", "lag_48", "lag_168", "lag_336",
                "rolling_mean_24_h24", "rolling_std_24_h24", "rolling_mean_168_h24"]

BLUE, ORANGE, AQUA, GREY, DARK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85", "#222222"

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
# 1. PHASE 0 CLEANING ON PJMW (SAME PROTOCOL AS PJME)
# ---------------------------------------------------------------------
section("1. AUDIT & CLEAN PJMW_hourly.csv")
raw = pd.read_csv(PJMW_RAW)
raw[TIME_COL] = pd.to_datetime(raw[TIME_COL])
raw = raw.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)

full_idx = pd.date_range(raw[TIME_COL].min(), raw[TIME_COL].max(), freq=pd.offsets.Hour(1))
clean = raw.groupby(TIME_COL)[TARGET].agg(["mean", "size"]).rename(columns={"mean": TARGET, "size": "n_rows"})
clean["is_dup_averaged"] = clean["n_rows"] > 1
clean = clean.reindex(full_idx)
clean.index.name = TIME_COL
clean["is_dup_averaged"] = clean["is_dup_averaged"].fillna(False).astype(bool)
# Implausible readings (< 1000 MW, e.g. 487 MW at 2003-05-29 00:00) are physically impossible
# for this zone. Previously they were only flagged and still fed lags, rolling stats and TDA
# windows for the next 14 days. Now they are set to missing and interpolated like a gap.
clean["is_implausible"] = clean[TARGET] < 1000.0
clean.loc[clean["is_implausible"], TARGET] = np.nan
was_missing = clean[TARGET].isna()
interp = clean[TARGET].interpolate(method="time", limit=3, limit_area="inside")
clean["is_imputed"] = was_missing & interp.notna()
clean[TARGET] = interp

# Same isolated-spike rule as Phase 0 (flag only, values unchanged): a strong hour-to-hour jump
# (robust z > 6, per hour of day) with an opposite-direction reversal (robust z > 4).
_hours = clean.index.hour
_d_in = clean[TARGET].diff()
_d_out = clean[TARGET].shift(-1) - clean[TARGET]


def _robust_z_by_hour(x: pd.Series) -> pd.Series:
    med = x.groupby(_hours).transform("median")
    mad = (x - med).abs().groupby(_hours).transform("median")
    return (x - med) / (1.4826 * mad + 1e-9)


_z_in, _z_out = _robust_z_by_hour(_d_in), _robust_z_by_hour(_d_out)
clean["is_suspicious_spike"] = ((np.maximum(_z_in.abs(), _z_out.abs()) > 6.0)
                                & (np.minimum(_z_in.abs(), _z_out.abs()) > 4.0)
                                & (np.sign(_z_in) != np.sign(_z_out)))
clean["eval_ok"] = ~(clean["is_imputed"] | clean["is_dup_averaged"] | clean["is_implausible"]
                     | clean["is_suspicious_spike"])
assert clean[TARGET].notna().all()
assert (np.diff(clean.index.values) == np.timedelta64(1, "h")).all()
print(f"PJMW cleaned rows: {len(clean):,} ({clean.index.min()} -> {clean.index.max()})")
print(f"  dup_averaged={int(clean.is_dup_averaged.sum())}, imputed={int(clean.is_imputed.sum())}, "
      f"implausible(<1000MW, replaced)={int(clean.is_implausible.sum())}, "
      f"suspicious spikes (flagged)={int(clean.is_suspicious_spike.sum())}")


# %% ------------------------------------------------------------------
# 2. CONVENTIONAL H24 + FROZEN CAUSAL TDA FEATURES FOR PJMW
# ---------------------------------------------------------------------
section("2. BUILD H24 CONVENTIONAL + FROZEN TDA FEATURES (PJMW)")
tda_cfg = json.load(open(TDA_CFG_PATH))
W = int(tda_cfg["window_size"])
TAU = int(tda_cfg["delay_tau"])
M = int(tda_cfg["embedding_dimension"])
STRIDE = int(tda_cfg["stride_hours"])
TDA_COLS = [c for c in tda_cfg["features"] if c != "tda_h0_count"]

# Calendar features (exact match to 03_feature_engineering.py)
ps = clean.index - pd.Timedelta(hours=1)
date = ps.normalize()
hol = USFederalHolidayCalendar().holidays(date.min() - pd.Timedelta(days=8), date.max() + pd.Timedelta(days=1), return_name=True)
major = set(hol[hol.isin(MAJOR_HOLIDAYS)].index)
minor = set(hol[~hol.isin(MAJOR_HOLIDAYS)].index)
thanks = hol[hol == "Thanksgiving Day"].index
bridge = set(thanks + pd.Timedelta(days=1))
for yy in range(date.min().year, date.max().year + 1):
    bridge |= {pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 26), pd.Timestamp(yy, 12, 31)}
bridge -= major | minor

cal = pd.DataFrame(index=clean.index)
cal["hour"] = ps.hour
cal["day_of_week"] = ps.day_of_week
cal["day_of_year"] = ps.day_of_year
cal["month"] = ps.month
cal["is_weekend"] = (ps.day_of_week >= 5).astype(int)
cal["is_major_holiday"] = date.isin(major).astype(int)
cal["is_minor_holiday"] = date.isin(minor).astype(int)
cal["is_bridge_day"] = date.isin(bridge).astype(int)
special = date.isin(major | minor | bridge)
cal["holiday_lag24"] = pd.Series(special, index=clean.index).shift(24, fill_value=False).astype(int)
cal["holiday_lag168"] = pd.Series(special, index=clean.index).shift(168, fill_value=False).astype(int)
cal["hour_sin"], cal["hour_cos"] = np.sin(2 * np.pi * cal.hour / 24), np.cos(2 * np.pi * cal.hour / 24)
cal["dow_sin"], cal["dow_cos"] = np.sin(2 * np.pi * cal.day_of_week / 7), np.cos(2 * np.pi * cal.day_of_week / 7)
cal["doy_sin"], cal["doy_cos"] = np.sin(2 * np.pi * cal.day_of_year / 365.25), np.cos(2 * np.pi * cal.day_of_year / 365.25)

y = clean[TARGET].astype(float)
conv_load = pd.DataFrame(index=clean.index)
for L in [24, 48, 168, 336]:
    conv_load[f"lag_{L}"] = y.shift(L)
base = y.shift(24)
conv_load["rolling_mean_24_h24"] = base.rolling(24, min_periods=24).mean()
conv_load["rolling_std_24_h24"] = base.rolling(24, min_periods=24).std()
conv_load["rolling_mean_168_h24"] = base.rolling(168, min_periods=168).mean()

CONV_COMPACT = list(cal.columns) + COMPACT_LOAD

# Causal TDA features using frozen PJME configuration (W=336, tau=14, m=5, zscore, stride=6h)
def _tda_one(win: np.ndarray) -> dict:
    mu, sd = float(np.mean(win)), float(np.std(win))
    w = (win - mu) / (sd if sd > 1e-8 else 1.0)
    n_pts = len(w) - (M - 1) * TAU
    cloud = np.column_stack([w[(M - 1 - j) * TAU : (M - 1 - j) * TAU + n_pts] for j in range(M)])
    dgms = ripser(cloud, maxdim=1)["dgms"]
    out = {}
    for prefix, dgm, need_std in [("tda_h0", dgms[0], False), ("tda_h1", dgms[1], True)]:
        fin = dgm[np.isfinite(dgm[:, 1])] if len(dgm) else np.empty((0, 2))
        if len(fin) == 0:
            out.update({f"{prefix}_mean_persistence": 0.0, f"{prefix}_max_persistence": 0.0,
                        f"{prefix}_total_persistence": 0.0, f"{prefix}_persistence_entropy": 0.0})
            if prefix == "tda_h1":
                out[f"{prefix}_count"] = 0.0
            if need_std:
                out[f"{prefix}_std_persistence"] = 0.0
        else:
            pers = np.maximum(fin[:, 1] - fin[:, 0], 0.0)
            tot = float(np.sum(pers))
            p = pers / tot if tot > 0 else np.zeros_like(pers)
            nz = p > 0
            ent = float(-np.sum(p[nz] * np.log(p[nz]))) if tot > 0 else 0.0
            out.update({
                f"{prefix}_mean_persistence": float(np.mean(pers)),
                f"{prefix}_max_persistence": float(np.max(pers)),
                f"{prefix}_total_persistence": tot,
                f"{prefix}_persistence_entropy": ent,
            })
            if prefix == "tda_h1":
                out[f"{prefix}_count"] = float(len(pers))
            if need_std:
                out[f"{prefix}_std_persistence"] = float(np.std(pers))
    d1 = dgms[1]
    fin1 = d1[np.isfinite(d1[:, 1])] if len(d1) else np.empty((0, 2))
    if len(fin1) == 0:
        out.update({"tda_h1_landscape_l1": 0.0, "tda_h1_landscape_l2": 0.0, "tda_h1_landscape_linf": 0.0})
    else:
        pl = PersLandscapeApprox(dgms=[dgms[0], fin1], hom_deg=1, num_steps=LANDSCAPE_STEPS)
        out.update({"tda_h1_landscape_l1": float(pl.p_norm(p=1)),
                    "tda_h1_landscape_l2": float(pl.p_norm(p=2)),
                    "tda_h1_landscape_linf": float(pl.sup_norm())})
    return out

arr = y.to_numpy()
u_grid = np.arange(W - 1, len(arr), STRIDE, dtype=int)
t0 = time.time()
batches = np.array_split(u_grid, min((os.cpu_count() or 4) * 2, len(u_grid)))
res_b = Parallel(n_jobs=-1)(
    delayed(lambda b: [_tda_one(arr[int(u) - W + 1 : int(u) + 1]) for u in b])(b)
    for b in batches if len(b) > 0
)
gdf = pd.DataFrame([x for sub in res_b for x in sub], index=u_grid)
t_idx = np.arange(len(arr))
u_max = t_idx - FORECAST_HORIZON
valid = u_max >= u_grid[0]
pos = np.searchsorted(u_grid, u_max[valid], side="right") - 1
mapped_u = u_grid[pos]
tda_pjmw = pd.DataFrame(np.nan, index=clean.index, columns=TDA_COLS)
tda_pjmw.iloc[np.where(valid)[0]] = gdf.loc[mapped_u, TDA_COLS].to_numpy(dtype=float)
src_lag_min = (t_idx[valid] - mapped_u).min()
assert src_lag_min >= FORECAST_HORIZON
print(f"Computed {len(u_grid):,} PJMW PH windows in {time.time() - t0:.2f}s (min_lag={src_lag_min}h)")

df = pd.concat([clean[[TARGET, "eval_ok"]], cal, conv_load, tda_pjmw], axis=1)
df["period_start"] = ps
df = df.dropna(subset=CONV_COMPACT + TDA_COLS).copy()
df["split"] = np.where(df["period_start"] < VAL_START, "train",
                       np.where(df["period_start"] < TEST_START, "val", "test"))

TR = df[df["split"] == "train"]
VA = df[df["split"] == "val"]
TE = df[df["split"] == "test"]
print(f"PJMW splits: train={len(TR):,}, val={len(VA):,}, test={len(TE):,}")


# %% ------------------------------------------------------------------
# 3. GENERALIZATION ABLATION: FORECASTING (VAL & TEST) + EARLY WARNING
# ---------------------------------------------------------------------
section("3. PJMW FORECASTING GENERALIZATION (FROZEN PROTOCOL)")
HYB_COMPACT = CONV_COMPACT + TDA_COLS

m_conv = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, max_depth=4, early_stopping=False,
                                       random_state=RANDOM_SEED).fit(TR[CONV_COMPACT], TR[TARGET])
m_hyb = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, max_depth=4, early_stopping=False,
                                      random_state=RANDOM_SEED).fit(TR[HYB_COMPACT], TR[TARGET])

rows = []
for sp_name, sub in [("val (2015-2016)", VA), ("test (2017-2018)", TE)]:
    msk = sub["eval_ok"].to_numpy()
    yt = sub.loc[msk, TARGET].to_numpy()
    p_sn = sub.loc[msk, "lag_168"].to_numpy()
    p_n24 = sub.loc[msk, "lag_24"].to_numpy()
    p_conv = m_conv.predict(sub.loc[msk, CONV_COMPACT])
    p_hyb = m_hyb.predict(sub.loc[msk, HYB_COMPACT])

    e_conv = yt - p_conv
    e_hyb = yt - p_hyb
    dm_s, dm_p = dm_test(e_hyb, e_conv, lag=DM_LAG)

    for mname, pr in [
        ("seasonal_naive_168h", p_sn),
        ("naive_24h", p_n24),
        ("gbm_conv_compact", p_conv),
        ("gbm_hybrid_compact", p_hyb),
    ]:
        e = yt - pr
        rows.append({
            "dataset": "PJMW",
            "task": "H24_forecast",
            "split": sp_name,
            "model": mname,
            "MAE": round(float(np.mean(np.abs(e))), 2),
            "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 2),
            "MAPE_%": round(float(100.0 * np.mean(np.abs(e) / yt)), 3),
            "R2": round(float(1.0 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)), 4),
            "DM_stat_hyb_vs_conv": round(dm_s, 3) if "hybrid" in mname else np.nan,
            "DM_p_hyb_vs_conv": dm_p if "hybrid" in mname else np.nan,
        })

# Day-ahead extreme-hour classification on PJMW (Q99 from PJMW train only). Every feature is at
# least 24 h old, so this is a 24 h-ahead warning for hour t. A naive baseline (score = load
# 24 h earlier) is reported so the PR-AUC can be judged against "no model".
q99_pjmw = float(TR[TARGET].quantile(0.99))
df_ew = df.copy()
df_ew["E_fut24"] = (df_ew[TARGET].astype(float) > q99_pjmw).astype(int)
tr_ew = df_ew[df_ew["split"] == "train"]
te_ew = df_ew[(df_ew["split"] == "test") & df_ew["eval_ok"]]
c_ew_conv = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, early_stopping=False,
                                           random_state=RANDOM_SEED).fit(tr_ew[CONV_COMPACT], tr_ew["E_fut24"])
c_ew_hyb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, early_stopping=False,
                                          random_state=RANDOM_SEED).fit(tr_ew[HYB_COMPACT], tr_ew["E_fut24"])
pr_ew_conv = average_precision_score(te_ew["E_fut24"], c_ew_conv.predict_proba(te_ew[CONV_COMPACT])[:, 1])
pr_ew_hyb = average_precision_score(te_ew["E_fut24"], c_ew_hyb.predict_proba(te_ew[HYB_COMPACT])[:, 1])
pr_ew_naive = average_precision_score(te_ew["E_fut24"], te_ew["lag_24"])
print(f"PJMW H24 Early-Warning PR-AUC (test, Q99={q99_pjmw:,.0f} MW): Conv={pr_ew_conv:.4f} vs "
      f"Conv+TDA={pr_ew_hyb:.4f}  (naive lag_24 = {pr_ew_naive:.4f})")

rows.append({
    "dataset": "PJMW", "task": "H24_early_warning_Q99", "split": "test (2017-2018)",
    "model": "gbm_conv_compact_clf", "MAE": np.nan, "RMSE": np.nan, "MAPE_%": np.nan,
    "R2": round(float(pr_ew_conv), 4), "DM_stat_hyb_vs_conv": np.nan, "DM_p_hyb_vs_conv": np.nan,
})
rows.append({
    "dataset": "PJMW", "task": "H24_early_warning_Q99", "split": "test (2017-2018)",
    "model": "gbm_hybrid_compact_clf", "MAE": np.nan, "RMSE": np.nan, "MAPE_%": np.nan,
    "R2": round(float(pr_ew_hyb), 4), "DM_stat_hyb_vs_conv": np.nan, "DM_p_hyb_vs_conv": np.nan,
})

rows.append({
    "dataset": "PJMW", "task": "H24_early_warning_Q99", "split": "test (2017-2018)",
    "model": "naive_lag24_score", "MAE": np.nan, "RMSE": np.nan, "MAPE_%": np.nan,
    "R2": round(float(pr_ew_naive), 4), "DM_stat_hyb_vs_conv": np.nan, "DM_p_hyb_vs_conv": np.nan,
})
gen_tbl = pd.DataFrame(rows)
print("\nPJMW Generalization Table (note: R2 column holds PR-AUC for early_warning rows):")
print(gen_tbl.to_string(index=False))
savetable(gen_tbl, "phase12_pjmw_generalization.csv")

# Plot PJMW vs PJME generalization summary
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
sub_f = gen_tbl[gen_tbl["task"] == "H24_forecast"]
for idx_s, sp in enumerate(["val (2015-2016)", "test (2017-2018)"]):
    s = sub_f[sub_f["split"] == sp].set_index("model")
    axes[0].bar([idx_s - 0.16, idx_s + 0.16],
                [s.loc["gbm_conv_compact", "MAE"], s.loc["gbm_hybrid_compact", "MAE"]],
                width=0.3, color=[BLUE, ORANGE],
                label=["GBM Conv Compact", "GBM Conv + TDA"] if idx_s == 0 else None)
axes[0].set_xticks([0, 1], ["Val (2015–2016)", "Test (2017–2018)"])
axes[0].set_ylabel("PJMW MAE (MW)")
axes[0].set_title("PJMW Day-Ahead Forecast MAE (Frozen PJME Protocol)")
axes[0].legend()

# Check PJMW drift in OOS error vs TDA landscape L1
te_df = TE[TE["eval_ok"]].copy()
te_df["ae"] = np.abs(te_df[TARGET].to_numpy() - m_conv.predict(te_df[CONV_COMPACT]))
va_df = VA[VA["eval_ok"]].copy()
va_df["ae"] = np.abs(va_df[TARGET].to_numpy() - m_conv.predict(va_df[CONV_COMPACT]))
axes[1].bar(["Val L1", "Test L1"], [va_df["tda_h1_landscape_l1"].mean(), te_df["tda_h1_landscape_l1"].mean()],
            color=[AQUA, ORANGE], width=0.5)
axes[1].set_ylabel("Mean H1 Landscape L1 norm")
axes[1].set_title("PJMW Structural Topology Shift (Val vs Test)")
savefig(fig, "phase12_pjmw_generalization.png")

with open(EXP_DIR / "phase12_pjmw_generalization.json", "w") as fh:
    json.dump({
        "experiment_id": "phase12_generalization_ablation_pjmw",
        "timestamp": pd.Timestamp.now().isoformat(),
        "q99_pjmw_train_MW": q99_pjmw,
        "early_warning_test_pr_auc_conv": float(pr_ew_conv),
        "early_warning_test_pr_auc_hybrid": float(pr_ew_hyb),
        "early_warning_test_pr_auc_naive_lag24": float(pr_ew_naive),
        "cleaning": "implausible <1000 MW replaced + interpolated; Phase 0 spike rule flags excluded from eval",
        "random_seed": RANDOM_SEED,
    }, fh, indent=2)
print("  [saved json]   results/experiments/phase12_pjmw_generalization.json")
