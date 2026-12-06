# %% [markdown]
# # 06 — Anomaly Detection & Topological Structural-Change Signals (Phase 6)
#
# **Goal:** Evaluate six conventional residual-based detectors (Static Z, Rolling Z,
# Rolling MAD, EWMA, CUSUM, Isolation Forest) alongside topological structural-change
# scores on PJME validation (`2015–2016`) and held-out test (`2017–2018`), with all
# parameters and thresholds calibrated strictly on `validation` (`eval_ok` hours only).
#
# **Important distinctions:**
# - Residual detectors measure point/local **forecast error** $e_t = y_t - \hat{y}_t$.
# - Topological change scores measure **geometric/structural change** in the delay-embedded
#   load trajectory $[y_{u-W+1}, \dots, y_u]$.
# - Because $e_t$ is observed at time $t$ (when $y_t$ arrives), we evaluate real-time
#   monitoring topology (window ending $u \le t$) and also record the H24-lagged
#   forecasting-horizon view ($u \le t - 24$).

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
import matplotlib
try:
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from joblib import Parallel, delayed
from sklearn.ensemble import IsolationForest
from ripser import ripser
from persim import wasserstein
from persim.landscapes import PersLandscapeApprox

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
RESID_PATH     = PROJECT_ROOT / "data" / "processed" / "residuals_h24.csv.gz"
TDA_FEAT_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
TDA_CFG_PATH   = PROJECT_ROOT / "data" / "processed" / "tda_config.json"

OUT_SCORES_PATH = PROJECT_ROOT / "data" / "processed" / "phase6_anomaly_scores.csv.gz"
FIG_DIR         = PROJECT_ROOT / "results" / "figures"
TABLE_DIR       = PROJECT_ROOT / "results" / "tables"
EXP_DIR         = PROJECT_ROOT / "results" / "experiments"

TIME_COL        = "Datetime"
TARGET          = "PJME_MW"
RANDOM_SEED     = 42
FIG_DPI         = 300
VAL_START       = pd.Timestamp("2015-01-01")
TEST_START      = pd.Timestamp("2017-01-01")

# Detector hyperparameters (calibrated on val only)
ROLL_WIN        = 168          # 1 week causal trailing window [t-168 .. t-1]
EWMA_LAMBDA     = 0.20
CUSUM_K         = 0.50
ALERT_QUANTILE  = 0.99         # matched 1% validation exceedance rate for fair comparison
IF_CONTAM       = 0.01

# Topology distance computation parameters (matching tda_config.json)
LANDSCAPE_STEPS = 200
GRID_START_HIST = pd.Timestamp("2014-12-01")
LANDSCAPE_GRID_SAMPLE = 300    # train windows sampled to fix ONE common landscape grid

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
# 1. LOAD RESIDUALS & TOPOLOGICAL FEATURES
# ---------------------------------------------------------------------
section("1. LOAD RESIDUALS & TOPOLOGY FEATURES")
res_df = pd.read_csv(RESID_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda_df = pd.read_csv(TDA_FEAT_PATH, parse_dates=[TIME_COL, "period_start", "tda_source_window_end"]).set_index(TIME_COL)
clean = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
tda_cfg = json.load(open(TDA_CFG_PATH))

W = int(tda_cfg["window_size"])
TAU = int(tda_cfg["delay_tau"])
M = int(tda_cfg["embedding_dimension"])
STRIDE = int(tda_cfg["stride_hours"])
TDA_COLS = [c for c in tda_cfg["features"] if c != "tda_h0_count"]

# Build aligned dataframe over val + test (with 240h pre-val buffer for causal rolling windows)
df = res_df.join(tda_df[TDA_COLS + ["tda_source_window_end"]], how="inner")
assert df.index.is_monotonic_increasing and df.index.is_unique
print(f"Loaded aligned residual+TDA rows: {len(df):,}  ({df.period_start.min()} -> {df.period_start.max()})")


# %% ------------------------------------------------------------------
# 2. CONVENTIONAL RESIDUAL-BASED ANOMALY DETECTORS (CALIBRATED ON VAL)
# ---------------------------------------------------------------------
section("2. CONVENTIONAL RESIDUAL DETECTORS")
# Restrict calibration parameters to validation eval_ok hours only
val_mask = (df["split"] == "val") & df["eval_ok"]
test_mask = (df["split"] == "test") & df["eval_ok"]

e_all = df["residual"].astype(float)
# Train-period residuals are in-sample (the frozen model was fitted on them). Blank them so no
# rolling window, EWMA or CUSUM state is built from in-sample errors.
if "is_in_sample" in df.columns:
    in_sample = df["is_in_sample"].astype(bool)
else:
    in_sample = df["split"] == "train"
e_all = e_all.where(~in_sample)
mu_val = float(e_all.loc[val_mask].mean())
sd_val = float(e_all.loc[val_mask].std())
print(f"Validation residual calibration: mean={mu_val:.2f} MW, std={sd_val:.2f} MW")

# 1) Static Z-score
df["score_static_z"] = (e_all - mu_val).abs() / sd_val

# 2) Rolling Z-score & 3) Rolling MAD over strictly prior [t-168 .. t-1]
# Using shift(1) ensures the candidate point e_t cannot inflate its own baseline dispersion
e_prior = e_all.shift(1)
roll_mean = e_prior.rolling(ROLL_WIN, min_periods=ROLL_WIN).mean()
roll_std = e_prior.rolling(ROLL_WIN, min_periods=ROLL_WIN).std().clip(lower=100.0)
df["score_rolling_z"] = (e_all - roll_mean).abs() / roll_std

vals_prior = e_prior.to_numpy()
rmed = np.full(len(vals_prior), np.nan)
rmad = np.full(len(vals_prior), np.nan)
win_v = np.lib.stride_tricks.sliding_window_view(vals_prior, ROLL_WIN)
valid_w = ~np.isnan(win_v).any(axis=1)
med_w = np.median(win_v[valid_w], axis=1)
mad_w = np.median(np.abs(win_v[valid_w] - med_w[:, None]), axis=1)
rmed[ROLL_WIN - 1 :][valid_w] = med_w
rmad[ROLL_WIN - 1 :][valid_w] = np.maximum(1.4826 * mad_w, 100.0)
df["score_rolling_mad"] = np.abs(e_all.to_numpy() - rmed) / rmad

# 4) EWMA & 5) Two-sided CUSUM.
# Both recursions start at the first OUT-OF-SAMPLE hour (validation start), not in 2002.
# CUSUM runs on the bias-adjusted residual (e_t minus its trailing 168h mean): with the raw
# residual it accumulated the model's persistent bias (-130 MW val, -170 MW test) and never
# came back down, so it measured bias, not anomalies (test alert rate 3.8 % vs 1 % calibrated).
z_std = ((e_all - mu_val) / sd_val).to_numpy()
z_cusum = ((e_all - roll_mean) / sd_val).to_numpy()
ewma_s = np.full(len(z_std), np.nan)
ewma_scale = np.sqrt(EWMA_LAMBDA / (2.0 - EWMA_LAMBDA))
cp = np.full(len(z_std), np.nan)
cm = np.full(len(z_std), np.nan)
s_prev = 0.0
cp_prev, cm_prev = 0.0, 0.0
started = False
for i, (zi, zc) in enumerate(zip(z_std, z_cusum)):
    if np.isnan(zi):
        continue                      # in-sample or missing hour: state is not updated
    started = True
    s_prev = EWMA_LAMBDA * zi + (1.0 - EWMA_LAMBDA) * s_prev
    ewma_s[i] = abs(s_prev) / ewma_scale
    if not np.isnan(zc):
        cp_prev = max(0.0, cp_prev + zc - CUSUM_K)
        cm_prev = max(0.0, cm_prev - zc - CUSUM_K)
        cp[i], cm[i] = cp_prev, cm_prev
df["score_ewma"] = ewma_s
df["score_cusum"] = np.maximum(cp, cm)

# 6) Isolation Forest on multivariate residual context (fitted on validation eval_ok only)
if_feats = pd.DataFrame({
    "resid": e_all,
    "abs_resid": e_all.abs(),
    "diff_1h": e_all.diff().fillna(0.0),
    "roll_std_24": e_prior.rolling(24, min_periods=1).std().fillna(sd_val),
}, index=df.index)
oos_rows = e_all.notna()

if_model = IsolationForest(
    n_estimators=200, contamination=IF_CONTAM, random_state=RANDOM_SEED, n_jobs=-1
).fit(if_feats.loc[val_mask])
df["score_isoforest"] = np.nan
df.loc[oos_rows, "score_isoforest"] = -if_model.decision_function(if_feats.loc[oos_rows])  # higher = more anomalous


# %% ------------------------------------------------------------------
# 3. TOPOLOGICAL STRUCTURAL-CHANGE SCORES (CONSECUTIVE WINDOWS)
# ---------------------------------------------------------------------
section("3. TOPOLOGICAL STRUCTURAL-CHANGE SCORES")

# Compute consecutive H1 persistence diagram Wasserstein & landscape L2 distances
# on the stride=6h grid across [GRID_START_HIST .. end], strictly causal at observation time u.
y_clean = clean[TARGET].to_numpy(dtype=float)
ts_clean = clean.index
idx_start = int(np.searchsorted(ts_clean, GRID_START_HIST))
idx_start = max(idx_start, W - 1)
u_grid = np.arange(idx_start, len(y_clean), STRIDE, dtype=int)


def _window_dgm1(u: int) -> np.ndarray:
    win = y_clean[u - W + 1 : u + 1]
    mu, sd = float(np.mean(win)), float(np.std(win))
    w = (win - mu) / (sd if sd > 1e-8 else 1.0)
    n_pts = len(w) - (M - 1) * TAU
    cloud = np.column_stack([w[(M - 1 - j) * TAU : (M - 1 - j) * TAU + n_pts] for j in range(M)])
    d1 = ripser(cloud, maxdim=1)["dgms"][1]
    return d1[np.isfinite(d1[:, 1])] if len(d1) else np.empty((0, 2))


# ONE landscape grid for every window. PersLandscapeApprox otherwise picks start/stop from each
# diagram, so value vectors of two windows sit on different x-grids and their difference
# (the old landscape L2 "distance") was meaningless. Grid range is fixed from TRAIN windows only.
_rng_grid = np.random.default_rng(RANDOM_SEED)
_train_u = np.arange(W - 1, int(np.searchsorted(ts_clean, VAL_START)) - 1)
_sample_u = _rng_grid.choice(_train_u, size=min(LANDSCAPE_GRID_SAMPLE, len(_train_u)), replace=False)
_deaths = [d[:, 1].max() for d in (_window_dgm1(int(u)) for u in _sample_u) if len(d)]
LAND_START = 0.0
LAND_STOP = float(1.10 * np.max(_deaths))
print(f"Common landscape grid (from {len(_sample_u)} train windows): [{LAND_START}, {LAND_STOP:.3f}]")


def _extract_dgm1_and_land(u: int):
    win = y_clean[u - W + 1 : u + 1]
    mu, sd = float(np.mean(win)), float(np.std(win))
    w = (win - mu) / (sd if sd > 1e-8 else 1.0)
    n_pts = len(w) - (M - 1) * TAU
    cloud = np.column_stack([w[(M - 1 - j) * TAU : (M - 1 - j) * TAU + n_pts] for j in range(M)])
    dgms = ripser(cloud, maxdim=1)["dgms"]
    d1 = dgms[1]
    fin1 = d1[np.isfinite(d1[:, 1])] if len(d1) else np.empty((0, 2))
    if len(fin1):
        pl = PersLandscapeApprox(dgms=[dgms[0], fin1], hom_deg=1, num_steps=LANDSCAPE_STEPS,
                                 start=LAND_START, stop=LAND_STOP)
        # Landscape values on the common grid -> differences between windows are now comparable
        l_vec = pl.values[:3].ravel() if pl.values.shape[0] >= 3 else np.pad(
            pl.values.ravel(), (0, max(0, 3 * LANDSCAPE_STEPS - pl.values.size))
        )
        h1_tot = float(np.sum(fin1[:, 1] - fin1[:, 0]))
        h1_max = float(np.max(fin1[:, 1] - fin1[:, 0]))
        l1_norm = float(pl.p_norm(p=1))
    else:
        l_vec = np.zeros(3 * LANDSCAPE_STEPS)
        h1_tot, h1_max, l1_norm = 0.0, 0.0, 0.0
    return fin1, l_vec, h1_tot, h1_max, l1_norm


t0 = time.time()
batches = np.array_split(u_grid, min((os.cpu_count() or 4) * 2, len(u_grid)))
res_batches = Parallel(n_jobs=-1)(
    delayed(lambda b: [_extract_dgm1_and_land(int(u)) for u in b])(b)
    for b in batches if len(b) > 0
)
grid_items = [x for sub in res_batches for x in sub]
print(f"Extracted {len(grid_items):,} H1 diagrams/landscapes in {time.time() - t0:.2f}s")


def _pair_wasserstein(pair_idx: int) -> float:
    d_prev = grid_items[pair_idx - 1][0]
    d_curr = grid_items[pair_idx][0]
    if len(d_prev) == 0 and len(d_curr) == 0:
        return 0.0
    return float(wasserstein(d_prev, d_curr, matching=False))


t0 = time.time()
wass_dists = [0.0] + Parallel(n_jobs=-1)(
    delayed(_pair_wasserstein)(i) for i in range(1, len(grid_items))
)
print(f"Computed {len(wass_dists) - 1:,} consecutive H1 Wasserstein distances in {time.time() - t0:.2f}s")

grid_scores = []
for i, u in enumerate(u_grid):
    if i == 0:
        l2_d, d_tot, d_max, d_l1 = 0.0, 0.0, 0.0, 0.0
    else:
        l2_d = float(np.linalg.norm(grid_items[i][1] - grid_items[i - 1][1]))
        d_tot = abs(grid_items[i][2] - grid_items[i - 1][2])
        d_max = abs(grid_items[i][3] - grid_items[i - 1][3])
        d_l1 = abs(grid_items[i][4] - grid_items[i - 1][4])
    grid_scores.append({
        "Datetime": ts_clean[u],
        "topo_h1_wasserstein": wass_dists[i],
        "topo_landscape_l2_dist": l2_d,
        "topo_d_h1_total": d_tot,
        "topo_d_h1_max": d_max,
        "topo_d_landscape_l1": d_l1,
    })

g_df = pd.DataFrame(grid_scores).set_index("Datetime")

# Multivariate standardized TDA change across all 13 features (train-calibrated std of diffs)
train_tda_u = tda_df.loc[tda_df["period_start"] < VAL_START, TDA_COLS].dropna().iloc[::STRIDE]
diff_sd_train = train_tda_u.diff().std().clip(lower=1e-8)

# Align monitoring-time topology (latest u <= t) onto df (using searchsorted on clean timestamps)
eval_region = df[df["period_start"] >= pd.Timestamp("2014-12-15")].copy()
g_ts = g_df.index.to_numpy()
pos_rt = np.clip(np.searchsorted(g_ts, eval_region.index.to_numpy(), side="right") - 1, 0, len(g_ts) - 1)
for c in g_df.columns:
    eval_region[c] = g_df[c].to_numpy()[pos_rt]

# Also add standardized multivariate 6h-step TDA change at monitoring time (u <= t)
tda_rt = tda_df[TDA_COLS].shift(-24)  # shifts tda(t-24) -> tda(t), valid at observation time t
tda_rt_eval = tda_rt.reindex(eval_region.index)
tda_diff_rt = (tda_rt_eval - tda_rt_eval.shift(STRIDE)).abs() / diff_sd_train
eval_region["topo_multivar_z"] = np.sqrt((tda_diff_rt ** 2).mean(axis=1)).fillna(0.0)

# Also record H24-lagged Wasserstein (u <= t - 24) for direct comparison
pos_h24 = np.clip(
    np.searchsorted(g_ts, (eval_region.index - pd.Timedelta(hours=24)).to_numpy(), side="right") - 1,
    0, len(g_ts) - 1
)
eval_region["topo_h1_wasserstein_h24"] = g_df["topo_h1_wasserstein"].to_numpy()[pos_h24]


# %% ------------------------------------------------------------------
# 4. COMPARE DETECTORS & TOPOLOGICAL SIGNALS (VALIDATION + HELD-OUT TEST)
# ---------------------------------------------------------------------
section("4. DETECTOR COMPARISON (THRESHOLDS CALIBRATED ON VALIDATION P99)")
SCORE_COLS = [
    ("score_static_z", "Residual: Static Z"),
    ("score_rolling_z", "Residual: Rolling Z (168h)"),
    ("score_rolling_mad", "Residual: Rolling MAD (168h)"),
    ("score_ewma", "Residual: EWMA"),
    ("score_cusum", "Residual: CUSUM"),
    ("score_isoforest", "Residual: Isolation Forest"),
    ("topo_d_h1_total", "Topology: |d H1 total pers.|"),
    ("topo_d_landscape_l1", "Topology: |d H1 landscape L1|"),
    ("topo_d_h1_max", "Topology: |d H1 max pers.|"),
    ("topo_landscape_l2_dist", "Topology: H1 landscape L2 dist"),
    ("topo_h1_wasserstein", "Topology: H1 Wasserstein dist"),
    ("topo_multivar_z", "Topology: Multivar Z change"),
]

va_e = eval_region[(eval_region["split"] == "val") & eval_region["eval_ok"]].copy()
te_e = eval_region[(eval_region["split"] == "test") & eval_region["eval_ok"]].copy()

# Alert flags calibrated at validation P99
thr_map = {}
for col, _ in SCORE_COLS:
    thr_map[col] = float(va_e[col].quantile(ALERT_QUANTILE))

# Reference high-error episodes on validation (top 1% of |residual|)
ref_err_va = va_e["abs_error"] >= va_e["abs_error"].quantile(ALERT_QUANTILE)
ref_err_te = te_e["abs_error"] >= te_e["abs_error"].quantile(ALERT_QUANTILE)

# Helper: fraction of detector alerts within +-24h of a top-1% |residual| hour
def proximity_overlap(alert_series: pd.Series, ref_series: pd.Series, radius_h: int = 24) -> float:
    ref_dilated = ref_series.rolling(2 * radius_h + 1, center=True, min_periods=1).max().astype(bool)
    n_al = int(alert_series.sum())
    return float((alert_series & ref_dilated).sum() / n_al) if n_al > 0 else 0.0

cmp_rows = []
for col, label in SCORE_COLS:
    thr = thr_map[col]
    al_va = va_e[col] >= thr
    al_te = te_e[col] >= thr
    sp_va = float(va_e[col].corr(va_e["abs_error"], method="spearman"))
    sp_te = float(te_e[col].corr(te_e["abs_error"], method="spearman"))
    cmp_rows.append({
        "detector": label,
        "column": col,
        "val_P99_threshold": round(thr, 4),
        "val_alert_pct": round(100.0 * float(al_va.mean()), 2),
        "test_alert_pct": round(100.0 * float(al_te.mean()), 2),
        "val_spearman_vs_abs_err": round(sp_va, 4),
        "test_spearman_vs_abs_err": round(sp_te, 4),
        # NOT a detection accuracy: the reference is built from the same residuals, so residual
        # detectors agree with it by construction. Kept only as a descriptive overlap measure.
        "val_agreement_with_top1pct_err_24h": round(proximity_overlap(al_va, ref_err_va, 24), 4),
        "test_agreement_with_top1pct_err_24h": round(proximity_overlap(al_te, ref_err_te, 24), 4),
    })

cmp_tbl = pd.DataFrame(cmp_rows)
print(cmp_tbl.to_string(index=False))
print("\nCAVEAT: there are no anomaly labels for real data. Spearman and 'agreement' columns compare")
print("each score with |residual|, which residual detectors are built from (circular), so they are")
print("descriptive only. Low agreement of topology scores does NOT show they are complementary;")
print("detection ability is measured only on labelled synthetic anomalies in Phase 7.")
savetable(cmp_tbl, "phase6_detector_comparison.csv")

# Save full score dataset for Phase 7 & 8
save_cols = [
    "period_start", "split", TARGET, "predicted", "residual", "abs_error", "eval_ok",
] + [c for c, _ in SCORE_COLS] + ["topo_h1_wasserstein_h24"]
eval_region[save_cols].reset_index().to_csv(
    OUT_SCORES_PATH, index=False, float_format="%.5f", compression="gzip"
)
print(f"  [saved data]   {OUT_SCORES_PATH.relative_to(PROJECT_ROOT)}  {eval_region[save_cols].shape}")


# %% ------------------------------------------------------------------
# 5. VISUALIZATION: RESIDUAL SCORES vs TOPOLOGY CHANGE SCORE
# ---------------------------------------------------------------------
section("5. PLOT TOPOLOGY CHANGE SCORE vs RESIDUAL DETECTORS")
va_plot = eval_region[eval_region["split"] == "val"]

fig, axes = plt.subplots(4, 1, figsize=(13.5, 9.2), sharex=True)
axes[0].plot(va_plot["period_start"], va_plot["abs_error"] / 1000.0, color=GREY, lw=0.5, label="|Forecast error| (GW)")
axes[0].axhline(va_e["abs_error"].quantile(0.99) / 1000.0, color=DARK, ls=":", lw=0.9, label="Val P99 |error|")
axes[0].set_ylabel("|Error| (GW)")
axes[0].set_title("Validation residual detectors vs causal topological structural-change scores (2015–2016)")
axes[0].legend(loc="upper right")

axes[1].plot(va_plot["period_start"], va_plot["score_rolling_mad"], color=BLUE, lw=0.6, label="Rolling MAD Z-score")
axes[1].axhline(thr_map["score_rolling_mad"], color=ORANGE, ls="--", lw=0.9, label=f"P99={thr_map['score_rolling_mad']:.2f}")
axes[1].set_ylabel("Rolling MAD")
axes[1].legend(loc="upper right")

axes[2].plot(va_plot["period_start"], va_plot["topo_h1_wasserstein"], color=ORANGE, lw=0.8, label="H1 Wasserstein change (6h)")
axes[2].axhline(thr_map["topo_h1_wasserstein"], color=DARK, ls="--", lw=0.9, label=f"P99={thr_map['topo_h1_wasserstein']:.2f}")
axes[2].set_ylabel("H1 Wasserstein")
axes[2].legend(loc="upper right")

axes[3].plot(va_plot["period_start"], va_plot["topo_multivar_z"], color=AQUA, lw=0.8, label="Multivariate TDA Z-change (6h)")
axes[3].axhline(thr_map["topo_multivar_z"], color=DARK, ls="--", lw=0.9, label=f"P99={thr_map['topo_multivar_z']:.2f}")
axes[3].set_ylabel("TDA Z-change")
axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
axes[3].legend(loc="upper right")
savefig(fig, "topology_change_score.png")

exp_rec = {
    "experiment_id": "phase6_anomaly_detection",
    "timestamp": pd.Timestamp.now().isoformat(),
    "val_mean_resid": mu_val,
    "val_std_resid": sd_val,
    "alert_quantile": ALERT_QUANTILE,
    "thresholds_val_calibrated": thr_map,
    "random_seed": RANDOM_SEED,
}
with open(EXP_DIR / "phase6_anomaly_detection.json", "w") as fh:
    json.dump(exp_rec, fh, indent=2)
print("  [saved json]   results/experiments/phase6_anomaly_detection.json")
