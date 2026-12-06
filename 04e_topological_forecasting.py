# %% [markdown]
# # 04e — Topology-Enhanced Day-Ahead Forecasting & Controlled Ablation (Phase 4E)
#
# **Research Question RQ1:** Do causal topological features extracted from recent
# electricity-demand dynamics provide predictive information beyond conventional
# lag, calendar, holiday, and rolling-statistical features for day-ahead (H24)
# electricity-demand forecasting?
#
# **Experimental controls:**
# - Exact same chronological split (`train`: 2002–2014, `val`: 2015–2016, `test`: 2017–2018 untouched).
# - Exact same `eval_ok` validation mask (`17,540` non-imputed, non-duplicate-averaged hours).
# - Exact same post-warm-up training rows across ALL models (`359` warm-up rows dropped).
# - Exact same learner (`HistGradientBoostingRegressor` / active backend) & equal tuning budget.
# - Validation-only parameter selection & ablation; test targets are NEVER loaded or evaluated.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import importlib.metadata as im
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
import matplotlib.dates as mdates
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from ripser import ripser
from persim.landscapes import PersLandscapeApprox

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
TDA_FEAT_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
TDA_CFG_PATH   = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
FSETS_PATH     = PROJECT_ROOT / "data" / "processed" / "feature_sets.json"
SPLITS_PATH    = PROJECT_ROOT / "data" / "processed" / "splits.json"
MODEL_SEL_PATH = PROJECT_ROOT / "results" / "tables" / "model_selection.json"

FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"
MODEL_DIR      = PROJECT_ROOT / "models"

TIME_COL         = "Datetime"
TARGET           = "PJME_MW"
RANDOM_SEED      = 42
FIG_DPI          = 300

VAL_START        = pd.Timestamp("2015-01-01")
TEST_START       = pd.Timestamp("2017-01-01")
FORECAST_HORIZON = 24

RIDGE_ALPHAS     = [0.1, 1, 10, 100, 1000]
GBM_DEPTHS       = [4, 6, 8]
GBM_LR           = 0.05
GBM_MAX_TREES    = 2000
GBM_EARLY_STOP   = 50
PEAK_QUANTILE    = 0.95
DM_LAG           = 24
SIMPLER_WITHIN   = 0.02

COMPACT_LOAD = [
    "lag_24", "lag_48", "lag_168", "lag_336",
    "rolling_mean_24_h24", "rolling_std_24_h24", "rolling_mean_168_h24",
]

PLOT_WEEKS = {"winter_week": "2016-01-11", "summer_week": "2016-07-11"}
SENSITIVITY_STRIDE = 24
LANDSCAPE_STEPS    = 250

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
)

for d in (FIG_DIR, TABLE_DIR, EXP_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": .6,
    "axes.edgecolor": "#9a9a95", "axes.titlesize": 10.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.frameon": False,
})

# Match Phase 4 gradient-boosting backend priority
try:
    import xgboost as xgb
    GBM_BACKEND = "xgboost"
except ImportError:
    try:
        import lightgbm as lgb
        GBM_BACKEND = "lightgbm"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        GBM_BACKEND = "sklearn_hgb"
print(f"Gradient-boosting backend: {GBM_BACKEND}")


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


def kfmt(ax) -> None:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))


# %% ------------------------------------------------------------------
# 1. LOAD & VALIDATE ALIGNMENT (KEEP TEST UNTOUCHED)
# ---------------------------------------------------------------------
section("1. LOAD CONVENTIONAL + TOPOLOGICAL FEATURES")
for p in (CLEAN_PATH, FEATURES_PATH, TDA_FEAT_PATH, TDA_CFG_PATH, FSETS_PATH, SPLITS_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Required input missing: {p}")

conv_df = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda_df = pd.read_csv(TDA_FEAT_PATH, parse_dates=[TIME_COL, "period_start", "tda_source_window_end"]).set_index(TIME_COL)
tda_cfg = json.load(open(TDA_CFG_PATH))
fsets = json.load(open(FSETS_PATH))["feature_sets"]
splits_cfg = json.load(open(SPLITS_PATH))

CAL = fsets["calendar"]
H24_CONV_FULL = fsets["H24"]
H24_LOAD_FULL = [c for c in H24_CONV_FULL if c not in CAL]
H24_CONV_COMPACT = CAL + COMPACT_LOAD
ALL_TDA_RAW = tda_cfg["features"]

# Alignment & causality checks
checks = {
    "conv and tda indices identical": conv_df.index.equals(tda_df.index),
    "conv and tda period_start identical": conv_df["period_start"].equals(tda_df["period_start"]),
    "timestamps sorted": conv_df.index.is_monotonic_increasing,
    "timestamps unique": conv_df.index.is_unique,
    "splits.json VAL_START match": pd.Timestamp(splits_cfg["train_end_exclusive"]) == VAL_START,
    "splits.json TEST_START match": pd.Timestamp(splits_cfg["val_end_exclusive"]) == TEST_START,
}

# Drop constant TDA features (tda_h0_count = N_pts - 1 = 279 everywhere)
df = pd.concat([conv_df, tda_df[ALL_TDA_RAW + ["tda_source_window_end", "tda_lag_hours"]]], axis=1)
df["split"] = np.where(df["period_start"] < VAL_START, "train",
                       np.where(df["period_start"] < TEST_START, "val", "test"))

# Drop warm-up rows consistently across all models (max of conventional 336 & TDA 359)
warm = df[H24_CONV_FULL + ALL_TDA_RAW].isna().any(axis=1)
checks["no warm-up NaNs in val or test"] = bool(warm[df["split"] != "train"].sum() == 0)
df = df[~warm].copy()
df["eval_ok"] = ~(df["is_imputed"].astype(bool) | df["is_dup_averaged"].astype(bool))

# Strict causality check on remaining rows
lag_h = (df.index - df["tda_source_window_end"]).dt.total_seconds() / 3600.0
checks["every row tda_source_window_end <= target - 24h"] = bool((lag_h >= FORECAST_HORIZON).all())

# Restrict working dataframe to train + val ONLY (test never touched here)
dev = df[df["split"] != "test"].copy()
checks["test rows excluded from development df"] = bool((dev["split"] == "test").sum() == 0)

for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
if not all(checks.values()):
    raise RuntimeError("Critical alignment or leakage check FAILED.")

TR = dev[dev["split"] == "train"].copy()
VA = dev[dev["split"] == "val"].copy()
VA_EVAL = VA["eval_ok"].to_numpy()
PEAK_THR = float(TR[TARGET].quantile(PEAK_QUANTILE))

# Identify zero-variance TDA features on TRAIN only
TDA_COLS = [c for c in ALL_TDA_RAW if TR[c].std() > 1e-12]
DROPPED_CONST = [c for c in ALL_TDA_RAW if c not in TDA_COLS]
print(f"\nTrain rows: {len(TR):,} ({TR.period_start.min()} -> {TR.period_start.max()})")
print(f"Val rows  : {len(VA):,} (eval_ok: {int(VA_EVAL.sum()):,})")
print(f"Train P95 high-demand threshold: {PEAK_THR:,.0f} MW")
print(f"TDA features used ({len(TDA_COLS)}): {TDA_COLS}")
if DROPPED_CONST:
    print(f"Dropped zero-variance TDA column(s): {DROPPED_CONST}")


# %% ------------------------------------------------------------------
# 2. METRICS, LEARNERS & DIEBOLD-MARIANO TEST
# ---------------------------------------------------------------------
def eval_metrics(y_true, y_pred, mask=None) -> dict:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if mask is not None:
        y_t, y_p = y_t[mask], y_p[mask]
    e = y_t - y_p
    pk = y_t >= PEAK_THR
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE_%": float(100.0 * np.mean(np.abs(e) / y_t)),
        "sMAPE_%": float(100.0 * np.mean(2.0 * np.abs(e) / (np.abs(y_t) + np.abs(y_p)))),
        "R2": float(1.0 - np.sum(e ** 2) / np.sum((y_t - y_t.mean()) ** 2)),
        "bias_MW": float(np.mean(e)),
        "MAE_peak_hours": float(np.mean(np.abs(e[pk]))),
        "n": int(len(y_t)),
    }


def dm_test(e1, e2, lag: int = DM_LAG):
    """Diebold-Mariano test on absolute-error loss; negative DM_stat -> model 1 better."""
    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), float(np.mean(d))
    dc = d - dbar
    gamma = [float(np.dot(dc[k:], dc[:n - k]) / n) for k in range(lag + 1)]
    var = gamma[0] + 2.0 * sum((1.0 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return 0.0, 1.0
    stat = dbar / np.sqrt(var / n)
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))
    return float(stat), pval


DAYTYPE = lambda d: np.where(
    d.is_major_holiday == 1, "hol",
    np.where(d.day_of_week == 6, "sun", np.where(d.day_of_week == 5, "sat", "wkd"))
)


def linear_design(d: pd.DataFrame, numeric_cols: list[str]):
    hd = pd.Categorical(
        [f"{h}_{t}" for h, t in zip(d.hour, DAYTYPE(d))],
        categories=[f"{h}_{t}" for h in range(24) for t in ["wkd", "sat", "sun", "hol"]],
    )
    hm = pd.Categorical(
        [f"{h}_{m}" for h, m in zip(d.hour, d.month)],
        categories=[f"{h}_{m}" for h in range(24) for m in range(1, 13)],
    )
    X_cat = pd.concat([
        pd.get_dummies(hd, prefix="hd", dtype=float).set_axis(d.index),
        pd.get_dummies(hm, prefix="hm", dtype=float).set_axis(d.index),
    ], axis=1)
    X_num = d[numeric_cols + [
        "is_minor_holiday", "is_bridge_day", "holiday_lag24", "holiday_lag168", "doy_sin", "doy_cos"
    ]].astype(float)
    return X_cat, X_num


def fit_ridge(train: pd.DataFrame, valid: pd.DataFrame, numeric_cols: list[str], alpha: float):
    Xtr_c, Xtr_n = linear_design(train, numeric_cols)
    Xva_c, Xva_n = linear_design(valid, numeric_cols)
    sc = StandardScaler().fit(Xtr_n)
    Xtr = np.hstack([Xtr_c.values, sc.transform(Xtr_n)])
    Xva = np.hstack([Xva_c.values, sc.transform(Xva_n)])
    t0 = time.time()
    m = Ridge(alpha=alpha).fit(Xtr, train[TARGET].values)
    fit_s = time.time() - t0
    t0 = time.time()
    pred = m.predict(Xva)
    pred_s = time.time() - t0
    return {"model": m, "scaler": sc, "pred": pred, "fit_s": fit_s, "pred_s": pred_s}


def fit_gbm(train: pd.DataFrame, valid: pd.DataFrame, cols: list[str], depth: int, n_trees=None):
    Xtr, ytr = train[cols], train[TARGET]
    Xva, yva = valid[cols], valid[TARGET]
    t0 = time.time()
    if GBM_BACKEND == "xgboost":
        kw = dict(learning_rate=GBM_LR, max_depth=depth, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1)
        if n_trees is None:
            m = xgb.XGBRegressor(n_estimators=GBM_MAX_TREES, early_stopping_rounds=GBM_EARLY_STOP, **kw)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            best = m.best_iteration + 1
        else:
            m = xgb.XGBRegressor(n_estimators=n_trees, **kw).fit(Xtr, ytr, verbose=False)
            best = n_trees
    elif GBM_BACKEND == "lightgbm":
        kw = dict(learning_rate=GBM_LR, num_leaves=min(2 ** depth - 1, 255), max_depth=depth,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1)
        if n_trees is None:
            m = lgb.LGBMRegressor(n_estimators=GBM_MAX_TREES, **kw)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(GBM_EARLY_STOP, verbose=False)])
            best = m.best_iteration_
        else:
            m = lgb.LGBMRegressor(n_estimators=n_trees, **kw).fit(Xtr, ytr)
            best = n_trees
    else:
        n = 1000 if n_trees is None else n_trees
        # early_stopping=False: the sklearn default holds out a random shuffled 10 % of train
        # (breaks time order and makes this baseline differ from the Phase 4 frozen model).
        m = HistGradientBoostingRegressor(max_iter=n, learning_rate=GBM_LR, max_depth=depth,
                                          early_stopping=False,
                                          random_state=RANDOM_SEED).fit(Xtr, ytr)
        best = int(getattr(m, "n_iter_", n))
    fit_s = time.time() - t0
    t0 = time.time()
    pred = m.predict(Xva)
    pred_s = time.time() - t0
    return {"model": m, "pred": pred, "fit_s": fit_s, "pred_s": pred_s, "n_trees": best}


# %% ------------------------------------------------------------------
# 3. CONTROLLED FORECASTING ABLATION (H24, TRAIN -> VAL)
# ---------------------------------------------------------------------
section("2. CONTROLLED H24 FORECASTING ABLATION (VALIDATION 2015–2016)")

pred_df = pd.DataFrame({"actual": VA[TARGET].values}, index=VA.index)
results, model_objs = [], {}


def record(name: str, family: str, feature_desc: str, p: np.ndarray,
           fit_s: float = 0.0, pred_s: float = 0.0, note: str = ""):
    pred_df[name] = p
    r = eval_metrics(VA[TARGET].values, p, VA_EVAL)
    r.update({
        "model": name,
        "family": family,
        "features": feature_desc,
        "fit_s": round(fit_s, 2),
        "predict_s": round(pred_s, 3),
        "note": note,
    })
    results.append(r)
    print(f"  {name:28s} MAE {r['MAE']:7.2f}  RMSE {r['RMSE']:7.2f}  sMAPE {r['sMAPE_%']:5.2f}%  "
          f"R2 {r['R2']:.4f}  PeakMAE {r['MAE_peak_hours']:7.1f}  fit {fit_s:5.2f}s  {note}")


# 1) Naive baselines
record("seasonal_naive_168h", "seasonal_naive", "lag_168", VA["lag_168"].values, note="y(t-168)")
record("naive_24h", "naive", "lag_24", VA["lag_24"].values, note="y(t-24)")

# 2) Ridge: Conventional vs Conventional + TDA
for r_name, num_cols, desc in [
    ("ridge_conv", H24_LOAD_FULL, f"Conv Full ({len(H24_CONV_FULL)})"),
    ("ridge_conv_tda", H24_LOAD_FULL + TDA_COLS, f"Conv Full + TDA ({len(H24_CONV_FULL)+len(TDA_COLS)})"),
]:
    best = None
    for a in RIDGE_ALPHAS:
        fit_r = fit_ridge(TR, VA, num_cols, a)
        mae = eval_metrics(VA[TARGET].values, fit_r["pred"], VA_EVAL)["MAE"]
        if best is None or mae < best[1]:
            best = (a, mae, fit_r)
    a, _, fit_r = best
    model_objs[r_name] = {"alpha": a, "cols": num_cols, "fitted": fit_r}
    record(r_name, "ridge", desc, fit_r["pred"], fit_r["fit_s"], fit_r["pred_s"], note=f"alpha={a}")

# 3) GBM equal-budget depth grid [4, 6, 8] across Conventional, TDA-only, and Hybrid
gbm_specs = [
    ("gbm_conv_compact", f"Conv Compact ({len(H24_CONV_COMPACT)})", H24_CONV_COMPACT),
    ("gbm_conv_full", f"Conv Full ({len(H24_CONV_FULL)})", H24_CONV_FULL),
    ("gbm_tda_pure", f"TDA Pure ({len(TDA_COLS)})", TDA_COLS),
    ("gbm_tda_cal", f"TDA + Calendar ({len(CAL) + len(TDA_COLS)})", CAL + TDA_COLS),
    ("gbm_hybrid_compact", f"Conv Compact + TDA ({len(H24_CONV_COMPACT) + len(TDA_COLS)})", H24_CONV_COMPACT + TDA_COLS),
    ("gbm_hybrid_full", f"Conv Full + TDA ({len(H24_CONV_FULL) + len(TDA_COLS)})", H24_CONV_FULL + TDA_COLS),
]

for name, desc, cols in gbm_specs:
    best = None
    for dpt in GBM_DEPTHS:
        fit_g = fit_gbm(TR, VA, cols, dpt)
        mae = eval_metrics(VA[TARGET].values, fit_g["pred"], VA_EVAL)["MAE"]
        if best is None or mae < best[1]:
            best = (dpt, mae, fit_g)
    dpt, _, fit_g = best
    model_objs[name] = {"depth": dpt, "n_trees": fit_g["n_trees"], "cols": cols, "fitted": fit_g}
    record(name, "gbm", desc, fit_g["pred"], fit_g["fit_s"], fit_g["pred_s"],
           note=f"{GBM_BACKEND}, d={dpt}, iters={fit_g['n_trees']}")

# Also check Hybrid at exact frozen baseline depth=4 if tuned depth differed
for base_name, hyb_name, hyb_cols in [
    ("gbm_conv_compact", "gbm_hybrid_compact", H24_CONV_COMPACT + TDA_COLS),
    ("gbm_conv_full", "gbm_hybrid_full", H24_CONV_FULL + TDA_COLS),
]:
    base_d = model_objs[base_name]["depth"]
    if model_objs[hyb_name]["depth"] != base_d:
        fit_fix = fit_gbm(TR, VA, hyb_cols, base_d)
        record(f"{hyb_name}_d{base_d}", "gbm_fixed_depth",
               f"{hyb_name} fixed d={base_d}", fit_fix["pred"], fit_fix["fit_s"],
               fit_fix["pred_s"], note=f"matched depth={base_d}")

res_tbl = pd.DataFrame(results)
cols_order = [
    "model", "family", "features", "MAE", "RMSE", "MAPE_%", "sMAPE_%", "R2",
    "bias_MW", "MAE_peak_hours", "fit_s", "predict_s", "n", "note"
]
res_tbl = res_tbl[cols_order].sort_values("MAE")
savetable(res_tbl.round(4), "topological_forecast_results.csv")


# %% ------------------------------------------------------------------
# 4. DIEBOLD-MARIANO SIGNIFICANCE TESTS
# ---------------------------------------------------------------------
section("3. DIEBOLD-MARIANO TESTS (ABS ERROR, NEWEY-WEST LAG=24)")
y_va_eval = VA[TARGET].to_numpy()[VA_EVAL]

dm_pairs = [
    ("gbm_hybrid_compact", "gbm_conv_compact"),
    ("gbm_hybrid_full", "gbm_conv_full"),
    ("gbm_hybrid_compact", "seasonal_naive_168h"),
    ("gbm_hybrid_compact", "naive_24h"),
    ("gbm_hybrid_compact", "ridge_conv"),
    ("gbm_conv_compact", "gbm_tda_cal"),
    ("ridge_conv_tda", "ridge_conv"),
]
dm_rows = []
for m1, m2 in dm_pairs:
    e1 = y_va_eval - pred_df[m1].to_numpy()[VA_EVAL]
    e2 = y_va_eval - pred_df[m2].to_numpy()[VA_EVAL]
    stat, pval = dm_test(e1, e2, lag=DM_LAG)
    mae1, mae2 = float(np.mean(np.abs(e1))), float(np.mean(np.abs(e2)))
    dm_rows.append({
        "model_1": m1,
        "model_2": m2,
        "MAE_1": round(mae1, 2),
        "MAE_2": round(mae2, 2),
        "delta_MAE_1_minus_2": round(mae1 - mae2, 2),
        "DM_stat": round(stat, 4),
        "p_value": pval,
        "model_1_better_p05": bool((stat < 0) and (pval < 0.05)),
    })

dm_tbl = pd.DataFrame(dm_rows)
print(dm_tbl.to_string(index=False))
savetable(dm_tbl, "topological_dm_tests.csv")


# %% ------------------------------------------------------------------
# 5. TOPOLOGY SUB-GROUP ABLATION (FIXED DEPTH = BASELINE DEPTH)
# ---------------------------------------------------------------------
section("4. COMPACT TOPOLOGY ABLATION (CONV COMPACT BASE, FIXED DEPTH)")
base_depth = model_objs["gbm_conv_compact"]["depth"]
H0_COLS = [c for c in TDA_COLS if c.startswith("tda_h0_")]
H1_SUMMARY_COLS = [c for c in TDA_COLS if c.startswith("tda_h1_") and "landscape" not in c]
LAND_COLS = [c for c in TDA_COLS if "landscape" in c]

abl_specs = [
    ("Conventional (Compact)", H24_CONV_COMPACT),
    ("Conventional + H0", H24_CONV_COMPACT + H0_COLS),
    ("Conventional + H1 summary", H24_CONV_COMPACT + H1_SUMMARY_COLS),
    ("Conventional + H0 + H1 summary", H24_CONV_COMPACT + H0_COLS + H1_SUMMARY_COLS),
    ("Conventional + H1 landscapes", H24_CONV_COMPACT + LAND_COLS),
    ("Full Hybrid (Conv + All TDA)", H24_CONV_COMPACT + TDA_COLS),
]

abl_rows = []
base_err_abl = None
for label, cols in abl_specs:
    fg = fit_gbm(TR, VA, cols, base_depth)
    m = eval_metrics(VA[TARGET].values, fg["pred"], VA_EVAL)
    e = y_va_eval - fg["pred"][VA_EVAL]
    if base_err_abl is None:
        base_err_abl = e
        dm_s, dm_p = 0.0, 1.0
    else:
        dm_s, dm_p = dm_test(e, base_err_abl, lag=DM_LAG)
    abl_rows.append({
        "ablation": label,
        "n_features": len(cols),
        "depth": base_depth,
        "MAE": round(m["MAE"], 2),
        "RMSE": round(m["RMSE"], 2),
        "sMAPE_%": round(m["sMAPE_%"], 3),
        "R2": round(m["R2"], 4),
        "MAE_peak_hours": round(m["MAE_peak_hours"], 2),
        "delta_MAE_vs_conv": round(m["MAE"] - abl_rows[0]["MAE"], 2) if abl_rows else 0.0,
        "DM_stat_vs_conv": round(dm_s, 3),
        "p_value_vs_conv": dm_p,
        "fit_s": round(fg["fit_s"], 2),
    })

abl_tbl = pd.DataFrame(abl_rows)
print(abl_tbl.to_string(index=False))
savetable(abl_tbl, "topology_ablation.csv")


# %% ------------------------------------------------------------------
# 6. FEATURE IMPORTANCE (PERMUTATION ON VALIDATION, GROUPED)
# ---------------------------------------------------------------------
section("5. FEATURE IMPORTANCE (HYBRID COMPACT, PERMUTATION ON VALIDATION)")
hyb_obj = model_objs["gbm_hybrid_compact"]
hyb_cols = hyb_obj["cols"]
hyb_model = hyb_obj["fitted"]["model"]

perm = permutation_importance(
    hyb_model,
    VA.loc[VA_EVAL, hyb_cols],
    VA.loc[VA_EVAL, TARGET],
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

def feat_group(col: str) -> str:
    if col in CAL:
        return "calendar"
    if col.startswith("lag_"):
        return "lag"
    if col.startswith("rolling_"):
        return "rolling"
    return "topology"

imp_df = pd.DataFrame({
    "feature": hyb_cols,
    "group": [feat_group(c) for c in hyb_cols],
    "mae_importance_mean": perm.importances_mean,
    "mae_importance_std": perm.importances_std,
}).sort_values("mae_importance_mean", ascending=False)

grp_sum = imp_df.groupby("group")["mae_importance_mean"].agg(["count", "sum", "mean"]).round(3)
grp_sum["share_pct"] = (100.0 * grp_sum["sum"] / max(grp_sum["sum"].sum(), 1e-9)).round(2)
print("Grouped permutation importance (MAE increase on validation when permuted):")
print(grp_sum.to_string())
print("\nTop 15 features + all topology features:")
top_or_tda = imp_df[(imp_df.index.isin(imp_df.head(15).index)) | (imp_df["group"] == "topology")]
print(top_or_tda.round(3).to_string(index=False))
savetable(imp_df.round(5), "topological_feature_importance.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
top20 = imp_df.head(20).iloc[::-1]
g_cols = [ORANGE if g == "topology" else (BLUE if g == "lag" else (AQUA if g == "rolling" else GREY))
          for g in top20["group"]]
axes[0].barh(top20["feature"], top20["mae_importance_mean"], color=g_cols, height=0.7)
axes[0].set_xlabel("Validation MAE increase when permuted (MW)")
axes[0].set_title("Top 20 features — Hybrid GBM (orange = TDA)")

grp_plot = grp_sum.sort_values("share_pct")
axes[1].barh(grp_plot.index, grp_plot["share_pct"],
             color=[ORANGE if g == "topology" else BLUE for g in grp_plot.index], height=0.55)
axes[1].set_xlabel("Share of total permutation MAE importance (%)")
axes[1].set_title("Contribution by feature group (permutation != causality)")
savefig(fig, "topological_feature_importance.png")


# %% ------------------------------------------------------------------
# 7. PARAMETER SENSITIVITY EXPERIMENT (TRAIN -> VAL, STRIDE=24h)
# ---------------------------------------------------------------------
section("6. PARAMETER SENSITIVITY EXPERIMENT (STRIDE = 24h ON TRAIN+VAL)")

clean_dev = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
clean_dev["period_start"] = clean_dev.index - pd.Timedelta(hours=1)
clean_dev = clean_dev[clean_dev["period_start"] < TEST_START]
y_dev = clean_dev[TARGET].astype(float)


def _win_tda_fast(win: np.ndarray, m: int, tau: int, normalize: str) -> dict:
    if normalize == "zscore":
        mu, sd = float(np.mean(win)), float(np.std(win))
        w = (win - mu) / (sd if sd > 1e-8 else 1.0)
    else:
        w = win
    n_pts = len(w) - (m - 1) * tau
    cloud = np.column_stack([w[(m - 1 - j) * tau : (m - 1 - j) * tau + n_pts] for j in range(m)])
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


def build_sensitivity_tda(W: int, tau: int, m: int, normalize: str, stride: int = SENSITIVITY_STRIDE) -> pd.DataFrame:
    arr = y_dev.to_numpy(dtype=float)
    n = len(arr)
    u_grid = np.arange(W - 1, n, stride, dtype=int)
    batches = np.array_split(u_grid, min((os.cpu_count() or 4) * 2, len(u_grid)))
    res_b = Parallel(n_jobs=-1)(
        delayed(lambda b: [_win_tda_fast(arr[u - W + 1 : u + 1], m, tau, normalize) for u in b])(b)
        for b in batches if len(b) > 0
    )
    recs = [x for sub in res_b for x in sub]
    gdf = pd.DataFrame(recs, index=u_grid)
    t_idx = np.arange(n)
    u_max = t_idx - FORECAST_HORIZON
    valid = u_max >= u_grid[0]
    pos = np.searchsorted(u_grid, u_max[valid], side="right") - 1
    mapped_u = u_grid[pos]
    out = pd.DataFrame(np.nan, index=y_dev.index, columns=TDA_COLS)
    out.iloc[np.where(valid)[0]] = gdf.loc[mapped_u, TDA_COLS].to_numpy(dtype=float)
    return out


# Use max warm-up across all sensitivity configs (W=672 -> 695 rows) so every config shares exact train rows
MAX_SENS_WARM = 672 - 1 + FORECAST_HORIZON
sens_mask_tr = (dev.index >= y_dev.index[MAX_SENS_WARM]) & (dev["split"] == "train")
TR_SENS_BASE = dev.loc[sens_mask_tr]
VA_SENS_BASE = VA.copy()

# Baseline on exact same training slice
fg_sens_base = fit_gbm(TR_SENS_BASE, VA_SENS_BASE, H24_CONV_COMPACT, base_depth)
base_sens_mae = eval_metrics(VA_SENS_BASE[TARGET].values, fg_sens_base["pred"], VA_EVAL)["MAE"]
base_sens_err = y_va_eval - fg_sens_base["pred"][VA_EVAL]

sens_configs = [
    ("W=168, tau=14, m=5, zscore", 168, 14, 5, "zscore"),
    ("W=336, tau=14, m=5, zscore (primary, s=24h)", 336, 14, 5, "zscore"),
    ("W=672, tau=14, m=5, zscore", 672, 14, 5, "zscore"),
    ("W=336, tau=6, m=5, zscore", 336, 6, 5, "zscore"),
    ("W=336, tau=14, m=4, zscore", 336, 14, 4, "zscore"),
    ("W=336, tau=14, m=5, raw", 336, 14, 5, "raw"),
]

sens_rows = [{
    "config": "Conventional Compact (no TDA, aligned rows)",
    "W": 0, "tau": 0, "m": 0, "normalize": "none", "stride_h": 0,
    "MAE": round(base_sens_mae, 2),
    "RMSE": round(eval_metrics(VA_SENS_BASE[TARGET].values, fg_sens_base["pred"], VA_EVAL)["RMSE"], 2),
    "delta_MAE_vs_conv": 0.0,
    "DM_stat_vs_conv": 0.0,
    "p_value_vs_conv": 1.0,
    "tda_compute_s": 0.0,
}]

for label, W, tau_c, m_c, norm_c in sens_configs:
    t0 = time.time()
    s_tda = build_sensitivity_tda(W, tau_c, m_c, norm_c, stride=SENSITIVITY_STRIDE)
    t_comp = time.time() - t0
    tr_s = TR_SENS_BASE[H24_CONV_COMPACT + [TARGET]].join(s_tda, how="left")
    va_s = VA_SENS_BASE[H24_CONV_COMPACT + [TARGET]].join(s_tda, how="left")
    assert tr_s[TDA_COLS].notna().all().all() and va_s[TDA_COLS].notna().all().all()
    fg_s = fit_gbm(tr_s, va_s, H24_CONV_COMPACT + TDA_COLS, base_depth)
    met_s = eval_metrics(va_s[TARGET].values, fg_s["pred"], VA_EVAL)
    e_s = y_va_eval - fg_s["pred"][VA_EVAL]
    dm_s, dm_p = dm_test(e_s, base_sens_err, lag=DM_LAG)
    sens_rows.append({
        "config": label,
        "W": W, "tau": tau_c, "m": m_c, "normalize": norm_c, "stride_h": SENSITIVITY_STRIDE,
        "MAE": round(met_s["MAE"], 2),
        "RMSE": round(met_s["RMSE"], 2),
        "delta_MAE_vs_conv": round(met_s["MAE"] - base_sens_mae, 2),
        "DM_stat_vs_conv": round(dm_s, 3),
        "p_value_vs_conv": dm_p,
        "tda_compute_s": round(t_comp, 2),
    })
    print(f"  {label:46s} MAE {met_s['MAE']:7.2f}  delta {met_s['MAE'] - base_sens_mae:+6.2f}  "
          f"DM p={dm_p:.3f}  tda {t_comp:.1f}s")

sens_tbl = pd.DataFrame(sens_rows)
savetable(sens_tbl, "tda_parameter_sensitivity.csv")


# %% ------------------------------------------------------------------
# 8. FORECAST VISUALIZATIONS (VALIDATION ONLY)
# ---------------------------------------------------------------------
section("7. FORECAST VISUALIZATIONS (CONVENTIONAL vs HYBRID)")
peak_day = VA[TARGET].idxmax().normalize()
windows = [
    ("Winter week (Jan 2016)", pd.Timestamp(PLOT_WEEKS["winter_week"]), 7),
    ("Summer week (Jul 2016)", pd.Timestamp(PLOT_WEEKS["summer_week"]), 7),
    ("High-demand week (Jul 2016)", peak_day - pd.Timedelta(days=3), 7),
]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
for ax, (title, start, days) in zip([axes[0, 0], axes[0, 1], axes[1, 0]], windows):
    mask_w = (VA.period_start >= start).values & (VA.period_start < start + pd.Timedelta(days=days)).values
    w = pred_df.loc[mask_w]
    x = VA.loc[w.index, "period_start"]
    ax.plot(x, w["actual"], color=DARK, lw=1.8, label="Actual")
    ax.plot(x, w["gbm_conv_compact"], color=BLUE, lw=1.2, ls="--", label="GBM Conventional")
    ax.plot(x, w["gbm_hybrid_compact"], color=ORANGE, lw=1.2, label="GBM Conv + TDA")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.set_ylabel("MW")
    kfmt(ax)
axes[0, 0].legend(loc="upper right")

ax_sc = axes[1, 1]
ax_sc.hexbin(pred_df.loc[VA_EVAL, "actual"], pred_df.loc[VA_EVAL, "gbm_hybrid_compact"],
             gridsize=55, cmap="Blues", mincnt=1, bins="log")
lo_v, hi_v = pred_df["actual"].min(), pred_df["actual"].max()
ax_sc.plot([lo_v, hi_v], [lo_v, hi_v], color=ORANGE, lw=1.2)
r_hyb = eval_metrics(VA[TARGET].values, pred_df["gbm_hybrid_compact"].values, VA_EVAL)
ax_sc.set_title(f"Hybrid GBM scatter (MAE={r_hyb['MAE']:.1f}, R2={r_hyb['R2']:.4f})")
ax_sc.set_xlabel("Actual (MW)")
ax_sc.set_ylabel("Predicted (MW)")
savefig(fig, "forecast_baseline_vs_tda.png")

# Error comparison figure: rolling 7-day MAE, residual histogram, daily AE diff
fig, axes = plt.subplots(3, 1, figsize=(13, 8.2))
e_conv = (pred_df["actual"] - pred_df["gbm_conv_compact"]).loc[VA_EVAL]
e_hyb = (pred_df["actual"] - pred_df["gbm_hybrid_compact"]).loc[VA_EVAL]
ps_eval = VA.loc[VA_EVAL, "period_start"]

ae_df = pd.DataFrame({
    "conv": np.abs(e_conv.values),
    "hybrid": np.abs(e_hyb.values),
}, index=ps_eval).resample("D").mean()
roll7 = ae_df.rolling(7, min_periods=1).mean()

axes[0].plot(roll7.index, roll7["conv"], color=BLUE, lw=1.2, label="GBM Conventional (7d MAE)")
axes[0].plot(roll7.index, roll7["hybrid"], color=ORANGE, lw=1.2, ls="--", label="GBM Conv + TDA (7d MAE)")
axes[0].set_ylabel("7-day MAE (MW)")
axes[0].set_title("Validation forecast error comparison (2015–2016, non-imputed hours)")
axes[0].legend(loc="upper right")

diff_daily = ae_df["conv"] - ae_df["hybrid"]
axes[1].bar(diff_daily.index, diff_daily.values, width=1.0,
            color=np.where(diff_daily.values >= 0, AQUA, ORANGE), alpha=0.8)
axes[1].axhline(0.0, color=DARK, lw=0.8)
axes[1].set_ylabel("MAE diff (MW)\n(+ = TDA better)")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

axes[2].hist(e_conv.values, bins=120, histtype="step", color=BLUE, lw=1.3, density=True,
             label=f"GBM Conventional (sd={e_conv.std():.0f})")
axes[2].hist(e_hyb.values, bins=120, histtype="step", color=ORANGE, lw=1.3, ls="--", density=True,
             label=f"GBM Conv + TDA (sd={e_hyb.std():.0f})")
axes[2].axvline(0.0, color=DARK, lw=0.8)
axes[2].set_xlabel("Residual: actual - predicted (MW)")
axes[2].set_ylabel("Density")
axes[2].legend(loc="upper right")
savefig(fig, "forecast_error_comparison.png")


# %% ------------------------------------------------------------------
# 9. FREEZE DECISION RECORD (TEST REMAINS UNTOUCHED PENDING REVIEW)
# ---------------------------------------------------------------------
section("8. SUMMARY & FREEZE RECORD")
mae_conv_cmp = float(res_tbl.set_index("model").loc["gbm_conv_compact", "MAE"])
mae_hyb_cmp = float(res_tbl.set_index("model").loc["gbm_hybrid_compact", "MAE"])
dm_main = dm_tbl[(dm_tbl["model_1"] == "gbm_hybrid_compact") & (dm_tbl["model_2"] == "gbm_conv_compact")].iloc[0]

print(f"Primary Comparison (GBM Conv Compact vs GBM Conv Compact + TDA):")
print(f"  GBM Conv Compact MAE : {mae_conv_cmp:.2f} MW")
print(f"  GBM Hybrid MAE       : {mae_hyb_cmp:.2f} MW  (delta = {mae_hyb_cmp - mae_conv_cmp:+.2f} MW)")
print(f"  Diebold-Mariano stat : {dm_main['DM_stat']:.4f}, p = {dm_main['p_value']:.4e}")
print(f"  Statistically better (p < 0.05): {bool(dm_main['model_1_better_p05'])}")
print("  Test period (2017–2018): UNTOUCHED.")

exp_record = {
    "experiment_id": "phase4e_topological_forecasting",
    "timestamp": pd.Timestamp.now().isoformat(),
    "data_period": "train 2002-01-16..2014-12-31, val 2015-01-01..2016-12-31 (test untouched)",
    "tda_config": tda_cfg,
    "gbm_backend": GBM_BACKEND,
    "primary_comparison": {
        "conv_compact_MAE": mae_conv_cmp,
        "hybrid_compact_MAE": mae_hyb_cmp,
        "delta_MAE": round(mae_hyb_cmp - mae_conv_cmp, 4),
        "dm_stat": float(dm_main["DM_stat"]),
        "dm_p_value": float(dm_main["p_value"]),
        "hybrid_significantly_better": bool(dm_main["model_1_better_p05"]),
    },
    "packages": {
        "ripser": im.version("ripser"),
        "persim": im.version("persim"),
        "scikit-learn": im.version("scikit-learn"),
    },
    "random_seed": RANDOM_SEED,
}
with open(EXP_DIR / "phase4e_topological_forecasting.json", "w") as fh:
    json.dump(exp_record, fh, indent=2)
print("  [saved json]   results/experiments/phase4e_topological_forecasting.json")
