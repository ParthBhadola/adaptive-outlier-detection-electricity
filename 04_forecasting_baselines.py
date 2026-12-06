# %% [markdown]
# # 04 — Time-aware Split (Phase 3) + Forecasting Baselines (Phase 4)
#
# **Phase 3 — split.** Chronological, never random:
# | Split | period_start | Used for |
# |---|---|---|
# | Train | 2002-01-15 → 2014-12-31 | fitting models |
# | Validation | 2015-01-01 → 2016-12-31 | model selection, hyper-parameters, later thresholds |
# | Test | 2017-01-01 → 2018-08-02 | **untouched** — this notebook never reads test targets |
#
# **Phase 4 — baselines, simple first.** All primary models are day-ahead (H24: only load up to t−24).
# The 1-hour-ahead models (H1) are a comparison only.
#
# **Pre-declared selection rule (written before seeing any result):**
# 1. Rank H24 models by validation MAE (on non-imputed hours).
# 2. If a simpler model is within 2 % of the best MAE, choose the simpler one
#    (order: naive < seasonal naive < Ridge < gradient boosting).
# 3. The chosen model must beat seasonal naive with a Diebold–Mariano p < 0.05; otherwise we report that ML adds nothing.
#
# **Model-fitting policy for MID:** the selected model is fitted on TRAIN only and frozen.
# It is NOT refitted on train+validation, so that (a) validation residuals used for threshold tuning and
# test residuals come from the same model, and (b) this frozen model is the "static, no adaptation"
# reference that the FINAL drift-adaptation experiment will compare against.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import time
import warnings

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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import joblib

PROJECT_ROOT  = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
FSETS_PATH    = PROJECT_ROOT / "data" / "processed" / "feature_sets.json"
SPLITS_PATH   = PROJECT_ROOT / "data" / "processed" / "splits.json"
VALPRED_PATH  = PROJECT_ROOT / "data" / "processed" / "val_predictions.csv.gz"
WF_PRED_PATH  = PROJECT_ROOT / "data" / "processed" / "walkforward_predictions.csv.gz"
MODEL_DIR     = PROJECT_ROOT / "models"
FIG_DIR       = PROJECT_ROOT / "fig_04"
TABLE_DIR     = PROJECT_ROOT / "results" / "tables"
FIG_DPI       = 300
RANDOM_SEED   = 42

TARGET = "PJME_MW"
VAL_START  = pd.Timestamp("2015-01-01")
TEST_START = pd.Timestamp("2017-01-01")

RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
GBM_DEPTHS   = [4, 6, 8]                 # small grid; chosen on validation
GBM_LR       = 0.05
GBM_MAX_TREES = 2000
GBM_EARLY_STOP = 50
SIMPLER_WITHIN = 0.02                    # selection rule: 2 % tolerance
PEAK_QUANTILE  = 0.95                    # "high-demand" hours = above train P95
DM_LAG         = 24                      # Newey–West lag for the Diebold–Mariano test (h = 24)

WALK_FORWARD_YEARS = [2011, 2012, 2013, 2014, 2015, 2016]   # expanding-window backtest years
RUN_WALK_FORWARD   = True                # set False to save ~2–5 minutes

# compact H24 set (one representative per redundant group from Phase 2)
COMPACT_LOAD = ["lag_24", "lag_48", "lag_168", "lag_336",
                "rolling_mean_24_h24", "rolling_std_24_h24", "rolling_mean_168_h24"]

PLOT_WEEKS = {"winter_week": "2016-01-11", "summer_week": "2016-07-11"}
PLOT_MONTH = "2016-07"

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
for d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_SEED)
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": .6,
    "axes.edgecolor": "#9a9a95", "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
})


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=FIG_DPI, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)
    print(f"  [saved figure] results/figures/{name}")


def savetable(df, name, index=False):
    df.to_csv(TABLE_DIR / name, index=index)
    print(f"  [saved table]  results/tables/{name}")


def kfmt(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))


# gradient-boosting backend: XGBoost → LightGBM → scikit-learn fallback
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

# %% ------------------------------------------------------------------
# 1. LOAD FEATURES
# ---------------------------------------------------------------------
section("1. LOAD")
df = pd.read_csv(FEATURES_PATH, parse_dates=["Datetime", "period_start"]).set_index("Datetime")
fsets = json.load(open(FSETS_PATH))["feature_sets"]
CAL, H24, H1 = fsets["calendar"], fsets["H24"], fsets["H1"]
print(f"Rows: {len(df):,}  columns: {df.shape[1]}  |  H24: {len(H24)}  H1: {len(H1)}")

# %% ------------------------------------------------------------------
# 2. PHASE 3 — CHRONOLOGICAL SPLIT
# ---------------------------------------------------------------------
section("2. PHASE 3: CHRONOLOGICAL SPLIT")
df["split"] = np.where(df.period_start < VAL_START, "train",
                       np.where(df.period_start < TEST_START, "val", "test"))
warm = df[sorted(set(H24) | set(H1))].isna().any(axis=1)
assert warm[df.split != "train"].sum() == 0, "NaN features outside the training warm-up"
df = df[~warm].copy()
df["eval_ok"] = ~(df.is_imputed.astype(bool) | df.is_dup_averaged.astype(bool))

rows = []
for s in ["train", "val", "test"]:
    d = df[df.split == s]
    rows.append({"split": s, "start": d.period_start.min(), "end": d.period_start.max(),
                 "hours": len(d), "eval_hours": int(d.eval_ok.sum()),
                 "years": round(len(d) / 8766, 2),
                 "summer_hours": int(d.period_start.dt.month.isin([6, 7, 8]).sum()),
                 "winter_hours": int(d.period_start.dt.month.isin([12, 1, 2]).sum())})
split_tbl = pd.DataFrame(rows)
print(split_tbl.to_string(index=False))
print(f"\nWarm-up rows dropped (start of 2002): {int(warm.sum())}")

# integrity checks
tr_end, va_start = df[df.split == "train"].period_start.max(), df[df.split == "val"].period_start.min()
va_end, te_start = df[df.split == "val"].period_start.max(), df[df.split == "test"].period_start.min()
checks = {
    "train ends before validation starts": tr_end < va_start,
    "validation ends before test starts": va_end < te_start,
    "no gap train→val (1 h)": va_start - tr_end == pd.Timedelta(hours=1),
    "no gap val→test (1 h)": te_start - va_end == pd.Timedelta(hours=1),
    "every split has summer and winter hours": bool((split_tbl.summer_hours > 0).all()
                                                    and (split_tbl.winter_hours > 0).all()),
}
for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
assert all(checks.values())
print("\nNote: features at the start of validation use load from the end of training (e.g. lag_168).")
print("That is legitimate — that load would be known at forecast time — and no TARGET from a later")
print("split is ever used to fit a model.")
savetable(split_tbl, "split_summary.csv")
json.dump({"train_end_exclusive": str(VAL_START), "val_end_exclusive": str(TEST_START),
           "split_on": "period_start = Datetime - 1h", "eval_mask": "not is_imputed and not is_dup_averaged"},
          open(SPLITS_PATH, "w"), indent=2)

# split timeline (test band shown empty on purpose)
dd = df[df.split != "test"].groupby(df.period_start.dt.normalize())[TARGET].mean()
fig, ax = plt.subplots(figsize=(12, 3))
ax.plot(dd.index, dd.values, color=GREY, lw=.4)
for s, c, a, b in [("Train", BLUE, df.period_start.min(), VAL_START),
                   ("Validation", ORANGE, VAL_START, TEST_START),
                   ("Test (held out)", AQUA, TEST_START, df.period_start.max())]:
    ax.axvspan(a, b, color=c, alpha=.15, lw=0)
    ax.text(a + (b - a) / 2, ax.get_ylim()[1] * .98, s, ha="center", va="top", fontsize=9, color=c)
ax.set_title("Chronological split (daily mean load; test targets not loaded for plotting)")
kfmt(ax)
savefig(fig, "split_timeline.png")

TR, VA = df[df.split == "train"], df[df.split == "val"]
VA_EVAL = VA.eval_ok.values
PEAK_THR = TR[TARGET].quantile(PEAK_QUANTILE)
print(f"\nHigh-demand threshold (train P{int(PEAK_QUANTILE*100)}): {PEAK_THR:,.0f} MW")

# %% [markdown]
# ### Rolling-origin (walk-forward) validation — should we use it?
# A single train→validation split gives ONE estimate of error, from 2015–2016 weather only.
# Walk-forward repeats the experiment: train on 2002…(Y−1), test on year Y, for several Y.
# It shows whether a model is consistently better or just lucky in one period.
#
# **Our use:** model *selection* uses the single validation split (cheap, pre-declared rule).
# A yearly expanding-window backtest (2011–2016) is then run for the strongest models to check
# **stability across years** and to produce **out-of-sample predictions for 2011–2016**,
# which Phase 8 needs (drift must be studied on residuals the model did not train on).
# The test period is never part of the backtest.

# %% ------------------------------------------------------------------
# 3. METRICS + HELPERS
# ---------------------------------------------------------------------


def metrics(y, yhat, mask=None):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if mask is not None:
        y, yhat = y[mask], yhat[mask]
    e = y - yhat
    pk = y >= PEAK_THR
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE_%": 100 * np.mean(np.abs(e) / y),
            "sMAPE_%": 100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(yhat))),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "bias_MW": np.mean(e), "MAE_peak_hours": np.mean(np.abs(e[pk])), "n": len(y)}


DAYTYPE = lambda d: np.where(d.is_major_holiday == 1, "hol",
                             np.where(d.day_of_week == 6, "sun",
                                      np.where(d.day_of_week == 5, "sat", "wkd")))


def linear_design(d, load_cols):
    """Ridge design: hour×day-type and hour×month one-hots (lets the daily shape vary by
    weekday/holiday and season — EDA showed this is essential) + scaled numeric features."""
    hd = pd.Categorical([f"{h}_{t}" for h, t in zip(d.hour, DAYTYPE(d))],
                        categories=[f"{h}_{t}" for h in range(24) for t in ["wkd", "sat", "sun", "hol"]])
    hm = pd.Categorical([f"{h}_{m}" for h, m in zip(d.hour, d.month)],
                        categories=[f"{h}_{m}" for h in range(24) for m in range(1, 13)])
    X = pd.concat([pd.get_dummies(hd, prefix="hd", dtype=float).set_axis(d.index),
                   pd.get_dummies(hm, prefix="hm", dtype=float).set_axis(d.index)], axis=1)
    num = d[load_cols + ["is_minor_holiday", "is_bridge_day", "holiday_lag24", "holiday_lag168",
                         "doy_sin", "doy_cos"]].astype(float)
    return X, num


def fit_ridge(train, valid, load_cols, alpha):
    Xtr_c, Xtr_n = linear_design(train, load_cols)
    Xva_c, Xva_n = linear_design(valid, load_cols)
    sc = StandardScaler().fit(Xtr_n)
    Xtr = np.hstack([Xtr_c.values, sc.transform(Xtr_n)])
    Xva = np.hstack([Xva_c.values, sc.transform(Xva_n)])
    t0 = time.time()
    m = Ridge(alpha=alpha).fit(Xtr, train[TARGET].values)
    t_fit = time.time() - t0
    t0 = time.time()
    p = m.predict(Xva)
    return {"model": m, "scaler": sc, "pred": p, "fit_s": t_fit, "pred_s": time.time() - t0}


def fit_gbm(train, valid, cols, depth, n_trees=None):
    """n_trees=None → early stopping on `valid` (model selection). Otherwise fixed size (backtest)."""
    Xtr, ytr, Xva, yva = train[cols], train[TARGET], valid[cols], valid[TARGET]
    t0 = time.time()
    if GBM_BACKEND == "xgboost":
        kw = dict(learning_rate=GBM_LR, max_depth=depth, subsample=.8, colsample_bytree=.8,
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
                  subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=RANDOM_SEED, verbose=-1)
        if n_trees is None:
            m = lgb.LGBMRegressor(n_estimators=GBM_MAX_TREES, **kw)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(GBM_EARLY_STOP, verbose=False)])
            best = m.best_iteration_
        else:
            m = lgb.LGBMRegressor(n_estimators=n_trees, **kw).fit(Xtr, ytr)
            best = n_trees
    else:
        n = 1000 if n_trees is None else n_trees
        # early_stopping=False: sklearn's default ('auto') silently holds out a RANDOM, shuffled
        # 10 % of the training rows once n > 10,000. That breaks time order and makes the
        # "same" model differ between scripts. Fixed tree count = reproducible frozen model.
        m = HistGradientBoostingRegressor(max_iter=n, learning_rate=GBM_LR, max_depth=depth,
                                          early_stopping=False,
                                          random_state=RANDOM_SEED).fit(Xtr, ytr)
        best = int(m.n_iter_)
    t_fit = time.time() - t0
    t0 = time.time()
    p = m.predict(Xva)
    return {"model": m, "pred": p, "fit_s": t_fit, "pred_s": time.time() - t0, "n_trees": best}


def dm_test(e1, e2, lag=DM_LAG):
    """Diebold–Mariano test on absolute-error loss; H0: equal accuracy.
    Negative statistic → model 1 more accurate. Newey–West variance handles autocorrelated errors."""
    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), d.mean()
    dc = d - dbar
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = dbar / np.sqrt(var / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


# %% ------------------------------------------------------------------
# 4. PHASE 4 — FIT AND EVALUATE ON VALIDATION
# ---------------------------------------------------------------------
section("4. PHASE 4: MODELS (fit on train, evaluate on validation)")
H24_LOAD = [c for c in H24 if c not in CAL]
H1_LOAD = [c for c in H1 if c not in CAL]
GBM_H24_FULL = H24
GBM_H24_COMPACT = CAL + COMPACT_LOAD
pred = pd.DataFrame({"actual": VA[TARGET].values}, index=VA.index)
results, info = [], {}


def record(name, horizon, family, p, fit_s=0.0, pred_s=0.0, note=""):
    pred[name] = p
    r = metrics(VA[TARGET].values, p, VA_EVAL)
    r.update({"model": name, "horizon": horizon, "family": family, "fit_s": round(fit_s, 2),
              "predict_s": round(pred_s, 3), "note": note})
    results.append(r)
    print(f"  {name:24s} MAE {r['MAE']:7.1f}  RMSE {r['RMSE']:7.1f}  MAPE {r['MAPE_%']:5.2f}%  "
          f"R² {r['R2']:.4f}  fit {fit_s:6.1f}s  {note}")


# --- naive baselines (no fitting) ---
record("naive_24h", "H24", "naive", VA["lag_24"].values, note="ŷ = y(t−24)")
record("seasonal_naive_168h", "H24", "seasonal_naive", VA["lag_168"].values, note="ŷ = y(t−168)")
record("naive_1h", "H1", "naive", VA["lag_1"].values, note="ŷ = y(t−1)  [comparison only]")
record("naive_1h_shape", "H1", "naive", (VA["lag_1"] + VA["lag_24"] - VA["lag_25"]).values,
       note="ŷ = y(t−1) + [y(t−24) − y(t−25)]  (no ML; sanity reference for H1)")

# --- Ridge (alpha chosen on validation) ---
for hz, load_cols in [("H24", H24_LOAD), ("H1", H1_LOAD)]:
    best = None
    for a in RIDGE_ALPHAS:
        r = fit_ridge(TR, VA, load_cols, a)
        mae = metrics(VA[TARGET].values, r["pred"], VA_EVAL)["MAE"]
        if best is None or mae < best[1]:
            best = (a, mae, r)
    a, _, r = best
    info[f"ridge_{hz.lower()}"] = {"alpha": a, "fitted": r}
    record(f"ridge_{hz.lower()}", hz, "ridge", r["pred"], r["fit_s"], r["pred_s"], note=f"alpha={a}")

# --- Gradient boosting (depth chosen on validation; early stopping on validation) ---
for name, hz, cols in [("gbm_h24_full", "H24", GBM_H24_FULL), ("gbm_h24_compact", "H24", GBM_H24_COMPACT),
                       ("gbm_h1", "H1", H1)]:
    best = None
    for dpt in GBM_DEPTHS:
        r = fit_gbm(TR, VA, cols, dpt)
        mae = metrics(VA[TARGET].values, r["pred"], VA_EVAL)["MAE"]
        if best is None or mae < best[1]:
            best = (dpt, mae, r)
    dpt, _, r = best
    info[name] = {"depth": dpt, "n_trees": r["n_trees"], "cols": cols, "fitted": r}
    record(name, hz, "gbm", r["pred"], r["fit_s"], r["pred_s"],
           note=f"{GBM_BACKEND}, depth={dpt}, trees={r['n_trees']}, {len(cols)} feats")

res = pd.DataFrame(results)
ref = res.set_index("model").loc["seasonal_naive_168h", "MAE"]
ref24 = res.set_index("model").loc["naive_24h", "MAE"]
res["skill_vs_seasonal_naive_%"] = (100 * (1 - res.MAE / ref)).round(1)
res["skill_vs_naive_24h_%"] = (100 * (1 - res.MAE / ref24)).round(1)
cols_out = ["model", "horizon", "family", "MAE", "RMSE", "MAPE_%", "sMAPE_%", "R2", "bias_MW",
            "MAE_peak_hours", "skill_vs_seasonal_naive_%", "skill_vs_naive_24h_%", "fit_s", "predict_s", "n", "note"]
res = res[cols_out].sort_values(["horizon", "MAE"], ascending=[False, True])
print("\nValidation results (2015–2016, non-imputed hours):")
print(res.drop(columns=["note"]).round(3).to_string(index=False))
savetable(res.round(4), "forecast_results.csv")
print("\nNote: hyper-parameters and early stopping used validation, so validation scores of tuned")
print("models are slightly optimistic. The untouched test set gives the unbiased number later.")

# %% ------------------------------------------------------------------
# 5. ERROR BY SEASON AND HOUR (selected candidates)
# ---------------------------------------------------------------------
section("5. ERROR BREAKDOWN (validation)")
cands = ["seasonal_naive_168h", "naive_24h", "ridge_h24", "gbm_h24_full", "gbm_h24_compact"]
seas = VA.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                     6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
by_season = pd.DataFrame({m: (pred[m] - pred.actual).abs()[VA_EVAL].groupby(seas[VA_EVAL]).mean()
                          for m in cands}).round(1).loc[["Winter", "Spring", "Summer", "Autumn"]]
print("MAE by season (MW):\n", by_season.to_string())
savetable(by_season.reset_index(names="season"), "forecast_mae_by_season.csv")

# %% ------------------------------------------------------------------
# 6. MODEL SELECTION (pre-declared rule) + Diebold–Mariano
# ---------------------------------------------------------------------
section("6. MODEL SELECTION")
h24 = res[res.horizon == "H24"].set_index("model")
order = {"naive": 0, "seasonal_naive": 1, "ridge": 2, "gbm": 3}
best_mae = h24.MAE.min()
eligible = h24[h24.MAE <= best_mae * (1 + SIMPLER_WITHIN)].copy()
eligible["complexity"] = eligible.family.map(order)
selected = eligible.sort_values(["complexity", "MAE"]).index[0]
print(f"Lowest validation MAE (H24): {h24.MAE.idxmin()} = {best_mae:.1f} MW")
print(f"Models within {SIMPLER_WITHIN:.0%}: {list(eligible.index)}")
print(f"→ SELECTED: {selected}")

e_sel = (pred.actual - pred[selected]).values[VA_EVAL]
e_sn = (pred.actual - pred["seasonal_naive_168h"]).values[VA_EVAL]
dm_stat, dm_p = dm_test(e_sel, e_sn)
dm_rows = [{"model_1": selected, "model_2": "seasonal_naive_168h", "DM_stat": round(dm_stat, 3),
            "p_value": dm_p, "model_1_better": dm_stat < 0}]
for other in ["naive_24h", "ridge_h24", "gbm_h24_full", "gbm_h24_compact"]:
    if other != selected:
        s_, p_ = dm_test(e_sel, (pred.actual - pred[other]).values[VA_EVAL])
        dm_rows.append({"model_1": selected, "model_2": other, "DM_stat": round(s_, 3),
                        "p_value": p_, "model_1_better": s_ < 0})
dm_tbl = pd.DataFrame(dm_rows)
print("\nDiebold–Mariano tests (absolute error, Newey–West lag 24; negative = model_1 better):")
print(dm_tbl.to_string(index=False))
beats_sn = dm_stat < 0 and dm_p < 0.05
print(f"\nSelected model beats seasonal naive significantly: {beats_sn}")
if not beats_sn:
    warnings.warn("Selected model does NOT significantly beat seasonal naive — report this honestly.")
savetable(dm_tbl, "forecast_dm_tests.csv")

selection = {"selected_model": selected, "selection_rule": "lowest val MAE; simpler within 2%; must beat "
             "seasonal naive (DM p<0.05)", "val_MAE": float(h24.loc[selected, "MAE"]),
             "seasonal_naive_val_MAE": float(ref), "beats_seasonal_naive": bool(beats_sn),
             "dm_p_vs_seasonal_naive": float(dm_p), "gbm_backend": GBM_BACKEND,
             "fitted_on": "train only (2002-01-15 → 2014-12-31), frozen"}
if selected in info:
    sel_info = {k: v for k, v in info[selected].items() if k != "fitted"}
    selection["hyperparameters"] = sel_info
json.dump(selection, open(TABLE_DIR / "model_selection.json", "w"), indent=2, default=str)
print(f"  [saved json]   results/tables/model_selection.json")

# save fitted models (frozen) for Phase 5
for name, obj in info.items():
    f = obj["fitted"]
    joblib.dump({"model": f["model"], "scaler": f.get("scaler"),
                 "cols": obj.get("cols"), "alpha": obj.get("alpha"), "depth": obj.get("depth"),
                 "n_trees": obj.get("n_trees"), "backend": GBM_BACKEND if name.startswith("gbm") else "sklearn"},
                MODEL_DIR / f"{name}.joblib")
print(f"  [saved models] models/*.joblib ({len(info)} fitted models)")
pred.to_csv(VALPRED_PATH, float_format="%.2f", compression="gzip")
print(f"  [saved data]   {VALPRED_PATH.relative_to(PROJECT_ROOT)}")

# %% ------------------------------------------------------------------
# 7. FORECAST VISUALISATION (validation only)
# ---------------------------------------------------------------------
section("7. FIGURES")
SHOW = [("naive_24h", GREY, "--"), ("ridge_h24", AQUA, "-"), (selected, ORANGE, "-")]
SHOW = list(dict((m, (m, c, ls)) for m, c, ls in SHOW).values())       # de-duplicate if selected = ridge
peak_day = VA[TARGET].idxmax().normalize()
windows = {"winter_week": (pd.Timestamp(PLOT_WEEKS["winter_week"]), 7),
           "summer_week": (pd.Timestamp(PLOT_WEEKS["summer_week"]), 7),
           "high_demand_week": (peak_day - pd.Timedelta(days=3), 7),
           "month": (pd.Timestamp(PLOT_MONTH + "-01"), 31)}
for key, (start, days) in windows.items():
    w = pred.loc[(VA.period_start >= start).values & (VA.period_start < start + pd.Timedelta(days=days)).values]
    x = VA.loc[w.index, "period_start"]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(x, w.actual, color=BLUE, lw=2, label="Actual")
    for m, c, ls in SHOW:
        ax.plot(x, w[m], color=c, lw=1.2, ls=ls, label=m)
    ax.set_title(f"Actual vs predicted (day-ahead), validation — {key.replace('_', ' ')} from {start:%d %b %Y}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d" if days <= 7 else "%d %b"))
    ax.set_ylabel("MW")
    kfmt(ax)
    ax.legend(ncol=4, loc="upper left")
    savefig(fig, f"actual_vs_predicted_{key}.png")

SCATTER = [("seasonal_naive_168h", GREY, "--")] + SHOW
fig, axes = plt.subplots(1, len(SCATTER), figsize=(4 * len(SCATTER), 4), sharex=True, sharey=True)
lo, hi = pred.actual.min(), pred.actual.max()
for ax, (m, c, _) in zip(np.atleast_1d(axes), SCATTER):
    ax.hexbin(pred.actual[VA_EVAL], pred[m][VA_EVAL], gridsize=60, cmap="Blues", mincnt=1, bins="log")
    ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=1)
    r = metrics(pred.actual, pred[m], VA_EVAL)
    ax.set_title(f"{m}\nMAE {r['MAE']:.0f}  R² {r['R2']:.3f}", fontsize=9)
    ax.set_xlabel("Actual (MW)")
np.atleast_1d(axes)[0].set_ylabel("Predicted (MW)")
savefig(fig, "actual_vs_predicted_scatter.png")

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
for m, c, _ in SHOW:
    e = (pred.actual - pred[m])[VA_EVAL]
    axes[0].hist(e, bins=120, histtype="step", color=c, lw=1.3, label=f"{m} (sd {e.std():.0f})", density=True)
axes[0].axvline(0, color=DARK, lw=.8)
axes[0].set_title("Validation residual distribution (actual − predicted)")
axes[0].set_xlabel("MW")
axes[0].legend()
e = pred.actual - pred[selected]
axes[1].plot(VA.period_start, e, color=ORANGE, lw=.3)
axes[1].axhline(0, color=DARK, lw=.8)
axes[1].set_title(f"Residual time series — {selected} (validation, 2015–2016)")
axes[1].set_ylabel("MW")
savefig(fig, "residual_overview_validation.png")

fig, ax = plt.subplots(figsize=(10, 4))
plot_res = res.sort_values("MAE")
colors = [BLUE if h == "H24" else GREY for h in plot_res.horizon]
ax.barh(plot_res.model[::-1], plot_res.MAE[::-1], color=colors[::-1], height=.6)
ax.axvline(ref, color=ORANGE, ls="--", lw=1, label=f"seasonal naive (t−168) = {ref:.0f} MW")
ax.axvline(ref24, color=DARK, ls=":", lw=1, label=f"naive (t−24) = {ref24:.0f} MW")
ax.set_xlabel("Validation MAE (MW)")
ax.set_title("Forecast comparison (blue = day-ahead H24, grey = 1 h-ahead comparison)")
ax.legend(loc="upper right")
savefig(fig, "forecast_model_comparison.png")

# %% ------------------------------------------------------------------
# 8. WALK-FORWARD BACKTEST (expanding window, yearly) — stability + OOS residual history
# ---------------------------------------------------------------------
section("8. WALK-FORWARD BACKTEST 2011–2016 (test period never used)")
if RUN_WALK_FORWARD:
    trval = df[df.split != "test"]
    wf_rows, wf_pred = [], []
    gbm_name = selected if selected.startswith("gbm") else "gbm_h24_full"
    g = info[gbm_name]
    for Y in WALK_FORWARD_YEARS:
        trn = trval[trval.period_start.dt.year < Y]
        tst = trval[trval.period_start.dt.year == Y]
        msk = tst.eval_ok.values
        out = pd.DataFrame({"actual": tst[TARGET].values, "seasonal_naive_168h": tst["lag_168"].values,
                            "naive_24h": tst["lag_24"].values}, index=tst.index)
        rr = fit_ridge(trn, tst, H24_LOAD, info["ridge_h24"]["alpha"])
        out["ridge_h24"] = rr["pred"]
        gg = fit_gbm(trn, tst, g["cols"], g["depth"], n_trees=g["n_trees"])
        out[gbm_name] = gg["pred"]
        for m in ["seasonal_naive_168h", "naive_24h", "ridge_h24", gbm_name]:
            r = metrics(out.actual, out[m], msk)
            wf_rows.append({"test_year": Y, "train_years": f"2002–{Y - 1}", "model": m,
                            "MAE": r["MAE"], "RMSE": r["RMSE"], "MAPE_%": r["MAPE_%"], "R2": r["R2"]})
        out["test_year"] = Y
        wf_pred.append(out)
        print(f"  {Y}: " + "  ".join(f"{m} MAE {metrics(out.actual, out[m], msk)['MAE']:.0f}"
                                     for m in ["seasonal_naive_168h", "naive_24h", "ridge_h24", gbm_name]))
    wf = pd.DataFrame(wf_rows)
    wf_sum = wf.groupby("model")[["MAE", "RMSE", "MAPE_%", "R2"]].agg(["mean", "std"]).round(2)
    print("\nBacktest summary (mean ± sd over 6 yearly folds):\n", wf_sum.to_string())
    wins = wf.pivot(index="test_year", columns="model", values="MAE")
    print(f"\nYears where {gbm_name} beats ridge_h24: {int((wins[gbm_name] < wins['ridge_h24']).sum())}/6")
    print(f"Years where {gbm_name} beats naive_24h: {int((wins[gbm_name] < wins['naive_24h']).sum())}/6")
    print(f"Years where {gbm_name} beats seasonal naive: {int((wins[gbm_name] < wins['seasonal_naive_168h']).sum())}/6")
    print("Caveat: hyper-parameters were tuned on 2015–2016, so the 2015 and 2016 folds are slightly optimistic.")
    savetable(wf.round(3), "forecast_walkforward.csv")
    pd.concat(wf_pred).to_csv(WF_PRED_PATH, float_format="%.2f", compression="gzip")
    print(f"  [saved data]   {WF_PRED_PATH.relative_to(PROJECT_ROOT)}  (out-of-sample predictions 2011–2016)")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for m, c, mk in [("seasonal_naive_168h", GREY, "s"), ("naive_24h", DARK, "^"),
                     ("ridge_h24", AQUA, "o"), (gbm_name, ORANGE, "D")]:
        ax.plot(wins.index, wins[m], color=c, marker=mk, lw=1.5, label=m)
    ax.set_xlabel("Test year (model trained on all earlier years)")
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Walk-forward backtest: is the ranking stable across years?")
    ax.legend()
    savefig(fig, "forecast_walkforward.png")
else:
    print("  skipped (RUN_WALK_FORWARD = False)")

# %% ------------------------------------------------------------------
# 9. SUMMARY
# ---------------------------------------------------------------------
section("9. PHASE 3 + 4 SUMMARY")
print(split_tbl[["split", "start", "end", "hours"]].to_string(index=False))
print()
print(res[["model", "horizon", "MAE", "RMSE", "MAPE_%", "R2", "skill_vs_seasonal_naive_%", "skill_vs_naive_24h_%"]].round(3).to_string(index=False))
print(f"\nSELECTED for residual analysis: {selected}  (fitted on train only, frozen)")
print(f"Beats seasonal naive (DM p < 0.05): {beats_sn}  (p = {dm_p:.2e})")
print("Test set: NOT touched in this notebook.")
print("\nDone. Send back: full console output + split_timeline, forecast_model_comparison,")
print("actual_vs_predicted_* (4 windows + scatter), residual_overview_validation, forecast_walkforward.")
