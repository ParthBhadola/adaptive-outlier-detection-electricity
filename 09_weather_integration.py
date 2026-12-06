# %% [markdown]
# # 09 — Weather Integration Ablation (FINAL)
#
# **Goal:** Test whether topological features remain informative after weather
# (`temperature`, `humidity`, `dew point`, `wind`, `precipitation`, `HDD`, `CDD`)
# explains temperature-driven demand variation in PJME day-ahead (H24) forecasting.
#
# **Required ablation (Section 42):**
#   1. `Load only` (`gbm_conv_compact`)
#   2. `Load + TDA`
#   3. `Load + Weather`
#   4. `Load + Weather + TDA`
#
# **Weather causality transparency:**
# We evaluate **both**:
#   - `(A) Causal observed weather <= t - 24h` (no target-time weather used), and
#   - `(B) Oracle weather at t`: ERA5 reanalysis AT the target hour, i.e. a PERFECT weather
#     forecast. This is an upper bound that no operational system can reach; it must never be
#     quoted as an achievable day-ahead result.
#   - `(C) Simulated day-ahead forecast`: the same target-hour weather with realistic forecast
#     error added (temperature and dew point: AR(1) hourly error, sd = 2.0 °C; HDD/CDD
#     recomputed from the noisy temperature). This is the closer stand-in for real NWP input.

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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
TDA_PATH       = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
WEATHER_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_weather_hourly.csv.gz"
TDA_CFG_PATH   = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
MODEL_SEL_PATH = PROJECT_ROOT / "results" / "tables" / "model_selection.json"

FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"

TIME_COL       = "Datetime"
TARGET         = "PJME_MW"
RANDOM_SEED    = 42
FIG_DPI        = 300
VAL_START      = pd.Timestamp("2015-01-01")
TEST_START     = pd.Timestamp("2017-01-01")
DM_LAG         = 24

W_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
          "wind_speed_10m", "precipitation", "HDD_65F", "CDD_65F"]

# Simulated day-ahead forecast error (sensitivity, not a measured NWP archive)
FC_TEMP_ERR_SD = 2.0      # °C, typical day-ahead 2 m temperature error
FC_ERR_AR1     = 0.95     # hour-to-hour persistence of forecast error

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
# 1. LOAD & ALIGN LOAD + TDA + WEATHER DATA
# ---------------------------------------------------------------------
section("1. LOAD & VERIFY ALIGNMENT (LOAD + TDA + WEATHER)")
for p in (FEATURES_PATH, TDA_PATH, WEATHER_PATH, TDA_CFG_PATH, MODEL_SEL_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {p}")

conv = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda = pd.read_csv(TDA_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
wthr = pd.read_csv(WEATHER_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)

tda_cfg = json.load(open(TDA_CFG_PATH))
ms = json.load(open(MODEL_SEL_PATH))
LOAD_ONLY_COLS = ms["hyperparameters"]["cols"]
TDA_COLS = [c for c in tda_cfg["features"] if c != "tda_h0_count"]
depth = int(ms["hyperparameters"]["depth"])
n_trees = int(ms["hyperparameters"]["n_trees"])

assert conv.index.equals(wthr.index) and conv["period_start"].equals(wthr["period_start"])
assert conv.index.equals(tda.index)
print(f"  [PASS] Exact 1:1 index & period_start alignment across load, TDA, and weather ({len(conv):,} rows)")

# Build causal observed weather (<= t - 24h) and target-hour NWP proxy
wf = pd.DataFrame(index=wthr.index)
obs_cols = []
for v in W_VARS:
    c_l24 = f"{v}_lag24"
    wf[c_l24] = wthr[v].shift(24)
    obs_cols.append(c_l24)
wf["temp_roll_mean_24_h24"] = wthr["temperature_2m"].shift(24).rolling(24, min_periods=24).mean()
wf["temp_roll_std_24_h24"] = wthr["temperature_2m"].shift(24).rolling(24, min_periods=24).std()
wf["hdd_roll_mean_24_h24"] = wthr["HDD_65F"].shift(24).rolling(24, min_periods=24).mean()
wf["cdd_roll_mean_24_h24"] = wthr["CDD_65F"].shift(24).rolling(24, min_periods=24).mean()
obs_cols += ["temp_roll_mean_24_h24", "temp_roll_std_24_h24",
             "hdd_roll_mean_24_h24", "cdd_roll_mean_24_h24"]

nwp_cols = list(obs_cols)
for v in W_VARS:
    c_t = f"{v}_at_t"
    wf[c_t] = wthr[v]
    nwp_cols.append(c_t)
wf["temp_diff_24h"] = wthr["temperature_2m"] - wthr["temperature_2m"].shift(24)
wf["hdd_diff_24h"] = wthr["HDD_65F"] - wthr["HDD_65F"].shift(24)
wf["cdd_diff_24h"] = wthr["CDD_65F"] - wthr["CDD_65F"].shift(24)
nwp_cols += ["temp_diff_24h", "hdd_diff_24h", "cdd_diff_24h"]

# (C) simulated forecast: perturb target-hour temperature / dew point with AR(1) error
rng_fc = np.random.default_rng(RANDOM_SEED)
innov = rng_fc.normal(0.0, FC_TEMP_ERR_SD * np.sqrt(1 - FC_ERR_AR1 ** 2), len(wthr))
err = np.zeros(len(wthr))
err[0] = rng_fc.normal(0.0, FC_TEMP_ERR_SD)
for i in range(1, len(err)):
    err[i] = FC_ERR_AR1 * err[i - 1] + innov[i]
temp_fc = wthr["temperature_2m"] + err
temp_fc_f = temp_fc * 9.0 / 5.0 + 32.0
fc_vals = {
    "temperature_2m": temp_fc,
    "relative_humidity_2m": wthr["relative_humidity_2m"],
    "dew_point_2m": wthr["dew_point_2m"] + err,
    "wind_speed_10m": wthr["wind_speed_10m"],
    "precipitation": wthr["precipitation"],
    "HDD_65F": np.maximum(0.0, 65.0 - temp_fc_f),
    "CDD_65F": np.maximum(0.0, temp_fc_f - 65.0),
}
fc_cols = list(obs_cols)
for v in W_VARS:
    wf[f"{v}_fc"] = fc_vals[v]
    fc_cols.append(f"{v}_fc")
wf["temp_fc_diff_24h"] = temp_fc - wthr["temperature_2m"].shift(24)
wf["hdd_fc_diff_24h"] = fc_vals["HDD_65F"] - wthr["HDD_65F"].shift(24)
wf["cdd_fc_diff_24h"] = fc_vals["CDD_65F"] - wthr["CDD_65F"].shift(24)
fc_cols += ["temp_fc_diff_24h", "hdd_fc_diff_24h", "cdd_fc_diff_24h"]

df = pd.concat([conv[[TARGET, "period_start", "is_imputed", "is_dup_averaged"] + LOAD_ONLY_COLS],
                tda[TDA_COLS], wf], axis=1)
warm = df[LOAD_ONLY_COLS + TDA_COLS + nwp_cols + fc_cols].isna().any(axis=1)
df = df[~warm].copy()
df["eval_ok"] = ~(df["is_imputed"].astype(bool) | df["is_dup_averaged"].astype(bool))
df["split"] = np.where(df["period_start"] < VAL_START, "train",
                       np.where(df["period_start"] < TEST_START, "val", "test"))

TR = df[df["split"] == "train"]
VA = df[df["split"] == "val"]
TE = df[df["split"] == "test"]
PEAK_THR = float(TR[TARGET].quantile(0.95))

# Quick train-period correlation sanity check (temperature / CDD / HDD vs PJME_MW)
corr_temp = float(TR["PJME_MW"].corr(TR["temperature_2m_at_t"]))
corr_cdd = float(TR["PJME_MW"].corr(TR["CDD_65F_at_t"]))
corr_hdd = float(TR["PJME_MW"].corr(TR["HDD_65F_at_t"]))
print(f"  Train weather correlations with PJME_MW: Temp r={corr_temp:.3f}, CDD r={corr_cdd:.3f}, HDD r={corr_hdd:.3f}")


# %% ------------------------------------------------------------------
# 2. SECTION 42 ABLATION: LOAD vs LOAD+TDA vs LOAD+WEATHER vs LOAD+WEATHER+TDA
# ---------------------------------------------------------------------
section("2. WEATHER + TDA CONTROLLED ABLATION (VAL 2015–2016 & TEST 2017–2018)")

configs = [
    ("Load only", "none", LOAD_ONLY_COLS),
    ("Load + TDA", "none", LOAD_ONLY_COLS + TDA_COLS),
    ("Load + Weather (Causal <= t-24h)", "causal_obs", LOAD_ONLY_COLS + obs_cols),
    ("Load + Weather (Causal <= t-24h) + TDA", "causal_obs", LOAD_ONLY_COLS + obs_cols + TDA_COLS),
    ("Load + Weather (Simulated forecast, 2C error)", "simulated_forecast", LOAD_ONLY_COLS + fc_cols),
    ("Load + Weather (Simulated forecast, 2C error) + TDA", "simulated_forecast", LOAD_ONLY_COLS + fc_cols + TDA_COLS),
    ("Load + Weather (ORACLE at t, upper bound)", "oracle_upper_bound", LOAD_ONLY_COLS + nwp_cols),
    ("Load + Weather (ORACLE at t, upper bound) + TDA", "oracle_upper_bound", LOAD_ONLY_COLS + nwp_cols + TDA_COLS),
]

preds_val, preds_test = {}, {}
models_fit = {}
rows = []

for label, w_mode, fcols in configs:
    t0 = time.time()
    m = HistGradientBoostingRegressor(
        max_iter=n_trees, learning_rate=0.05, max_depth=depth, early_stopping=False,
        random_state=RANDOM_SEED
    ).fit(TR[fcols], TR[TARGET])
    fit_s = time.time() - t0
    models_fit[label] = (m, fcols)

    pv = m.predict(VA[fcols])
    pt = m.predict(TE[fcols])
    preds_val[label] = pv
    preds_test[label] = pt

    for sp_name, sub, pr in [("val (2015-2016)", VA, pv), ("test (2017-2018)", TE, pt)]:
        msk = sub["eval_ok"].to_numpy()
        yt = sub.loc[msk, TARGET].to_numpy()
        yp = pr[msk]
        e = yt - yp
        pk = yt >= PEAK_THR
        rows.append({
            "model": label,
            "weather_mode": w_mode,
            "n_features": len(fcols),
            "split": sp_name,
            "MAE": round(float(np.mean(np.abs(e))), 2),
            "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 2),
            "MAPE_%": round(float(100.0 * np.mean(np.abs(e) / yt)), 3),
            "R2": round(float(1.0 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)), 4),
            "MAE_peak_hours": round(float(np.mean(np.abs(e[pk]))), 2),
            "fit_s": round(fit_s, 2),
        })

abl_tbl = pd.DataFrame(rows)
savetable(abl_tbl, "phase9_weather_ablation.csv")
print("Note: 'Load only' is refitted here on the rows shared by ALL configurations (TDA + weather")
print("warm-up removed), so it can differ by a few MW from the Phase 4 frozen model's MAE.")
print("\nValidation (2015–2016):")
print(abl_tbl[abl_tbl["split"] == "val (2015-2016)"].drop(columns=["split"]).to_string(index=False))
print("\nHeld-out Test (2017–2018):")
print(abl_tbl[abl_tbl["split"] == "test (2017-2018)"].drop(columns=["split"]).to_string(index=False))


# %% ------------------------------------------------------------------
# 3. DIEBOLD-MARIANO TESTS & PERMUTATION IMPORTANCE
# ---------------------------------------------------------------------
section("3. DIEBOLD-MARIANO TESTS & WEATHER+TDA IMPORTANCE")
dm_pairs = [
    ("Load + Weather (Causal <= t-24h)", "Load only"),
    ("Load + Weather (Causal <= t-24h) + TDA", "Load + Weather (Causal <= t-24h)"),
    ("Load + Weather (Simulated forecast, 2C error)", "Load only"),
    ("Load + Weather (Simulated forecast, 2C error) + TDA", "Load + Weather (Simulated forecast, 2C error)"),
    ("Load + Weather (ORACLE at t, upper bound)", "Load only"),
    ("Load + Weather (ORACLE at t, upper bound) + TDA", "Load + Weather (ORACLE at t, upper bound)"),
]

dm_rows = []
for sp_name, sub, p_dict in [("val (2015-2016)", VA, preds_val), ("test (2017-2018)", TE, preds_test)]:
    msk = sub["eval_ok"].to_numpy()
    yt = sub.loc[msk, TARGET].to_numpy()
    for m1, m2 in dm_pairs:
        e1 = yt - p_dict[m1][msk]
        e2 = yt - p_dict[m2][msk]
        stat, pval = dm_test(e1, e2, lag=DM_LAG)
        mae1, mae2 = float(np.mean(np.abs(e1))), float(np.mean(np.abs(e2)))
        dm_rows.append({
            "split": sp_name, "model_1": m1, "model_2": m2,
            "MAE_1": round(mae1, 2), "MAE_2": round(mae2, 2),
            "delta_MAE": round(mae1 - mae2, 2),
            "DM_stat": round(stat, 3), "p_value": pval,
            "model_1_better_p05": bool((stat < 0) and (pval < 0.05)),
        })

dm_tbl = pd.DataFrame(dm_rows)
print(dm_tbl.to_string(index=False))
savetable(dm_tbl, "phase9_weather_dm_tests.csv")

# Do weather inputs fix the largest Load-only validation errors? (found here, not hard-coded)
err_lo = VA[TARGET].to_numpy() - preds_val["Load only"]
cand = np.where(VA["eval_ok"].to_numpy())[0]
for pos in cand[np.argsort(-np.abs(err_lo[cand]))[:3]]:
    actual = float(VA[TARGET].iloc[pos])
    e_fc = actual - float(preds_val["Load + Weather (Simulated forecast, 2C error)"][pos])
    e_or = actual - float(preds_val["Load + Weather (ORACLE at t, upper bound)"][pos])
    print(f"  Largest Load-only error at period_start {VA['period_start'].iloc[pos]}: "
          f"{err_lo[pos]:+.0f} MW -> simulated forecast {e_fc:+.0f} MW, oracle {e_or:+.0f} MW")

# Permutation importance on Load + Weather (simulated forecast) + TDA (validation eval_ok)
m_full, cols_full = models_fit["Load + Weather (Simulated forecast, 2C error) + TDA"]
perm = permutation_importance(
    m_full, VA.loc[VA["eval_ok"], cols_full], VA.loc[VA["eval_ok"], TARGET],
    scoring="neg_mean_absolute_error", n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1
)

def grp_name(c):
    if c in TDA_COLS:
        return "topology"
    if c in nwp_cols or c in fc_cols:
        return "weather"
    if c.startswith("lag_") or c.startswith("rolling_"):
        return "load_lag_roll"
    return "calendar"

imp = pd.DataFrame({
    "feature": cols_full,
    "group": [grp_name(c) for c in cols_full],
    "mae_imp": perm.importances_mean,
}).sort_values("mae_imp", ascending=False)
grp_imp = imp.groupby("group")["mae_imp"].sum().sort_values(ascending=False)
grp_pct = (100.0 * grp_imp / max(grp_imp.sum(), 1e-9)).round(2)
print("\nGrouped permutation importance share (%) — Load + Weather (simulated forecast) + TDA:")
print(grp_pct.to_string())


# %% ------------------------------------------------------------------
# 4. VISUALIZATION
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
order_labels = [c[0] for c in configs]
val_sub = abl_tbl[abl_tbl["split"] == "val (2015-2016)"].set_index("model").loc[order_labels]
test_sub = abl_tbl[abl_tbl["split"] == "test (2017-2018)"].set_index("model").loc[order_labels]

y_pos = np.arange(len(order_labels))
axes[0].barh(y_pos - 0.17, val_sub["MAE"], height=0.32, color=BLUE, label="Validation (2015–2016)")
axes[0].barh(y_pos + 0.17, test_sub["MAE"], height=0.32, color=ORANGE, label="Test (2017–2018)")
axes[0].set_yticks(y_pos, order_labels)
axes[0].invert_yaxis()
axes[0].set_xlabel("Day-ahead H24 MAE (MW)")
axes[0].set_title("Phase 9 Ablation: Load vs Weather vs TDA")
axes[0].legend(loc="lower right")

axes[1].barh(grp_pct.index[::-1], grp_pct.values[::-1],
             color=[ORANGE if g == "topology" else (AQUA if g == "weather" else BLUE) for g in grp_pct.index[::-1]],
             height=0.55)
axes[1].set_xlabel("Share of permutation MAE importance (%)")
axes[1].set_title("Feature Group Contribution (Load + simulated-forecast weather + TDA)")
savefig(fig, "phase9_weather_integration.png")

with open(EXP_DIR / "phase9_weather_integration.json", "w") as fh:
    json.dump({
        "experiment_id": "phase9_weather_integration",
        "timestamp": pd.Timestamp.now().isoformat(),
        "weather_source": "Open-Meteo ERA5 archive (Philadelphia, Newark, Baltimore mean)",
        "oracle_note": "ORACLE rows use observed weather at the target hour = perfect forecast (upper bound only)",
        "simulated_forecast": {"temp_err_sd_C": FC_TEMP_ERR_SD, "ar1": FC_ERR_AR1},
        "ablation": abl_tbl.to_dict(orient="records"),
        "dm_tests": dm_tbl.to_dict(orient="records"),
        "group_importance_pct": grp_pct.to_dict(),
        "random_seed": RANDOM_SEED,
    }, fh, indent=2)
print("  [saved json]   results/experiments/phase9_weather_integration.json")
