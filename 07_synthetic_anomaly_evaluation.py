# %% [markdown]
# # 07 — Controlled Synthetic Anomaly Evaluation (Phase 7)
#
# **Goal:** Quantitatively benchmark the six conventional residual detectors
# (`Static Z`, `Rolling Z`, `Rolling MAD`, `EWMA`, `CUSUM`, `Isolation Forest`),
# a causal `Topology-based score`, and a `Combined (Rolling MAD + Topology)` score
# under controlled synthetic corruptions injected into a copy of the validation
# period (`2015–2016`), strictly excluding imputed/duplicate-averaged hours.
#
# **Safety & evaluation rules (revised 6 Dec 2026):**
# - Original/cleaned data files are NEVER modified.
# - **Out-of-sample calibration (2-fold by year):** thresholds, Static-Z mean/std, the Isolation
#   Forest and the topology scaling are fitted on the CLEAN series of one validation year and
#   applied to the CORRUPTED copy of the other year (calibrate 2015 -> evaluate 2016, and
#   calibrate 2016 -> evaluate 2015). Previously the same clean year was used for both, which
#   fixed the false-alarm rate in-sample.
# - **Forecast echoes are excluded from scoring:** an injected value enters the H24 lag/rolling
#   features 24–191 h and 336 h later and creates "echo" residuals. Those hours are neither true
#   anomalies nor genuine false alarms, so they are left out of every metric (for all detectors).
# - **Repeated injections:** `N_SEEDS` independent random placements (15 episodes per year per
#   seed). Results are reported as mean ± sd over runs, with pooled event recall + Wilson 95 % CI.
# - Evaluated using Precision, Recall, F1, PR-AUC, MCC, False alarms/month,
#   Event-level Recall/Precision, and Mean Detection Delay (never accuracy).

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
import matplotlib
try:
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from ripser import ripser
from persim.landscapes import PersLandscapeApprox
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, matthews_corrcoef, precision_recall_fscore_support

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
TDA_CFG_PATH   = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
FROZEN_PATH    = PROJECT_ROOT / "models" / "gbm_h24_compact_frozen.joblib"
SYNTH_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "phase7_synthetic_benchmark.csv.gz"
FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"

TIME_COL       = "Datetime"
TARGET         = "PJME_MW"
RANDOM_SEED    = 42
FIG_DPI        = 300
VAL_START      = pd.Timestamp("2015-01-01")
YEAR2_START    = pd.Timestamp("2016-01-01")
TEST_START     = pd.Timestamp("2017-01-01")
BUFFER_START   = pd.Timestamp("2014-12-01")

ROLL_WIN       = 168
EWMA_LAMBDA    = 0.20
CUSUM_K        = 0.50
ALERT_QUANTILE = 0.99

# Synthetic injection settings
ANOMALY_TYPES  = ["positive_spike", "negative_drop", "level_shift", "ramp", "variance_burst"]
MAG_LEVELS     = {"low": 2.5, "medium": 4.0, "high": 6.0}  # multiples of clean val residual std
N_SEEDS        = int(os.environ.get("PHASE7_SEEDS", 10))  # independent injection runs (15 episodes in 2015 + 15 in 2016 each)
MIN_SPACING_H  = 384         # >= 16 days between episodes so rolling/TDA windows stay isolated

# Hours whose H24 features read an injected value: rolling windows cover t-24 .. t-191, plus lag_336
ECHO_RANGE     = (24, 191)
ECHO_EXTRA     = [336]

# Topology monitoring stride for Phase 7 (3h grid)
TDA_STRIDE     = 3
LANDSCAPE_STEPS = 200
LANDSCAPE_GRID_SAMPLE = 300

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
)

for d in (FIG_DIR, TABLE_DIR, EXP_DIR):
    d.mkdir(parents=True, exist_ok=True)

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
# 1. LOAD CLEAN SERIES, CALENDAR FEATURES & FROZEN FORECASTER
# ---------------------------------------------------------------------
section("1. LOAD CLEAN DATA & FROZEN MODEL")
clean_full = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
clean_full["period_start"] = clean_full.index - pd.Timedelta(hours=1)
conv_cal = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda_cfg = json.load(open(TDA_CFG_PATH))
frozen = joblib.load(FROZEN_PATH)
model = frozen["model"]
model_cols = frozen["cols"]

W = int(tda_cfg["window_size"])
TAU = int(tda_cfg["delay_tau"])
M = int(tda_cfg["embedding_dimension"])
CAL_COLS = [c for c in model_cols if not (c.startswith("lag_") or c.startswith("rolling_"))]

# Slice dev window [2014-12-01 .. 2016-12-31] (plus earlier buffer for lag_336 / W=336)
work_start = BUFFER_START - pd.Timedelta(hours=400)
sub = clean_full.loc[(clean_full["period_start"] >= work_start) & (clean_full["period_start"] < TEST_START)].copy()
sub["eval_ok"] = ~(sub["is_imputed"].astype(bool) | sub["is_dup_averaged"].astype(bool))
sub = sub.join(conv_cal[CAL_COLS], how="left")
PS = sub["period_start"]
N = len(sub)


def build_h24_predictions(load: np.ndarray) -> np.ndarray:
    y = pd.Series(load, index=sub.index, dtype=float)
    f = pd.DataFrame(index=sub.index)
    for c in CAL_COLS:
        f[c] = sub[c]
    for L in [24, 48, 168, 336]:
        f[f"lag_{L}"] = y.shift(L)
    base = y.shift(24)
    f["rolling_mean_24_h24"] = base.rolling(24, min_periods=24).mean()
    f["rolling_std_24_h24"] = base.rolling(24, min_periods=24).std()
    f["rolling_mean_168_h24"] = base.rolling(168, min_periods=168).mean()
    valid = f[model_cols].notna().all(axis=1).to_numpy()
    pred = np.full(N, np.nan)
    pred[valid] = model.predict(f.loc[valid, model_cols])
    return pred


orig_load = sub[TARGET].to_numpy(dtype=float)
orig_pred = build_h24_predictions(orig_load)
orig_resid = orig_load - orig_pred

# Two folds: calibrate on the clean series of one year, evaluate on the corrupted other year
YEAR_MASKS = {
    2015: ((PS >= VAL_START) & (PS < YEAR2_START)).to_numpy(),
    2016: ((PS >= YEAR2_START) & (PS < TEST_START)).to_numpy(),
}
EVAL_OK = sub["eval_ok"].to_numpy()
FOLDS = [(2015, 2016), (2016, 2015)]           # (calibration year, evaluation year)
for y_c, y_e in FOLDS:
    m = YEAR_MASKS[y_c] & EVAL_OK
    print(f"Calibration {y_c}: clean residual mean={np.nanmean(orig_resid[m]):.1f} MW, "
          f"std={np.nanstd(orig_resid[m]):.1f} MW  -> evaluated on corrupted {y_e}")

val_ok = (YEAR_MASKS[2015] | YEAR_MASKS[2016]) & EVAL_OK
SD_ALL_VAL = float(np.nanstd(orig_resid[val_ok]))   # only sets the injected magnitude scale


# %% ------------------------------------------------------------------
# 2. DETECTOR BUILDING BLOCKS
# ---------------------------------------------------------------------
def rolling_prior_stats(resid: np.ndarray):
    s = pd.Series(resid)
    prior = s.shift(1)
    rm = prior.rolling(ROLL_WIN, min_periods=ROLL_WIN).mean().to_numpy()
    rs = prior.rolling(ROLL_WIN, min_periods=ROLL_WIN).std().clip(lower=100.0).to_numpy()
    vp = prior.to_numpy()
    rmed = np.full(len(vp), np.nan)
    rmad = np.full(len(vp), np.nan)
    wv = np.lib.stride_tricks.sliding_window_view(vp, ROLL_WIN)
    ok_w = ~np.isnan(wv).any(axis=1)
    med_w = np.median(wv[ok_w], axis=1)
    mad_w = np.median(np.abs(wv[ok_w] - med_w[:, None]), axis=1)
    rmed[ROLL_WIN - 1 :][ok_w] = med_w
    rmad[ROLL_WIN - 1 :][ok_w] = np.maximum(1.4826 * mad_w, 100.0)
    roll_std24 = prior.rolling(24, min_periods=1).std().to_numpy()
    return rm, rs, rmed, rmad, roll_std24


def if_matrix(resid: np.ndarray, roll_std24: np.ndarray, sd_fill: float) -> np.ndarray:
    r = np.nan_to_num(resid, nan=0.0)
    d1 = np.diff(r, prepend=r[0])
    rs24 = np.where(np.isnan(roll_std24), sd_fill, roll_std24)
    return np.column_stack([r, np.abs(r), d1, rs24])


def residual_scores(resid: np.ndarray, calib: dict) -> dict:
    """Six residual detectors. Calibration constants come from the CLEAN calibration year."""
    mu, sd = calib["mu"], calib["sd"]
    rm, rs, rmed, rmad, rs24 = rolling_prior_stats(resid)
    out = {
        "score_static_z": np.abs(resid - mu) / sd,
        "score_rolling_z": np.abs(resid - rm) / rs,
        "score_rolling_mad": np.abs(resid - rmed) / rmad,
    }
    z = np.nan_to_num((resid - mu) / sd, nan=0.0)
    zc = np.nan_to_num((resid - rm) / sd, nan=0.0)   # bias-adjusted (see Phase 6)
    ew, cs = np.zeros(N), np.zeros(N)
    sp, cpp, cmm = 0.0, 0.0, 0.0
    scale = np.sqrt(EWMA_LAMBDA / (2.0 - EWMA_LAMBDA))
    for i in range(N):
        sp = EWMA_LAMBDA * z[i] + (1.0 - EWMA_LAMBDA) * sp
        ew[i] = abs(sp) / scale
        cpp = max(0.0, cpp + zc[i] - CUSUM_K)
        cmm = max(0.0, cmm - zc[i] - CUSUM_K)
        cs[i] = max(cpp, cmm)
    out["score_ewma"] = ew
    out["score_cusum"] = cs
    out["score_isoforest"] = -calib["if_model"].decision_function(if_matrix(resid, rs24, sd))
    return out


# ---- topology (monitoring time: window ending u <= t) on a COMMON landscape grid ----
def _cloud(win: np.ndarray) -> np.ndarray:
    mu, sd = float(np.mean(win)), float(np.std(win))
    w = (win - mu) / (sd if sd > 1e-8 else 1.0)
    n_pts = len(w) - (M - 1) * TAU
    return np.column_stack([w[(M - 1 - j) * TAU : (M - 1 - j) * TAU + n_pts] for j in range(M)])


y_full = clean_full[TARGET].to_numpy(dtype=float)
_train_end_pos = int(np.searchsorted(clean_full.index, VAL_START))
_rng_g = np.random.default_rng(RANDOM_SEED)
_sample_u = _rng_g.choice(np.arange(W - 1, _train_end_pos - 1), size=LANDSCAPE_GRID_SAMPLE, replace=False)
_deaths = []
for u in _sample_u:
    d1 = ripser(_cloud(y_full[u - W + 1 : u + 1]), maxdim=1)["dgms"][1]
    d1 = d1[np.isfinite(d1[:, 1])]
    if len(d1):
        _deaths.append(d1[:, 1].max())
LAND_START, LAND_STOP = 0.0, float(1.10 * max(_deaths))
print(f"Common landscape grid fixed from {LANDSCAPE_GRID_SAMPLE} train windows: [0, {LAND_STOP:.3f}]")


def window_topology(win: np.ndarray) -> dict:
    dgms = ripser(_cloud(win), maxdim=1)["dgms"]
    d0 = dgms[0][np.isfinite(dgms[0][:, 1])]
    d1 = dgms[1][np.isfinite(dgms[1][:, 1])]
    p0 = np.maximum(d0[:, 1] - d0[:, 0], 0.0) if len(d0) else np.array([0.0])
    p1 = np.maximum(d1[:, 1] - d1[:, 0], 0.0) if len(d1) else np.array([0.0])
    if len(d1):
        pl = PersLandscapeApprox(dgms=[dgms[0], d1], hom_deg=1, num_steps=LANDSCAPE_STEPS,
                                 start=LAND_START, stop=LAND_STOP)
        vals = pl.values[:3]
        lvec = np.zeros((3, LANDSCAPE_STEPS))
        lvec[: vals.shape[0]] = vals
        l1, l2, linf = float(pl.p_norm(p=1)), float(pl.p_norm(p=2)), float(pl.sup_norm())
    else:
        lvec = np.zeros((3, LANDSCAPE_STEPS))
        l1, l2, linf = 0.0, 0.0, 0.0
    return {"h0_mean": float(np.mean(p0)), "h0_max": float(np.max(p0)), "h1_count": float(len(d1)),
            "h1_mean": float(np.mean(p1)), "h1_max": float(np.max(p1)), "h1_tot": float(np.sum(p1)),
            "l1": l1, "l2": l2, "linf": linf, "lvec": lvec.ravel()}


TOPO_FEATS = ["h0_mean", "h0_max", "h1_count", "h1_mean", "h1_max", "h1_tot", "l1", "l2", "linf"]
U_GRID = np.arange(max(W - 1, int(np.searchsorted(PS, BUFFER_START))), N, TDA_STRIDE, dtype=int)


def compute_topology_items(load: np.ndarray, u_list: np.ndarray) -> dict:
    batches = np.array_split(u_list, min((os.cpu_count() or 4) * 2, max(len(u_list), 1)))
    res = Parallel(n_jobs=-1)(
        delayed(lambda b: [(int(u), window_topology(load[int(u) - W + 1 : int(u) + 1])) for u in b])(b)
        for b in batches if len(b) > 0
    )
    return {u: it for b in res for u, it in b}


def topology_raw(items: dict) -> tuple[pd.DataFrame, np.ndarray]:
    gdf = pd.DataFrame([{k: items[u][k] for k in TOPO_FEATS} for u in U_GRID], index=U_GRID)
    lv = np.stack([items[u]["lvec"] for u in U_GRID])
    l2d = np.r_[0.0, np.linalg.norm(np.diff(lv, axis=0), axis=1)]
    return gdf, l2d


def topology_scores(gdf: pd.DataFrame, l2d: np.ndarray, ref_diff_sd: pd.Series) -> dict:
    diffs = gdf.diff().abs()
    mz = np.sqrt(((diffs / ref_diff_sd) ** 2).mean(axis=1)).fillna(0.0).to_numpy()
    pos = np.clip(np.searchsorted(U_GRID, np.arange(N), side="right") - 1, 0, len(U_GRID) - 1)
    return {"score_topo_multivar": mz[pos], "score_topo_land_l2": l2d[pos]}


def fit_calibration(cal_mask: np.ndarray, gdf_clean: pd.DataFrame) -> dict:
    """Everything a detector needs, fitted on the CLEAN calibration year only."""
    mu = float(np.nanmean(orig_resid[cal_mask]))
    sd = float(np.nanstd(orig_resid[cal_mask]))
    _, _, _, _, rs24 = rolling_prior_stats(orig_resid)
    X = if_matrix(orig_resid, rs24, sd)
    ifm = IsolationForest(n_estimators=200, contamination=0.01, random_state=RANDOM_SEED,
                          n_jobs=-1).fit(X[cal_mask & ~np.isnan(orig_resid)])
    u_cal = U_GRID[cal_mask[U_GRID]]
    ref_sd = gdf_clean.diff().abs().loc[u_cal].std().clip(lower=1e-8)
    calib = {"mu": mu, "sd": sd, "if_model": ifm, "ref_sd": ref_sd}
    sc = residual_scores(orig_resid, calib)
    sc.update(topology_scores(gdf_clean, l2d_clean, ref_sd))
    calib["comb"] = (np.nanmean(sc["score_rolling_mad"][cal_mask]), np.nanstd(sc["score_rolling_mad"][cal_mask]),
                     np.nanmean(sc["score_topo_multivar"][cal_mask]), np.nanstd(sc["score_topo_multivar"][cal_mask]))
    sc["score_combined"] = combine(sc, calib)
    calib["thr"] = {k: float(np.nanquantile(v[cal_mask], ALERT_QUANTILE)) for k, v in sc.items()}
    return calib


def combine(sc: dict, calib: dict) -> np.ndarray:
    a, b, c, d = calib["comb"]
    return (sc["score_rolling_mad"] - a) / b + (sc["score_topo_multivar"] - c) / d


section("2. CLEAN TOPOLOGY + CALIBRATION PER FOLD")
t0 = time.time()
items_clean = compute_topology_items(orig_load, U_GRID)
gdf_clean, l2d_clean = topology_raw(items_clean)
print(f"Clean topology: {len(U_GRID):,} windows in {time.time() - t0:.1f}s")
CALIBS = {y_c: fit_calibration(YEAR_MASKS[y_c] & EVAL_OK, gdf_clean) for y_c, _ in FOLDS}


# %% ------------------------------------------------------------------
# 3. INJECTION (ONE RUN = 15 EPISODES IN EACH VALIDATION YEAR)
# ---------------------------------------------------------------------
def make_delta(atype: str, mag_mw: float, sign: float, rng) -> np.ndarray:
    if atype == "positive_spike":
        return np.full(2, +mag_mw)
    if atype == "negative_drop":
        return np.full(2, -mag_mw)
    if atype == "level_shift":
        return np.full(24, sign * mag_mw)
    if atype == "ramp":
        return sign * np.linspace(0.2 * mag_mw, mag_mw, 24)
    if atype == "variance_burst":
        return np.clip(rng.normal(0.0, 0.75 * mag_mw, size=24), -1.2 * mag_mw, 1.2 * mag_mw)
    raise ValueError(atype)


def inject(seed: int):
    rng = np.random.default_rng(RANDOM_SEED + 1000 * seed)
    corrupted = orig_load.copy()
    label = np.zeros(N, dtype=int)
    episodes = []
    bad = ~EVAL_OK
    for year in (2015, 2016):
        idx_year = np.where(YEAR_MASKS[year])[0]
        lo, hi = idx_year[0] + 14 * 24, idx_year[-1] - 16 * 24      # keep inside the year
        eligible = np.array([i for i in range(lo, hi) if not bad[i - 24 : i + 48].any()])
        combos = [(t, m) for t in ANOMALY_TYPES for m in MAG_LEVELS]
        rng.shuffle(combos)
        step = len(eligible) // len(combos)
        assert step >= MIN_SPACING_H, f"Not enough spacing ({step} < {MIN_SPACING_H})"
        for k, (atype, mname) in enumerate(combos):
            s_idx = int(rng.choice(eligible[k * step + 48 : (k + 1) * step - 48]))
            delta = make_delta(atype, MAG_LEVELS[mname] * SD_ALL_VAL, rng.choice([-1.0, 1.0]), rng)
            sl = slice(s_idx, s_idx + len(delta))
            corrupted[sl] = np.maximum(5000.0, orig_load[sl] + delta)
            label[sl] = 1
            episodes.append({"seed": seed, "year": year, "type": atype, "magnitude": mname,
                             "start_idx": s_idx, "end_idx": s_idx + len(delta) - 1,
                             "start_ts": sub.index[s_idx], "duration_h": len(delta)})
    lab = pd.Series(label, dtype=float)
    echo = lab.shift(ECHO_RANGE[0]).rolling(ECHO_RANGE[1] - ECHO_RANGE[0] + 1, min_periods=1).max().fillna(0) > 0
    for L in ECHO_EXTRA:
        echo |= lab.shift(L).fillna(0) > 0
    echo = echo.to_numpy() & (label == 0)
    return corrupted, label, echo, pd.DataFrame(episodes)


# %% ------------------------------------------------------------------
# 4. RUN DETECTORS ON CORRUPTED COPIES & SCORE OUT-OF-SAMPLE
# ---------------------------------------------------------------------
DETECTORS = [
    ("score_static_z", "Static Z"),
    ("score_rolling_z", "Rolling Z"),
    ("score_rolling_mad", "Rolling MAD"),
    ("score_ewma", "EWMA"),
    ("score_cusum", "CUSUM"),
    ("score_isoforest", "Isolation Forest"),
    ("score_topo_multivar", "Topology (Multivar Z)"),
    ("score_topo_land_l2", "Topology (Landscape L2)"),
    ("score_combined", "Combined (MAD + Topo)"),
]


def alert_runs(yp: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, f in enumerate(yp):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(yp) - 1))
    return runs


section("3. INJECT, DETECT AND SCORE (2-FOLD OUT-OF-SAMPLE, MULTI-SEED)")
run_rows, ep_rows = [], []
t0 = time.time()
first_run = None
for seed in range(N_SEEDS):
    corrupted, label, echo, ep_df = inject(seed)
    if first_run is None:
        first_run = (corrupted.copy(), label.copy(), ep_df.copy())
    corr_resid = corrupted - build_h24_predictions(corrupted)

    # recompute only the topology windows that contain an injected hour
    touched = np.zeros(N, dtype=bool)
    for _, ep in ep_df.iterrows():
        touched[int(ep.start_idx) : min(N, int(ep.end_idx) + W)] = True
    u_re = U_GRID[touched[U_GRID]]
    items = dict(items_clean)
    items.update(compute_topology_items(corrupted, u_re))
    gdf_c, l2d_c = topology_raw(items)

    for y_c, y_e in FOLDS:
        calib = CALIBS[y_c]
        sc = residual_scores(corr_resid, calib)
        sc.update(topology_scores(gdf_c, l2d_c, calib["ref_sd"]))
        sc["score_combined"] = combine(sc, calib)
        ev = YEAR_MASKS[y_e] & EVAL_OK & ~echo
        yt = label[ev]
        months = ev.sum() / (24.0 * 30.4375)
        eps = ep_df[ep_df["year"] == y_e]
        for col, name in DETECTORS:
            s = np.nan_to_num(sc[col][ev], nan=-np.inf)
            yp = (s >= calib["thr"][col]).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
            runs = alert_runs(yp)
            tp_runs = sum(1 for a, b in runs if yt[a : b + 1].any())
            full_alert = np.nan_to_num(sc[col], nan=-np.inf) >= calib["thr"][col]
            hits, delays = 0, []
            for _, ep in eps.iterrows():
                seg = full_alert[int(ep.start_idx) : int(ep.end_idx) + 1]
                det = bool(seg.any())
                hits += det
                if det:
                    delays.append(float(np.argmax(seg)))
                ep_rows.append({"seed": seed, "eval_year": y_e, "detector": name, "type": ep.type,
                                "magnitude": ep.magnitude, "detected": det})
            run_rows.append({
                "seed": seed, "eval_year": y_e, "detector": name,
                "precision": prec, "recall": rec, "f1": f1,
                "pr_auc": average_precision_score(yt, np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]))),
                "mcc": matthews_corrcoef(yt, yp) if len(np.unique(yp)) > 1 else 0.0,
                "false_alarms_per_month": float(((yp == 1) & (yt == 0)).sum()) / months,
                "event_recall": hits / max(len(eps), 1),
                "event_precision": tp_runs / len(runs) if runs else np.nan,
                "mean_delay_h": float(np.mean(delays)) if delays else np.nan,
                "echo_hours_excluded": int((YEAR_MASKS[y_e] & echo).sum()),
            })
    print(f"  seed {seed + 1:2d}/{N_SEEDS}: {len(ep_df)} episodes, {len(u_re):,} windows recomputed "
          f"({time.time() - t0:.0f}s elapsed)")

runs_df = pd.DataFrame(run_rows)
eps_all = pd.DataFrame(ep_rows)


# %% ------------------------------------------------------------------
# 5. AGGREGATE (MEAN ± SD OVER RUNS, POOLED EVENT RECALL WITH WILSON CI)
# ---------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


section("4. RESULTS")
metric_cols = ["precision", "recall", "f1", "pr_auc", "mcc", "false_alarms_per_month",
               "event_recall", "event_precision", "mean_delay_h"]
agg = runs_df.groupby("detector")[metric_cols].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg["n_runs"] = runs_df.groupby("detector").size()
agg = agg.reset_index()
agg.insert(0, "scope", "overall")
agg.insert(1, "subset", "all_anomalies")

grp_rows = []
for scope, key in [("by_type", "type"), ("by_magnitude", "magnitude")]:
    for (det, val), g in eps_all.groupby(["detector", key]):
        k, n = int(g["detected"].sum()), len(g)
        lo, hi = wilson(k, n)
        grp_rows.append({"scope": scope, "subset": val, "detector": det, "event_recall_mean": k / n,
                         "event_recall_ci_low": lo, "event_recall_ci_high": hi, "n_episodes": n})
grp = pd.DataFrame(grp_rows)
k_all = eps_all.groupby("detector")["detected"].agg(["sum", "count"])
agg["n_episodes"] = agg["detector"].map(k_all["count"])
agg["event_recall_ci_low"] = [wilson(int(k_all.loc[d, "sum"]), int(k_all.loc[d, "count"]))[0] for d in agg.detector]
agg["event_recall_ci_high"] = [wilson(int(k_all.loc[d, "sum"]), int(k_all.loc[d, "count"]))[1] for d in agg.detector]

eval_tbl = pd.concat([agg, grp], ignore_index=True)
savetable(eval_tbl.round(4), "topology_anomaly_results.csv")
savetable(runs_df.round(4), "topology_anomaly_results_per_run.csv")

ov = agg.sort_values("pr_auc_mean", ascending=False)
print(f"Overall ({N_SEEDS} seeds x 2 folds = {N_SEEDS * 2} runs; {int(k_all['count'].iloc[0])} episodes per detector):")
print(ov[["detector", "precision_mean", "recall_mean", "f1_mean", "pr_auc_mean", "pr_auc_std",
          "false_alarms_per_month_mean", "event_recall_mean", "event_recall_ci_low",
          "event_recall_ci_high", "mean_delay_h_mean"]].round(3).to_string(index=False))
piv_ev = grp[grp.scope == "by_type"].pivot(index="detector", columns="subset", values="event_recall_mean")
print("\nPooled event recall by anomaly type:")
print(piv_ev.round(3).to_string())

# Save one injected benchmark copy (seed 0; original files never overwritten)
corr0, lab0, ep0 = first_run
bench = pd.DataFrame({"period_start": PS.to_numpy(), "original_load": orig_load, "corrupted_load": corr0,
                      "anomaly_label": lab0, "eval_ok": EVAL_OK}, index=sub.index)
bench.loc[PS.to_numpy() >= VAL_START].reset_index().to_csv(SYNTH_OUT_PATH, index=False,
                                                          float_format="%.3f", compression="gzip")
print(f"  [saved data]   {SYNTH_OUT_PATH.relative_to(PROJECT_ROOT)} (seed 0)")


# %% ------------------------------------------------------------------
# 6. VISUALIZATION
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
ov_p = ov.sort_values("pr_auc_mean")
cols_bar = [ORANGE if "Topology" in d else (AQUA if "Combined" in d else BLUE) for d in ov_p["detector"]]
axes[0].barh(ov_p["detector"], ov_p["pr_auc_mean"], xerr=ov_p["pr_auc_std"], color=cols_bar,
             height=0.65, error_kw={"lw": 0.8})
axes[0].set_xlabel(f"PR-AUC, mean ± sd over {N_SEEDS * 2} out-of-sample runs")
axes[0].set_title("Overall PR-AUC across detectors")
axes[0].set_xlim(0, 1.05)

piv_plot = piv_ev.loc[ov["detector"], ANOMALY_TYPES]
im = axes[1].imshow(piv_plot.values, cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
axes[1].set_xticks(range(len(ANOMALY_TYPES)), ANOMALY_TYPES, rotation=25, ha="right")
axes[1].set_yticks(range(len(piv_plot.index)), piv_plot.index)
axes[1].grid(False)
for i in range(piv_plot.shape[0]):
    for j in range(piv_plot.shape[1]):
        v = piv_plot.values[i, j]
        axes[1].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if v > 0.55 else DARK)
axes[1].set_title("Pooled event recall by injected anomaly type")
fig.colorbar(im, ax=axes[1], shrink=0.8)
savefig(fig, "phase7_synthetic_anomaly_evaluation.png")

with open(EXP_DIR / "phase7_synthetic_anomaly.json", "w") as fh:
    json.dump({"experiment_id": "phase7_synthetic_anomaly_evaluation",
               "timestamp": pd.Timestamp.now().isoformat(),
               "design": "2-fold by year (calibrate on clean year A, evaluate corrupted year B)",
               "n_seeds": N_SEEDS, "episodes_per_run": 15,
               "echo_exclusion_hours": f"t+{ECHO_RANGE[0]}..t+{ECHO_RANGE[1]} and t+336",
               "landscape_grid": [LAND_START, LAND_STOP],
               "tda_stride_h": TDA_STRIDE, "random_seed": RANDOM_SEED}, fh, indent=2)
print("  [saved json]   results/experiments/phase7_synthetic_anomaly.json")
