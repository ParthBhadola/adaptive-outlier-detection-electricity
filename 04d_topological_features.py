# %% [markdown]
# # 04d — Causal Topological Feature Generation (Phase 4D)
#
# **Goal:** Benchmark Vietoris–Rips persistent homology runtime, execute an automated
# H24 causal leakage audit, generate causal topological features across the PJME
# timeline, inspect feature distributions (train+val only), and save the processed
# topological feature table + JSON config.
#
# **Causality guarantee:**
# For target $y_t$ issued at $t - 24\text{ h}$, the latest computed window ending at
# $u$ satisfies $u \le t - 24$. No load observation after $t - 24$ ever enters any
# topological feature for row $t$.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import importlib.metadata as im
import json
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import numpy as np
import pandas as pd
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from joblib import Parallel, delayed
from ripser import ripser
from persim.landscapes import PersLandscapeApprox

PROJECT_ROOT   = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
SPLITS_PATH    = PROJECT_ROOT / "data" / "processed" / "splits.json"
TDA_FEAT_PATH  = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
TDA_CFG_PATH   = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
FIG_DIR        = PROJECT_ROOT / "results" / "figures"
TABLE_DIR      = PROJECT_ROOT / "results" / "tables"
EXP_DIR        = PROJECT_ROOT / "results" / "experiments"

TIME_COL         = "Datetime"
TARGET_COL       = "PJME_MW"
RANDOM_SEED      = 42
FIG_DPI          = 300
TEST_START       = pd.Timestamp("2017-01-01")
FORECAST_HORIZON = 24

# Primary TDA configuration (justified in 04b & 04c)
WINDOW_HOURS     = 336       # 2 weeks (280 points per cloud at m=5, tau=14)
TAU_HOURS        = 14        # AMI first local minimum
EMBED_DIM        = 5         # FNN < 1% stabilization
NORMALIZE_MODE   = "zscore"  # window standardization isolates shape from rolling_std
HOMOLOGY_DIMS    = [0, 1]
LANDSCAPE_STEPS  = 250       # compact grid for fast, exact landscape norm integration
STRIDE_HOURS     = 6         # compute every 6h; causal forward-map to u <= t - 24
N_JOBS           = -1
BENCHMARK_N      = 200
N_LEAKAGE_CUTS   = 5

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
)

for d in (FIG_DIR, TABLE_DIR, EXP_DIR):
    d.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)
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
# 1. CORE TOPOLOGY COMPUTATION FUNCTIONS
# ---------------------------------------------------------------------
TDA_FEATURE_COLS = [
    "tda_h0_count",
    "tda_h0_mean_persistence",
    "tda_h0_max_persistence",
    "tda_h0_total_persistence",
    "tda_h0_persistence_entropy",
    "tda_h1_count",
    "tda_h1_mean_persistence",
    "tda_h1_std_persistence",
    "tda_h1_max_persistence",
    "tda_h1_total_persistence",
    "tda_h1_persistence_entropy",
    "tda_h1_landscape_l1",
    "tda_h1_landscape_l2",
    "tda_h1_landscape_linf",
]


def _diagram_stats(dgm: np.ndarray, prefix: str, include_std: bool = False) -> dict:
    finite = dgm[np.isfinite(dgm[:, 1])] if len(dgm) else np.empty((0, 2), dtype=float)
    if len(finite) == 0:
        out = {
            f"{prefix}_count": 0.0,
            f"{prefix}_mean_persistence": 0.0,
            f"{prefix}_max_persistence": 0.0,
            f"{prefix}_total_persistence": 0.0,
            f"{prefix}_persistence_entropy": 0.0,
        }
        if include_std:
            out[f"{prefix}_std_persistence"] = 0.0
        return out
    pers = np.maximum(finite[:, 1] - finite[:, 0], 0.0)
    tot = float(np.sum(pers))
    if tot > 0.0:
        p = pers / tot
        nz = p > 0.0
        ent = float(-np.sum(p[nz] * np.log(p[nz])))
    else:
        ent = 0.0
    out = {
        f"{prefix}_count": float(len(pers)),
        f"{prefix}_mean_persistence": float(np.mean(pers)),
        f"{prefix}_max_persistence": float(np.max(pers)),
        f"{prefix}_total_persistence": tot,
        f"{prefix}_persistence_entropy": ent,
    }
    if include_std:
        out[f"{prefix}_std_persistence"] = float(np.std(pers))
    return out


def compute_window_tda(window: np.ndarray, m: int, tau: int, normalize: str,
                       landscape_steps: int) -> dict:
    """Compute H0/H1 persistence summaries + H1 landscape norms for one window."""
    if normalize == "zscore":
        mu = float(np.mean(window))
        sd = float(np.std(window))
        w = (window - mu) / (sd if sd > 1e-8 else 1.0)
    elif normalize == "raw":
        w = window
    else:
        raise ValueError(f"Unsupported normalize={normalize}")

    n_pts = len(w) - (m - 1) * tau
    cloud = np.column_stack([w[(m - 1 - j) * tau : (m - 1 - j) * tau + n_pts] for j in range(m)])
    dgms = ripser(cloud, maxdim=1)["dgms"]

    feats = {}
    feats.update(_diagram_stats(dgms[0], "tda_h0", include_std=False))
    feats.update(_diagram_stats(dgms[1], "tda_h1", include_std=True))

    dgm1 = dgms[1]
    finite1 = dgm1[np.isfinite(dgm1[:, 1])] if len(dgm1) else np.empty((0, 2), dtype=float)
    if len(finite1) == 0:
        feats["tda_h1_landscape_l1"] = 0.0
        feats["tda_h1_landscape_l2"] = 0.0
        feats["tda_h1_landscape_linf"] = 0.0
    else:
        pl = PersLandscapeApprox(dgms=[dgms[0], finite1], hom_deg=1, num_steps=landscape_steps)
        feats["tda_h1_landscape_l1"] = float(pl.p_norm(p=1))
        feats["tda_h1_landscape_l2"] = float(pl.p_norm(p=2))
        feats["tda_h1_landscape_linf"] = float(pl.sup_norm())
    return feats


def _compute_batch(y_arr: np.ndarray, u_indices: np.ndarray, W: int, m: int, tau: int,
                   normalize: str, landscape_steps: int) -> list[dict]:
    out = []
    for u in u_indices:
        win = y_arr[u - W + 1 : u + 1]
        out.append(compute_window_tda(win, m=m, tau=tau, normalize=normalize,
                                      landscape_steps=landscape_steps))
    return out


def compute_causal_tda_series(
    y: pd.Series,
    W: int = WINDOW_HOURS,
    tau: int = TAU_HOURS,
    m: int = EMBED_DIM,
    normalize: str = NORMALIZE_MODE,
    stride: int = STRIDE_HOURS,
    horizon: int = FORECAST_HORIZON,
    landscape_steps: int = LANDSCAPE_STEPS,
    n_jobs: int = N_JOBS,
    u_subset: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Build causal topology features aligned to target index `y.index`.
    Windows end at grid indices u in {W-1, W-1+stride, ...}.
    Target row t maps to the latest grid index u <= t - horizon.
    """
    y_arr = y.to_numpy(dtype=float)
    n = len(y_arr)
    ts_arr = y.index.to_numpy()

    if u_subset is None:
        u_grid = np.arange(W - 1, n, stride, dtype=int)
    else:
        u_grid = np.asarray(u_subset, dtype=int)

    # Parallel batch execution
    eff_jobs = os.cpu_count() if n_jobs == -1 else max(1, n_jobs)
    if eff_jobs > 1 and len(u_grid) >= 200:
        batches = np.array_split(u_grid, min(eff_jobs * 2, len(u_grid)))
        res_batches = Parallel(n_jobs=n_jobs)(
            delayed(_compute_batch)(y_arr, b, W, m, tau, normalize, landscape_steps)
            for b in batches if len(b) > 0
        )
        grid_records = [item for sub in res_batches for item in sub]
    else:
        grid_records = _compute_batch(y_arr, u_grid, W, m, tau, normalize, landscape_steps)

    grid_df = pd.DataFrame(grid_records, index=u_grid)

    # Map each target row t -> latest u <= t - horizon
    t_idx = np.arange(n)
    u_max = t_idx - horizon
    valid_target = u_max >= u_grid[0]

    out = pd.DataFrame(index=y.index)
    out["period_start"] = y.index - pd.Timedelta(hours=1)
    out["tda_source_window_end"] = pd.NaT
    out["tda_lag_hours"] = np.nan
    for col in TDA_FEATURE_COLS:
        out[col] = np.nan

    # Searchsorted gives insertion point; -1 gives largest u_grid <= u_max
    pos = np.searchsorted(u_grid, u_max[valid_target], side="right") - 1
    mapped_u = u_grid[pos]
    valid_rows = np.where(valid_target)[0]
    valid_idx = out.index[valid_rows]

    out.loc[valid_idx, "tda_source_window_end"] = ts_arr[mapped_u]
    out.loc[valid_idx, "tda_lag_hours"] = (t_idx[valid_rows] - mapped_u).astype(float)
    out.loc[valid_idx, TDA_FEATURE_COLS] = grid_df.loc[mapped_u, TDA_FEATURE_COLS].to_numpy(dtype=float)
    return out


# %% ------------------------------------------------------------------
# 2. LOAD DATA & BENCHMARK RUNTIME
# ---------------------------------------------------------------------
section("1. LOAD DATA & RUNTIME BENCHMARK")
for p in (CLEAN_PATH, FEATURES_PATH, SPLITS_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Required file missing: {p}")

clean = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
conv = pd.read_csv(FEATURES_PATH, usecols=[TIME_COL, "period_start"],
                   parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
assert clean.index.is_monotonic_increasing and clean.index.is_unique
assert clean.index.equals(conv.index), "Clean and conventional feature indices do not match"
y = clean[TARGET_COL].astype(float)
print(f"Loaded {len(y):,} hourly rows ({y.index.min()} -> {y.index.max()})")

# Single-window & batch benchmark on first 200 valid windows
u_bench = np.arange(WINDOW_HOURS - 1, WINDOW_HOURS - 1 + BENCHMARK_N * STRIDE_HOURS, STRIDE_HOURS)
t0 = time.time()
_ = _compute_batch(y.to_numpy(dtype=float), u_bench, WINDOW_HOURS, EMBED_DIM,
                   TAU_HOURS, NORMALIZE_MODE, LANDSCAPE_STEPS)
bench_s = time.time() - t0
avg_ms = 1000.0 * bench_s / BENCHMARK_N
n_total_windows = len(np.arange(WINDOW_HOURS - 1, len(y), STRIDE_HOURS))
print(f"Benchmark ({BENCHMARK_N} windows, single-core): {bench_s:.2f}s "
      f"(avg {avg_ms:.2f} ms/window)")
print(f"Total windows at stride={STRIDE_HOURS}h: {n_total_windows:,} "
      f"(estimated parallel time ~{n_total_windows * avg_ms / 1000.0 / max(1, (os.cpu_count() or 4) * 0.7):.1f}s)")


# %% ------------------------------------------------------------------
# 3. AUTOMATED H24 CAUSAL LEAKAGE AUDIT (BEFORE FULL GENERATION)
# ---------------------------------------------------------------------
section("2. TOPOLOGY CAUSAL LEAKAGE AUDIT")
audit_rows = []

# Test on local windows around 5 random cutoffs c in train/val (no test needed)
n_dev = int((clean.index - pd.Timedelta(hours=1) < TEST_START).sum())
cutoffs = np.sort(rng.integers(WINDOW_HOURS + 100, n_dev - 200, N_LEAKAGE_CUTS))
unchanged_ok = True
sensitive_ok = True

for c in cutoffs:
    # Slice only a local neighborhood around c so perturbation test runs in <2s
    lo = max(0, c - WINDOW_HOURS - 60)
    hi = min(len(y), c + FORECAST_HORIZON + 120)
    y_sub = y.iloc[lo:hi].copy()
    c_rel = c - lo

    base_sub = compute_causal_tda_series(
        y_sub, W=WINDOW_HOURS, tau=TAU_HOURS, m=EMBED_DIM,
        normalize=NORMALIZE_MODE, stride=STRIDE_HOURS, horizon=FORECAST_HORIZON,
        landscape_steps=LANDSCAPE_STEPS, n_jobs=1
    )

    y_pert = y_sub.copy()
    y_pert.iloc[c_rel + 1 :] = rng.normal(y.iloc[:c].mean(), y.iloc[:c].std(), len(y_sub) - c_rel - 1)
    pert_sub = compute_causal_tda_series(
        y_pert, W=WINDOW_HOURS, tau=TAU_HOURS, m=EMBED_DIM,
        normalize=NORMALIZE_MODE, stride=STRIDE_HOURS, horizon=FORECAST_HORIZON,
        landscape_steps=LANDSCAPE_STEPS, n_jobs=1
    )

    # All targets t <= c_rel + 24 must have identical topology features
    safe_end = c_rel + FORECAST_HORIZON + 1
    a = base_sub.iloc[:safe_end][TDA_FEATURE_COLS]
    b = pert_sub.iloc[:safe_end][TDA_FEATURE_COLS]
    unchanged_ok &= bool(((a == b) | (a.isna() & b.isna())).all().all())

    # Targets well after c_rel + 24 + STRIDE must differ (proves sensitivity)
    # Note: tda_h0_count == N_pts - 1 (= 279) for any cloud of distinct points, so check
    # all 13 non-trivial topological features.
    sens_cols = [col for col in TDA_FEATURE_COLS if col != "tda_h0_count"]
    after_start = c_rel + FORECAST_HORIZON + STRIDE_HOURS + 1
    a_aft = base_sub.iloc[after_start:][sens_cols]
    b_aft = pert_sub.iloc[after_start:][sens_cols]
    sensitive_ok &= bool((a_aft != b_aft).any().all())

audit_rows.append((
    "H24 perturbation: target t <= c+24 unaffected by future load (>c)",
    unchanged_ok,
    f"{N_LEAKAGE_CUTS} random cut-offs",
))
audit_rows.append((
    "H24 perturbation sensitivity: target t > c+24+stride changes",
    sensitive_ok,
    "13 non-constant TDA features (tda_h0_count = N_pts - 1 = 279)",
))
for chk, ok_flag, det in audit_rows:
    print(f"  [{'PASS' if ok_flag else 'FAIL'}] {chk}  ({det})")
if not (unchanged_ok and sensitive_ok):
    raise RuntimeError("PERTURBATION LEAKAGE AUDIT FAILED — STOP BEFORE GENERATION.")


# %% ------------------------------------------------------------------
# 4. GENERATE FULL CAUSAL TOPOLOGICAL FEATURE TABLE
# ---------------------------------------------------------------------
section("3. GENERATE CAUSAL TOPOLOGICAL FEATURES")
t_gen0 = time.time()
tda_df = compute_causal_tda_series(
    y, W=WINDOW_HOURS, tau=TAU_HOURS, m=EMBED_DIM, normalize=NORMALIZE_MODE,
    stride=STRIDE_HOURS, horizon=FORECAST_HORIZON, landscape_steps=LANDSCAPE_STEPS,
    n_jobs=N_JOBS,
)
gen_time_s = time.time() - t_gen0
print(f"Generated {len(tda_df):,} aligned rows ({n_total_windows:,} PH windows) in {gen_time_s:.2f}s "
      f"({1000.0 * gen_time_s / n_total_windows:.2f} ms effective/window)")

# Complete structural & boundary checks on full table
non_na = tda_df.dropna(subset=TDA_FEATURE_COLS)
lag_hours = (
    pd.Series(non_na.index, index=non_na.index) - pd.to_datetime(non_na["tda_source_window_end"])
).dt.total_seconds() / 3600.0
max_src_le_t24 = bool((lag_hours >= FORECAST_HORIZON).all())
expected_warmup = WINDOW_HOURS - 1 + FORECAST_HORIZON  # 359 leading warm-up rows
actual_warmup = int(tda_df[TDA_FEATURE_COLS].isna().any(axis=1).sum())
val_test_mask = tda_df["period_start"] >= pd.Timestamp("2015-01-01")
no_nan_val_test = bool(tda_df.loc[val_test_mask, TDA_FEATURE_COLS].notna().all().all())
all_finite = bool(np.isfinite(non_na[TDA_FEATURE_COLS].to_numpy()).all())
aligned_conv = bool(tda_df.index.equals(conv.index) and tda_df["period_start"].equals(conv["period_start"]))

audit_rows.extend([
    ("Max topology load timestamp <= target - 24h on every row", max_src_le_t24,
     f"min lag = {lag_hours.min():.1f}h, max lag = {lag_hours.max():.1f}h"),
    ("Aligned Datetime & period_start with pjme_features.csv.gz", aligned_conv,
     f"rows = {len(tda_df):,}"),
    ("All non-warmup TDA features finite", all_finite,
     f"valid rows = {len(non_na):,}, warm-up NaNs = {actual_warmup} (expected {expected_warmup})"),
    ("Zero NaNs in validation and test splits", no_nan_val_test,
     f"val+test rows = {int(val_test_mask.sum()):,}"),
])

audit_df = pd.DataFrame(audit_rows, columns=["check", "passed", "detail"])
print("\nTopology Leakage & Integrity Audit:")
for _, r in audit_df.iterrows():
    print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.check}  ({r.detail})")
savetable(audit_df, "tda_leakage_audit.csv")

if not audit_df["passed"].all():
    raise RuntimeError("TOPOLOGY LEAKAGE AUDIT FAILED — STOP EXECUTION.")

# Add config identifier columns and save
tda_df["tda_W"] = WINDOW_HOURS
tda_df["tda_tau"] = TAU_HOURS
tda_df["tda_m"] = EMBED_DIM
tda_df["tda_norm"] = NORMALIZE_MODE
tda_df["tda_stride"] = STRIDE_HOURS

tda_df.reset_index().to_csv(TDA_FEAT_PATH, index=False, float_format="%.6f", compression="gzip")
print(f"  [saved data]   {TDA_FEAT_PATH.relative_to(PROJECT_ROOT)}  {tda_df.shape}")

tda_cfg = {
    "window_size": WINDOW_HOURS,
    "delay_tau": TAU_HOURS,
    "embedding_dimension": EMBED_DIM,
    "normalization": NORMALIZE_MODE,
    "homology_dimensions": HOMOLOGY_DIMS,
    "landscape_steps": LANDSCAPE_STEPS,
    "library": "ripser+persim",
    "library_versions": {
        "ripser": im.version("ripser"),
        "persim": im.version("persim"),
    },
    "stride_hours": STRIDE_HOURS,
    "forecast_horizon": FORECAST_HORIZON,
    "n_windows_computed": int(n_total_windows),
    "avg_single_core_ms": round(avg_ms, 2),
    "total_runtime_s": round(gen_time_s, 2),
    "warmup_rows": actual_warmup,
    "features": TDA_FEATURE_COLS,
    "random_seed": RANDOM_SEED,
}
with open(TDA_CFG_PATH, "w") as fh:
    json.dump(tda_cfg, fh, indent=2)
print(f"  [saved json]   {TDA_CFG_PATH.relative_to(PROJECT_ROOT)}")


# %% ------------------------------------------------------------------
# 5. INSPECT TOPOLOGY FEATURE DISTRIBUTIONS & TEMPORAL BEHAVIOR (NO TEST!)
# ---------------------------------------------------------------------
section("4. INSPECT TOPOLOGY TIME SERIES (TRAIN + VAL ONLY)")
dev_mask = (tda_df["period_start"] < TEST_START) & tda_df[TDA_FEATURE_COLS].notna().all(axis=1)
dev_tda = tda_df.loc[dev_mask, TDA_FEATURE_COLS].copy()
dev_tda["PJME_MW"] = y.loc[dev_tda.index]
dev_tda["period_start"] = tda_df.loc[dev_tda.index, "period_start"]
dev_tda["season"] = dev_tda["period_start"].dt.month.map({
    12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
    3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
    6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)",
    9: "Autumn (SON)", 10: "Autumn (SON)", 11: "Autumn (SON)",
})

summary_stats = dev_tda[TDA_FEATURE_COLS].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
summary_stats = summary_stats[["count", "mean", "std", "min", "5%", "50%", "95%", "max"]].round(4)
print("\nTopological feature summary (train + val, 2002–2016):")
print(summary_stats.to_string())
savetable(summary_stats.reset_index(names="feature"), "tda_feature_summary.csv")

seas_means = dev_tda.groupby("season")[
    ["tda_h1_max_persistence", "tda_h1_total_persistence", "tda_h1_persistence_entropy",
     "tda_h1_landscape_l1", "tda_h1_landscape_linf", "tda_h0_max_persistence"]
].mean().loc[["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"]].round(4)
print("\nMean topological features by season (train + val):")
print(seas_means.to_string())

# Daily means for clean multi-year plots (train + val only, 2002–2016)
daily = dev_tda.set_index("period_start").resample("D").mean(numeric_only=True)

fig, axes = plt.subplots(4, 1, figsize=(13, 9.0), sharex=True)
axes[0].plot(daily.index, daily["PJME_MW"] / 1000.0, color=DARK, lw=0.7)
axes[0].set_ylabel("Load (GW)")
axes[0].set_title("PJME daily mean load vs causal H1 topological summaries (2002–2016, train + val)")

axes[1].plot(daily.index, daily["tda_h1_max_persistence"], color=ORANGE, lw=0.7)
axes[1].set_ylabel("H1 max pers.")

axes[2].plot(daily.index, daily["tda_h1_total_persistence"], color=BLUE, lw=0.7)
axes[2].set_ylabel("H1 total pers.")

axes[3].plot(daily.index, daily["tda_h1_persistence_entropy"], color=AQUA, lw=0.7)
axes[3].set_ylabel("H1 entropy")
axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for ax in axes:
    ax.axvline(pd.Timestamp("2015-01-01"), color=GREY, ls="--", lw=0.9)
savefig(fig, "tda_h1_over_time.png")

fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True)
axes[0].plot(daily.index, daily["PJME_MW"] / 1000.0, color=DARK, lw=0.7)
axes[0].set_ylabel("Load (GW)")
axes[0].set_title("PJME daily mean load vs H1 persistence landscape norms (2002–2016, train + val)")

axes[1].plot(daily.index, daily["tda_h1_landscape_l1"], color=BLUE, lw=0.7)
axes[1].set_ylabel("Landscape L1")

axes[2].plot(daily.index, daily["tda_h1_landscape_linf"], color=ORANGE, lw=0.7)
axes[2].set_ylabel("Landscape L-inf")
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for ax in axes:
    ax.axvline(pd.Timestamp("2015-01-01"), color=GREY, ls="--", lw=0.9)
savefig(fig, "tda_landscape_norm_over_time.png")

exp_rec = {
    "experiment_id": "phase4d_topological_features",
    "timestamp": pd.Timestamp.now().isoformat(),
    "config": tda_cfg,
    "audit_passed": bool(audit_df["passed"].all()),
}
with open(EXP_DIR / "phase4d_topological_features.json", "w") as fh:
    json.dump(exp_rec, fh, indent=2)
print("  [saved json]   results/experiments/phase4d_topological_features.json")
