# %% [markdown]
# # 04c — TDA Exploration & Visual Validation (Phase 4C)

# **Goal:** Visually and quantitatively validate delay-coordinate embeddings,
# Vietoris–Rips persistent homology ($H_0, H_1$), persistence diagrams, and
# persistence landscapes across distinct electricity-demand regimes in
# train/validation (`period_start < 2017-01-01`).

# **Methodological rules:**
# - Test data (`period_start >= 2017-01-01`) is NEVER touched.
# - Every example window for target $t$ is strictly causal: $[y_{t-24-W+1}, \dots, y_{t-24}]$.
# - Compare Representation A (raw MW) vs Representation B (window-standardized z-score).
# - Compare AMI-selected $\tau = 14\text{ h}$ vs quarter-day $\tau = 6\text{ h}$ and $\tau = 24\text{ h}$.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import importlib.metadata as im
import json
import os
import sys
import time
from typing import cast

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import numpy as np
import pandas as pd
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from ripser import ripser
from persim.landscapes import PersLandscapeApprox

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
VALPRED_PATH = PROJECT_ROOT / "data" / "processed" / "val_predictions.csv.gz"
SPLITS_PATH  = PROJECT_ROOT / "data" / "processed" / "splits.json"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
EXP_DIR      = PROJECT_ROOT / "results" / "experiments"

TIME_COL         = "Datetime"
TARGET_COL       = "PJME_MW"
RANDOM_SEED      = 42
FIG_DPI          = 300
TEST_START       = pd.Timestamp("2017-01-01")
FORECAST_HORIZON = 24

# Parameters informed by Phase 4B
TAU_PRIMARY      = 14     # AMI first local minimum
TAU_QUARTER_DAY  = 6      # domain quarter-day candidate
EMBED_DIM        = 5      # FNN < 1% stabilization
WINDOW_HOURS     = 336    # 2 weeks (middle of {168, 336, 672})
LANDSCAPE_STEPS  = 500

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
# 1. LOAD DATA & CHECKS (NO TEST DATA TOUCHED)
# ---------------------------------------------------------------------
section("1. LOAD DATA & SELECT REGIMES (TRAIN + VAL ONLY)")
for p in (CLEAN_PATH, SPLITS_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Required file missing: {p}")

raw = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
raw["period_start"] = raw.index - pd.Timedelta(hours=1)
assert raw.index.is_monotonic_increasing and raw.index.is_unique
assert (np.diff(raw.index.values) == np.timedelta64(1, "h")).all()

dev = raw[raw["period_start"] < TEST_START].copy()
assert dev["period_start"].max() < TEST_START, "Test data must not be loaded in 04c!"
print(f"  [PASS] Loaded dev series (< {TEST_START.date()}): {len(dev):,} rows")

# Pick representative target timestamps t (whose causal window ends at t - 24h)
# 1) Normal winter (validation Jan 2016, non-holiday week)
t_winter = pd.Timestamp("2016-01-18 01:00:00")
# 2) Normal summer (validation Jul 2016, non-holiday week)
t_summer = pd.Timestamp("2016-07-18 01:00:00")
# 3) High-demand period (24h after validation peak hour, so peak is inside causal window)
val_sub = dev[dev["period_start"] >= pd.Timestamp("2015-01-01")]
val_peak_ts = val_sub[TARGET_COL].idxmax()
t_high = val_peak_ts + pd.Timedelta(hours=24)
# 4) Low-demand period (24h after validation minimum hour, inside spring mild trough)
val_low_ts = val_sub[TARGET_COL].idxmin()
t_low = val_low_ts + pd.Timedelta(hours=24)

# 5) High-residual validation period from frozen baseline gbm_h24_compact
if VALPRED_PATH.exists():
    vp = pd.read_csv(VALPRED_PATH, parse_dates=["Datetime"]).set_index("Datetime")
    vp = vp.join(dev[["is_imputed", "is_dup_averaged"]], how="inner")
    ok = ~(vp["is_imputed"].astype(bool) | vp["is_dup_averaged"].astype(bool))
    abs_err = (vp.loc[ok, "actual"] - vp.loc[ok, "gbm_h24_compact"]).abs()
    t_high_res = abs_err.idxmax()
    high_res_val = float(abs_err.loc[t_high_res])
else:
    t_high_res = pd.Timestamp("2016-12-26 18:00:00")
    high_res_val = np.nan

REGIMES = [
    ("winter", "Normal Winter (Jan 2016)", t_winter, BLUE),
    ("summer", "Normal Summer (Jul 2016)", t_summer, ORANGE),
    ("high_demand", f"High Demand (val peak {val_peak_ts:%Y-%m-%d})", t_high, "#c0392b"),
    ("low_demand", f"Low Demand (val trough {val_low_ts:%Y-%m-%d})", t_low, AQUA),
    ("high_residual", f"High Baseline Residual ({t_high_res:%Y-%m-%d})", t_high_res, YELLOW),
]

for key, label, t_target, _ in REGIMES:
    t_end = t_target - pd.Timedelta(hours=FORECAST_HORIZON)
    t_start = t_end - pd.Timedelta(hours=WINDOW_HOURS - 1)
    assert t_target < TEST_START, f"Target {t_target} enters test period"
    assert t_end <= t_target - pd.Timedelta(hours=24)
    w = dev.loc[t_start:t_end, TARGET_COL]
    assert len(w) == WINDOW_HOURS
    print(f"  {key:14s}: target={t_target} | window=[{t_start} .. {t_end}] "
          f"mean={w.mean():.0f} std={w.std():.0f} min={w.min():.0f} max={w.max():.0f}")


# %% ------------------------------------------------------------------
# 2. TDA HELPER FUNCTIONS
# ---------------------------------------------------------------------
def extract_causal_window(series: pd.Series, target_ts: pd.Timestamp, W: int,
                          horizon: int = 24) -> np.ndarray:
    end_ts = target_ts - pd.Timedelta(hours=horizon)
    start_ts = end_ts - pd.Timedelta(hours=W - 1)
    win = series.loc[start_ts:end_ts].to_numpy(dtype=float)
    assert len(win) == W, f"Expected {W} hours, got {len(win)}"
    return win


def takens_embedding(window: np.ndarray, m: int, tau: int, normalize: str = "zscore") -> np.ndarray:
    if normalize == "zscore":
        mu = float(np.mean(window))
        sd = float(np.std(window))
        w = (window - mu) / (sd if sd > 1e-8 else 1.0)
    elif normalize == "raw":
        w = window.astype(float)
    else:
        raise ValueError(f"Unknown normalize={normalize}")
    n_pts = len(w) - (m - 1) * tau
    assert n_pts > 10, f"Too few points ({n_pts}) for W={len(w)}, m={m}, tau={tau}"
    return np.column_stack([w[(m - 1 - j) * tau : (m - 1 - j) * tau + n_pts] for j in range(m)])


def summarize_diagram(dgm: np.ndarray, prefix: str) -> dict:
    """Summarize finite bars of a persistence diagram."""
    if len(dgm) == 0:
        finite = np.empty((0, 2), dtype=float)
    else:
        finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_mean_persistence": 0.0,
            f"{prefix}_std_persistence": 0.0,
            f"{prefix}_max_persistence": 0.0,
            f"{prefix}_total_persistence": 0.0,
            f"{prefix}_persistence_entropy": 0.0,
        }
    pers = np.maximum(finite[:, 1] - finite[:, 0], 0.0)
    tot = float(np.sum(pers))
    if tot > 0.0:
        p = pers / tot
        nz = p > 0.0
        ent = float(-np.sum(p[nz] * np.log(p[nz])))
    else:
        ent = 0.0
    return {
        f"{prefix}_count": int(len(pers)),
        f"{prefix}_mean_persistence": float(np.mean(pers)),
        f"{prefix}_std_persistence": float(np.std(pers)),
        f"{prefix}_max_persistence": float(np.max(pers)),
        f"{prefix}_total_persistence": tot,
        f"{prefix}_persistence_entropy": ent,
    }


def compute_h1_landscape_norms(dgms: list, num_steps: int = LANDSCAPE_STEPS):
    dgm1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
    finite1 = dgm1[np.isfinite(dgm1[:, 1])] if len(dgm1) else np.empty((0, 2))
    if len(finite1) == 0:
        return None, {"tda_h1_landscape_l1": 0.0, "tda_h1_landscape_l2": 0.0, "tda_h1_landscape_linf": 0.0}
    pl = PersLandscapeApprox(dgms=[dgms[0], finite1], hom_deg=1, num_steps=num_steps)
    norms = {
        "tda_h1_landscape_l1": float(pl.p_norm(p=1)),
        "tda_h1_landscape_l2": float(pl.p_norm(p=2)),
        "tda_h1_landscape_linf": float(pl.sup_norm()),
    }
    return pl, norms


# %% ------------------------------------------------------------------
# 3. EMBEDDING PLOTS (2D & 3D) + DELAY COMPARISON
# ---------------------------------------------------------------------
section("2. VISUALIZE TIME-DELAY EMBEDDINGS")


def plot_regime_embedding(win: np.ndarray, title: str, fname: str, tau: int, color: str) -> None:
    cloud_z = takens_embedding(win, m=3, tau=tau, normalize="zscore")
    fig = plt.figure(figsize=(12.5, 3.8))
    ax1 = fig.add_subplot(1, 3, 1)
    hrs = np.arange(len(win))
    ax1.plot(hrs, win / 1000.0, color=color, lw=1.1)
    ax1.set_title("Causal 2-week load window")
    ax1.set_xlabel("Hours in window (oldest -> t-24h)")
    ax1.set_ylabel("Load (GW)")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(cloud_z[:, 0], cloud_z[:, 1], color=color, lw=0.7, alpha=0.65)
    sc = ax2.scatter(cloud_z[:, 0], cloud_z[:, 1], c=np.arange(len(cloud_z)),
                     cmap="viridis", s=10, zorder=3)
    ax2.set_title(f"2D embedding (tau={tau}h, z-scored)")
    ax2.set_xlabel("z(t)")
    ax2.set_ylabel(f"z(t - {tau}h)")
    ax2.set_aspect("equal", adjustable="datalim")

    ax3 = cast(Axes3D, fig.add_subplot(1, 3, 3, projection="3d"))
    ax3.plot(cloud_z[:, 0], cloud_z[:, 1], cloud_z[:, 2], color=color, lw=0.6, alpha=0.6)
    ax3.scatter(cloud_z[:, 0], cloud_z[:, 1], cloud_z[:, 2], c=np.arange(len(cloud_z)),
                cmap="viridis", s=7)
    ax3.set_title(f"3D embedding (tau={tau}h, m=3)")
    ax3.set_xlabel("z(t)", fontsize=7)
    ax3.set_ylabel(f"z(t-{tau})", fontsize=7)
    ax3.set_zlabel(f"z(t-{2*tau})", fontsize=7)
    fig.suptitle(title, fontsize=11, y=1.02)
    savefig(fig, fname)


for key in ("winter", "summer", "high_demand"):
    _, label, t_target, col = [r for r in REGIMES if r[0] == key][0]
    w = extract_causal_window(dev[TARGET_COL], t_target, WINDOW_HOURS, FORECAST_HORIZON)
    plot_regime_embedding(w, f"{label} — Delay Embedding (tau={TAU_PRIMARY}h)",
                          f"tda_embedding_{key}.png", tau=TAU_PRIMARY, color=col)

# Compare tau = 6h vs 14h vs 24h on the Summer window (visualizing loop unfolding)
w_sum = extract_causal_window(dev[TARGET_COL], t_summer, WINDOW_HOURS, FORECAST_HORIZON)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, tau_c, col in zip(axes, [6, 14, 24], [AQUA, ORANGE, GREY]):
    cz = takens_embedding(w_sum, m=2, tau=tau_c, normalize="zscore")
    ax.plot(cz[:, 0], cz[:, 1], color=col, lw=0.7, alpha=0.65)
    ax.scatter(cz[:, 0], cz[:, 1], c=np.arange(len(cz)), cmap="viridis", s=10, zorder=3)
    ax.set_title(f"Summer 2D embedding (tau={tau_c}h)")
    ax.set_xlabel("z(t)")
    ax.set_ylabel(f"z(t - {tau_c}h)")
    ax.set_aspect("equal", adjustable="datalim")
savefig(fig, "tda_embedding_tau_comparison.png")


# %% ------------------------------------------------------------------
# 4. PERSISTENT HOMOLOGY, DIAGRAMS & LANDSCAPES (RAW vs Z-SCORED)
# ---------------------------------------------------------------------
section("3. VIETORIS-RIPS PERSISTENT HOMOLOGY (H0 & H1)")

records = []
landscapes_z = {}

for key, label, t_target, col in REGIMES:
    w = extract_causal_window(dev[TARGET_COL], t_target, WINDOW_HOURS, FORECAST_HORIZON)
    for norm in ("zscore", "raw"):
        for tau_c in (TAU_PRIMARY, TAU_QUARTER_DAY):
            cloud = takens_embedding(w, m=EMBED_DIM, tau=tau_c, normalize=norm)
            t0 = time.time()
            res = ripser(cloud, maxdim=1)
            dt = time.time() - t0
            dgms = res["dgms"]
            h0_sum = summarize_diagram(dgms[0], "tda_h0")
            h1_sum = summarize_diagram(dgms[1], "tda_h1")
            pl, l_norms = compute_h1_landscape_norms(dgms, num_steps=LANDSCAPE_STEPS)

            row = {
                "regime": key,
                "label": label,
                "target_ts": str(t_target),
                "normalize": norm,
                "tau": tau_c,
                "m": EMBED_DIM,
                "W": WINDOW_HOURS,
                "n_points": len(cloud),
                "ph_time_ms": round(dt * 1000, 2),
                **h0_sum,
                **h1_sum,
                **l_norms,
            }
            records.append(row)

            # Save persistence diagrams for z-scored primary tau on winter/summer/high_demand
            if norm == "zscore" and tau_c == TAU_PRIMARY:
                landscapes_z[key] = (label, col, pl, dgms)
                if key in ("winter", "summer", "high_demand"):
                    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
                    # Left: Persistence Diagram
                    d0 = dgms[0][np.isfinite(dgms[0][:, 1])]
                    d1 = dgms[1][np.isfinite(dgms[1][:, 1])]
                    max_v = max(
                        float(d0.max()) if len(d0) else 1.0,
                        float(d1.max()) if len(d1) else 1.0,
                    ) * 1.08
                    axes[0].plot([0, max_v], [0, max_v], color=GREY, ls="--", lw=1)
                    if len(d0):
                        axes[0].scatter(d0[:, 0], d0[:, 1], color=BLUE, s=22, alpha=0.75, label=f"H0 (n={len(d0)})")
                    if len(d1):
                        axes[0].scatter(d1[:, 0], d1[:, 1], color=ORANGE, marker="^", s=34, alpha=0.9, label=f"H1 (n={len(d1)})")
                    axes[0].set_xlim(-0.05 * max_v, max_v)
                    axes[0].set_ylim(-0.05 * max_v, max_v)
                    axes[0].set_xlabel("Birth radius")
                    axes[0].set_ylabel("Death radius")
                    axes[0].set_title(f"Persistence Diagram — {label}\n(z-scored, m={EMBED_DIM}, tau={tau_c}h)")
                    axes[0].legend(loc="lower right")

                    # Right: H1 Barcode (top 15 longest bars)
                    if len(d1):
                        pers1 = d1[:, 1] - d1[:, 0]
                        ord_idx = np.argsort(pers1)[-15:]
                        for k_idx, b_i in enumerate(ord_idx):
                            axes[1].plot([d1[b_i, 0], d1[b_i, 1]], [k_idx, k_idx], color=ORANGE, lw=2.2)
                        axes[1].set_yticks(range(len(ord_idx)))
                        axes[1].set_yticklabels([f"{pers1[b_i]:.2f}" for b_i in ord_idx], fontsize=7)
                    axes[1].set_xlabel("Filtration radius")
                    axes[1].set_ylabel("H1 bar persistence")
                    axes[1].set_title(f"Top H1 Persistence Bars (max={h1_sum['tda_h1_max_persistence']:.3f})")
                    savefig(fig, f"persistence_diagram_{key}.png")

exp_tbl = pd.DataFrame(records)
savetable(exp_tbl, "tda_exploration_examples.csv")

print("\nZ-scored examples summary (tau=14h, m=5, W=336h):")
sub_z = exp_tbl[(exp_tbl["normalize"] == "zscore") & (exp_tbl["tau"] == TAU_PRIMARY)]
cols_show = ["regime", "tda_h0_count", "tda_h0_max_persistence", "tda_h1_count",
             "tda_h1_max_persistence", "tda_h1_total_persistence",
             "tda_h1_persistence_entropy", "tda_h1_landscape_l1", "tda_h1_landscape_linf", "ph_time_ms"]
print(sub_z[cols_show].round(3).to_string(index=False))

print("\nRaw MW vs Z-scored comparison (tau=14h, m=5, W=336h):")
sub_cmp = exp_tbl[exp_tbl["tau"] == TAU_PRIMARY][
    ["regime", "normalize", "tda_h1_count", "tda_h1_max_persistence",
     "tda_h1_total_persistence", "tda_h1_persistence_entropy", "tda_h1_landscape_l1"]
]
print(sub_cmp.round(3).to_string(index=False))

# Plot Persistence Landscapes across all 5 regimes
fig, axes = plt.subplots(1, len(REGIMES), figsize=(15, 3.3), sharey=True)
for ax, (key, label, _, col) in zip(axes, REGIMES):
    _, _, pl, _ = landscapes_z[key]
    if pl is not None and len(pl.values) > 0 and pl.start is not None and pl.stop is not None:
        grid = np.linspace(float(pl.start), float(pl.stop), int(pl.num_steps))
        for depth_i in range(min(3, pl.values.shape[0])):
            ax.plot(grid, pl.values[depth_i], lw=1.6 if depth_i == 0 else 1.0,
                    alpha=1.0 - 0.25 * depth_i, color=col if depth_i == 0 else GREY,
                    label=f"L{depth_i + 1}" if depth_i < 2 else None)
    ax.set_title(key.replace("_", " ").title(), fontsize=9.5)
    ax.set_xlabel("Midpoint radius")
    if key == "winter":
        ax.set_ylabel("Landscape height")
        ax.legend(loc="upper right")
fig.suptitle(f"H1 Persistence Landscapes across regimes (z-scored, W={WINDOW_HOURS}h, tau={TAU_PRIMARY}h, m={EMBED_DIM})",
             fontsize=11, y=1.03)
savefig(fig, "persistence_landscape_examples.png")

# %% ------------------------------------------------------------------
# 5. RECORD ENVIRONMENT & EXPERIMENT METADATA
# ---------------------------------------------------------------------
section("4. PHASE 4C SUMMARY & VERSIONS")
versions = {
    "ripser": im.version("ripser"),
    "persim": im.version("persim"),
    "numpy": im.version("numpy"),
    "pandas": im.version("pandas"),
    "scipy": im.version("scipy"),
    "scikit-learn": im.version("scikit-learn"),
}
exp_meta = {
    "experiment_id": "phase4c_tda_exploration",
    "timestamp": pd.Timestamp.now().isoformat(),
    "packages": versions,
    "tau_primary": TAU_PRIMARY,
    "tau_quarter_day": TAU_QUARTER_DAY,
    "embedding_dim": EMBED_DIM,
    "window_hours": WINDOW_HOURS,
    "landscape_steps": LANDSCAPE_STEPS,
    "regimes_evaluated": [r[0] for r in REGIMES],
    "random_seed": RANDOM_SEED,
}
with open(EXP_DIR / "phase4c_tda_exploration.json", "w") as fh:
    json.dump(exp_meta, fh, indent=2)
print("  Versions:", versions)
print("  [saved json]   results/experiments/phase4c_tda_exploration.json")
