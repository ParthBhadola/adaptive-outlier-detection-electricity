# %% [markdown]
# # 04b — TDA Parameter Selection (Phase 4B)
#
# **Goal:** Select and justify time-delay embedding parameters (`tau`, `m`),
# sliding-window length candidates (`W`), and normalization strategy (`raw` vs
# `window-standardized`) using ONLY the training period (`period_start < 2015-01-01`).
#
# **Strict leakage rules:**
# - Validation (`2015–2016`) and Test (`2017–2018`) targets are NEVER inspected here.
# - Delay `tau` is investigated using:
#     (A) Autocorrelation Function (ACF: 1/e crossing, zero crossing, first minimum)
#     (B) Average Mutual Information (AMI, Fraser & Swinney 1986: first local minimum)
#     (C) Domain-informed candidates (e.g., quarter-day 6h, half-day 12h, 24h, 168h)
# - Embedding dimension `m` is investigated using:
#     (A) False Nearest Neighbours (FNN, Kennel et al. 1992) with a Theiler window
#     (B) Cao's E1(m) and E2(m) statistics (Cao 1997)
# - Window length candidates `W in {168, 336, 672}` hours and normalization
#   (raw MW vs window z-score) are diagnosed for point-cloud sample size and scale.
#   Final `W` and normalization choice will be validated in Phase 4E on validation data.

# %% ------------------------------------------------------------------
# CONFIGURATION — every tunable constant lives here
# ---------------------------------------------------------------------
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
try:
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
SPLITS_PATH  = PROJECT_ROOT / "data" / "processed" / "splits.json"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
EXP_DIR      = PROJECT_ROOT / "results" / "experiments"

TIME_COL     = "Datetime"
TARGET_COL   = "PJME_MW"
RANDOM_SEED  = 42
FIG_DPI      = 300

# Chronological boundary (must match Phase 3 splits.json)
VAL_START    = pd.Timestamp("2015-01-01")
FORECAST_HORIZON = 24

# Delay selection parameters
ACF_MAX_LAG        = 168            # 1 week in hours
AMI_MAX_LAG        = 72             # 3 days in hours
AMI_N_BINS         = 64             # histogram bins for AMI (sensitivity checked at 32)
AMI_SENS_BINS      = 32
DOMAIN_TAU_LIST    = [6, 12, 24, 168]

# Embedding dimension selection parameters (m = 2..6 tested, plus m=1 context)
EMBED_M_CANDIDATES = [1, 2, 3, 4, 5, 6]
FNN_RTOL           = 15.0           # Kennel et al. (1992) relative distance threshold
FNN_ATOL           = 2.0            # Kennel et al. (1992) attractor-size threshold
THEILER_WINDOW     = 24             # exclude temporal neighbours |i - j| <= 24 h
# Subsample stride=1 contiguous tail of train for fast exact KDTree FNN (last 4 train years)
FNN_TRAIN_YEARS    = 4              # 2011-01-01 .. 2014-12-31 (~35,064 hours)

# Window & normalization candidates
WINDOW_CANDIDATES  = [168, 336, 672]  # 1 week, 2 weeks, 4 weeks
NORM_SAMPLE_STRIDE = 24             # sample daily windows in train for scale diagnostics

BLUE, ORANGE, AQUA, YELLOW, GREY, DARK = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85", "#222222"
)

for d in (FIG_DIR, TABLE_DIR, EXP_DIR):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": .6,
    "axes.edgecolor": "#9a9a95", "axes.titlesize": 11, "axes.labelsize": 9,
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
# 1. LOAD CLEANED DATA & ENFORCE TRAIN-ONLY BOUNDARY
# ---------------------------------------------------------------------
section("1. LOAD CLEANED DATA & VALIDATE SPLIT HYGIENE")
if not CLEAN_PATH.exists():
    raise FileNotFoundError(f"Cleaned file not found: {CLEAN_PATH}")
if not SPLITS_PATH.exists():
    raise FileNotFoundError(f"Splits file not found: {SPLITS_PATH}")

splits_cfg = json.load(open(SPLITS_PATH))
assert pd.Timestamp(splits_cfg["train_end_exclusive"]) == VAL_START, (
    f"splits.json train_end_exclusive={splits_cfg['train_end_exclusive']} != {VAL_START}"
)

raw = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
raw["period_start"] = raw.index - pd.Timedelta(hours=1)

checks = {
    "index is sorted": raw.index.is_monotonic_increasing,
    "index is unique": raw.index.is_unique,
    "strict 1-hour spacing": bool((np.diff(raw.index.values) == np.timedelta64(1, "h")).all()),
    "no NaN load": bool(raw[TARGET_COL].notna().all()),
}

train_df = raw[raw["period_start"] < VAL_START].copy()
checks["train strictly before VAL_START (2015-01-01)"] = bool(
    train_df["period_start"].max() < VAL_START
)
checks["no validation or test rows used"] = bool(len(train_df) < len(raw))

for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
if not all(checks.values()):
    raise RuntimeError("Data integrity / split check FAILED — stopping.")

y_train = train_df[TARGET_COL].to_numpy(dtype=float)
print(f"\nTrain rows       : {len(train_df):,}  "
      f"({train_df['period_start'].min()} -> {train_df['period_start'].max()})")
print(f"Train load stats : mean={y_train.mean():.1f} MW, std={y_train.std():.1f} MW, "
      f"min={y_train.min():.0f} MW, max={y_train.max():.0f} MW")


# %% ------------------------------------------------------------------
# 2. DELAY SELECTION (ACF + AMI + DOMAIN CANDIDATES)
# ---------------------------------------------------------------------
section("2. DELAY TAU SELECTION (TRAIN ONLY)")


def compute_ami(series: np.ndarray, max_lag: int, n_bins: int = 64) -> np.ndarray:
    """Average Mutual Information I(y_t; y_{t-tau}) in nats via 2D histogram."""
    # Quantile-clipped or uniform edges on train range
    lo, hi = float(np.min(series)), float(np.max(series))
    edges = np.linspace(lo, hi, n_bins + 1)
    # Digitize into 0 .. n_bins-1
    idx = np.clip(np.digitize(series, edges[1:-1], right=False), 0, n_bins - 1)

    ami = np.zeros(max_lag + 1, dtype=float)
    for lag in range(max_lag + 1):
        if lag == 0:
            x = idx
            y = idx
        else:
            x = idx[lag:]
            y = idx[:-lag]
        joint = np.bincount(x * n_bins + y, minlength=n_bins * n_bins).reshape(n_bins, n_bins)
        pxy = joint / joint.sum()
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        nz = pxy > 0
        expected = px * py
        ami[lag] = float(np.sum(pxy[nz] * np.log(pxy[nz] / expected[nz])))
    return ami


def first_local_min(vals: np.ndarray, start_lag: int = 1) -> int | None:
    for k in range(max(1, start_lag), len(vals) - 1):
        if vals[k] < vals[k - 1] and vals[k] <= vals[k + 1]:
            return int(k)
    return None


t0 = time.time()
acf_vals = acf(y_train, nlags=ACF_MAX_LAG, fft=True)
ami_64 = compute_ami(y_train, AMI_MAX_LAG, n_bins=AMI_N_BINS)
ami_32 = compute_ami(y_train, AMI_MAX_LAG, n_bins=AMI_SENS_BINS)
print(f"Computed ACF (0..{ACF_MAX_LAG}h) and AMI (0..{AMI_MAX_LAG}h) in {time.time() - t0:.2f}s")

# Diagnostic landmarks
acf_1e_idx = int(np.argmax(acf_vals < (1.0 / np.e))) if np.any(acf_vals < (1.0 / np.e)) else None
acf_zero_idx = int(np.argmax(acf_vals < 0.0)) if np.any(acf_vals < 0.0) else None
acf_min_idx = first_local_min(acf_vals, start_lag=1)
ami64_min_idx = first_local_min(ami_64, start_lag=1)
ami32_min_idx = first_local_min(ami_32, start_lag=1)

print(f"  ACF 1/e (~0.368) first crossing : lag = {acf_1e_idx} h (ACF = {acf_vals[acf_1e_idx]:.4f})")
print(f"  ACF <= 0 first crossing         : lag = {acf_zero_idx} h" if acf_zero_idx else "  ACF <= 0 first crossing         : none in 0..168 h")
print(f"  ACF first local minimum         : lag = {acf_min_idx} h (ACF = {acf_vals[acf_min_idx]:.4f})")
print(f"  AMI (64 bins) first local min   : lag = {ami64_min_idx} h (AMI = {ami_64[ami64_min_idx]:.4f} nats)")
print(f"  AMI (32 bins) first local min   : lag = {ami32_min_idx} h (AMI = {ami_32[ami32_min_idx]:.4f} nats)")

# Seasonal sub-period check (Winter DJF vs Summer JJA in train) for robustness
train_df["month"] = train_df["period_start"].dt.month
win_mask = train_df["month"].isin([12, 1, 2]).to_numpy()
sum_mask = train_df["month"].isin([6, 7, 8]).to_numpy()
print(f"  Train seasonal coverage: DJF={win_mask.sum():,}h, JJA={sum_mask.sum():,}h")

# Build unified delay candidate table
cand_lags = sorted(set(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 18, 24, 48, 72, 168]
    + [x for x in (acf_1e_idx, acf_min_idx, ami64_min_idx, ami32_min_idx) if x is not None]
))

delay_rows = []
for lag in cand_lags:
    tags = []
    if lag == acf_1e_idx:
        tags.append("ACF_1_over_e")
    if lag == acf_min_idx:
        tags.append("ACF_first_local_min")
    if lag == ami64_min_idx:
        tags.append("AMI64_first_local_min")
    if lag == ami32_min_idx:
        tags.append("AMI32_first_local_min")
    if lag in DOMAIN_TAU_LIST:
        tags.append("domain_candidate")
    note = {
        6: "Quarter-day (24h/4): unfolds 24h cycle orthogonally in phase space",
        12: "Half-day (24h/2): anti-phase peak/trough; can fold daily loop",
        24: "Full daily cycle: aligns same-hour across days (collapses intra-day loop)",
        168: "Full weekly cycle: aligns same weekday+hour (too large for short windows)",
    }.get(lag, "")
    delay_rows.append({
        "tau_hours": lag,
        "acf": round(float(acf_vals[lag]), 4),
        "ami_64bins_nats": round(float(ami_64[lag]), 4) if lag <= AMI_MAX_LAG else np.nan,
        "ami_32bins_nats": round(float(ami_32[lag]), 4) if lag <= AMI_MAX_LAG else np.nan,
        "criterion_tags": ";".join(tags) if tags else "reference",
        "interpretation": note,
    })

delay_tbl = pd.DataFrame(delay_rows)
print("\nDelay candidate table:\n", delay_tbl.to_string(index=False))
savetable(delay_tbl, "tda_delay_candidates.csv")

# Primary data-driven tau (AMI64 first local minimum, or ACF 1/e if AMI min absent)
TAU_DATA_DRIVEN = ami64_min_idx if ami64_min_idx is not None else acf_1e_idx
TAU_CANDIDATES_FOR_FNN = sorted(set([x for x in [acf_1e_idx, TAU_DATA_DRIVEN, 6, 12, 24] if x is not None]))

# Plot 1: ACF delay selection
fig, ax = plt.subplots(figsize=(10, 3.8))
lags_acf = np.arange(len(acf_vals))
ax.plot(lags_acf, acf_vals, color=BLUE, lw=1.5, label="Hourly ACF (train 2002–2014)")
ax.axhline(1.0 / np.e, color=ORANGE, ls="--", lw=1.1, label=f"1/e threshold ({1/np.e:.3f})")
ax.axhline(0.0, color=GREY, lw=0.8)
if acf_1e_idx is not None:
    ax.scatter([acf_1e_idx], [acf_vals[acf_1e_idx]], color=ORANGE, s=55, zorder=4)
    ax.annotate(f"1/e crossing: {acf_1e_idx}h", xy=(acf_1e_idx, acf_vals[acf_1e_idx]),
                xytext=(acf_1e_idx + 5, acf_vals[acf_1e_idx] + 0.08),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9), fontsize=8, color=ORANGE)
if acf_min_idx is not None:
    ax.scatter([acf_min_idx], [acf_vals[acf_min_idx]], color=AQUA, s=55, zorder=4)
    ax.annotate(f"1st local min: {acf_min_idx}h", xy=(acf_min_idx, acf_vals[acf_min_idx]),
                xytext=(acf_min_idx + 6, acf_vals[acf_min_idx] - 0.12),
                arrowprops=dict(arrowstyle="->", color=AQUA, lw=0.9), fontsize=8, color=AQUA)
for d_lag in (24, 168):
    ax.axvline(d_lag, color=GREY, ls=":", lw=0.9)
    ax.text(d_lag, 0.96, f" {d_lag}h", fontsize=7.5, color=DARK, va="top")
ax.set_xlabel("Delay tau (hours)")
ax.set_ylabel("Autocorrelation")
ax.set_title("TDA delay selection: Autocorrelation Function (PJME train, 2002–2014)")
ax.set_xlim(0, ACF_MAX_LAG)
ax.set_ylim(-0.05, 1.05)
ax.legend(loc="upper right")
savefig(fig, "tda_acf_delay_selection.png")

# Plot 2: AMI delay selection
fig, ax = plt.subplots(figsize=(10, 3.8))
lags_ami = np.arange(1, AMI_MAX_LAG + 1)
ax.plot(lags_ami, ami_64[1:], color=BLUE, lw=1.6, label=f"AMI ({AMI_N_BINS} bins)")
ax.plot(lags_ami, ami_32[1:], color=AQUA, lw=1.1, ls="--", label=f"AMI ({AMI_SENS_BINS} bins, sensitivity)")
if ami64_min_idx is not None:
    ax.scatter([ami64_min_idx], [ami_64[ami64_min_idx]], color=ORANGE, s=60, zorder=4)
    ax.annotate(f"1st local min: tau={ami64_min_idx}h\n({ami_64[ami64_min_idx]:.3f} nats)",
                xy=(ami64_min_idx, ami_64[ami64_min_idx]),
                xytext=(ami64_min_idx - 1.5, ami_64[ami64_min_idx] + 0.38),
                ha="center",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9), fontsize=8, color=ORANGE)
for d_lag in (6, 12, 24, 48):
    ax.axvline(d_lag, color=GREY, ls=":", lw=0.9)
    ax.text(d_lag + 0.5, ax.get_ylim()[1] * 0.95 if d_lag != 6 else 1.4, f"{d_lag}h",
            fontsize=7.5, color=DARK, va="top")
ax.set_xlabel("Delay tau (hours)")
ax.set_ylabel("Average Mutual Information (nats)")
ax.set_title("TDA delay selection: Average Mutual Information (PJME train, 2002–2014)")
ax.set_xlim(1, AMI_MAX_LAG)
ax.legend(loc="upper right")
savefig(fig, "tda_ami_delay_selection.png")


# %% ------------------------------------------------------------------
# 3. EMBEDDING DIMENSION SELECTION (FNN + CAO'S METHOD, TRAIN ONLY)
# ---------------------------------------------------------------------
section("3. EMBEDDING DIMENSION SELECTION (FNN & CAO, TRAIN ONLY)")


def build_delay_matrix(series: np.ndarray, m: int, tau: int) -> np.ndarray:
    """Delay embedding matrix X_t = [y_t, y_{t-tau}, ..., y_{t-(m-1)*tau}]."""
    n_pts = len(series) - (m - 1) * tau
    if n_pts <= 0:
        raise ValueError(f"Series length {len(series)} too short for m={m}, tau={tau}")
    cols = [series[(m - 1 - j) * tau : (m - 1 - j) * tau + n_pts] for j in range(m)]
    return np.column_stack(cols)


def fnn_and_cao(
    series: np.ndarray,
    tau: int,
    m_values: list[int],
    rtol: float = 15.0,
    atol: float = 2.0,
    theiler: int = 24,
) -> pd.DataFrame:
    """
    Compute Kennel et al. (1992) False Nearest Neighbours % and Cao (1997) E1, E2
    for dimensions m in m_values using cKDTree with Theiler temporal exclusion.
    """
    ra = float(np.std(series))
    max_m = max(m_values)
    # Align all m up to max_m+1 to the same common future target tail so N is identical
    n_common = len(series) - max_m * tau
    assert n_common > 1000, "Insufficient points for FNN/Cao"

    # Build full (max_m + 1) embedding once; slice first m columns for dimension m
    offset_start = max_m * tau
    X_full = np.column_stack([series[offset_start - j * tau : offset_start - j * tau + n_common]
                              for j in range(max_m + 1)])

    rows = []
    E_vals = {}
    Estar_vals = {}

    k_query = min(2 * theiler + 5, n_common - 1)

    for m in range(1, max_m + 2):
        Xm = X_full[:, :m]
        tree = cKDTree(Xm)
        dists, idxs = tree.query(Xm, k=k_query, workers=-1)

        # Pick nearest neighbour outside Theiler window |i - j| > theiler
        row_idx = np.arange(n_common)[:, None]
        valid = np.abs(idxs - row_idx) > theiler
        # First True column per row
        first_valid_col = np.argmax(valid, axis=1)
        has_valid = valid[np.arange(n_common), first_valid_col]
        nn_idx = idxs[np.arange(n_common), first_valid_col]
        rm = dists[np.arange(n_common), first_valid_col]

        # Avoid division by zero for identical vectors
        nz = has_valid & (rm > 1e-12)

        if m <= max_m:
            # Next coordinate y_{t - m*tau} -> column m of X_full
            next_coord_diff = np.abs(X_full[:, m] - X_full[nn_idx, m])
            rm_next = np.sqrt(rm ** 2 + next_coord_diff ** 2)

            # Kennel et al. criteria
            crit1 = (next_coord_diff[nz] / rm[nz]) > rtol
            crit2 = (rm_next[nz] / ra) > atol
            fnn_pct = 100.0 * float(np.mean(crit1 | crit2))

            # Cao (1997) Chebyshev / L-inf distance ratio a(i, m)
            linf_m = np.max(np.abs(Xm[nz] - Xm[nn_idx[nz]]), axis=1)
            Xm1 = X_full[:, :m + 1]
            linf_m1 = np.max(np.abs(Xm1[nz] - Xm1[nn_idx[nz]]), axis=1)
            nz_linf = linf_m > 1e-12
            E_vals[m] = float(np.mean(linf_m1[nz_linf] / linf_m[nz_linf]))
            Estar_vals[m] = float(np.mean(next_coord_diff[nz]))

            if m in m_values:
                rows.append({
                    "tau": tau,
                    "m": m,
                    "fnn_pct": round(fnn_pct, 3),
                    "fnn_crit1_pct": round(100.0 * float(np.mean(crit1)), 3),
                    "fnn_crit2_pct": round(100.0 * float(np.mean(crit2)), 3),
                    "n_eval_points": int(nz.sum()),
                    "E_m": round(E_vals[m], 4),
                    "Estar_m": round(Estar_vals[m], 2),
                })

    df_out = pd.DataFrame(rows)
    df_out["cao_E1"] = [round(E_vals[m + 1] / E_vals[m], 4) if (m + 1) in E_vals else np.nan
                        for m in df_out["m"]]
    df_out["cao_E2"] = [round(Estar_vals[m + 1] / Estar_vals[m], 4) if (m + 1) in Estar_vals else np.nan
                        for m in df_out["m"]]
    return df_out


# Use recent 4 years of train (2011–2014) for fast, high-resolution FNN + Cao
fnn_start = VAL_START - pd.DateOffset(years=FNN_TRAIN_YEARS)
y_fnn = train_df.loc[train_df["period_start"] >= fnn_start, TARGET_COL].to_numpy(dtype=float)
print(f"FNN/Cao subset: {fnn_start.date()} -> {train_df['period_start'].max().date()} "
      f"({len(y_fnn):,} hours, Theiler={THEILER_WINDOW}h)")

t0 = time.time()
fnn_tables = []
for tau_cand in TAU_CANDIDATES_FOR_FNN:
    res_tau = fnn_and_cao(
        y_fnn, tau=tau_cand, m_values=EMBED_M_CANDIDATES,
        rtol=FNN_RTOL, atol=FNN_ATOL, theiler=THEILER_WINDOW
    )
    fnn_tables.append(res_tau)
    print(f"  tau={tau_cand:2d}h done  | FNN%: " +
          "  ".join(f"m={int(r.m)}:{r.fnn_pct:.2f}%" for _, r in res_tau.iterrows()))

fnn_all = pd.concat(fnn_tables, ignore_index=True)
print(f"FNN + Cao completed in {time.time() - t0:.2f}s")
savetable(fnn_all, "tda_embedding_dimension_candidates.csv")

# Plot 3: FNN & Cao dimension diagnostic
fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
palette_tau = [BLUE, ORANGE, AQUA, YELLOW, DARK]
for idx_t, tau_cand in enumerate(TAU_CANDIDATES_FOR_FNN):
    sub = fnn_all[fnn_all["tau"] == tau_cand]
    c = palette_tau[idx_t % len(palette_tau)]
    lw = 2.0 if tau_cand == TAU_DATA_DRIVEN else 1.3
    ls = "-" if tau_cand == TAU_DATA_DRIVEN else "--"
    lbl = f"tau = {tau_cand}h" + (" (AMI min)" if tau_cand == TAU_DATA_DRIVEN else "")
    axes[0].plot(sub["m"], sub["fnn_pct"], marker="o", ms=4, color=c, lw=lw, ls=ls, label=lbl)

axes[0].axhline(1.0, color=GREY, ls=":", lw=0.9, label="1% FNN reference")
axes[0].set_xticks(EMBED_M_CANDIDATES)
axes[0].set_xlabel("Embedding dimension m")
axes[0].set_ylabel("False Nearest Neighbours (%)")
axes[0].set_title(f"FNN vs embedding dimension (Rtol={FNN_RTOL}, Theiler={THEILER_WINDOW}h)")
axes[0].legend(loc="upper right")

sub_cao = fnn_all[fnn_all["tau"] == TAU_DATA_DRIVEN].dropna(subset=["cao_E1"])
axes[1].plot(sub_cao["m"], sub_cao["cao_E1"], marker="o", ms=4, color=BLUE, lw=1.8, label="Cao E1(m)")
axes[1].plot(sub_cao["m"], sub_cao["cao_E2"], marker="s", ms=4, color=ORANGE, lw=1.5, ls="--", label="Cao E2(m)")
axes[1].axhline(1.0, color=GREY, ls=":", lw=0.9)
axes[1].set_xticks(sub_cao["m"].astype(int))
axes[1].set_xlabel("Embedding dimension m")
axes[1].set_ylabel("Cao statistic")
axes[1].set_title(f"Cao E1(m) & E2(m) for tau = {TAU_DATA_DRIVEN}h")
axes[1].set_ylim(0.0, 1.12)
axes[1].legend(loc="lower right")
savefig(fig, "tda_fnn_dimension.png")


# %% ------------------------------------------------------------------
# 4. WINDOW LENGTH & NORMALIZATION DIAGNOSTICS (TRAIN ONLY)
# ---------------------------------------------------------------------
section("4. WINDOW LENGTH & NORMALIZATION DIAGNOSTICS (TRAIN ONLY)")

# Determine compact m where FNN stabilizes (< 1% or elbow) for primary tau
sub_primary = fnn_all[(fnn_all["tau"] == TAU_DATA_DRIVEN) & (fnn_all["m"] >= 2)]
below_1pct = sub_primary[sub_primary["fnn_pct"] < 1.0]
M_RECOMMENDED = int(below_1pct["m"].iloc[0]) if len(below_1pct) else 4
if M_RECOMMENDED < 3:
    M_RECOMMENDED = 3  # >=3 needed to embed 2D/3D loops cleanly without self-intersection

print(f"Data-driven heuristic summary (train only):")
print(f"  Primary tau (AMI first local min) : {TAU_DATA_DRIVEN} h")
print(f"  Recommended compact m             : {M_RECOMMENDED} (from FNN stabilization)")

# Evaluate point-cloud sizes and window-scale variability across W in {168, 336, 672}
diag_rows = []
for W in WINDOW_CANDIDATES:
    # Sliding windows strictly inside train
    win_view = np.lib.stride_tricks.sliding_window_view(y_train, W)[::NORM_SAMPLE_STRIDE]
    win_means = win_view.mean(axis=1)
    win_stds = win_view.std(axis=1)
    for tau_c in sorted(set([TAU_DATA_DRIVEN, 6, 24])):
        for m_c in [3, 4]:
            n_pts = W - (m_c - 1) * tau_c
            diag_rows.append({
                "W_hours": W,
                "W_days": W // 24,
                "tau": tau_c,
                "m": m_c,
                "embedding_span_hours": (m_c - 1) * tau_c,
                "point_cloud_size_N": n_pts,
                "adequate_cloud_ge_100": n_pts >= 100,
                "train_win_mean_min_MW": round(float(win_means.min()), 1),
                "train_win_mean_max_MW": round(float(win_means.max()), 1),
                "train_win_std_min_MW": round(float(win_stds.min()), 1),
                "train_win_std_max_MW": round(float(win_stds.max()), 1),
                "std_ratio_max_over_min": round(float(win_stds.max() / max(win_stds.min(), 1e-6)), 2),
            })

diag_tbl = pd.DataFrame(diag_rows)
print("\nWindow size & scale variability across training windows:\n",
      diag_tbl[diag_tbl["tau"].isin([TAU_DATA_DRIVEN, 24])].to_string(index=False))
savetable(diag_tbl, "tda_window_normalization_diagnostics.csv")


# %% ------------------------------------------------------------------
# 5. SUMMARY & EXPERIMENT LOG
# ---------------------------------------------------------------------
section("5. PHASE 4B SUMMARY")
exp_record = {
    "experiment_id": "phase4b_tda_parameter_selection",
    "timestamp": pd.Timestamp.now().isoformat(),
    "data_period_used": f"{train_df['period_start'].min()} -> {train_df['period_start'].max()} (train only)",
    "forecast_horizon": FORECAST_HORIZON,
    "acf_1_over_e_tau": acf_1e_idx,
    "acf_first_local_min_tau": acf_min_idx,
    "ami_64bins_first_local_min_tau": ami64_min_idx,
    "ami_32bins_first_local_min_tau": ami32_min_idx,
    "domain_tau_candidates": DOMAIN_TAU_LIST,
    "recommended_tau_data_driven": TAU_DATA_DRIVEN,
    "recommended_m": M_RECOMMENDED,
    "window_candidates": WINDOW_CANDIDATES,
    "theiler_window": THEILER_WINDOW,
    "random_seed": RANDOM_SEED,
}
with open(EXP_DIR / "phase4b_parameter_selection.json", "w") as fh:
    json.dump(exp_record, fh, indent=2)
print("  [saved json]   results/experiments/phase4b_parameter_selection.json")
print("\nDone. Review the tables and figures before proceeding to 04c_tda_exploration.py.")
