# %% [markdown]
# # 11 — True Future Extreme-Event Early Warning (FINAL — RQ3 / H4)
#
# **Research Question RQ3 / H4:** Do causal topological features observed up to
# issue time $t$ provide useful predictive information beyond conventional load
# and calendar features for predicting a genuine FUTURE extreme-demand event
# $E_{t+h} = \mathbb{I}(y_{t+h} > Q_{0.99}^{\text{train}})$ at horizons
# $h \in \{1, 6, 12, 24\}$ hours?
#
# **Leakage controls:**
# - $Q_{0.99}^{\text{train}}$ is computed strictly from `train` (`2002–2014`).
# - At issue time $t$, features use ONLY load & topology with timestamps $\le t$
#   plus deterministic calendar attributes of target $t + h$.
# - Classifiers are fitted on `train`, thresholded on `val` (`2015–2016`), and
#   evaluated once on held-out `test` (`2017–2018`).
#
# **Revised 6 Dec 2026:**
# - Lead time is now measured to the episode ONSET: a warning that targets hour a+i of an
#   episode starting at a was issued at a+i-h, so lead = h - i (negative = issued after onset).
#   The old formula h + (b-a) - i measured to the episode END and inflated lead times.
# - `event_recall_timely` counts an episode only if a warning was issued at or before onset;
#   `event_recall_any` keeps the old, lenient definition (any warning inside the episode).
# - Naive baselines added (persistence y_t and same-hour-yesterday y_{t+h-24}) so PR-AUC can be
#   judged against "no model".
# - Day-block bootstrap 95 % CI for the test PR-AUC gain of Conv+TDA over Conv.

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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
TDA_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_topological_features.csv.gz"
TDA_CFG_PATH = PROJECT_ROOT / "data" / "processed" / "tda_config.json"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
EXP_DIR      = PROJECT_ROOT / "results" / "experiments"

TIME_COL     = "Datetime"
TARGET       = "PJME_MW"
RANDOM_SEED  = 42
FIG_DPI      = 300
VAL_START    = pd.Timestamp("2015-01-01")
TEST_START   = pd.Timestamp("2017-01-01")

HORIZONS     = [1, 6, 12, 24]
EXTREME_Q    = 0.99
N_BOOT       = 500
BOOT_BLOCK_H = 24 * 7       # one-week blocks keep within-week dependence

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


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def episode_metrics(y_true: np.ndarray, y_pred_bin: np.ndarray, horizon: int) -> tuple[float, float, float]:
    """Event recall (any / timely) over contiguous extreme episodes and mean lead to ONSET."""
    episodes = []
    in_ep = False
    s = 0
    for i, v in enumerate(y_true):
        if v == 1 and not in_ep:
            in_ep, s = True, i
        elif v == 0 and in_ep:
            episodes.append((s, i - 1))
            in_ep = False
    if in_ep:
        episodes.append((s, len(y_true) - 1))

    if not episodes:
        return np.nan, np.nan, np.nan
    hits, timely = 0, 0
    leads = []
    for a, b in episodes:
        seg = y_pred_bin[a : b + 1]
        if seg.any():
            hits += 1
            first_hit = int(np.argmax(seg))
            # Warning for target hour a+first_hit was issued at a+first_hit-h, so the lead
            # relative to the episode ONSET a is h - first_hit (negative = after onset).
            lead = float(horizon - first_hit)
            leads.append(lead)
            timely += lead >= 0
    return hits / len(episodes), timely / len(episodes), (float(np.mean(leads)) if leads else np.nan)


def block_bootstrap_pr_auc_diff(y_true, p_a, p_b, rng) -> tuple[float, float]:
    """95 % CI of PR-AUC(p_b) - PR-AUC(p_a) with moving one-week blocks."""
    n = len(y_true)
    starts = np.arange(0, n - BOOT_BLOCK_H)
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([np.arange(s0, s0 + BOOT_BLOCK_H)
                              for s0 in rng.choice(starts, size=int(np.ceil(n / BOOT_BLOCK_H)))])[:n]
        if y_true[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y_true[idx], p_b[idx]) - average_precision_score(y_true[idx], p_a[idx]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# %% ------------------------------------------------------------------
# 1. LOAD DATA & DEFINE TRAINING-ONLY EXTREME THRESHOLD
# ---------------------------------------------------------------------
section("1. LOAD DATA & COMPUTE TRAIN P99 THRESHOLD")
clean = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
conv = pd.read_csv(FEATURES_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda = pd.read_csv(TDA_PATH, parse_dates=[TIME_COL, "period_start"]).set_index(TIME_COL)
tda_cfg = json.load(open(TDA_CFG_PATH))

TDA_COLS = [c for c in tda_cfg["features"] if c != "tda_h0_count"]
CAL_TARGET_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
                   "is_weekend", "is_major_holiday", "is_bridge_day"]

y = clean[TARGET].astype(float)
ps = clean.index - pd.Timedelta(hours=1)
train_mask_raw = ps < VAL_START
Q99_TRAIN = float(y.loc[train_mask_raw].quantile(EXTREME_Q))
print(f"Extreme threshold Q0.99 (TRAIN ONLY 2002-2014): {Q99_TRAIN:,.1f} MW")

# Build issue-time t features (available strictly at time t)
base_t = pd.DataFrame(index=clean.index)
base_t["period_start"] = ps
base_t["eval_ok"] = ~(clean["is_imputed"].astype(bool) | clean["is_dup_averaged"].astype(bool))
base_t["y_t"] = y
base_t["y_t_m1"] = y.shift(1)
base_t["y_t_m6"] = y.shift(6)
base_t["y_t_m24"] = y.shift(24)
base_t["y_t_m48"] = y.shift(48)
base_t["y_t_m168"] = y.shift(168)
base_t["diff_1h"] = y - y.shift(1)
base_t["diff_24h"] = y - y.shift(24)
base_t["roll_mean_24"] = y.rolling(24, min_periods=24).mean()
base_t["roll_std_24"] = y.rolling(24, min_periods=24).std()
base_t["roll_max_24"] = y.rolling(24, min_periods=24).max()
base_t["roll_mean_168"] = y.rolling(168, min_periods=168).mean()

# Topology available at issue time t: tda_df had u <= row_time - 24h, so shift(-24) aligns u <= t!
tda_at_t = tda[TDA_COLS].shift(-24)
base_t = base_t.join(tda_at_t, how="left")


# %% ------------------------------------------------------------------
# 2. MULTI-HORIZON EARLY WARNING ABLATION (h in {1, 6, 12, 24})
# ---------------------------------------------------------------------
section("2. MULTI-HORIZON EARLY WARNING MODELS (CONV vs CONV + TDA)")
rows = []
boot_rows = []

for h in HORIZONS:
    # Target is y(t + h) > Q99_TRAIN; target calendar & target split belong to t + h
    df_h = base_t.copy()
    df_h["target_ts"] = clean.index.to_series().shift(-h)
    df_h["target_ps"] = conv["period_start"].shift(-h)
    df_h["target_eval_ok"] = base_t["eval_ok"].shift(-h)
    df_h["y_target"] = y.shift(-h)
    df_h["E_target"] = (df_h["y_target"] > Q99_TRAIN).astype(float)

    # Target-time deterministic calendar features + same-hour-previous-day load (known at t since t+h-24 <= t)
    for c in CAL_TARGET_COLS:
        df_h[f"tgt_{c}"] = conv[c].shift(-h)
    df_h["y_same_hour_prev_day"] = y.shift(h - 24)  # for h<=24, shift is <=0? Wait: shift(24-h)!
    # CAREFUL: y_target is y.shift(-h). Same hour 24h earlier is y(t + h - 24) = y.shift(-(h - 24)) = y.shift(24 - h)!
    df_h["y_same_hour_prev_day"] = y.shift(24 - h)
    # Assert shift >= 0 so strictly <= t!
    assert (24 - h) >= 0, "Leakage in y_same_hour_prev_day!"

    CONV_COLS = (
        ["y_t", "y_t_m1", "y_t_m6", "y_t_m24", "y_t_m48", "y_t_m168",
         "diff_1h", "diff_24h", "roll_mean_24", "roll_std_24", "roll_max_24",
         "roll_mean_168", "y_same_hour_prev_day"]
        + [f"tgt_{c}" for c in CAL_TARGET_COLS]
    )
    HYB_COLS = CONV_COLS + TDA_COLS

    df_h = df_h.dropna(subset=HYB_COLS + ["y_target", "target_ps"]).copy()
    df_h["split"] = np.where(df_h["target_ps"] < VAL_START, "train",
                             np.where(df_h["target_ps"] < TEST_START, "val", "test"))

    tr = df_h[df_h["split"] == "train"]
    va = df_h[(df_h["split"] == "val") & df_h["target_eval_ok"].astype(bool)]
    te = df_h[(df_h["split"] == "test") & df_h["target_eval_ok"].astype(bool)]

    ytr = tr["E_target"].to_numpy(dtype=int)
    yva = va["E_target"].to_numpy(dtype=int)
    yte = te["E_target"].to_numpy(dtype=int)

    def score_and_record(model_family, feat_label, p_va, p_te, fit_s, thr_grid):
        # Select optimal F1 threshold on VALIDATION ONLY
        best_thr, best_f1 = float(thr_grid[0]), -1.0
        for thr_c in thr_grid:
            _, _, f1_c, _ = precision_recall_fscore_support(
                yva, (p_va >= thr_c).astype(int), average="binary", zero_division=0
            )
            if f1_c > best_f1:
                best_f1, best_thr = f1_c, float(thr_c)
        is_prob = model_family != "naive"
        for split_name, yt_s, yp_s in [("val", yva, p_va), ("test", yte, p_te)]:
            yb = (yp_s >= best_thr).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(yt_s, yb, average="binary", zero_division=0)
            ev_any, ev_timely, mean_lead = episode_metrics(yt_s, yb, h)
            n_months = len(yt_s) / (24.0 * 30.4375)
            rows.append({
                "horizon_h": h, "model": model_family, "features": feat_label, "split": split_name,
                "n_events_hours": int(yt_s.sum()),
                "val_opt_thr": round(best_thr, 3),
                "pr_auc": round(float(average_precision_score(yt_s, yp_s)), 4),
                "roc_auc": round(float(roc_auc_score(yt_s, yp_s)), 4),
                "precision": round(float(prec), 4), "recall": round(float(rec), 4), "f1": round(float(f1), 4),
                "event_recall_any": round(float(ev_any), 4) if not np.isnan(ev_any) else np.nan,
                "event_recall_timely": round(float(ev_timely), 4) if not np.isnan(ev_timely) else np.nan,
                "false_warn_per_mo": round(float(((yb == 1) & (yt_s == 0)).sum()) / max(n_months, 1e-6), 2),
                "mean_lead_to_onset_h": round(float(mean_lead), 2) if not np.isnan(mean_lead) else np.nan,
                "brier": round(float(brier_score_loss(yt_s, yp_s)), 5) if is_prob else np.nan,
                "ece": round(expected_calibration_error(yt_s, yp_s), 5) if is_prob else np.nan,
                "fit_s": round(fit_s, 2),
            })

    # Naive baselines (no model): rank hours by a known load value
    for naive_label, ncol in [("persistence y_t", "y_t"), ("same hour yesterday", "y_same_hour_prev_day")]:
        p_va_n, p_te_n = va[ncol].to_numpy(float), te[ncol].to_numpy(float)
        score_and_record("naive", naive_label, p_va_n, p_te_n, 0.0,
                         np.quantile(p_va_n, np.linspace(0.90, 0.999, 100)))

    probs_test = {}
    for model_family in ["logreg", "gbm"]:
        for feat_label, fcols in [("Conventional", CONV_COLS), ("Conv + TDA", HYB_COLS)]:
            t0 = time.time()
            if model_family == "logreg":
                sc = StandardScaler().fit(tr[fcols])
                clf = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)
                clf.fit(sc.transform(tr[fcols]), ytr)
                p_va = clf.predict_proba(sc.transform(va[fcols]))[:, 1]
                p_te = clf.predict_proba(sc.transform(te[fcols]))[:, 1]
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=300, learning_rate=0.05, max_depth=4, early_stopping=False,
                    random_state=RANDOM_SEED
                )
                clf.fit(tr[fcols], ytr)
                p_va = clf.predict_proba(va[fcols])[:, 1]
                p_te = clf.predict_proba(te[fcols])[:, 1]
            fit_s = time.time() - t0

            probs_test[(model_family, feat_label)] = p_te
            score_and_record(model_family, feat_label, p_va, p_te, fit_s, np.linspace(0.05, 0.85, 81))

    rng_b = np.random.default_rng(RANDOM_SEED + h)
    for fam in ["logreg", "gbm"]:
        lo, hi = block_bootstrap_pr_auc_diff(yte, probs_test[(fam, "Conventional")],
                                             probs_test[(fam, "Conv + TDA")], rng_b)
        boot_rows.append({"horizon_h": h, "model": fam,
                          "test_pr_auc_conv": round(average_precision_score(yte, probs_test[(fam, "Conventional")]), 4),
                          "test_pr_auc_conv_tda": round(average_precision_score(yte, probs_test[(fam, "Conv + TDA")]), 4),
                          "diff_ci95_low": round(lo, 4), "diff_ci95_high": round(hi, 4),
                          "n_test_episodes": int(np.sum(np.diff(np.r_[0, yte]) == 1))})

res_tbl = pd.DataFrame(rows)
savetable(res_tbl, "phase11_early_warning_results.csv")
boot_tbl = pd.DataFrame(boot_rows)
savetable(boot_tbl, "phase11_tda_gain_bootstrap.csv")
print("\nTest PR-AUC gain of Conv+TDA over Conv (one-week block bootstrap, 95 % CI):")
print(boot_tbl.to_string(index=False))

print("\nHeld-out TEST (2017–2018) Early Warning Summary (GBM):")
sub_te = res_tbl[(res_tbl["split"] == "test") & (res_tbl["model"] == "gbm")]
print(sub_te[["horizon_h", "features", "n_events_hours", "pr_auc", "roc_auc",
              "precision", "recall", "f1", "event_recall_timely", "mean_lead_to_onset_h",
              "false_warn_per_mo", "brier", "ece"]].to_string(index=False))
print("\nNaive baselines on TEST:")
print(res_tbl[(res_tbl["split"] == "test") & (res_tbl["model"] == "naive")][
    ["horizon_h", "features", "pr_auc", "f1", "event_recall_timely", "mean_lead_to_onset_h"]].to_string(index=False))

print("\nValidation (2015–2016) Early Warning Summary (GBM):")
sub_va = res_tbl[(res_tbl["split"] == "val") & (res_tbl["model"] == "gbm")]
print(sub_va[["horizon_h", "features", "n_events_hours", "pr_auc", "roc_auc",
              "precision", "recall", "f1", "event_recall_timely", "false_warn_per_mo", "brier", "ece"]].to_string(index=False))


# %% ------------------------------------------------------------------
# 3. VISUALIZE PR-AUC & BRIER ACROSS HORIZONS
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, metric, title in [
    (axes[0], "pr_auc", "Future extreme-event PR-AUC (Test 2017–2018)"),
    (axes[1], "brier", "Probability calibration — Brier score (lower = better)"),
]:
    for feat_l, c, mk in [("Conventional", BLUE, "o"), ("Conv + TDA", ORANGE, "s")]:
        s = res_tbl[(res_tbl["split"] == "test") & (res_tbl["model"] == "gbm") & (res_tbl["features"] == feat_l)]
        ax.plot(s["horizon_h"], s[metric], color=c, marker=mk, lw=1.8, label=f"GBM {feat_l}")
    for feat_l, c, mk in [("Conventional", AQUA, "^"), ("Conv + TDA", GREY, "v")]:
        s = res_tbl[(res_tbl["split"] == "test") & (res_tbl["model"] == "logreg") & (res_tbl["features"] == feat_l)]
        ax.plot(s["horizon_h"], s[metric], color=c, marker=mk, lw=1.2, ls="--", label=f"LogReg {feat_l}")
    if metric == "pr_auc":
        s = res_tbl[(res_tbl["split"] == "test") & (res_tbl["model"] == "naive") & (res_tbl["features"] == "same hour yesterday")]
        ax.plot(s["horizon_h"], s[metric], color=DARK, marker="x", lw=1.0, ls=":", label="Naive: same hour yesterday")
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Forecast lead horizon h (hours)")
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.legend()

savefig(fig, "phase11_early_warning.png")

with open(EXP_DIR / "phase11_early_warning.json", "w") as fh:
    json.dump({
        "experiment_id": "phase11_topological_early_warning",
        "timestamp": pd.Timestamp.now().isoformat(),
        "q99_train_MW": Q99_TRAIN,
        "horizons": HORIZONS,
        "random_seed": RANDOM_SEED,
    }, fh, indent=2)
print("  [saved json]   results/experiments/phase11_early_warning.json")
