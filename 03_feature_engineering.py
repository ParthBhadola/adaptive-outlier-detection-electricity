# %% [markdown]
# # 03 — Feature Engineering (Phase 2)
#
# **Goal:** build forecasting features that use ONLY information available when the forecast is made,
# prove that with an automated leakage test, and check redundancy before any model is trained.
#
# **Forecasting setups (agreed earlier)**
# | Set | Forecast of y_t is issued at | Allowed load information | Role |
# |---|---|---|---|
# | `H24` | t − 24 h | y up to t − 24 | **Primary** — its residuals feed anomaly detection |
# | `H1`  | t − 1 h  | y up to t − 1  | Comparison only (shows how much the last hours help) |
#
# Calendar features (hour, weekday, holidays…) are known in advance, so both sets may use them.
#
# **EDA findings that shaped this notebook**
# - Daily shape depends on season (summer: one afternoon peak; winter: morning + evening peaks)
#   → calendar features must allow hour × season interaction (trees learn it; linear models need explicit terms, built in Phase 4).
# - Holidays: Thanksgiving −12 %, Labor Day −11 %, Christmas −10 %, 4 July −9 %, but MLK / Presidents / Columbus ≈ 0 %
#   → two flags (`is_major_holiday`, `is_minor_holiday`) instead of one.
# - Bridge days: day after Thanksgiving −9 %, 24 Dec −6 %, 26 Dec −6 % → `is_bridge_day`.
# - Lag 24 and lag 168 carry most of the day-ahead information (r = 0.89, 0.79); lag 12 is nearly useless (r = 0.18).
# - Holiday/bridge days distort the lags of the following day/week → `holiday_lag24`, `holiday_lag168` flags.
#
# Timestamps are hour-ending, so calendar features use `period_start = Datetime − 1 h`.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
import json
import time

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
from pandas.tseries.holiday import USFederalHolidayCalendar

PROJECT_ROOT  = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH    = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "pjme_features.csv.gz"
FSETS_PATH    = PROJECT_ROOT / "data" / "processed" / "feature_sets.json"
FIG_DIR       = PROJECT_ROOT / "results" / "figures"
TABLE_DIR     = PROJECT_ROOT / "results" / "tables"
FIG_DPI       = 300
RANDOM_SEED   = 42

TIME_COL, TARGET_COL = "Datetime", "PJME_MW"

# Provisional training end — used ONLY for redundancy/correlation diagnostics here.
# The formal split is fixed in Phase 3; nothing in this notebook is fitted.
DIAG_TRAIN_END = pd.Timestamp("2015-01-01")

LAGS_H1  = [1, 2, 3, 6, 12, 24, 48, 168]          # brief's list (1 h-ahead comparison model)
LAGS_H24 = [24, 25, 48, 72, 168, 336]             # day-ahead: every lag must be >= 24
ROLL_WINDOWS = {"mean": [6, 24, 168], "std": [24, 168], "median": [24, 168], "mad": [24, 168]}
MAD_WINDOWS_FAST = True                           # use a vectorised MAD (see function below)

MAJOR_HOLIDAYS = ["New Year's Day", "Memorial Day", "Independence Day", "Labor Day",
                  "Thanksgiving Day", "Christmas Day"]          # EDA: mean effect <= -4 %
# The remaining federal holidays (MLK, Washington's Birthday, Columbus, Veterans) → "minor"

N_LEAKAGE_CUTOFFS = 5                             # random cut-off points for the perturbation test
CORR_REDUNDANCY   = 0.95                          # |r| above this → flagged as redundant pair

BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8a85"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(RANDOM_SEED)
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


# %% ------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------
section("1. LOAD")
if not CLEAN_PATH.exists():
    raise FileNotFoundError(f"{CLEAN_PATH} not found — run 01_data_audit first.")
raw = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
assert raw.index.is_monotonic_increasing and raw.index.is_unique
assert (np.diff(raw.index.values) == np.timedelta64(1, "h")).all(), "series is not regular hourly"
y = raw[TARGET_COL].astype(float)
print(f"Rows: {len(raw):,}   {raw.index.min()} → {raw.index.max()}")

# %% ------------------------------------------------------------------
# 2. FEATURE FUNCTIONS
# ---------------------------------------------------------------------
# Every load-based feature is computed as  f( y.shift(h) )  where h is the forecast horizon.
# shift(h) moves the series forward so that row t only sees y_{t-h}, y_{t-h-1}, …
# Rolling windows are applied AFTER the shift, so a 24-h window at row t covers
# [t-h-23, t-h] and never contains y_t (or anything later than t-h).


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    ps = index - pd.Timedelta(hours=1)                     # hour-ending → period start
    date = ps.normalize()
    cal = USFederalHolidayCalendar()
    hol = cal.holidays(date.min() - pd.Timedelta(days=8), date.max() + pd.Timedelta(days=1),
                       return_name=True)
    major = set(hol[hol.isin(MAJOR_HOLIDAYS)].index)
    minor = set(hol[~hol.isin(MAJOR_HOLIDAYS)].index)
    thanks = hol[hol == "Thanksgiving Day"].index
    bridge = set(thanks + pd.Timedelta(days=1))
    for yy in range(date.min().year, date.max().year + 1):
        bridge |= {pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 26), pd.Timestamp(yy, 12, 31)}
    bridge -= major | minor                                # an actual holiday wins over "bridge"

    c = pd.DataFrame(index=index)
    c["hour"] = ps.hour
    c["day_of_week"] = ps.dayofweek
    c["day_of_year"] = ps.dayofyear
    c["month"] = ps.month
    c["is_weekend"] = (ps.dayofweek >= 5).astype(int)
    c["is_major_holiday"] = date.isin(major).astype(int)
    c["is_minor_holiday"] = date.isin(minor).astype(int)
    c["is_bridge_day"] = date.isin(bridge).astype(int)
    special = date.isin(major | minor | bridge)
    c["holiday_lag24"] = pd.Series(special, index=index).shift(24, fill_value=False).astype(int)
    c["holiday_lag168"] = pd.Series(special, index=index).shift(168, fill_value=False).astype(int)
    c["hour_sin"], c["hour_cos"] = np.sin(2 * np.pi * c.hour / 24), np.cos(2 * np.pi * c.hour / 24)
    c["dow_sin"], c["dow_cos"] = np.sin(2 * np.pi * c.day_of_week / 7), np.cos(2 * np.pi * c.day_of_week / 7)
    c["doy_sin"] = np.sin(2 * np.pi * c.day_of_year / 365.25)
    c["doy_cos"] = np.cos(2 * np.pi * c.day_of_year / 365.25)
    return c


def rolling_mad(s: pd.Series, w: int) -> pd.Series:
    """MAD = median(|x_i - median(window)|) over a trailing window, NaN until the window is full."""
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    if len(vals) < w:
        return pd.Series(out, index=s.index)
    win = np.lib.stride_tricks.sliding_window_view(vals, w)          # shape (n-w+1, w)
    med = np.median(win, axis=1, keepdims=True)
    mad = np.median(np.abs(win - med), axis=1)
    mad[np.isnan(win).any(axis=1)] = np.nan
    out[w - 1:] = mad
    return pd.Series(out, index=s.index)


def load_features(y: pd.Series, horizon: int, lags) -> pd.DataFrame:
    """All load-derived features for a forecast issued `horizon` hours before the target hour."""
    if min(lags) < horizon:
        raise ValueError(f"lag {min(lags)} < horizon {horizon}: would use unavailable data")
    f = pd.DataFrame(index=y.index)
    for L in lags:
        f[f"lag_{L}"] = y.shift(L)
    base = y.shift(horizon)                       # latest value known at issue time
    sfx = f"_h{horizon}"
    for w in ROLL_WINDOWS["mean"]:
        f[f"rolling_mean_{w}{sfx}"] = base.rolling(w, min_periods=w).mean()
    for w in ROLL_WINDOWS["std"]:
        f[f"rolling_std_{w}{sfx}"] = base.rolling(w, min_periods=w).std()
    for w in ROLL_WINDOWS["median"]:
        f[f"rolling_median_{w}{sfx}"] = base.rolling(w, min_periods=w).median()
    for w in ROLL_WINDOWS["mad"]:
        f[f"rolling_mad_{w}{sfx}"] = rolling_mad(base, w)
    return f


# %% ------------------------------------------------------------------
# 3. BUILD FEATURE TABLE
# ---------------------------------------------------------------------
section("3. BUILD FEATURES")
t0 = time.time()
cal = calendar_features(raw.index)
f_h24 = load_features(y, 24, LAGS_H24)
f_h1 = load_features(y, 1, LAGS_H1)
f_h1 = f_h1.drop(columns=[c for c in f_h1.columns if c in f_h24.columns])   # shared lags kept once

feat = pd.concat([raw[[TARGET_COL, "is_imputed", "is_dup_averaged", "is_suspicious_spike"]],
                  cal, f_h24, f_h1], axis=1)
feat.insert(1, "period_start", raw.index - pd.Timedelta(hours=1))
print(f"Built {feat.shape[1]} columns in {time.time() - t0:.1f} s")

CAL_COLS = list(cal.columns)
H24_LOAD = list(f_h24.columns)
H1_LOAD = [f"lag_{L}" for L in LAGS_H1] + [c for c in f_h1.columns if not c.startswith("lag_")]
FEATURE_SETS = {
    "calendar": CAL_COLS,
    "H24": CAL_COLS + H24_LOAD,
    "H1": CAL_COLS + H1_LOAD,
}
for k, v in FEATURE_SETS.items():
    print(f"  {k:8s}: {len(v)} features")

# %% ------------------------------------------------------------------
# 4. LEAKAGE AUDIT
# ---------------------------------------------------------------------
# (a) Rule check: no H24 feature may be built from a lag < 24.
# (b) Perturbation test: replace every load value AFTER a cut-off c with random noise and rebuild.
#     For horizon h, features at rows t <= c + h depend only on y <= c and MUST be unchanged.
#     Rows t > c + h SHOULD change — this proves the test is sensitive, not trivially passing.
# (c) Target check: no feature may equal the target exactly.
section("4. LEAKAGE AUDIT")
audit = []

bad_rule = [c for c in H24_LOAD if c.startswith("lag_") and int(c.split("_")[1]) < 24]
audit.append(("H24 lags all >= 24", len(bad_rule) == 0, f"violations: {bad_rule}"))

n = len(y)
cutoffs = np.sort(rng.integers(400, n - 1000, N_LEAKAGE_CUTOFFS))
for h, lags, cols in [(24, LAGS_H24, H24_LOAD), (1, LAGS_H1, None)]:
    base_feats = load_features(y, h, lags)
    unchanged_ok, sensitive_ok = True, True
    for c in cutoffs:
        y_pert = y.copy()
        y_pert.iloc[c + 1:] = rng.normal(y.mean(), y.std(), n - c - 1)
        pert = load_features(y_pert, h, lags)
        safe = slice(0, c + h + 1)                        # rows t <= c + h (positions)
        a, b = base_feats.iloc[safe], pert.iloc[safe]
        unchanged_ok &= bool(((a == b) | (a.isna() & b.isna())).all().all())
        after = slice(c + h + 1, c + max(lags) + 400)      # long enough for the longest lag
        sensitive_ok &= bool((base_feats.iloc[after] != pert.iloc[after]).any().all())
    audit.append((f"H{h}: features at t <= c+{h} unaffected by future values", unchanged_ok,
                  f"{N_LEAKAGE_CUTOFFS} random cut-offs"))
    audit.append((f"H{h}: test is sensitive (later rows do change)", sensitive_ok, "every feature"))

cal_pert = calendar_features(raw.index)                    # calendar never touches y
audit.append(("Calendar features independent of load", cal_pert.equals(cal), "rebuilt identically"))

all_feat_cols = sorted(set(FEATURE_SETS["H24"]) | set(FEATURE_SETS["H1"]))
eq_target = [c for c in all_feat_cols if feat[c].equals(feat[TARGET_COL])]
audit.append(("No feature equals the target", len(eq_target) == 0, f"{eq_target}"))

audit_df = pd.DataFrame(audit, columns=["check", "passed", "detail"])
for _, r in audit_df.iterrows():
    print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.check}  ({r.detail})")
if not audit_df.passed.all():
    raise RuntimeError("LEAKAGE AUDIT FAILED — do not continue.")
savetable(audit_df, "fe_leakage_audit.csv")

# Manual spot check the reader can verify by eye
t_chk = feat.index[5000]
print(f"\nSpot check at {t_chk}:  y_t = {feat.at[t_chk, TARGET_COL]:.0f}")
print(f"  lag_24  = {feat.at[t_chk, 'lag_24']:.0f}   (y at {t_chk - pd.Timedelta(hours=24)} = "
      f"{y[t_chk - pd.Timedelta(hours=24)]:.0f})")
win = y[t_chk - pd.Timedelta(hours=47): t_chk - pd.Timedelta(hours=24)]
print(f"  rolling_mean_24_h24 = {feat.at[t_chk, 'rolling_mean_24_h24']:.1f}   "
      f"(manual mean of y[t-47 … t-24] = {win.mean():.1f}, n = {len(win)})")

# %% ------------------------------------------------------------------
# 5. MISSINGNESS FROM LAGS / WINDOWS
# ---------------------------------------------------------------------
section("5. WARM-UP ROWS")
na_counts = feat[all_feat_cols].isna().sum().sort_values(ascending=False)
first_full_h24 = feat[FEATURE_SETS["H24"]].dropna().index.min()
first_full_h1 = feat[FEATURE_SETS["H1"]].dropna().index.min()
print(f"Max leading NaN in any feature: {na_counts.max()} rows (from lag_336 / 168-h windows)")
print(f"First complete H24 row: {first_full_h24}")
print(f"First complete H1  row: {first_full_h1}")
print("These warm-up rows (~2 weeks of 2002) are dropped in Phase 3 — no imputation of features.")

# %% ------------------------------------------------------------------
# 6. REDUNDANCY (provisional training period only)
# ---------------------------------------------------------------------
section("6. REDUNDANCY AND RELEVANCE (training period only)")
tr = feat[feat.period_start < DIAG_TRAIN_END].dropna(subset=all_feat_cols)
print(f"Diagnostic rows: {len(tr):,} (period_start < {DIAG_TRAIN_END.date()})")

num_cols = [c for c in all_feat_cols if c not in ("hour", "day_of_week", "day_of_year", "month")]
corr = tr[num_cols].corr()
pairs = []
for i, a in enumerate(num_cols):
    for b in num_cols[i + 1:]:
        r = corr.at[a, b]
        if abs(r) >= CORR_REDUNDANCY:
            pairs.append((a, b, round(r, 4)))
red = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]).sort_values(
    "pearson_r", key=abs, ascending=False)
print(f"Feature pairs with |r| >= {CORR_REDUNDANCY}: {len(red)}")
print(red.to_string(index=False) if len(red) else "  none")
savetable(red, "fe_redundant_pairs.csv")

target_corr = pd.DataFrame({
    "pearson_r_with_target": tr[all_feat_cols].corrwith(tr[TARGET_COL]),
    "spearman_r_with_target": tr[all_feat_cols].corrwith(tr[TARGET_COL], method="spearman"),
}).round(4)
target_corr["in_H24"] = target_corr.index.isin(FEATURE_SETS["H24"])
target_corr["in_H1"] = target_corr.index.isin(FEATURE_SETS["H1"])
target_corr = target_corr.sort_values("spearman_r_with_target", key=abs, ascending=False)
print("\nCorrelation with target (training period):\n", target_corr.to_string())
savetable(target_corr.reset_index(names="feature"), "fe_target_correlation.csv")

# %% ------------------------------------------------------------------
# 7. FIGURES
# ---------------------------------------------------------------------
section("7. FIGURES")

# 7a. alignment check: one week of y vs the main H24 features
wk = feat.loc["2014-03-10 01:00":"2014-03-17 00:00"]
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(wk.period_start, wk[TARGET_COL], color=BLUE, lw=1.8, label="y(t) actual")
ax.plot(wk.period_start, wk["lag_24"], color=ORANGE, lw=1.1, label="lag_24 = y(t−24)")
ax.plot(wk.period_start, wk["lag_168"], color=AQUA, lw=1.1, label="lag_168 = y(t−168)")
ax.plot(wk.period_start, wk["rolling_mean_24_h24"], color=GREY, lw=1.4, ls="--",
        label="rolling_mean_24_h24 (mean of y[t−47 … t−24])")
ax.set_title("H24 features are shifted copies of the past — visual alignment check (one week, 2014)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
ax.set_ylabel("MW")
ax.legend(ncol=2, loc="upper right")
savefig(fig, "fe_alignment_check.png")

# 7b. feature-target correlation, H24 vs H1 load features
show = target_corr.loc[[c for c in target_corr.index if c not in CAL_COLS]]
fig, ax = plt.subplots(figsize=(8, 0.28 * len(show) + 1))
colors = [BLUE if r.in_H24 else ORANGE for _, r in show.iterrows()]
ax.barh(show.index[::-1], show.spearman_r_with_target[::-1], color=colors[::-1], height=.65)
ax.set_xlabel("Spearman r with y(t), training period")
ax.set_title("Load features: blue = usable day-ahead (H24), orange = 1 h-ahead only (H1)")
ax.set_xlim(min(0, show.spearman_r_with_target.min()) - .05, 1)
savefig(fig, "fe_target_correlation.png")

# 7c. correlation heatmap of H24 load features
h24c = tr[H24_LOAD].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(h24c.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(H24_LOAD)), H24_LOAD, rotation=90, fontsize=7)
ax.set_yticks(range(len(H24_LOAD)), H24_LOAD, fontsize=7)
ax.grid(False)
for i in range(len(H24_LOAD)):
    for j in range(len(H24_LOAD)):
        ax.text(j, i, f"{h24c.values[i, j]:.2f}", ha="center", va="center", fontsize=5,
                color="white" if h24c.values[i, j] > .7 else "#333")
fig.colorbar(im, ax=ax, shrink=.7, label="Pearson r")
ax.set_title("Correlation among H24 load features (training period)")
savefig(fig, "fe_h24_correlation_heatmap.png")

# %% ------------------------------------------------------------------
# 8. FEATURE DICTIONARY + SAVE
# ---------------------------------------------------------------------
section("8. SAVE")
DESC = {
    "hour": ("calendar", "Hour of day 0–23 (hour-beginning)", "Daily cycle; strongest seasonal component (MSTL strength 0.85)"),
    "day_of_week": ("calendar", "0 = Monday … 6 = Sunday", "Weekly cycle; weekends ~10 % lower"),
    "day_of_year": ("calendar", "1–366", "Annual position (heating/cooling seasons)"),
    "month": ("calendar", "1–12", "Coarse annual position; July peak, April/October trough"),
    "is_weekend": ("calendar", "Saturday or Sunday", "Captures the weekday/weekend step directly"),
    "is_major_holiday": ("calendar", "New Year, Memorial, 4 July, Labor, Thanksgiving, Christmas", "EDA: −4 % to −12 % vs same weekday"),
    "is_minor_holiday": ("calendar", "MLK, Washington's Birthday, Columbus, Veterans", "EDA: ≈ 0 % effect; kept separate so the model can learn that"),
    "is_bridge_day": ("calendar", "Day after Thanksgiving, 24/26/31 Dec", "EDA: −4 % to −9 %; not federal holidays"),
    "holiday_lag24": ("calendar", "Was the day 24 h ago a holiday/bridge day?", "Warns that lag_24 is unrepresentative"),
    "holiday_lag168": ("calendar", "Was the day 168 h ago a holiday/bridge day?", "Warns that lag_168 is unrepresentative"),
    "hour_sin": ("calendar", "sin(2π·hour/24)", "Makes 23:00 and 00:00 neighbours (cyclic)"),
    "hour_cos": ("calendar", "cos(2π·hour/24)", "Pair with hour_sin"),
    "dow_sin": ("calendar", "sin(2π·dow/7)", "Cyclic weekday"),
    "dow_cos": ("calendar", "cos(2π·dow/7)", "Pair with dow_sin"),
    "doy_sin": ("calendar", "sin(2π·doy/365.25)", "Smooth annual cycle"),
    "doy_cos": ("calendar", "cos(2π·doy/365.25)", "Pair with doy_sin"),
}
rows = []
for c in all_feat_cols:
    if c in DESC:
        g, d, why = DESC[c]
        uses = "calendar only (known in advance)"
    elif c.startswith("lag_"):
        L = int(c.split("_")[1])
        g, d, uses = "lag", f"y(t−{L})", f"y at t−{L}"
        why = {1: "Previous hour (r=0.97) — only usable 1 h ahead", 24: "Same hour yesterday (r=0.89)",
               168: "Same hour last week (r=0.79); carries weekday shape", 336: "Same hour two weeks ago; more stable weekly reference",
               25: "Hour before same-hour-yesterday; local slope", 48: "Same hour two days ago",
               72: "Same hour three days ago", 12: "Half-day lag; weak (r=0.18), kept only for the brief's H1 list"}.get(L, "Recent history")
    else:
        parts = c.split("_")
        kind, w, h = parts[1], int(parts[2]), int(parts[3][1:])
        g = f"rolling_{kind}"
        d = f"{kind} of y over [t−{h + w - 1}, t−{h}]"
        uses = f"y up to t−{h}"
        why = {"mean": "Recent level", "std": "Recent volatility (summer ≈ 2× winter)",
               "median": "Robust recent level", "mad": "Robust recent volatility"}[kind]
    rows.append({"feature": c, "group": g, "definition": d, "uses_data_up_to": uses,
                 "in_H24": c in FEATURE_SETS["H24"], "in_H1": c in FEATURE_SETS["H1"],
                 "rationale": why})
fdict = pd.DataFrame(rows).sort_values(["in_H24", "group"], ascending=[False, True])
savetable(fdict, "fe_feature_dictionary.csv")

feat.reset_index().to_csv(FEATURES_PATH, index=False, float_format="%.4f", compression="gzip")
print(f"  [saved data]   {FEATURES_PATH.relative_to(PROJECT_ROOT)}  {feat.shape}")
with open(FSETS_PATH, "w") as fh:
    json.dump({"feature_sets": FEATURE_SETS, "target": TARGET_COL,
               "primary_set": "H24", "note": "calendar columns use period_start = Datetime - 1h"},
              fh, indent=2)
print(f"  [saved json]   {FSETS_PATH.relative_to(PROJECT_ROOT)}")

# %% ------------------------------------------------------------------
# 9. SUMMARY
# ---------------------------------------------------------------------
section("9. PHASE 2 SUMMARY")
print(f"Feature table      : {feat.shape[0]:,} rows × {feat.shape[1]} columns")
print(f"H24 (primary)      : {len(FEATURE_SETS['H24'])} features "
      f"({len(CAL_COLS)} calendar + {len(H24_LOAD)} load)")
print(f"H1  (comparison)   : {len(FEATURE_SETS['H1'])} features")
print(f"Leakage audit      : {'ALL PASSED' if audit_df.passed.all() else 'FAILED'} ({len(audit_df)} checks)")
print(f"Redundant pairs    : {len(red)} with |r| >= {CORR_REDUNDANCY} (selection happens in Phase 4 on validation)")
print("\nDone. Send back: the full console output + the 3 figures (fe_*.png).")
