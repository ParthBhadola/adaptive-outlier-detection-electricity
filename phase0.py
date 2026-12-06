# %% [markdown]
# # 01 — PJME Data Audit and Cleaning (Phase 0)
#
# **Goal:** understand every data-quality issue in PJME_hourly.csv before any modelling,
# then produce a separate cleaned file. The raw file is never modified.
#
# **Key decisions made here (justified in the printed log):**
# 1. Timestamps are treated as local prevailing time (US Eastern, with DST); the labels look like hour-ending.
# 2. Duplicate timestamps are investigated first; if they sit on fall-back DST dates, the two
#    values are averaged (not dropped) so the series stays on a regular 24-hour grid.
# 3. Missing hours are linearly interpolated ONLY if the gap is short; every filled hour is flagged.
# 4. Suspicious values are FLAGGED, never deleted or altered, at this stage.

# %% ------------------------------------------------------------------
# CONFIGURATION — every tunable constant lives here
# ---------------------------------------------------------------------
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
try:                                   # running inside Jupyter?
    get_ipython                        # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")              # headless backend for plain `python` runs
import matplotlib.pyplot as plt

# Project root: works whether you run from the project root or from notebooks/
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

DATA_PATH      = PROJECT_ROOT / "PJME_hourly.csv"
PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR     = PROJECT_ROOT / "results"
FIG_DIR        = OUTPUT_DIR / "figures"
TABLE_DIR      = OUTPUT_DIR / "tables"
CLEAN_PATH     = PROCESSED_DIR / "pjme_clean.csv"

TIME_COL       = "Datetime"
TARGET_COL     = "PJME_MW"
RANDOM_SEED    = 42            # not used for randomness here; kept for project-wide consistency
FIG_DPI        = 300

MAX_INTERP_GAP_HOURS = 3       # gaps longer than this are NOT interpolated (left NaN + warning)
SPIKE_Z_STRONG       = 6.0     # robust z of the larger hour-to-hour jump (into or out of the point)
SPIKE_Z_REVERSAL     = 4.0     # robust z of the opposite-direction jump that must accompany it
N_EXTREMES_TO_LIST   = 10      # how many highest/lowest loads to tabulate

for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

HOUR = pd.offsets.Hour(1)      # version-safe hourly frequency


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
# 1. LOAD RAW DATA (read-only)
# ---------------------------------------------------------------------
section("1. LOAD RAW DATA")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Raw file not found: {DATA_PATH}\n"
                            "Put PJME_hourly.csv in data/raw/ or edit DATA_PATH.")

raw_md5_before = md5(DATA_PATH)
raw = pd.read_csv(DATA_PATH)
print(f"File: {DATA_PATH}\nMD5 : {raw_md5_before}")

expected_cols = {TIME_COL, TARGET_COL}
if set(raw.columns) != expected_cols:
    raise ValueError(f"Unexpected columns {list(raw.columns)}; expected {expected_cols}")

raw[TIME_COL] = pd.to_datetime(raw[TIME_COL], errors="coerce")
n_bad_ts = raw[TIME_COL].isna().sum()
if n_bad_ts:
    warnings.warn(f"{n_bad_ts} timestamps could not be parsed")

df = raw.copy()                # all work happens on a copy

# %% ------------------------------------------------------------------
# 2. BASIC STRUCTURE
# ---------------------------------------------------------------------
section("2. BASIC STRUCTURE")
print(f"Shape   : {df.shape}")
print(f"Columns : {list(df.columns)}")
print(f"Dtypes  :\n{df.dtypes.to_string()}")
print("\nFirst 5 rows (file order):\n", df.head().to_string())
print("\nLast 5 rows (file order):\n", df.tail().to_string())

is_sorted = df[TIME_COL].is_monotonic_increasing
n_order_breaks = int((df[TIME_COL].diff() < pd.Timedelta(0)).sum())
print(f"\nSorted in file order? {is_sorted}  (backward jumps in file order: {n_order_breaks})")

df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)   # stable sort
print("\nFirst 5 rows (sorted):\n", df.head().to_string())
print("\nLast 5 rows (sorted):\n", df.tail().to_string())

print("\nDescriptive statistics (MW):")
print(df[TARGET_COL].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(1).to_string())

# %% ------------------------------------------------------------------
# 3. MISSING VALUES, DUPLICATES, COVERAGE
# ---------------------------------------------------------------------
section("3. MISSING VALUES, DUPLICATES, COVERAGE")
n_nan_load = int(df[TARGET_COL].isna().sum())
n_dup_rows = int(df.duplicated().sum())
n_dup_ts   = int(df[TIME_COL].duplicated().sum())
t_min, t_max = df[TIME_COL].min(), df[TIME_COL].max()
full_index = pd.date_range(t_min, t_max, freq=HOUR)
missing_ts = full_index.difference(pd.DatetimeIndex(df[TIME_COL].unique()))

step_counts = df[TIME_COL].drop_duplicates().diff().value_counts().head(5)

print(f"NaN load values          : {n_nan_load}")
print(f"Fully duplicated rows    : {n_dup_rows}")
print(f"Duplicated timestamps    : {n_dup_ts}")
print(f"Earliest timestamp       : {t_min}")
print(f"Latest timestamp         : {t_max}")
print(f"Span                     : {(t_max - t_min).days / 365.25:.2f} years")
print(f"Unique timestamps        : {df[TIME_COL].nunique()}")
print(f"Expected hourly stamps   : {len(full_index)}")
print(f"Missing timestamps       : {len(missing_ts)}")
print(f"Most common time steps   :\n{step_counts.to_string()}")
print(f"Apparent frequency       : {step_counts.index[0]}")

yearly = (df.assign(year=df[TIME_COL].dt.year)
            .groupby("year").agg(rows=(TARGET_COL, "size"),
                                 first=(TIME_COL, "min"), last=(TIME_COL, "max")))
yearly["expected_hours"] = [
    len(pd.date_range(max(pd.Timestamp(y, 1, 1), t_min),
                      min(pd.Timestamp(y, 12, 31, 23), t_max), freq=HOUR))
    for y in yearly.index]
yearly["coverage_pct"] = (100 * yearly["rows"] / yearly["expected_hours"]).round(3)
print("\nYearly coverage:\n", yearly.to_string())

# %% ------------------------------------------------------------------
# 4. DAYLIGHT-SAVING-TIME INVESTIGATION
# ---------------------------------------------------------------------
# US rules: 1987–2006 → first Sunday of April / last Sunday of October
#           2007+     → second Sunday of March / first Sunday of November
section("4. DAYLIGHT-SAVING-TIME INVESTIGATION")


def us_dst_dates(year: int):
    if year < 2007:
        apr1 = pd.Timestamp(year, 4, 1)
        spring = apr1 + pd.Timedelta(days=(6 - apr1.weekday()) % 7)
        oct31 = pd.Timestamp(year, 10, 31)
        fall = oct31 - pd.Timedelta(days=(oct31.weekday() + 1) % 7)
    else:
        mar1 = pd.Timestamp(year, 3, 1)
        spring = mar1 + pd.Timedelta(days=(6 - mar1.weekday()) % 7 + 7)
        nov1 = pd.Timestamp(year, 11, 1)
        fall = nov1 + pd.Timedelta(days=(6 - nov1.weekday()) % 7)
    return spring.date(), fall.date()


years = range(t_min.year, t_max.year + 1)
dst = {y: us_dst_dates(y) for y in years}
spring_days = {v[0] for v in dst.values()}
fall_days   = {v[1] for v in dst.values()}


def classify(ts: pd.Timestamp) -> str:
    if ts.date() in spring_days:
        return "spring_dst_day"
    if ts.date() in fall_days:
        return "fall_dst_day"
    return "not_dst"


# --- duplicates ---
dup_mask = df[TIME_COL].duplicated(keep=False)
dup_tbl = df[dup_mask].copy()
dup_tbl["dst_class"] = dup_tbl[TIME_COL].map(classify)
dup_summary = (dup_tbl.groupby(TIME_COL)
               .agg(n=(TARGET_COL, "size"), values=(TARGET_COL, list),
                    abs_diff=(TARGET_COL, lambda s: s.max() - s.min()),
                    dst_class=("dst_class", "first"))
               .reset_index())
print("Duplicated timestamps:\n", dup_summary.to_string(index=False))

# context: neighbouring hours, so we can see both duplicate values are plausible
uniq = df.groupby(TIME_COL)[TARGET_COL].mean()
for ts in dup_summary[TIME_COL]:
    win = uniq[ts - 2 * HOUR: ts + 2 * HOUR]
    print(f"\n  Context around duplicate {ts} (duplicates shown as mean):\n{win.to_string()}")

# --- missing ---
miss_tbl = pd.DataFrame({TIME_COL: missing_ts})
miss_tbl["dst_class"] = miss_tbl[TIME_COL].map(classify)
miss_tbl["hour"] = miss_tbl[TIME_COL].dt.hour
miss_tbl["year"] = miss_tbl[TIME_COL].dt.year
print("\nMissing timestamps by DST class:\n",
      miss_tbl.groupby(["dst_class", "hour"]).size().rename("count").to_string())
print("\nMissing timestamps NOT on a DST day:\n",
      miss_tbl.loc[miss_tbl.dst_class == "not_dst", TIME_COL].to_string(index=False))

# fall-back pattern by year: duplicated hour vs missing hour vs neither
fall_pattern = []
for y in years:
    fd = dst[y][1]
    has_dup = any(pd.Timestamp(t).date() == fd for t in dup_summary[TIME_COL])
    has_miss = any(t.date() == fd for t in miss_tbl[TIME_COL])
    if pd.Timestamp(fd) > t_max:
        continue
    fall_pattern.append({"year": y, "fall_dst_date": fd,
                         "pattern": "duplicated_hour" if has_dup else
                                    ("missing_hour" if has_miss else "neither")})
fall_pattern = pd.DataFrame(fall_pattern)
print("\nFall-back day handling by year:\n", fall_pattern.to_string(index=False))

# gap lengths (consecutive missing hours)
if len(missing_ts):
    m = pd.Series(missing_ts)
    run_id = (m.diff() != pd.Timedelta(hours=1)).cumsum()
    gap_lengths = m.groupby(run_id).agg(["first", "size"]).rename(
        columns={"first": "gap_start", "size": "gap_hours"})
    print(f"\nLongest consecutive gap: {gap_lengths.gap_hours.max()} hour(s)")
else:
    gap_lengths = pd.DataFrame(columns=["gap_start", "gap_hours"])

# %% ------------------------------------------------------------------
# 5. SUSPICIOUS VALUES (flag only — nothing is removed)
# ---------------------------------------------------------------------
# Hour-to-hour changes have a strong daily pattern (morning ramps are always large),
# so each change is compared with the robust distribution of changes AT THE SAME HOUR.
# An "isolated spike" = a strong jump on one side AND a clear reversal on the other, in
# opposite directions. The reversal threshold is lower because the normal daily ramp in the
# following hour partly masks the jump back.
section("5. SUSPICIOUS VALUES")
s = uniq.reindex(full_index)                     # regular grid, NaN where missing
d_in = s.diff()                                  # y_t - y_{t-1}
d_out = s.shift(-1) - s                          # y_{t+1} - y_t
hours = s.index.hour


def robust_z_by_hour(x: pd.Series) -> pd.Series:
    med = x.groupby(hours).transform("median")
    mad = (x - med).abs().groupby(hours).transform("median")
    return (x - med) / (1.4826 * mad + 1e-9)


z_in, z_out = robust_z_by_hour(d_in), robust_z_by_hour(d_out)
z_big = np.maximum(z_in.abs(), z_out.abs())
z_small = np.minimum(z_in.abs(), z_out.abs())
spike = (z_big > SPIKE_Z_STRONG) & (z_small > SPIKE_Z_REVERSAL) & (np.sign(z_in) != np.sign(z_out))
susp = pd.DataFrame({"load_MW": s, "prev_MW": s.shift(1), "next_MW": s.shift(-1),
                     "z_jump_in": z_in.round(2), "z_jump_out": z_out.round(2)})[spike]
susp.index.name = TIME_COL
print(f"Non-positive loads : {int((s <= 0).sum())}")
print(f"Non-finite loads   : {int((~np.isfinite(s.dropna())).sum())}")
print(f"Isolated spikes (one jump |z| > {SPIKE_Z_STRONG}, reversal |z| > {SPIKE_Z_REVERSAL}): {len(susp)}")
print(susp.to_string() if len(susp) else "  none")

lowest = s.nsmallest(N_EXTREMES_TO_LIST).rename("load_MW").to_frame()
highest = s.nlargest(N_EXTREMES_TO_LIST).rename("load_MW").to_frame()
print(f"\nLowest {N_EXTREMES_TO_LIST} hourly loads:\n{lowest.to_string()}")
print(f"\nHighest {N_EXTREMES_TO_LIST} hourly loads:\n{highest.to_string()}")
print("\nNOTE: extreme values are listed, not flagged as errors. An extreme load can be a real "
      "event (heatwave, storm outage). Only patterns that look physically implausible, such as "
      "isolated one-hour spikes, are flagged for review.")

# %% ------------------------------------------------------------------
# 6. CLEANING (new dataframe; raw untouched)
# ---------------------------------------------------------------------
section("6. CLEANING")
clean = (df.groupby(TIME_COL)[TARGET_COL]
           .agg(["mean", "size"])
           .rename(columns={"mean": TARGET_COL, "size": "n_raw_rows"}))
clean["is_dup_averaged"] = clean["n_raw_rows"] > 1
clean = clean.reindex(full_index)
clean.index.name = TIME_COL
clean["n_raw_rows"] = clean["n_raw_rows"].fillna(0).astype(int)
clean["is_dup_averaged"] = clean["is_dup_averaged"].fillna(False).astype(bool)

was_missing = clean[TARGET_COL].isna()
interp = clean[TARGET_COL].interpolate(method="time", limit=MAX_INTERP_GAP_HOURS,
                                       limit_area="inside")
clean["is_imputed"] = was_missing & interp.notna()
clean[TARGET_COL] = interp

reason = pd.Series("", index=clean.index)
cls = pd.Series(clean.index.map(classify), index=clean.index)
reason[clean.is_imputed & (cls == "spring_dst_day")] = "spring_dst_nonexistent_hour"
reason[clean.is_imputed & (cls == "fall_dst_day")]   = "fall_dst_hour_dropped_in_source"
reason[clean.is_imputed & (cls == "not_dst")]        = "other_gap"
reason[clean.is_dup_averaged]                        = "fall_dst_duplicate_averaged"
clean["cleaning_note"] = reason

clean["is_suspicious_spike"] = False
clean.loc[susp.index, "is_suspicious_spike"] = True

still_nan = int(clean[TARGET_COL].isna().sum())
if still_nan:
    warnings.warn(f"{still_nan} hours remain NaN (gaps longer than {MAX_INTERP_GAP_HOURS} h)")

print(f"Duplicate pairs averaged     : {int(clean.is_dup_averaged.sum())}")
print(f"Hours imputed (interpolated) : {int(clean.is_imputed.sum())}")
print(clean.loc[clean.cleaning_note != "", "cleaning_note"].value_counts().to_string())
print(f"Suspicious spikes flagged    : {int(clean.is_suspicious_spike.sum())} (values NOT changed)")
print(f"Remaining NaN                : {still_nan}")

# %% ------------------------------------------------------------------
# 7. VALIDATION OF THE CLEANED SERIES
# ---------------------------------------------------------------------
section("7. VALIDATION")
checks = {
    "index is sorted":                clean.index.is_monotonic_increasing,
    "index is unique":                clean.index.is_unique,
    "strict 1-hour spacing":          bool((np.diff(clean.index.values) ==
                                            np.timedelta64(1, "h")).all()),
    "length == expected hours":       len(clean) == len(full_index),
    "no NaN load":                    still_nan == 0,
    "all loads > 0":                  bool((clean[TARGET_COL] > 0).all()),
    "non-imputed values == raw":      bool(np.allclose(
        clean.loc[~clean.is_imputed & ~clean.is_dup_averaged, TARGET_COL],
        uniq.reindex(clean.index[~clean.is_imputed & ~clean.is_dup_averaged]))),
}
for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
if not all(checks.values()):
    warnings.warn("At least one validation check FAILED — inspect before continuing.")

raw_md5_after = md5(DATA_PATH)
print(f"\n  Raw file unchanged (MD5 match): {raw_md5_before == raw_md5_after}")

# %% ------------------------------------------------------------------
# 8. FIGURES (audit-only; full EDA happens in Phase 1)
# ---------------------------------------------------------------------
section("8. FIGURES")

# 8a. Timeline of data-quality events
fig, ax = plt.subplots(figsize=(12, 3))
ev = [("Fall DST duplicate (averaged)", clean.index[clean.is_dup_averaged], "tab:orange", "^"),
      ("Spring DST missing (imputed)", clean.index[clean.cleaning_note == "spring_dst_nonexistent_hour"], "tab:blue", "v"),
      ("Fall DST missing (imputed)", clean.index[clean.cleaning_note == "fall_dst_hour_dropped_in_source"], "tab:green", "v"),
      ("Other gap (imputed)", clean.index[clean.cleaning_note == "other_gap"], "tab:red", "x"),
      ("Suspicious spike (flagged)", clean.index[clean.is_suspicious_spike], "black", "*")]
for i, (lab, idx, c, mk) in enumerate(ev):
    ax.scatter(idx, np.full(len(idx), i), label=f"{lab} (n={len(idx)})", color=c, marker=mk, s=50)
ax.set_yticks(range(len(ev)))
ax.set_yticklabels([e[0] for e in ev], fontsize=8)
ax.set_title("PJME data-quality events over time")
ax.grid(axis="x", alpha=.3)
savefig(fig, "phase0_quality_events_timeline.png")

# 8b. One fall-DST duplicate day and one spring-DST missing day (raw vs cleaned)
examples = []
if clean.is_dup_averaged.any():
    examples.append(("Fall DST with duplicate", clean.index[clean.is_dup_averaged][0]))
sp = clean.index[clean.cleaning_note == "spring_dst_nonexistent_hour"]
if len(sp):
    examples.append(("Spring DST missing hour", sp[-1]))
fd = clean.index[clean.cleaning_note == "fall_dst_hour_dropped_in_source"]
if len(fd):
    examples.append(("Fall DST missing hour (pre-2014)", fd[-1]))
if examples:
    fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 3.5))
    axes = np.atleast_1d(axes)
    for ax, (title, ts) in zip(axes, examples):
        lo, hi = ts - 6 * HOUR, ts + 6 * HOUR
        r = df[(df[TIME_COL] >= lo) & (df[TIME_COL] <= hi)]
        c = clean.loc[lo:hi]
        ax.plot(c.index, c[TARGET_COL], "-", color="grey", lw=1, label="cleaned")
        ax.scatter(r[TIME_COL], r[TARGET_COL], s=18, color="tab:blue", label="raw rows", zorder=3)
        imp = c[c.is_imputed | c.is_dup_averaged]
        ax.scatter(imp.index, imp[TARGET_COL], s=60, facecolors="none",
                   edgecolors="tab:red", label="imputed / averaged", zorder=4)
        ax.set_title(f"{title}\n{ts:%Y-%m-%d}", fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.set_ylabel("MW")
    axes[0].legend(fontsize=7)
    savefig(fig, "phase0_dst_examples.png")

# 8c. Context windows around flagged spikes and the series minimum/maximum
focus = list(susp.index[:3]) + [s.idxmin(), s.idxmax()]
labels = [f"Flagged spike" for _ in susp.index[:3]] + ["Series minimum", "Series maximum"]
fig, axes = plt.subplots(1, len(focus), figsize=(4 * len(focus), 3.2))
axes = np.atleast_1d(axes)
for ax, ts, lab in zip(axes, focus, labels):
    w = clean.loc[ts - 48 * HOUR: ts + 48 * HOUR, TARGET_COL]
    ax.plot(w.index, w.values, lw=1)
    ax.axvline(ts, color="red", ls="--", lw=.8)
    ax.set_title(f"{lab}\n{ts:%Y-%m-%d %H:%M}", fontsize=9)
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
axes[0].set_ylabel("MW")
savefig(fig, "phase0_suspicious_and_extreme_context.png")

# %% ------------------------------------------------------------------
# 9. SAVE CLEANED DATA AND TABLES
# ---------------------------------------------------------------------
section("9. SAVE OUTPUTS")
clean.reset_index().to_csv(CLEAN_PATH, index=False)
print(f"  [saved data]   {CLEAN_PATH.relative_to(PROJECT_ROOT)}  ({len(clean)} rows)")

summary = pd.DataFrame([
    ("raw_rows", len(raw)), ("raw_sorted_in_file", is_sorted),
    ("nan_load_values", n_nan_load), ("fully_duplicated_rows", n_dup_rows),
    ("duplicated_timestamps", n_dup_ts), ("earliest", t_min), ("latest", t_max),
    ("span_years", round((t_max - t_min).days / 365.25, 2)),
    ("unique_timestamps", df[TIME_COL].nunique()), ("expected_hourly", len(full_index)),
    ("missing_timestamps", len(missing_ts)),
    ("missing_on_spring_dst", int((miss_tbl.dst_class == "spring_dst_day").sum())),
    ("missing_on_fall_dst", int((miss_tbl.dst_class == "fall_dst_day").sum())),
    ("missing_not_dst", int((miss_tbl.dst_class == "not_dst").sum())),
    ("longest_gap_hours", int(gap_lengths.gap_hours.max()) if len(gap_lengths) else 0),
    ("min_MW", s.min()), ("min_at", s.idxmin()), ("max_MW", s.max()), ("max_at", s.idxmax()),
    ("mean_MW", round(s.mean(), 1)), ("std_MW", round(s.std(), 1)),
    ("suspicious_spikes_flagged", len(susp)),
    ("clean_rows", len(clean)), ("hours_imputed", int(clean.is_imputed.sum())),
    ("dup_pairs_averaged", int(clean.is_dup_averaged.sum())),
    ("raw_md5", raw_md5_before),
], columns=["metric", "value"])

savetable(summary, "phase0_audit_summary.csv")
savetable(yearly.reset_index(), "phase0_yearly_coverage.csv")
savetable(dup_summary.assign(values=dup_summary["values"].map(json.dumps)),
          "phase0_duplicate_timestamps.csv")
savetable(miss_tbl, "phase0_missing_timestamps.csv")
savetable(fall_pattern, "phase0_fall_dst_pattern.csv")
savetable(susp.reset_index(), "phase0_suspicious_spikes.csv")
savetable(pd.concat([lowest.assign(kind="lowest"), highest.assign(kind="highest")])
            .reset_index().rename(columns={"index": TIME_COL}), "phase0_extreme_values.csv")

# %% ------------------------------------------------------------------
# 10. CONSOLE SUMMARY
# ---------------------------------------------------------------------
section("10. PHASE 0 SUMMARY")
print(summary.to_string(index=False))
print("\nPreprocessing decisions applied:")
print("  1. Sorted chronologically (raw file is not in time order).")
print("  2. Fall-DST duplicate timestamps: two real hours share one label -> averaged, flagged.")
print("  3. Spring-DST missing hour does not exist in local time -> interpolated, flagged.")
print("  4. Fall-DST missing hour (older years) -> interpolated, flagged.")
print(f"  5. Other short gaps (<= {MAX_INTERP_GAP_HOURS} h) -> interpolated, flagged.")
print("  6. Suspicious spikes FLAGGED only; values unchanged pending review.")
print("  7. Imputed/averaged hours must be excluded from anomaly evaluation and synthetic injection.")
print("\nDone. Send back: the full console output + the 3 figures in results/figures/.")
