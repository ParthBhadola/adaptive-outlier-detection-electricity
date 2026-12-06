# %% [markdown]
# # 02 — PJME Exploratory Data Analysis (Phase 1)
#
# **Goal:** describe the structure of PJME demand (seasonality, trend, variance, extremes,
# non-stationarity) with evidence, so that later modelling choices are justified.
#
# **Rules followed in this notebook**
# - Input is the Phase 0 output `data/processed/pjme_clean.csv`; nothing is modified.
# - Timestamps are hour-ending (Phase 0 finding). All calendar groupings use
#   `period_start = Datetime - 1 h`, so the row stamped 00:00 counts as hour 23 of the previous day.
# - **EDA conclusions use only train + validation data (period_start < 2017-01-01).**
#   The test period is shown greyed out in the full-series plot for context only, so that
#   nothing we "see" in the test period can influence model or threshold choices.
# - A visible change is NOT called concept drift here. Drift is tested formally in Phase 8.

# %% ------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
from pathlib import Path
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
from pandas.tseries.holiday import USFederalHolidayCalendar
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.tsa.seasonal import MSTL

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
FIG_DIR      = PROJECT_ROOT / "results" / "figures"
TABLE_DIR    = PROJECT_ROOT / "results" / "tables"
FIG_DPI      = 300
RANDOM_SEED  = 42

TIME_COL, TARGET_COL = "Datetime", "PJME_MW"

TEST_START       = pd.Timestamp("2017-01-01")   # period_start >= this is held out (confirmed in Phase 3)
REP_YEAR         = 2016                         # representative full year (inside validation)
REP_MONTH        = "2016-07"                    # representative month (summer peak season)
REP_WEEK_WINTER  = "2016-01-11"                 # Monday; no federal holiday that week
REP_WEEK_SUMMER  = "2016-07-11"                 # Monday; no federal holiday that week
ACF_MAX_LAG_H    = 400                          # hourly ACF: covers 24 h and 168 h cycles
ACF_MAX_LAG_D    = 800                          # daily-mean ACF: covers the 365-day cycle twice
LAGS_TO_CHECK    = [1, 2, 3, 6, 12, 24, 48, 168, 336, 8736]   # 8736 h = 52 weeks
MSTL_HOURLY_YEAR = 2016                         # hourly MSTL window (periods 24, 168)
EXTREME_Q_LOW, EXTREME_Q_HIGH = 0.01, 0.99      # descriptive only; NOT detection thresholds

# Palette (validated categorical slots, light mode) — colour = identity, fixed order
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, LIGHT = "#8a8a85", "#d9d9d4"
SEASON_COLORS = {"Winter (DJF)": BLUE, "Spring (MAM)": AQUA,
                 "Summer (JJA)": ORANGE, "Autumn (SON)": YELLOW}

FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_SEED)
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": .6,
    "axes.edgecolor": "#9a9a95", "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.frameon": False, "lines.linewidth": 1.2,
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


def mw_axis(ax, label="Load (MW)"):
    ax.set_ylabel(label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))


# %% ------------------------------------------------------------------
# 1. LOAD CLEANED DATA + CALENDAR COLUMNS
# ---------------------------------------------------------------------
section("1. LOAD")
if not CLEAN_PATH.exists():
    raise FileNotFoundError(f"{CLEAN_PATH} not found — run 01_data_audit first.")
df = pd.read_csv(CLEAN_PATH, parse_dates=[TIME_COL]).set_index(TIME_COL)
assert df.index.is_monotonic_increasing and df.index.is_unique, "cleaned index is not regular"
assert df[TARGET_COL].notna().all(), "NaN in cleaned load"

ps = df.index - pd.Timedelta(hours=1)                      # period_start (hour-beginning)
df["period_start"] = ps
df["hour"]   = ps.hour
df["dow"]    = ps.dayofweek                                # 0 = Monday
df["month"]  = ps.month
df["year"]   = ps.year
df["date"]   = ps.normalize()
df["season"] = df["month"].map({12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
                                 3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
                                 6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)",
                                 9: "Autumn (SON)", 10: "Autumn (SON)", 11: "Autumn (SON)"})
hol = USFederalHolidayCalendar().holidays(df["date"].min(), df["date"].max())
df["is_holiday"] = df["date"].isin(hol)

full = df.copy()                                           # includes test, context only
eda = df[df["period_start"] < TEST_START].copy()           # train + validation
y = eda[TARGET_COL]
print(f"All rows        : {len(full):,}  ({full.period_start.min()} → {full.period_start.max()})")
print(f"EDA rows (≤2016): {len(eda):,}  ({eda.period_start.min()} → {eda.period_start.max()})")
print(f"Held-out rows   : {len(full) - len(eda):,} (used ONLY as greyed context in figure 1)")
print(f"Imputed hours in EDA window: {int(eda.is_imputed.sum())} (kept; negligible for EDA)")

daily = eda.groupby("date")[TARGET_COL].agg(["mean", "min", "max"])
full_years = [yy for yy in sorted(eda.year.unique())
              if eda.loc[eda.year == yy].shape[0] >= 8700]          # complete years only
print(f"Complete years used for annual statistics: {full_years[0]}–{full_years[-1]} ({len(full_years)})")

# %% [markdown]
# ## Figure 1 — Complete series (daily mean with daily min–max band)
# 145k hourly points cannot be read in one plot, so each day is summarised.
# **Look for:** annual cycle, summer vs winter peaks, long-run level, isolated drops (Sandy 2012).

# %% 1. complete series
section("2. FIGURES 1–5: SERIES VIEWS")
dfull = full.groupby("date")[TARGET_COL].agg(["mean", "min", "max"])
fig, ax = plt.subplots(figsize=(13, 4))
ax.fill_between(dfull.index, dfull["min"], dfull["max"], color=BLUE, alpha=.18, lw=0,
                label="Daily min–max")
ax.plot(dfull.index, dfull["mean"], color=BLUE, lw=.6, label="Daily mean")
ax.axvspan(TEST_START, dfull.index.max(), color=LIGHT, alpha=.6, lw=0)
ax.text(TEST_START + pd.Timedelta(days=30), ax.get_ylim()[1] * .97,
        "Held-out test\n(not used in EDA)", va="top", fontsize=8, color="#5a5a55")
ax.set_title("PJME hourly load, 2002–2018 (daily summary)")
mw_axis(ax)
ax.legend(loc="upper left")
savefig(fig, "pjme_full_series.png")

# %% [markdown]
# ## Figure 2 — Long-run trend
# Trailing 365-day mean of daily load removes the annual cycle; dots are calendar-year means.

# %% 2. yearly trend
roll365 = daily["mean"].rolling(365, min_periods=365).mean()
annual = eda[eda.year.isin(full_years)].groupby("year")[TARGET_COL].mean()
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(roll365.index, roll365, color=BLUE, lw=1.6, label="Trailing 365-day mean")
ax.scatter(pd.to_datetime([f"{yy}-07-01" for yy in annual.index]), annual.values,
           color=ORANGE, s=28, zorder=3, label="Calendar-year mean")
ax.set_title("Long-run level of PJME load (annual cycle removed)")
mw_axis(ax)
ax.legend()
savefig(fig, "yearly_trend.png")

# %% 3. representative year
yr = daily.loc[str(REP_YEAR)]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.fill_between(yr.index, yr["min"], yr["max"], color=BLUE, alpha=.18, lw=0, label="Daily min–max")
ax.plot(yr.index, yr["mean"], color=BLUE, lw=1.2, label="Daily mean")
ax.set_title(f"Representative year: {REP_YEAR}")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
mw_axis(ax)
ax.legend()
savefig(fig, "representative_year.png")

# %% 4. representative month
mo = eda.loc[eda.period_start.dt.strftime("%Y-%m") == REP_MONTH]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(mo.period_start, mo[TARGET_COL], color=BLUE, lw=1)
for d in pd.date_range(mo.period_start.min(), mo.period_start.max(), freq="D"):
    if d.dayofweek == 5:
        ax.axvspan(d, d + pd.Timedelta(days=2), color=LIGHT, alpha=.5, lw=0)
ax.set_title(f"Representative month: {REP_MONTH} (hourly; shaded = weekends)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
mw_axis(ax)
savefig(fig, "representative_month.png")

# %% 5. representative weeks (winter vs summer: different daily shapes)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
for ax, start, lab, c in [(axes[0], REP_WEEK_WINTER, "Winter week", BLUE),
                          (axes[1], REP_WEEK_SUMMER, "Summer week", ORANGE)]:
    s0 = pd.Timestamp(start)
    wk = eda[(eda.period_start >= s0) & (eda.period_start < s0 + pd.Timedelta(days=7))]
    ax.plot(wk.period_start, wk[TARGET_COL], color=c, lw=1.4)
    ax.set_title(f"{lab}: {s0:%d %b %Y} (Mon) – {s0 + pd.Timedelta(days=6):%d %b}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
mw_axis(axes[0])
savefig(fig, "representative_week.png")

# %% [markdown]
# ## Figures 6–9 — Average profiles
# **Look for:** daily shape by season (one vs two peaks), weekday vs weekend gap,
# summer/winter peaks by month, holiday effect (justifies `is_holiday`).

# %% 6. average by hour, per season
section("3. FIGURES 6–12: PROFILES AND DISTRIBUTIONS")
prof = eda.groupby(["season", "hour"])[TARGET_COL].mean().unstack(0)
fig, ax = plt.subplots(figsize=(8, 4))
for s, c in SEASON_COLORS.items():
    ax.plot(prof.index, prof[s], color=c, lw=2, label=s, marker="o", ms=3)
ax.plot(prof.index, eda.groupby("hour")[TARGET_COL].mean(), color=GREY, ls="--", lw=1.2,
        label="All seasons")
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("Hour of day (hour-beginning)")
ax.set_title("Average load by hour of day")
mw_axis(ax)
ax.legend(ncol=2)
savefig(fig, "hourly_pattern.png")

# %% 7. average by day of week + holiday effect
dnames = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dday = eda.groupby("date").agg(load=(TARGET_COL, "mean"), dow=("dow", "first"),
                               hol=("is_holiday", "first"))
by_dow = dday[~dday.hol].groupby("dow")["load"].mean()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(dnames, by_dow.values, color=BLUE, width=.6, label="Non-holiday days")
hol_mean = dday[dday.hol]["load"].mean()
ax.bar(["Holiday"], [hol_mean], color=GREY, width=.6, label="Federal holidays")
ax.set_ylim(by_dow.min() * .85, by_dow.max() * 1.03)
ax.set_title("Average daily load by day of week (grey = federal holidays)")
mw_axis(ax)
savefig(fig, "weekday_pattern.png")

# holiday effect vs the SAME weekday one week before and after (controls for season)
hd = dday[dday.hol].copy()
nbr = pd.concat([dday["load"].reindex(hd.index - pd.Timedelta(days=7)).set_axis(hd.index),
                 dday["load"].reindex(hd.index + pd.Timedelta(days=7)).set_axis(hd.index)], axis=1)
hd["same_dow_pm7d_mean"] = nbr.mean(axis=1)
hd["pct_diff"] = 100 * (hd["load"] / hd["same_dow_pm7d_mean"] - 1)
hd["holiday"] = [USFederalHolidayCalendar().holidays(d, d, return_name=True).iloc[0]
                 for d in hd.index]
hol_tbl = (hd.groupby("holiday")["pct_diff"].agg(["mean", "std", "count"]).round(2)
             .sort_values("mean"))
print("Holiday daily load vs same weekday ±7 days (% difference):\n", hol_tbl.to_string())
savetable(hol_tbl.reset_index(), "eda_holiday_effect.csv")

# %% 8. average by month
by_month = eda.groupby("month")[TARGET_COL].mean()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(range(1, 13), by_month.values, color=BLUE, width=.65)
ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylim(by_month.min() * .85, by_month.max() * 1.03)
ax.set_title("Average load by month")
mw_axis(ax)
savefig(fig, "monthly_pattern.png")

# %% 9. yearly average and yearly peak (two panels — never two y-axes)
ann = eda[eda.year.isin(full_years)].groupby("year")[TARGET_COL].agg(["mean", "max", "min", "std"])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].bar(ann.index, ann["mean"], color=BLUE, width=.7)
axes[0].set_ylim(ann["mean"].min() * .9, ann["mean"].max() * 1.03)
axes[0].set_title("Annual mean load")
axes[1].bar(ann.index, ann["max"], color=ORANGE, width=.7)
axes[1].set_ylim(ann["max"].min() * .9, ann["max"].max() * 1.03)
axes[1].set_title("Annual peak hourly load")
for a in axes:
    mw_axis(a)
    a.set_xticks(ann.index[::2])
savefig(fig, "yearly_average.png")

# %% 10. histogram
q_lo, q_hi = y.quantile([EXTREME_Q_LOW, EXTREME_Q_HIGH])
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(y, bins=120, color=BLUE, alpha=.85)
for q, lab in [(q_lo, "P1"), (y.median(), "Median"), (q_hi, "P99")]:
    ax.axvline(q, color=GREY, ls="--", lw=1)
    ax.text(q, ax.get_ylim()[1] * .95, f" {lab}\n {q:,.0f}", fontsize=7, va="top")
ax.set_xlabel("Hourly load (MW)")
ax.set_ylabel("Hours")
ax.set_title(f"Distribution of hourly load (skewness {stats.skew(y):.2f})")
savefig(fig, "load_histogram.png")

# %% 11–12. boxplots
for col, labels, fname, title in [
        ("hour", [str(h) for h in range(24)], "boxplot_hour.png", "Load by hour of day"),
        ("month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
         "boxplot_month.png", "Load by month")]:
    groups = [eda.loc[eda[col] == k, TARGET_COL].values for k in sorted(eda[col].unique())]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.boxplot(groups, widths=.6, showfliers=True,
               flierprops=dict(marker=".", ms=1.5, alpha=.3, color=GREY),
               medianprops=dict(color=ORANGE, lw=1.5),
               boxprops=dict(color=BLUE), whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_title(f"{title} (whiskers 1.5×IQR; dots beyond are not 'anomalies')")
    mw_axis(ax)
    savefig(fig, fname)

# %% [markdown]
# ## Figures 13–16 — Rolling statistics (trailing windows)
# The 24 h mean removes the daily cycle; the 168 h mean also removes the weekly cycle.
# Rolling std shows whether variability changes over time (heteroscedasticity).

# %% 13–16. rolling mean / std
section("4. FIGURES 13–16: ROLLING STATISTICS")
roll = pd.DataFrame({
    "mean_24": y.rolling(24).mean(), "mean_168": y.rolling(168).mean(),
    "std_24": y.rolling(24).std(), "std_168": y.rolling(168).std()})
roll_d = roll.iloc[::24]                                     # one point per day for readability
xs = eda.period_start.iloc[::24]
for kind, fname, title in [("mean", "rolling_mean.png", "Rolling mean"),
                           ("std", "rolling_std.png", "Rolling standard deviation")]:
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for ax, w, c in [(axes[0], 24, BLUE), (axes[1], 168, ORANGE)]:
        ax.plot(xs, roll_d[f"{kind}_{w}"], color=c, lw=.7)
        ax.set_title(f"{title}, {w}-hour trailing window", loc="left")
        mw_axis(ax, "MW")
    savefig(fig, fname)

std_by_year = eda[eda.year.isin(full_years)].groupby("year").apply(
    lambda g: pd.Series({"mean": g[TARGET_COL].mean(), "std": g[TARGET_COL].std(),
                         "cv_pct": 100 * g[TARGET_COL].std() / g[TARGET_COL].mean(),
                         "mean_daily_range": (g.groupby("date")[TARGET_COL].max()
                                              - g.groupby("date")[TARGET_COL].min()).mean()}),
    include_groups=False).round(1)
print("Variability by year:\n", std_by_year.to_string())

# %% [markdown]
# ## Figures 17–18 — Autocorrelation and lag correlation
# **Look for:** peaks at 24 h and 168 h (daily/weekly memory) and the 365-day cycle in daily means.
# The lag-24 vs lag-1 correlation matters directly for our 24-hours-ahead forecasting decision.

# %% 17. ACF
section("5. FIGURES 17–18: AUTOCORRELATION")
acf_h = acf(y.values, nlags=ACF_MAX_LAG_H, fft=True)
acf_d = acf(daily["mean"].values, nlags=ACF_MAX_LAG_D, fft=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].vlines(range(len(acf_h)), 0, acf_h, color=BLUE, lw=.8)
for L in (24, 168, 336):
    axes[0].axvline(L, color=ORANGE, ls=":", lw=1)
    axes[0].text(L, 1.02, f"{L}h", fontsize=7, ha="center", color="#5a5a55")
axes[0].set_title("ACF of hourly load (lags in hours)")
axes[0].set_xlabel("Lag (hours)")
axes[1].vlines(range(len(acf_d)), 0, acf_d, color=BLUE, lw=.6)
for L in (182, 365, 730):
    axes[1].axvline(L, color=ORANGE, ls=":", lw=1)
    axes[1].text(L, 1.02, f"{L}d", fontsize=7, ha="center", color="#5a5a55")
axes[1].set_title("ACF of daily mean load (lags in days)")
axes[1].set_xlabel("Lag (days)")
for a in axes:
    a.axhline(0, color=GREY, lw=.8)
    a.set_ylim(-1, 1.1)
savefig(fig, "autocorrelation.png")
print("Hourly ACF at key lags:", {L: round(acf_h[L], 3) for L in (1, 12, 24, 48, 168, 336)})
print("Daily  ACF at key lags:", {L: round(acf_d[L], 3) for L in (1, 7, 182, 365, 730)})

# %% 18. lag correlation
lag_corr = pd.Series({L: y.corr(y.shift(L)) for L in LAGS_TO_CHECK}, name="pearson_r")
lag_corr.index.name = "lag_hours"
print("Correlation of y_t with y_(t-L):\n", lag_corr.round(4).to_string())
savetable(lag_corr.round(4).reset_index(), "eda_lag_correlation.csv")

fig = plt.figure(figsize=(14, 3.8))
gs = fig.add_gridspec(1, 4, width_ratios=[1.4, 1, 1, 1])
ax0 = fig.add_subplot(gs[0])
ax0.bar([str(L) for L in lag_corr.index], lag_corr.values, color=BLUE, width=.65)
ax0.set_ylim(min(0, lag_corr.min()) - .05, 1.02)
ax0.set_title("Pearson r with y(t−L)")
ax0.set_xlabel("Lag L (hours)")
ax0.tick_params(axis="x", labelrotation=45)
for i, L in enumerate((1, 24, 168)):
    ax = fig.add_subplot(gs[i + 1])
    pair = pd.concat([y.shift(L), y], axis=1).dropna()
    ax.hexbin(pair.iloc[:, 0], pair.iloc[:, 1], gridsize=60, cmap="Blues", mincnt=1, bins="log")
    ax.set_title(f"y(t) vs y(t−{L}),  r = {lag_corr[L]:.3f}")
    ax.set_xlabel(f"y(t−{L})")
    if i == 0:
        ax.set_ylabel("y(t)")
savefig(fig, "lag_correlation.png")

# %% [markdown]
# ## Figure 19 — Seasonal decomposition (MSTL)
# Classical STL handles ONE seasonal period; this series has three (24 h, 168 h, ~365 days),
# so MSTL (multiple STL) is used, at two resolutions:
# - hourly, one year, periods (24, 168) → daily + weekly components; annual shape goes to trend
# - daily means, 2002–2016, periods (7, 365) → weekly + annual components + long-run trend
#
# Seasonal strength (Wang, Smith & Hyndman): F = max(0, 1 − Var(R) / Var(S + R)); near 1 = strong.

# %% 19. MSTL
section("6. FIGURE 19: MSTL DECOMPOSITION")


def strength(seasonal, resid):
    return max(0.0, 1 - np.var(resid) / np.var(seasonal + resid))


def plot_mstl(res, title, fname, xfmt):
    comps = [("Observed", res.observed)] + [("Trend", res.trend)] + \
            [(f"Seasonal {c.split('_')[-1]}", res.seasonal[c]) for c in res.seasonal.columns] + \
            [("Residual", res.resid)]
    fig, axes = plt.subplots(len(comps), 1, figsize=(12, 1.6 * len(comps)), sharex=True)
    for ax, (lab, ser) in zip(axes, comps):
        ax.plot(ser.index, ser.values, color=GREY if lab == "Residual" else BLUE, lw=.5)
        ax.set_ylabel(lab, fontsize=8)
    axes[0].set_title(title)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(xfmt))
    savefig(fig, fname)


yh = eda.loc[eda.year == MSTL_HOURLY_YEAR].set_index("period_start")[TARGET_COL].asfreq("h")
res_h = MSTL(yh, periods=(24, 168)).fit()
plot_mstl(res_h, f"MSTL of hourly load, {MSTL_HOURLY_YEAR} (periods 24 h, 168 h)",
          "mstl_hourly.png", "%b")

yd = daily["mean"].asfreq("D")
res_d = MSTL(yd, periods=(7, 365)).fit()
plot_mstl(res_d, "MSTL of daily mean load, 2002–2016 (periods 7 d, 365 d)",
          "mstl_daily.png", "%Y")

strengths = pd.DataFrame([
    ("hourly", "daily (24 h)", strength(res_h.seasonal["seasonal_24"], res_h.resid)),
    ("hourly", "weekly (168 h)", strength(res_h.seasonal["seasonal_168"], res_h.resid)),
    ("daily", "weekly (7 d)", strength(res_d.seasonal["seasonal_7"], res_d.resid)),
    ("daily", "annual (365 d)", strength(res_d.seasonal["seasonal_365"], res_d.resid)),
    ("daily", "trend", max(0.0, 1 - np.var(res_d.resid) / np.var(res_d.trend + res_d.resid))),
], columns=["resolution", "component", "strength"]).round(3)
print("Component strength (0 = none, 1 = dominant):\n", strengths.to_string(index=False))
savetable(strengths, "eda_seasonal_strength.csv")

# %% [markdown]
# ## Extra figures — year × month heatmap and extreme-hour counts
# The heatmap shows whether particular months changed over the years (possible structural
# change — a hypothesis for Phase 8, not a conclusion). Extreme-hour counts use P1/P99 of the
# EDA period as a DESCRIPTIVE yardstick only; they are not anomaly thresholds.

# %% extras
section("7. EXTRA: STRUCTURE OVER YEARS AND EXTREMES")
hm = eda[eda.year.isin(full_years)].groupby(["year", "month"])[TARGET_COL].mean().unstack()
fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(hm.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.set_yticks(range(len(hm.index)), hm.index)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=.8)
cb.set_label("Mean load (MW)")
ax.set_title("Mean load by year and month")
savefig(fig, "year_month_heatmap.png")

ext = eda[eda.year.isin(full_years)].groupby("year")[TARGET_COL].agg(
    hours_above_P99=lambda s: int((s > q_hi).sum()),
    hours_below_P1=lambda s: int((s < q_lo).sum()))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharex=True)
axes[0].bar(ext.index, ext.hours_above_P99, color=ORANGE, width=.7)
axes[0].set_title(f"Hours above P99 ({q_hi:,.0f} MW)")
axes[1].bar(ext.index, ext.hours_below_P1, color=BLUE, width=.7)
axes[1].set_title(f"Hours below P1 ({q_lo:,.0f} MW)")
for a in axes:
    a.set_ylabel("Hours")
    a.set_xticks(ext.index[::2])
savefig(fig, "extremes_per_year.png")

top_days = daily["max"].nlargest(10).rename("daily_peak_MW").to_frame()
low_days = daily["min"].nsmallest(10).rename("daily_min_MW").to_frame()
print("Top-10 peak days:\n", top_days.to_string())
print("Lowest-10 days:\n", low_days.to_string())

# %% ------------------------------------------------------------------
# 8. FORMAL TESTS: TREND, VARIANCE, STATIONARITY
# ---------------------------------------------------------------------
# Trend: Theil–Sen slope + Mann–Kendall-type test (Kendall's tau vs year) on annual means.
# Stationarity: ADF (H0 = unit root) and KPSS (H0 = level-stationary) on DAILY means.
# Caution: these tests assume no deterministic seasonality; with a strong annual cycle the
# results describe "is the series stationary as it stands", not "is there drift".
section("8. FORMAL TESTS")
tests = []
for name, ser in [("annual_mean_MW", ann["mean"]), ("annual_peak_MW", ann["max"]),
                  ("annual_std_MW", std_by_year["std"]), ("annual_cv_pct", std_by_year["cv_pct"])]:
    yrs = np.array(ser.index, dtype=float)
    slope, icpt, lo, hi = stats.theilslopes(ser.values, yrs)
    tau, p = stats.kendalltau(yrs, ser.values)
    tests.append({"series": name, "theil_sen_slope_per_year": round(slope, 2),
                  "slope_95ci_low": round(lo, 2), "slope_95ci_high": round(hi, 2),
                  "kendall_tau": round(tau, 3), "p_value": round(p, 4), "n_years": len(ser)})
trend_tbl = pd.DataFrame(tests)
print("Trend tests on annual series (complete years only):\n", trend_tbl.to_string(index=False))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")                      # KPSS p-value table-bound warnings
    adf_stat, adf_p, *_ = adfuller(daily["mean"].values, autolag="AIC")
    kpss_stat, kpss_p, *_ = kpss(daily["mean"].values, regression="c", nlags="auto")
    kpss_t_stat, kpss_t_p, *_ = kpss(daily["mean"].values, regression="ct", nlags="auto")
stat_tbl = pd.DataFrame([
    ("ADF (H0: unit root)", adf_stat, adf_p),
    ("KPSS level (H0: level-stationary)", kpss_stat, kpss_p),
    ("KPSS trend (H0: trend-stationary)", kpss_t_stat, kpss_t_p)],
    columns=["test_on_daily_mean", "statistic", "p_value"]).round(4)
print("\nStationarity tests on daily mean load:\n", stat_tbl.to_string(index=False))
print("(KPSS p-values are bounded to [0.01, 0.10] by its lookup table.)")

savetable(trend_tbl, "eda_trend_tests.csv")
savetable(stat_tbl, "eda_stationarity_tests.csv")
savetable(std_by_year.reset_index(), "eda_variability_by_year.csv")
savetable(ann.round(1).reset_index(), "eda_annual_stats.csv")
savetable(ext.reset_index(), "eda_extremes_per_year.csv")
savetable(prof.round(1).reset_index(), "eda_hourly_profile_by_season.csv")

# %% ------------------------------------------------------------------
# 9. CONSOLE SUMMARY (numbers only — interpretation happens in review)
# ---------------------------------------------------------------------
section("9. PHASE 1 SUMMARY")
peak_hour = {s: int(prof[s].idxmax()) for s in prof.columns}
summary = pd.DataFrame([
    ("eda_window", f"{eda.period_start.min():%Y-%m-%d} → {eda.period_start.max():%Y-%m-%d}"),
    ("mean_MW", round(y.mean(), 1)), ("median_MW", round(y.median(), 1)),
    ("std_MW", round(y.std(), 1)), ("skewness", round(stats.skew(y), 3)),
    ("P1_MW", round(q_lo, 1)), ("P99_MW", round(q_hi, 1)),
    ("peak_month", int(by_month.idxmax())), ("lowest_month", int(by_month.idxmin())),
    ("peak_hour_by_season", peak_hour),
    ("weekday_mean_MW", round(by_dow.loc[0:4].mean(), 1)),
    ("weekend_mean_MW", round(by_dow.loc[5:6].mean(), 1)),
    ("weekend_vs_weekday_pct", round(100 * (by_dow.loc[5:6].mean() / by_dow.loc[0:4].mean() - 1), 2)),
    ("holiday_mean_MW", round(hol_mean, 1)),
    ("acf_lag1", round(acf_h[1], 3)), ("acf_lag24", round(acf_h[24], 3)),
    ("acf_lag168", round(acf_h[168], 3)), ("acf_daily_lag365", round(acf_d[365], 3)),
], columns=["metric", "value"])
print(summary.to_string(index=False))
savetable(summary.astype(str), "eda_summary.csv")
print("\nDone. Send back: the full console output + all figures listed above.")
