# Adaptive Outlier Detection for Early Warning of Extreme Events in Non-Stationary Electricity Demand Time Series

B.Tech CSE (Data Science) research implementation on **PJME hourly electricity demand** (`2002–2018`), evaluating whether causal **Topological Data Analysis (TDA)** representations provide complementary predictive and structural information beyond conventional load-based time-series features for day-ahead forecasting, anomaly monitoring, and drift analysis.

> **Research scope:** Complete end-to-end implementation of **Phases 0 through 8** (including TDA branch **4B–4E**) and **FINAL Phases 9 through 12** (weather integration, drift adaptation, true future extreme-event early warning, and PJMW generalization).

---

## Architecture

```text
PJME Hourly Demand (PJME_hourly.csv)
  ↓
Phase 0: Audit & Cleaning (phase0.py / 01_data_audit.py)
  ↓
Phase 1: Exploratory Data Analysis (02_eda.py)
  ↓
Phase 2: Causal Conventional Features (03_feature_engineering.py) ──────────┐
                                                                            │
Historical Load [y_{t-24-W+1}, ..., y_{t-24}]                               │
  ↓                                                                         │
Phase 4B: Delay & Dimension Selection (04b_tda_parameter_selection.py)      │
  ↓                                                                         │
Phase 4C: Delay Embedding & PH Exploration (04c_tda_exploration.py)         │
  ↓                                                                         │
Phase 4D: Causal Topological Features (04d_topological_features.py) ────────┤
                                                                            ↓
Phase 3–4 & 4E: Chronological Split & Controlled Ablation (04 / 04e)
  ↓  (Frozen gbm_h24_compact selected; TDA did not improve H24 point MAE)
Phase 5: Residual Analysis (05_residual_analysis.py)
  ↓
Phase 6: Residual Anomaly Detectors & Topological Change Scores (06_anomaly_detection.py)
  ↓
Phase 7: Controlled Synthetic Anomaly Evaluation (07_synthetic_anomaly_evaluation.py)
  ↓
Phase 8: Offline PELT & Online Page-Hinkley Drift Analysis (08_drift_topology_analysis.py)
  ↓
FINAL Stage:
  ├── 09_weather_integration.py (Load vs Weather vs TDA Ablation; Open-Meteo ERA5)
  ├── 10_drift_adaptation.py (Static vs Periodic vs Residual/Topology PH Retraining)
  ├── 11_topological_early_warning.py (RQ3/H4 Future Extreme-Event Early Warning)
  └── 12_generalization_ablation.py (Frozen Protocol Generalization to PJMW)
```

---

## Chronological Split & Leakage Controls

| Split | `period_start` (`Datetime - 1h`) | Rows | Non-imputed `eval_ok` | Role |
|---|---|---:|---:|---|
| **Train** | `2002-01-15` $\to$ `2014-12-31` | `113,616` (`113,593` post-TDA warm-up) | `113,589` | Model fitting; ACF/AMI/FNN TDA parameter selection |
| **Validation** | `2015-01-01` $\to$ `2016-12-31` | `17,544` | `17,540` | Model selection, TDA ablation, anomaly threshold calibration (`P99`) |
| **Test (held out)** | `2017-01-01` $\to$ `2018-08-02` | `13,896` | `13,893` | Never used for tuning or model choice. **Reported in Phases 5, 6, 8–12**, so it is no longer a single-use hold-out: treat Phase 5 (frozen model) as the primary test number and every other test comparison as exploratory |

**Key leakage controls:**
1. **H24 horizon boundary:** Every forecasting feature (conventional and TDA) for target $y_t$ uses load observations strictly $\le t - 24\text{h}$.
2. **Automated perturbation audits:** Both [fe_leakage_audit.csv](results/tables/fe_leakage_audit.csv) (7 checks) and [tda_leakage_audit.csv](results/tables/tda_leakage_audit.csv) (6 checks) corrupt future load $> c$ and verify all targets $\le c + 24\text{h}$ remain bitwise identical while later targets change.
3. **Imputed / duplicate-averaged exclusions:** 30 short-gap interpolated hours and 4 fall-DST averaged duplicate hours are retained for grid continuity but excluded (`eval_ok = False`) from forecast metrics, residual calibration, and synthetic anomaly injection.
4. **Offline vs. online distinction:** PELT in Phase 8 is explicitly flagged as an offline retrospective changepoint method, whereas Page-Hinkley operates strictly sequentially.
5. **One frozen model:** every gradient-boosting fit uses `early_stopping=False` (scikit-learn's default holds out a random, shuffled 10 % of training rows) and Phase 5 loads the exact Phase 4 model instead of refitting it.
6. **Retraining cutoff (Phase 10):** a model used from day $D$ is trained only on targets with `period_start < D - 24h`.

---

## Phase-by-Phase Pipeline Summary

| Phase | Script | Purpose | Input | Method | Key Output | Scientific Justification |
|---|---|---|---|---|---|---|
| **0** | `phase0.py` / `01_data_audit.py` | Data audit & grid regularity | `PJME_hourly.csv` | Sort, average 4 fall-DST duplicates, interpolate $\le 3\text{h}$ gaps, flag 1 spike | `data/processed/pjme_clean.csv` (`145,392` rows) | Preserves 24h grid without modifying raw data (`MD5` verified) |
| **1** | `02_eda.py` | Structure & seasonality | `pjme_clean.csv` (`< 2017`) | MSTL, ACF, holiday diff, Theil–Sen, ADF/KPSS | `eda_*.csv`, `figure2/*.png` | Establishes daily/weekly/annual cycles & holiday effects |
| **2** | `03_feature_engineering.py` | Causal H24 & H1 features | `pjme_clean.csv` | Calendar (16) + shifted lags/rolling stats + perturbation audit | `pjme_features.csv.gz` (`145,392 x 51`), `fe_leakage_audit.csv` | Proves zero future-target leakage before modeling |
| **3–4** | `04_forecasting_baselines.py` | Split & baselines | `pjme_features.csv.gz` | Naive, Ridge, `HistGradientBoostingRegressor` + DM tests + 2011–2016 backtest | `forecast_results.csv`, `model_selection.json` | Selects `gbm_h24_compact` (`23` feats, `depth=4`) |
| **4B** | `04b_tda_parameter_selection.py` | Justify $\tau, m, W$, norm | `pjme_clean.csv` (Train only) | ACF (`1/e=7h`), AMI (`min=14h`), FNN + Cao (`m=5`), window scale check | `tda_delay_candidates.csv`, `tda_embedding_dimension_candidates.csv` | Grounds Takens parameters in train-only diagnostics |
| **4C** | `04c_tda_exploration.py` | Visual & PH validation | `pjme_clean.csv` (`< 2017`) | 2D/3D Takens plots, `ripser` ($H_0, H_1$), `persim` landscapes (raw vs z-score) | `tda_exploration_examples.csv`, `tda_embedding_*.png`, `persistence_*.png` | Verifies $\tau=14$ unfolds diurnal loops; z-score isolates shape from $\sigma_W$ |
| **4D** | `04d_topological_features.py` | Causal TDA time series | `pjme_clean.csv` | Parallel VR PH (`W=336, tau=14, m=5, zscore, stride=6h`), causal map $u \le t-24$ | `pjme_topological_features.csv.gz` (`145,392 x 22`), `tda_leakage_audit.csv` | Guarantees H24 causality across all `24,177` PH windows |
| **4E** | `04e_topological_forecasting.py` | RQ1 controlled ablation | Conv + TDA features (Train/Val) | Equal-budget H24 GBM/Ridge ablation, DM tests, permutation importance, sensitivity | `topological_forecast_results.csv`, `topology_ablation.csv`, `tda_parameter_sensitivity.csv` | Tests whether causal TDA adds incremental H24 accuracy |
| **5** | `05_residual_analysis.py` | Residual diagnostics | `pjme_features.csv.gz` | Frozen `gbm_h24_compact` errors ($e_t = y_t - \hat{y}_t$) on val & single test eval | `residuals_h24.csv.gz`, `phase5_frozen_test_evaluation.csv`, `phase5_*.png` | Separates forecast error behavior from anomaly labels |
| **6** | `06_anomaly_detection.py` | Residual vs TDA detectors | `residuals_h24.csv.gz`, `pjme_clean.csv` | 6 residual detectors + consecutive $H_1$ Wasserstein / landscape $L_2$ / multivar Z | `phase6_detector_comparison.csv`, `topology_change_score.png` | Tests orthogonality of topological change vs pointwise error |
| **7** | `07_synthetic_anomaly_evaluation.py` | Synthetic anomaly benchmark | Validation copy (`2015–2016`) | 30 episodes (5 types $\times$ 3 magnitudes), Precision/Recall/F1/PR-AUC/MCC/Delay | `topology_anomaly_results.csv`, `phase7_synthetic_anomaly_evaluation.png` | Benchmarks point vs structural sensitivity without label leakage |
| **8** | `08_drift_topology_analysis.py` | Multi-year drift comparison | `2011–2018` OOS series | Offline PELT + Online Page-Hinkley on load, OOS residuals, & TDA series | `topology_drift_results.csv`, `phase8_drift_topology_comparison.png` | Compares persistent structural drift across representations |
| **9** | `fetch_pjme_weather.py`, `09_weather_integration.py` | Weather + TDA ablation | Open-Meteo ERA5 (Phila, Newark, Baltimore) + load/TDA | Causal $\le t-24\text{h}$, simulated-forecast (2 °C error) and target-hour ORACLE (upper bound) weather (`temp`, `RH`, `dew`, `wind`, `precip`, `HDD`, `CDD`) | `pjme_weather_hourly.csv.gz`, `phase9_weather_ablation.csv`, `phase9_weather_integration.png` | Tests whether TDA remains informative after weather explains demand variation |
| **10** | `10_drift_adaptation.py` | Drift adaptation benchmark | `2002–2018` features & TDA | Static vs yearly expanding vs 5y sliding vs residual/topology PH triggers | `phase10_drift_adaptation_results.csv`, `phase10_drift_adaptation.png` | Tests selective retraining & expanding vs sliding memory |
| **11** | `11_topological_early_warning.py` | RQ3 / H4 early warning | `pjme_clean.csv` + TDA at $t$ | $P(E_{t+h}=1 \mid X_t)$ for $E_{t+h} = I(y_{t+h} > Q_{0.99}^{\text{train}})$, $h \in \{1,6,12,24\}$ | `phase11_early_warning_results.csv`, `phase11_early_warning.png` | Genuine future extreme-event prediction & calibration |
| **12** | `12_generalization_ablation.py` | PJMW generalization | `PJMW_hourly.csv` | Frozen PJME cleaning, H24 + TDA (`W=336, tau=14, m=5`), forecast & EW | `phase12_pjmw_generalization.csv`, `phase12_pjmw_generalization.png` | Out-of-zone validation without parameter redesign |

---

## Experimental Findings (Honest Summary)

1. **RQ1 / H1 (Day-Ahead Forecasting):** **Not supported.** On `2015–2016` validation (`17,540` `eval_ok` hours, rows shared by all models), `gbm_conv_compact` achieves **MAE `1651.77 MW`** ($R^2 = 0.8841$), whereas `gbm_hybrid_compact` (`Conv + 13 TDA`) degrades to **MAE `1704.36 MW`** ($\Delta = +52.6\text{ MW}$, Diebold–Mariano $p = 2.0 \times 10^{-4}$). Every TDA sub-group makes it worse (`+H0` `+29.8`, `+H1 summary` `+44.8`, `+landscapes` `+30.8 MW`, all p < 0.03), and Ridge gains nothing from TDA (`1776.2` vs `1778.2 MW`, p = 0.55). Parameter sensitivity: `W=168` `+43.4 MW` (p = 0.007) and primary `W=336` `+48.8 MW` (p = 0.001) after the fix; `W=672`, `tau=6`, `m=4` and raw scaling were all worse in the pre-fix run and are refreshed when `04e_topological_forecasting.py` is re-run.
2. **Frozen Test Evaluation (Phase 5, primary test number):** the frozen Phase 4 `gbm_h24_compact` model goes from validation MAE `1648.84 MW` ($R^2 = 0.8841$) to **test MAE `1861.58 MW`** ($R^2 = 0.8335$, `13,893` `eval_ok` hours).
3. **Anomaly & Structural-Change Signals (Phases 6–7):** Real data has no anomaly labels, so Phase 6 only describes alert rates; with CUSUM now started at validation and run on the bias-adjusted residual, its test alert rate falls from `3.79 %` to `1.70 %` (calibrated 1 %). On labelled synthetic anomalies (Phase 7, now calibrated out-of-sample by year, forecast echoes excluded, repeated seeds), residual detectors clearly beat topology. Over 10 seeds x 2 folds (20 runs, 300 injected episodes per detector): PR-AUC `0.62` Isolation Forest (event recall `0.81`, 95 % CI `0.77–0.85`), `0.55` Static Z, `0.54` Rolling MAD, `0.43` Rolling Z, versus `0.15` Topology (Multivar Z) and `0.06` Topology (Landscape L2, on a common grid). Residual detectors run at about `6–7` false alarms per month. Adding topology to Rolling MAD lowers PR-AUC (`0.54 -> 0.37`) and raises false alarms from `6.2` to `15.6` per month. Static Z matches or beats Rolling Z/MAD, so adaptive thresholds have not shown an advantage (RQ2 open).
4. **Drift Analysis (Phase 8, deseasonalised):** All daily series are deseasonalised (annual Fourier + weekday + holiday regression fitted on 2011–2014) before change-point detection. **PELT finds no persistent mean shift in any series** (load, OOS residual, OOS MAE, TDA). Page-Hinkley, with its threshold calibrated to give zero alarms in 2011–2014, raises 0–5 alarms per series (2 on load, 3 on OOS MAE, none on three of four TDA summaries). With one consistent yearly walk-forward protocol, OOS daily MAE is `1587 MW` (2011–14), `1638 MW` (2015–16) and `1855 MW` (2017–18): 2017–18 is harder to forecast even for freshly retrained models, but no abrupt change point supports calling this concept drift. The earlier "seasonal" change points were artefacts of running PELT/Page-Hinkley on raw seasonal series.
5. **Weather Integration (Phase 9):** Causal weather $\le t-24\text{h}$ improves MAE (`1651.8 -> 1565.0 MW` Val, `1876.8 -> 1765.9 MW` Test, $p < 2 \times 10^{-9}$). Target-hour weather with **simulated 2 °C forecast error** gives `1106.4 MW` Val / `1231.2 MW` Test. Target-hour **oracle** weather (observed ERA5 = perfect forecast) gives `763.9 MW` Val / `881.2 MW` Test: this is an **upper bound only** and must not be quoted as achievable. Adding TDA hurts with causal weather (`+44.8` Val, `+68.4 MW` Test) and with simulated-forecast weather (`+24.6` Val, `+32.8 MW` Test), and is not significant with oracle weather (p = 0.43 Val, 0.12 Test); topology's share of permutation importance is `0.79 %`.
6. **Drift Adaptation (Phase 10):** No retraining strategy significantly beats the static frozen model on 2017–18 test. Yearly expanding retraining: `1851.3` vs `1861.6 MW` ($\Delta = -10.2$, DM p = 0.41); quarterly expanding `-12.8 MW` (p = 0.27); residual-PH expanding `-11.1 MW` (p = 0.35); topology-PH expanding `+4.4 MW` (p = 0.76). Every 5-year sliding-window variant is worse (`+60` to `+84 MW`), so discarding older history hurts regardless of the trigger. (The earlier "significant −33 MW" result came from the random early-stopping holdout and the 1-day training cutoff leak.)
7. **True Early Warning (Phase 11):** **TDA not supported.** With lead time now measured to episode onset, Conv+TDA never beats Conv: one-week block-bootstrap 95 % CIs for the test PR-AUC gain all include 0 (e.g. 24 h GBM `0.3386 -> 0.3392`, CI `[-0.067, +0.053]`; 24 h logistic `0.4647 -> 0.4657`, CI `[-0.021, +0.018]`). At 24 h the logistic model (PR-AUC `0.465`) beats the naive same-hour-yesterday score (`0.387`); the GBM classifier (`0.339`) does not. Only 12 extreme episodes fall in the test period, so all event-level numbers are uncertain.
8. **PJMW Generalization (Phase 12):** After replacing the 487 MW reading and applying the Phase 0 spike rule, `gbm_conv_compact` beats `gbm_hybrid_compact` on both Val (`293.5` vs `300.8 MW`, DM p = 0.016) and Test (`318.5` vs `337.4 MW`, DM p < 0.0001), so topology hurts in a second region too. For day-ahead extreme-hour classification, the naive lag-24 score (PR-AUC `0.501`) beats both GBM classifiers (`0.280` Conv, `0.238` Conv+TDA), so that classifier set-up needs rework before any claim.

---

## Reproducibility

Windows (from the project folder, with the virtual environment activated: `.venv\Scripts\activate`):

```bash
python phase0.py
python 02_eda.py
python 03_feature_engineering.py
python 04_forecasting_baselines.py
python 04b_tda_parameter_selection.py
python 04c_tda_exploration.py
python 04d_topological_features.py
python 04e_topological_forecasting.py
python 05_residual_analysis.py
python 06_anomaly_detection.py
python 07_synthetic_anomaly_evaluation.py
python 08_drift_topology_analysis.py
python fetch_pjme_weather.py
python 09_weather_integration.py
python 10_drift_adaptation.py
python 11_topological_early_warning.py
python 12_generalization_ablation.py
```

Run order matters: Phase 5 loads the model saved by Phase 4, and Phases 7 and 10 load the Phase 5 copy. Phase 7 defaults to 10 injection seeds (set the environment variable `PHASE7_SEEDS` to change this).

Dependencies are pinned in `requirements.txt` (`Python 3.13`, `ripser==0.6.15`, `persim==0.4.3`, `scikit-learn==1.9.1`, `statsmodels==0.15.0`, `scipy==1.18.1`, `pandas==3.1.2`, `numpy==2.5.5`).

## Dashboard

After the pipeline has run, start the dashboard with `run_dashboard.bat` (or `streamlit run dashboard.py`). It opens at `http://localhost:8501` and reads only the files the pipeline writes (`results/tables`, `results/figures`, `data/processed`), so it always shows your latest run. Pages: overview, forecasting (actual vs forecast explorer), live outlier detection (pick a detector and dates, see flagged hours), synthetic anomaly benchmark, topology extension (with vs without topology for every task), drift and retraining, weather, early warning, data and leakage checks, and all figures.
