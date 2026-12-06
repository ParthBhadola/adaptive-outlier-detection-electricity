"""Run the whole pipeline in order with one command:  python run_all.py

Options:
  python run_all.py --from 06        start at a given step (e.g. after fixing an error in 06)
  python run_all.py --full           also re-run data prep (phase0, 02, 03, 04b, 04c, 04d, weather fetch)
  python run_all.py --seeds 2        quick run of Phase 7 with 2 injection seeds (default 10)

Each script's output is saved to logs/<script>.log. The run stops at the first error.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PREP = [
    "phase0.py",
    "02_eda.py",
    "03_feature_engineering.py",
    "04b_tda_parameter_selection.py",
    "04c_tda_exploration.py",
    "04d_topological_features.py",
    "fetch_pjme_weather.py",
]
MAIN = [
    "04_forecasting_baselines.py",
    "04e_topological_forecasting.py",
    "05_residual_analysis.py",
    "06_anomaly_detection.py",
    "07_synthetic_anomaly_evaluation.py",
    "08_drift_topology_analysis.py",
    "09_weather_integration.py",
    "10_drift_adaptation.py",
    "11_topological_early_warning.py",
    "12_generalization_ablation.py",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None, help="step prefix to start from, e.g. 06 or 04e")
    ap.add_argument("--full", action="store_true", help="also re-run data preparation scripts")
    ap.add_argument("--seeds", type=int, default=None, help="Phase 7 injection seeds (default 10)")
    args = ap.parse_args()

    steps = (PREP if args.full else []) + MAIN
    if args.start:
        idx = next((i for i, s in enumerate(steps) if s.startswith(args.start)), None)
        if idx is None:
            print(f"No step starts with '{args.start}'. Steps: {', '.join(steps)}")
            return 2
        steps = steps[idx:]

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"              # save figures without opening windows
    env["PYTHONIOENCODING"] = "utf-8"      # Windows console: allow symbols like ± and °
    if args.seeds:
        env["PHASE7_SEEDS"] = str(args.seeds)

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    t_all = time.time()
    for i, script in enumerate(steps, 1):
        if not (ROOT / script).exists():
            print(f"[{i}/{len(steps)}] {script}: file not found, stopping.")
            return 1
        log = log_dir / (Path(script).stem + ".log")
        print(f"[{i}/{len(steps)}] {script} ... ", end="", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([sys.executable, "-u", script], cwd=ROOT, env=env,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - t0) / 60
        if rc != 0:
            print(f"FAILED after {mins:.1f} min (see {log.relative_to(ROOT)})")
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            print("\n".join("    " + line for line in tail))
            print(f"\nFix the error, then resume with:  python run_all.py --from {script.split('_')[0]}")
            return rc
        print(f"done in {mins:.1f} min")
    print(f"\nAll {len(steps)} steps finished in {(time.time() - t_all) / 60:.1f} min. "
          f"Tables: results/tables, figures: results/figures, logs: logs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
