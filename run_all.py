# -*- coding: utf-8 -*-
"""
ECG Arrhythmia Monitor - Master Runner
=======================================
Executes the full pipeline in order:

  Phase 1 -- Data loading, R-peak detection, feature extraction
  Phase 2 -- Clinical decision-rule classifier (synthetic test cases)
  Phase 3 -- Random Forest training & validation (saves the deployed model)
  Phase 5 -- Validation report (not a regulatory submission)
  ad8232  -- AD8232 simulation agreement check + before/after AFib evaluation
             (optional: add --with-ad8232, or run it alone with --phase ad8232)

There is no Phase 4: the production analyzer (src/ecg_analyzer.py) plays that role.

Usage
-----
    python run_all.py                     # phases 1, 2, 3, 5 (build dataset from scratch)
    python run_all.py --with-ad8232       # ... then the AD8232 reports
    python run_all.py --skip-build        # reuse data/ecg_dataset_cache.npz in Phase 3
    python run_all.py --phase 3 --skip-build
    python run_all.py --phase ad8232

After Phase 3, analyse any ECG CSV with the trained model:

    python src/ecg_analyzer.py <your_ecg.csv> --patient-id P001

Output files
------------
  data/ecg_dataset_cache.npz                        -- feature matrix (gitignored)
  models/ecg_model.joblib                           -- deployed Random Forest
  outputs/plots/ecg_record100_rpeaks.png            -- Phase 1 ECG plot
  outputs/plots/ecg_phase1_features.png             -- Phase 1 feature summary
  outputs/plots/ecg_phase3_{confusion,roc,importance}.png
  outputs/reports/ecg_phase3_metrics.json           -- single-split dev metrics
  outputs/reports/ecg_clinical_validation_report.{txt,json}  -- Phase 5 report
  outputs/plots/ecg_phase5_metrics.png              -- Phase 5 CI bar chart
  outputs/reports/ecg_ad8232_simulation.json        -- AD8232 agreement check
  outputs/reports/ecg_ad8232_eval.json              -- AD8232 before/after AFib

Retrain once, on master, after merging any change that affects training, and
commit the regenerated model and outputs in one commit (see README).
"""

import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

PHASES = ("1", "2", "3", "5", "ad8232")


def run_phase(name: str, skip_build: bool = False):
    print(f"\n{'#'*68}")
    print(f"#  PHASE {name}")
    print(f"{'#'*68}")
    t0 = time.time()

    if name == "1":
        from ecg_phase1 import run_phase1
        run_phase1()

    elif name == "2":
        from ecg_phase2 import run_phase2
        run_phase2()

    elif name == "3":
        from ecg_phase3 import run_phase3
        run_phase3(skip_build=skip_build)

    elif name == "5":
        from ecg_phase5_validation import run_phase5
        run_phase5()

    elif name == "ad8232":
        import ecg_ad8232_eval
        import ecg_afe_check
        ecg_afe_check.main()
        ecg_ad8232_eval.main()

    elapsed = time.time() - t0
    print(f"\n  Phase {name} finished in {elapsed:.1f} s")


def main():
    parser = argparse.ArgumentParser(description="ECG Monitor -- master runner")
    parser.add_argument("--phase", choices=PHASES, default=None,
                        help="Run a single phase. Default: 1, 2, 3, 5.")
    parser.add_argument("--with-ad8232", action="store_true",
                        help="After the default phases, also regenerate the AD8232 reports")
    parser.add_argument("--skip-build",  action="store_true",
                        help="Phase 3: load cached dataset instead of rebuilding")
    args = parser.parse_args()

    os.chdir(_ROOT)

    if args.phase:
        phases = [args.phase]
    else:
        phases = ["1", "2", "3", "5"] + (["ad8232"] if args.with_ad8232 else [])
    for phase in phases:
        run_phase(phase, skip_build=args.skip_build)

    print(f"\n{'='*68}")
    print("  All requested phases complete.")
    print("  Model: models/ecg_model.joblib")
    print("  Run the analyzer:")
    print("    python src/ecg_analyzer.py <ecg_file.csv> --patient-id P001")
    print(f"{'='*68}\n")


if __name__ == "__main__":
    main()
