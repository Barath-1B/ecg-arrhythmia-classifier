# -*- coding: utf-8 -*-
"""
ECG Monitor - does AD8232 augmentation help? (before / after)
=============================================================
Scores the deployed decision path (Phase 2 rules first, ML fallback) on
MIT-BIH windows passed through the simulated AD8232 + UNO chain, against the
cardiologist annotations, with record-level 5-fold cross-validation.

Two arms share the same folds and hyperparameters and differ only in the ML
training rows:

  before : original MIT-BIH windows only (the model before augmentation)
  after  : original windows + their AD8232-simulated copies

Unlike ecg_afe_check.py (agreement between two versions of a signal), this
measures accuracy against annotations. It is still a simulation: no electrode
noise, motion or mains interference, and the filter is an approximation.

Run after Phase 3 (needs the dataset cache with AD8232 rows):

    python src/ecg_ad8232_eval.py
"""

import json
import os
import sys

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from ecg_phase3 import ML_CLASSES, VARIANT_AD8232, VARIANT_ORIGINAL
from ecg_phase5_validation import (
    CLASSES,
    DATASET_PATH,
    INCONCLUSIVE,
    MODEL_PATH,
    hybrid_predict,
)

REPORT_PATH = os.path.join(ROOT, "outputs", "reports", "ecg_ad8232_eval.json")
SEEDS       = (42, 43, 44, 45, 46)   # fold shuffles; 42 is the headline
AFIB        = CLASSES.index("AFib")
NORMAL      = CLASSES.index("Normal")
ARMS        = ("before", "after")
VARIANT_NAMES = {VARIANT_ORIGINAL: "original", VARIANT_AD8232: "ad8232"}


def _pct(num: int, den: int):
    return round(100.0 * num / den, 1) if den else None


def _score(y: np.ndarray, pred: np.ndarray, shipped: np.ndarray) -> dict:
    """AFib-focused metrics. `pred` forces a class; `shipped` may be INCONCLUSIVE."""
    afib, normal = y == AFIB, y == NORMAL
    called = pred == AFIB
    return {
        "windows"                 : int(len(y)),
        "afib_windows"            : int(afib.sum()),
        "afib_recall_pct"         : _pct(int((called & afib).sum()), int(afib.sum())),
        "afib_recall_as_shipped_pct": _pct(int((shipped[afib] == AFIB).sum()), int(afib.sum())),
        "afib_precision_pct"      : _pct(int((called & afib).sum()), int(called.sum())),
        "afib_false_alarm_on_normal_pct": _pct(int((called & normal).sum()), int(normal.sum())),
        "inconclusive_on_afib_pct": _pct(int((shipped[afib] == INCONCLUSIVE).sum()),
                                         int(afib.sum())),
        "accuracy_pct"            : _pct(int((pred == y).sum()), len(y)),
        "recall_pct"              : {CLASSES[c]: _pct(int(((pred == c) & (y == c)).sum()),
                                                      int((y == c).sum()))
                                     for c in range(len(CLASSES)) if (y == c).any()},
    }


def cross_validate(X, y, groups, variants, base_model, seed: int) -> dict:
    """Out-of-fold predictions for both arms, scored separately per variant."""
    pred = {a: np.full(len(y), -1) for a in ARMS}
    ship = {a: np.full(len(y), INCONCLUSIVE) for a in ARMS}
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    # Folds are drawn on the original rows' records, so both arms and both
    # variants see exactly the same record split.
    for tr, te in sgkf.split(X, y, groups=groups):
        ml = np.isin(y[tr], ML_CLASSES)
        train_rows = {"before": ml & (variants[tr] == VARIANT_ORIGINAL), "after": ml}
        for arm in ARMS:
            clf = clone(base_model).fit(X[tr][train_rows[arm]], y[tr][train_rows[arm]])
            p, _, s = hybrid_predict(X[te], clf)
            pred[arm][te], ship[arm][te] = p, s
    return {arm: {VARIANT_NAMES[v]: _score(y[variants == v], pred[arm][variants == v],
                                           ship[arm][variants == v])
                  for v in VARIANT_NAMES}
            for arm in ARMS}


def run_eval() -> dict:
    data = np.load(DATASET_PATH)
    if "variants" not in data.files or not (data["variants"] == VARIANT_AD8232).any():
        raise SystemExit("Dataset cache has no AD8232 rows. Rebuild it: "
                         "python run_all.py --phase 3")
    X, y, groups, variants = data["X"], data["y"], data["record_ids"], data["variants"]
    base = joblib.load(MODEL_PATH)
    base.set_params(n_jobs=-1)

    runs = {}
    for seed in SEEDS:
        print(f"  seed {seed} ...")
        runs[seed] = cross_validate(X, y, groups, variants, base, seed)

    def spread(arm, variant, key):
        vals = [runs[s][arm][variant][key] for s in SEEDS]
        return {"min": min(vals), "max": max(vals),
                "mean": round(float(np.mean(vals)), 1)}

    headline = runs[SEEDS[0]]
    return {
        "_note": (
            "SIMULATION. Record-level 5-fold CV of the deployed decision path "
            "(rules first, ML fallback), scored against MIT-BIH annotations. "
            "'ad8232' windows are the same windows passed through the software "
            "AD8232 + UNO chain in src/ecg_ad8232.py. 'before' trains the ML on "
            "original windows only; 'after' adds the AD8232-simulated copies. "
            "Both arms use the same folds and hyperparameters. recall_pct forces "
            "a class on every window; *_as_shipped counts INCONCLUSIVE as missed. "
            "Windows overlap by 50% and folds are grouped by record, not person."
        ),
        "seed": SEEDS[0],
        "results": headline,
        "afib_recall_pct_across_seeds": {
            arm: {VARIANT_NAMES[v]: spread(arm, VARIANT_NAMES[v], "afib_recall_pct")
                  for v in VARIANT_NAMES}
            for arm in ARMS
        },
        "seeds": list(SEEDS),
    }


if __name__ == "__main__":
    result = run_eval()
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"  Saved -> {REPORT_PATH}")
