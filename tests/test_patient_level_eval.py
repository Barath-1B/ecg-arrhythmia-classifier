"""Patient-level evaluation in Phase 3/5 (no MIT-BIH data needed).

Covers the three things that make the reported numbers honest:
  * records 201 and 202 are mapped to ONE patient;
  * confidence intervals resample patients, not overlapping windows;
  * every tuned hyperparameter is chosen on training patients only, and no
    patient is ever on both sides of an outer fold.
"""

import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

import ecg_phase3
import ecg_phase5_validation as p5
from ecg_phase1 import FEATURE_KEYS


def test_records_201_and_202_are_one_patient():
    pats = ecg_phase3.record_to_patient([100, 201, 202, 203])
    assert pats.tolist() == [100, 201, 201, 203]


def test_bootstrap_resamples_patients_not_windows():
    # 20 patients, each 50 identical windows that are either all right or all
    # wrong. Window-level resampling would treat that as 1000 independent
    # samples (CI ~ +/-3 pts); the honest CI reflects only 20 patients.
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(20), 50)
    correct = np.repeat(rng.random(20) < 0.7, 50)
    y_true = np.zeros(len(patients), dtype=int)
    y_pred = np.where(correct, 0, 2)
    y_proba = np.zeros((len(patients), p5.N_CLASSES))
    y_proba[np.arange(len(patients)), y_pred] = 1.0

    boot = p5.patient_bootstrap(y_true, y_pred, y_proba, patients, n_iter=500)
    acc = boot["accuracy"]
    assert acc["value"] == pytest.approx(correct.mean())
    assert acc["ci_high"] - acc["ci_low"] > 0.25   # ~patient-level binomial width
    assert acc["n_defined"] == 500


def test_bootstrap_marks_undefined_class_metrics_nan():
    # Class 4 has a single patient, so it is absent from many draws: its
    # sensitivity must be NaN there (not 0) and excluded from the CI.
    patients = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_true   = np.array([0, 0, 0, 0, 1, 1, 4, 4])
    y_pred   = y_true.copy()
    y_proba  = np.eye(p5.N_CLASSES)[y_pred]
    boot = p5.patient_bootstrap(y_true, y_pred, y_proba, patients, n_iter=200)
    tachy = boot["Tachycardia.sensitivity"]
    assert tachy["value"] == 1.0
    assert 0 < tachy["n_defined"] < 200
    assert tachy["ci_low"] == 1.0


def test_train_model_cv_is_grouped_by_patient(monkeypatch):
    seen = {}

    class SpyGrid:
        def __init__(self, est, grid, cv, **kw):
            self.cv = cv
            self.best_estimator_ = est
            self.best_params_, self.best_score_ = {}, 0.0

        def fit(self, X, y, groups=None):
            seen["groups"] = groups
            for tr, te in self.cv.split(X, y, groups):
                assert not set(groups[tr]) & set(groups[te])
            return self

    monkeypatch.setattr(ecg_phase3, "GridSearchCV", SpyGrid)
    X = np.random.default_rng(0).random((60, 3))
    y = np.tile([0, 1, 2], 20)
    groups = np.repeat(np.arange(6), 10)
    ecg_phase3.train_model(X, y, groups=groups, verbose=False)
    assert seen["groups"] is not None


def test_run_phase5_nested_cv_is_patient_disjoint(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    records = [100, 101, 103, 105, 201, 202, 203, 205, 207, 208, 209, 210]
    rec_ids = np.repeat(records, 12)
    y = np.tile([0, 0, 0, 1, 1, 2, 2, 2, 0, 0, 1, 2], len(records))
    X = rng.random((len(y), len(FEATURE_KEYS)))
    data_path = tmp_path / "cache.npz"
    np.savez(data_path, X=X, y=y, record_ids=rec_ids)

    monkeypatch.setattr(p5, "DATASET_PATH", str(data_path))
    monkeypatch.setattr(p5, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "PLOTS_DIR", str(tmp_path))
    monkeypatch.setattr(p5, "REPORT_PATH", str(tmp_path / "r.txt"))
    monkeypatch.setattr(p5, "REPORT_JSON", str(tmp_path / "r.json"))
    monkeypatch.setattr(p5, "N_BOOTSTRAP", 50)

    # Rules never decide here, so every window exercises the ML fallback.
    monkeypatch.setattr(p5, "classify_ecg", lambda f: {"diagnosis": "INCONCLUSIVE"})

    tuned_on = []

    def fake_train(X_tr, y_tr, groups, verbose=True):
        tuned_on.append(set(np.asarray(groups).tolist()))
        return RandomForestClassifier(n_estimators=5, random_state=0).fit(X_tr, y_tr)

    monkeypatch.setattr(p5, "train_model", fake_train)
    p5.run_phase5()

    report = json.loads((tmp_path / "r.json").read_text())
    ev = report["evaluation"]
    assert ev["n_records"] == 12 and ev["n_patients"] == 11   # 201+202 merged
    assert len(tuned_on) == 5
    # 201 and 202 always land in the same fold
    for pats in tuned_on:
        assert 202 not in pats
    # each fold's tuning patients exclude that fold's scored patients
    all_pats = set(ecg_phase3.record_to_patient(records).tolist())
    scored = [all_pats - pats for pats in tuned_on]
    assert set().union(*scored) == all_pats
    for i in range(5):
        for j in range(i + 1, 5):
            assert not scored[i] & scored[j]
    assert "patient" in ev["ci_method"]
    assert set(report["overall_ci"]) >= {"accuracy", "roc_auc", "fnr", "fpr"}
