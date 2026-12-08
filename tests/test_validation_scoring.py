"""Phase 5 must score what the tool really returns, including INCONCLUSIVE and VT."""

import numpy as np

import ecg_phase5_validation as p5


def test_hybrid_predict_reports_the_shipped_outcome(make_model, monkeypatch):
    rule = iter(["Atrial Fibrillation", "Ventricular Tachycardia", "INCONCLUSIVE"])
    monkeypatch.setattr(p5, "classify_ecg", lambda f: {"diagnosis": next(rule)})
    model = make_model([0, 1, 2], [0.1, 0.3, 0.59])
    model.predict_proba = lambda X: np.tile([0.1, 0.31, 0.59], (len(X), 1))

    preds, _, shipped = p5.hybrid_predict(np.zeros((3, len(p5.FEATURE_KEYS))), model)

    assert preds.tolist() == [1, 2, 2]                        # forced choice
    assert shipped.tolist() == [1, p5.VT, p5.INCONCLUSIVE]    # 0.59 < 0.60


def test_shipped_stats_counts_inconclusive_as_not_detected():
    y       = np.array([0, 0, 0, 1, 1, 2])
    shipped = np.array([0, p5.INCONCLUSIVE, p5.VT, 1, p5.INCONCLUSIVE, 0])
    s = p5.shipped_stats(y, shipped)
    assert s["inconclusive_pct"] == 33.33
    assert s["accuracy_pct"] == 33.33
    assert s["accuracy_when_labelled_pct"] == 66.67
    assert s["sensitivity_pct"]["AFib"] == 50.0
    assert s["false_negative_rate"] == 33.33   # only the PVC read as Normal
    assert s["false_positive_rate"] == 33.33   # VT is an alarm, INCONCLUSIVE is not
