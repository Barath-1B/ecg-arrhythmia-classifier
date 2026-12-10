# -*- coding: utf-8 -*-
"""
ECG Monitor - Phase 5: Clinical Validation Report
==============================================================
Generates a Clinical Validation Summary for this research/screening
prototype. This device is NOT FDA cleared and the report is not a
regulatory submission; the format is FDA-510(k)-inspired only.

The report covers:
  - Per-class performance metrics with 95 % bootstrap CIs
  - Confusion matrix (5 × 5)
  - Failure analysis (most-confused pairs, systematic biases)
  - Clinical safety statistics (false negative/positive rates,
    dangerous misclassification check)
  - Device limitations and disclaimers

Run AFTER Phase 3 has trained the model and generated the test split.
Requires:  ecg_model.joblib  (trained RF)
           ecg_dataset_cache.npz  (feature matrix + labels)
"""

import datetime
import json
import os
import sys
import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

_HERE        = os.path.dirname(os.path.abspath(__file__))
ROOT         = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

# Reuse the exact deployed decision logic rather than re-deriving it here.
from ecg_analyzer import CONFIDENCE_THRESHOLD, _canonical_diagnosis
from ecg_phase1 import FEATURE_KEYS
from ecg_phase2 import classify_ecg
from ecg_phase3 import ML_CLASSES, VARIANT_ORIGINAL, record_to_patient, train_model

CLASSES      = ["Normal", "AFib", "PVC", "Bradycardia", "Tachycardia"]
N_CLASSES    = len(CLASSES)
# Classes the ML sub-model predicts (Normal/AFib/PVC). Bradycardia/Tachycardia
# are rule-owned (see ecg_phase3.ML_CLASSES).
RATE_CLASSES = tuple(c for c in range(N_CLASSES) if c not in ML_CLASSES)  # (3, 4)
RANDOM_STATE = 42
N_BOOTSTRAP  = 2000   # iterations for 95 % CI

# Known ways these figures can flatter the system; printed in both reports.
OPTIMISM_NOTES = [
    "Slightly optimistic: the P-wave baseline and threshold were chosen on MIT-BIH itself",
]

PLOTS_DIR    = os.path.join(ROOT, "outputs", "plots")
REPORTS_DIR  = os.path.join(ROOT, "outputs", "reports")
MODEL_PATH   = os.path.join(ROOT, "models",  "ecg_model.joblib")
DATASET_PATH = os.path.join(ROOT, "data",    "ecg_dataset_cache.npz")
REPORT_PATH  = os.path.join(REPORTS_DIR, "ecg_clinical_validation_report.txt")
REPORT_JSON  = os.path.join(REPORTS_DIR, "ecg_clinical_validation_report.json")


# =============================================================================
# 0. HYBRID PREDICTOR (what actually ships)
# =============================================================================

# Non-class outcomes in the `shipped` array returned by hybrid_predict
INCONCLUSIVE, VT = -1, -2


def hybrid_predict(X: np.ndarray, clf) -> tuple:
    """
    Predict class indices with the DEPLOYED decision path (predict_combined),
    operating on cached feature vectors instead of raw signals.

    Rules first (Phase 2): if they emit a canonical 5-class diagnosis
    (Normal/AFib/Bradycardia/Tachycardia), use it. PVC and rule-INCONCLUSIVE
    windows fall through to the ML sub-model (`clf`, trained on ML_CLASSES).

    Note on scoring: the shipped tool may return "INCONCLUSIVE" when both the
    rules abstain and ML confidence < CONFIDENCE_THRESHOLD. For a scorable
    confusion matrix we take the ML best guess in that case (forced choice), so
    every window gets a class in 0..4. That overstates how often the tool names
    an arrhythmia, so the real outcome is returned too and reported separately.

    Returns
    -------
    preds   : forced-choice class index per window
    proba   : ML probabilities, shape (n, N_CLASSES)
    shipped : what predict_combined would return: a class index, INCONCLUSIVE or VT
    """
    raw = clf.predict_proba(X)
    proba = np.zeros((len(X), N_CLASSES))
    for col_idx, cls_idx in enumerate(clf.classes_):
        proba[:, cls_idx] = raw[:, col_idx]

    preds   = np.empty(len(X), dtype=int)
    shipped = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        features = {k: float(X[i, j]) for j, k in enumerate(FEATURE_KEYS)}
        canon = _canonical_diagnosis(classify_ecg(features)["diagnosis"])
        if canon in CLASSES:
            preds[i] = shipped[i] = CLASSES.index(canon)   # rule owns this window
        else:                                       # INCONCLUSIVE / VT -> ML
            preds[i] = int(np.argmax(proba[i]))
            if canon != "INCONCLUSIVE":
                shipped[i] = VT
            elif proba[i].max() >= CONFIDENCE_THRESHOLD:
                shipped[i] = preds[i]
            else:
                shipped[i] = INCONCLUSIVE
    return preds, proba, shipped


def shipped_stats(y_true: np.ndarray, shipped: np.ndarray) -> dict:
    """Score the tool's real output. INCONCLUSIVE counts as not detected."""
    def pct(mask):
        return round(100.0 * float(np.mean(mask)), 2) if len(mask) else None
    labelled = shipped >= 0
    return {
        "inconclusive_pct"         : pct(shipped == INCONCLUSIVE),
        "accuracy_pct"             : pct(shipped == y_true),
        "accuracy_when_labelled_pct": pct((shipped == y_true)[labelled]),
        "sensitivity_pct"          : {name: pct(shipped[y_true == c] == c)
                                      for c, name in enumerate(CLASSES)},
        "false_negative_rate"      : pct(shipped[y_true != 0] == 0),
        "false_positive_rate"      : pct(~np.isin(shipped[y_true == 0], (0, INCONCLUSIVE))),
    }


# =============================================================================
# 1. PATIENT-LEVEL (CLUSTER) BOOTSTRAP CI
# =============================================================================
#
# Windows are NOT independent: each record is cut into overlapping 30 s windows
# (50 % stride), so one patient contributes up to ~120 near-duplicate rows.
# Resampling windows treats those as independent evidence and makes the CIs far
# too narrow. The unit of independence is the PATIENT, so the bootstrap draws
# patients with replacement and takes all of each drawn patient's windows.

def _class_rates(cm: np.ndarray, c: int) -> dict:
    """Sensitivity/specificity/precision/F1 of class c from a confusion matrix.

    A rate whose denominator is zero is NaN (undefined), not 0: a bootstrap
    sample with no patient of that class says nothing about its sensitivity.
    """
    tp = cm[c, c]
    fn = cm[c, :].sum() - tp
    fp = cm[:, c].sum() - tp
    tn = cm.sum() - tp - fn - fp
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    if np.isnan(sens) or np.isnan(prec):
        f1 = np.nan
    else:
        f1 = 2 * sens * prec / (sens + prec) if (sens + prec) > 0 else 0.0
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1}


def _ml_roc_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Macro one-vs-rest ROC-AUC of the ML sub-model over the ML classes present."""
    present = [c for c in ML_CLASSES if np.any(y_true == c)]
    mask = np.isin(y_true, present)
    if len(present) < 2:
        return np.nan
    y_bin = label_binarize(y_true[mask], classes=list(range(N_CLASSES)))
    try:
        return float(roc_auc_score(y_bin[:, present], y_proba[mask][:, present],
                                   average="macro", multi_class="ovr"))
    except ValueError:
        return np.nan


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray) -> dict:
    """Every reported scalar metric, computed from one set of predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    per = [_class_rates(cm, c) for c in range(N_CLASSES)]
    out = {
        "accuracy"  : float(np.trace(cm) / cm.sum()) if cm.sum() else np.nan,
        # Macro over the classes with support in this sample (matches the point
        # estimate, where every class is present).
        "macro_sens": float(np.nanmean([p["sensitivity"] for p in per])),
        "macro_spec": float(np.nanmean([p["specificity"] for p in per])),
        "roc_auc"   : _ml_roc_auc(y_true, y_proba),
    }
    arr, nrm = y_true != 0, y_true == 0
    out["fnr"] = float(np.mean(y_pred[arr] == 0)) if arr.any() else np.nan
    out["fpr"] = float(np.mean(y_pred[nrm] != 0)) if nrm.any() else np.nan
    for c, cname in enumerate(CLASSES):
        for k, v in per[c].items():
            out[f"{cname}.{k}"] = float(v)
    return out


def patient_bootstrap(y_true: np.ndarray, y_pred: np.ndarray,
                      y_proba: np.ndarray, patients: np.ndarray,
                      n_iter: int = N_BOOTSTRAP, ci: float = 0.95) -> dict:
    """
    Point estimates and 95 % CIs for summary_metrics(), bootstrapping over
    PATIENTS (cluster bootstrap), not windows.

    Returns {metric: {"value", "ci_low", "ci_high", "n_defined"}} where
    n_defined counts the bootstrap draws in which the metric was defined (e.g.
    Tachycardia sensitivity is undefined in draws that contain none of its few
    patients). CIs use only the defined draws.
    """
    point = summary_metrics(y_true, y_pred, y_proba)
    uniq = np.unique(patients)
    rows_of = [np.flatnonzero(patients == p) for p in uniq]
    rng = np.random.default_rng(RANDOM_STATE)
    draws = {k: [] for k in point}
    for _ in range(n_iter):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([rows_of[i] for i in pick])
        m = summary_metrics(y_true[idx], y_pred[idx], y_proba[idx])
        for k, v in m.items():
            draws[k].append(v)
    alpha = (1.0 - ci) / 2.0
    out = {}
    for k, v in point.items():
        d = np.asarray(draws[k], dtype=float)
        d = d[~np.isnan(d)]
        if len(d):
            lo, hi = np.percentile(d, [alpha * 100, (1.0 - alpha) * 100])
        else:
            lo = hi = np.nan
        out[k] = {"value": float(v), "ci_low": float(lo), "ci_high": float(hi),
                  "n_defined": int(len(d))}
    return out


def patients_per_class(y_true: np.ndarray, patients: np.ndarray) -> dict:
    """Number of distinct patients contributing windows to each class."""
    return {cname: int(len(np.unique(patients[y_true == c])))
            for c, cname in enumerate(CLASSES)}


# =============================================================================
# 2. FAILURE ANALYSIS
# =============================================================================

def failure_analysis(cm: np.ndarray) -> list:
    """
    Identify the most-confused class pairs and return a ranked list.

    Returns
    -------
    list of dicts: {true_class, pred_class, count, rate}
    """
    confusions = []
    for i in range(N_CLASSES):
        row_total = cm[i, :].sum()
        if row_total == 0:
            continue
        for j in range(N_CLASSES):
            if i == j:
                continue
            if cm[i, j] > 0:
                confusions.append({
                    "true_class" : CLASSES[i],
                    "pred_class" : CLASSES[j],
                    "count"      : int(cm[i, j]),
                    "rate"       : round(float(cm[i, j] / row_total), 4),
                })
    confusions.sort(key=lambda x: -x["count"])
    return confusions


def dangerous_misclassifications(cm: np.ndarray) -> list:
    """
    Check for clinically dangerous misclassifications.

    Two dangerous patterns are checked:
      (a) any arrhythmia read as Normal   -> the arrhythmia is missed entirely
      (b) arrhythmia read as a DIFFERENT arrhythmia that changes management
          (e.g. AFib -> PVC: AFib needs anticoagulation, PVC often benign)

    Class indices: 0=Normal, 1=AFib, 2=PVC, 3=Bradycardia, 4=Tachycardia.
    (There is no separate VT class in this 5-class model.)
    """
    dangerous = [
        (1, 0),   # AFib        -> Normal   (missed AFib: stroke risk)
        (2, 0),   # PVC         -> Normal   (missed ventricular ectopy)
        (3, 0),   # Bradycardia -> Normal   (missed brady: may need pacing)
        (4, 0),   # Tachycardia -> Normal   (missed tachyarrhythmia)
        (1, 2),   # AFib        -> PVC      (dangerous substitution)
        (4, 2),   # Tachycardia -> PVC      (dangerous substitution)
    ]
    found = []
    for (true_idx, pred_idx) in dangerous:
        count = int(cm[true_idx, pred_idx])
        if count > 0:
            found.append({
                "true"  : CLASSES[true_idx],
                "pred"  : CLASSES[pred_idx],
                "count" : count,
                "status": "FAIL",
            })
        else:
            found.append({
                "true"  : CLASSES[true_idx],
                "pred"  : CLASSES[pred_idx],
                "count" : 0,
                "status": "PASS",
            })
    return found


# =============================================================================
# 3. CLINICAL SAFETY METRICS
# =============================================================================

def clinical_safety_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    False negative rate (FNR) and false positive rate (FPR) for arrhythmia
    classes as a group (classes 1-4) vs. Normal (class 0).

    FNR = missed arrhythmias / total arrhythmias  [target < 12 %]
    FPR = false alarms / total normal recordings   [target < 8 %]
    """
    # False negatives: arrhythmia predicted as Normal
    fn = int(np.sum((y_true != 0) & (y_pred == 0)))
    tp = int(np.sum((y_true != 0) & (y_pred != 0)))
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # False positives: Normal predicted as arrhythmia
    fp = int(np.sum((y_true == 0) & (y_pred != 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Arrhythmia flagged as SOME arrhythmia but the WRONG class (e.g. AFib->PVC).
    # The FNR above misses these entirely (they are non-Normal, so not "missed"),
    # which is exactly how the old metric hid AFib->PVC substitutions. Surface
    # them: total arrhythmia error = missed (->Normal) + substituted (->other).
    subs   = int(np.sum((y_true != 0) & (y_pred != 0) & (y_pred != y_true)))
    total_arr = fn + tp
    sub_rate  = subs / total_arr if total_arr > 0 else 0.0
    arr_err   = fn + subs
    arr_err_rate = arr_err / total_arr if total_arr > 0 else 0.0

    return {
        "false_negative_rate": round(fnr * 100, 2),   # %
        "false_positive_rate": round(fpr * 100, 2),   # %
        "missed_arrhythmias" : fn,
        "total_arrhythmias"  : total_arr,
        "false_alarms"       : fp,
        "total_normals"      : fp + tn,
        "arrhythmia_substitutions": subs,             # arrhythmia -> wrong arrhythmia
        "substitution_rate_pct"   : round(sub_rate * 100, 2),
        "misclassified_arrhythmias": arr_err,         # missed + substituted
        "arrhythmia_error_rate_pct": round(arr_err_rate * 100, 2),
        "fnr_target_pct"     : 12.0,
        "fpr_target_pct"     :  8.0,
        "fnr_pass"           : fnr * 100 < 12.0,
        "fpr_pass"           : fpr * 100 <  8.0,
    }


# =============================================================================
# 4. REPORT WRITER
# =============================================================================

def write_report(content: str, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  Report saved -> {path}")


def generate_report(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray,
                    overall_roc_auc: float,
                    per_class_metrics: dict,
                    safety: dict,
                    confusions: list,
                    dangerous: list,
                    cm: np.ndarray,
                    boot: dict | None = None,
                    n_patients: int | None = None) -> str:
    """Build the full Clinical Validation Summary as a formatted string.

    `boot` is patient_bootstrap()'s output; when given, overall metrics and
    the safety rates are printed with their patient-level 95 % CIs.
    """
    def pct(v):
        return "  n/a" if v is None or np.isnan(v) else f"{v * 100:5.1f}"

    def ci_txt(d):
        if np.isnan(d["ci_low"]):
            return "n/a"
        return f"{d['ci_low'] * 100:.1f}-{d['ci_high'] * 100:.1f}"

    now   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []

    def h1(title):
        lines.append("=" * 72)
        lines.append(f"  {title}")
        lines.append("=" * 72)

    def h2(title):
        lines.append("")
        lines.append(f"  {'-'*68}")
        lines.append(f"  {title}")
        lines.append(f"  {'-'*68}")

    def row(label, val, ci=""):
        ci_str = f"  95% CI [{ci}]" if ci else ""
        lines.append(f"    {label:<30} {val}{ci_str}")

    # Title
    h1("CLINICAL VALIDATION SUMMARY")
    lines.append("  Device        : Portable ECG Monitor with Arrhythmia Detector")
    lines.append("  Algorithm     : Pan-Tompkins + hybrid (Phase 2 rules -> Random Forest)")
    lines.append("                  ML owns Normal/AFib/PVC; rules own Bradycardia/Tachycardia")
    lines.append(f"  Report date   : {now}")
    lines.append("  Intended use  : Research/education screening prototype (adults)")
    lines.append("  Regulatory    : NOT FDA cleared -- not a medical device")

    # 1. Per-class performance
    h2("1. PER-CLASS PERFORMANCE (nested 5-fold PATIENT-level cross-validation)")
    lines.append("  Leakage-free: a patient's overlapping windows never span train/test")
    lines.append("  (records 201/202 are one patient), and the RF hyperparameters are")
    lines.append("  re-tuned inside each fold on that fold's training patients only.")
    lines.append(f"  95% CIs: patient-level cluster bootstrap ({N_BOOTSTRAP} draws over "
                 f"{n_patients if n_patients is not None else '?'} patients),")
    lines.append("  NOT window-level: overlapping windows from one patient are not")
    lines.append("  independent evidence. Pts = patients contributing to the class.")
    lines.append("  Metrics are for the HYBRID pipeline that ships (rules -> ML fallback).")
    lines.append("  Normal/AFib/PVC are ML-decided; Bradycardia/Tachycardia are rule-decided")
    lines.append("  (rate rules): their sensitivity reflects how often the HR rule fires on")
    lines.append("  MIT-BIH's few, borderline rate-class records, not an ML failure.")
    hdr = (f"  {'Class':<18} {'Sens%':>7} {'95% CI':>16}  "
           f"{'Spec%':>7} {'95% CI':>16}  "
           f"{'Prec%':>7}  {'F1%':>7}  {'N':>5}  {'Pts':>4}")
    lines.append(hdr)
    lines.append(f"  {'-'*100}")

    targets_met = True
    for cname, m in per_class_metrics.items():
        sens  = m["sensitivity"]
        spec  = m["specificity"]
        prec  = m["precision"]
        f1    = m["f1"]
        n     = m["support"]

        sens_ci = ci_txt(sens)
        spec_ci = ci_txt(spec)
        n_pts   = m.get("patients", 0)

        flag = ""
        if CLASSES.index(cname) in RATE_CLASSES:
            flag += " [rule-owned]"
        if not sens["value"] >= 0.85:
            flag += " [SENS BELOW TARGET]"
            targets_met = False
        if not spec["value"] >= 0.90:
            flag += " [SPEC BELOW TARGET]"
            targets_met = False

        lines.append(
            f"  {cname:<18} {pct(sens['value']):>7} "
            f"{sens_ci:>16}  {pct(spec['value']):>7} "
            f"{spec_ci:>16}  {pct(prec['value']):>7}  "
            f"{pct(f1['value']):>7}  {n:5d}  {n_pts:4d}{flag}"
        )

    lines.append(f"\n  ML sub-model ROC-AUC (Normal/AFib/PVC, macro OvR): {overall_roc_auc:.4f}"
                 + (" [BELOW TARGET 0.90]" if overall_roc_auc < 0.90 else "  [OK]"))

    # 2. Confusion matrix
    h2("2. CONFUSION MATRIX (rows = true class, cols = predicted)")
    hdr = f"  {'':>14}" + "".join(f"  {c[:7]:>9}" for c in CLASSES)
    lines.append(hdr)
    for i, cname in enumerate(CLASSES):
        row_str = f"  {cname:>14}" + "".join(
            f"  {cm[i,j]:9d}" for j in range(N_CLASSES)
        )
        lines.append(row_str)

    # 3. Failure analysis
    h2("3. FAILURE ANALYSIS -- Most-Confused Pairs")
    if confusions:
        lines.append(f"  {'True class':<18} {'Predicted as':<18} {'Count':>6} {'Rate':>8}")
        lines.append(f"  {'-'*55}")
        for c in confusions[:10]:   # top 10 confusions
            lines.append(
                f"  {c['true_class']:<18} {c['pred_class']:<18} "
                f"{c['count']:>6}  {c['rate']*100:>7.1f}%"
            )
        lines.append("")
        lines.append("  Likely causes:")
        lines.append("    - AFib/Normal confusion: borderline RR variability in short windows")
        lines.append("    - PVC/Normal: isolated PVCs < 15% threshold missed by labeller")
        lines.append("    - Tachy/AFib: rapid AFib can mimic tachycardia at high HR")
    else:
        lines.append("  No misclassifications found.")

    # 4. Clinical safety
    h2("4. CLINICAL SAFETY METRICS")
    fnr_pass = "[PASS]" if safety["fnr_pass"] else "[FAIL]"
    fpr_pass = "[PASS]" if safety["fpr_pass"] else "[FAIL]"
    lines.append(
        f"  False Negative Rate (missed arrhythmias): "
        f"{safety['false_negative_rate']:.1f}%  "
        f"(target < {safety['fnr_target_pct']}%)  {fnr_pass}"
    )
    lines.append(
        f"  False Positive Rate (false alarms):       "
        f"{safety['false_positive_rate']:.1f}%  "
        f"(target < {safety['fpr_target_pct']}%)  {fpr_pass}"
    )
    lines.append(
        f"  Missed arrhythmias : {safety['missed_arrhythmias']} / "
        f"{safety['total_arrhythmias']} arrhythmia windows"
    )
    lines.append(
        f"  False alarms       : {safety['false_alarms']} / "
        f"{safety['total_normals']} normal windows"
    )
    lines.append(
        f"  Arrhythmia -> wrong arrhythmia (e.g. AFib->PVC): "
        f"{safety['arrhythmia_substitutions']} "
        f"({safety['substitution_rate_pct']:.1f}% of arrhythmias)"
    )
    lines.append(
        f"  Total arrhythmia error (missed + substituted): "
        f"{safety['misclassified_arrhythmias']} / {safety['total_arrhythmias']} "
        f"({safety['arrhythmia_error_rate_pct']:.1f}%)"
    )
    lines.append(
        "  NOTE: FNR above counts only arrhythmia->Normal. A substitution keeps"
    )
    lines.append(
        "  a non-Normal label yet can still change management, so it is reported"
    )
    lines.append(
        "  separately here rather than folded into a single PASS/FAIL."
    )

    h2("4b. DANGEROUS MISCLASSIFICATION CHECK")
    lines.append(f"  {'True class':<18} {'Predicted as':<18} {'Count':>7}  {'Status':>6}")
    lines.append(f"  {'-'*55}")
    all_safe = True
    for d in dangerous:
        lines.append(
            f"  {d['true']:<18} {d['pred']:<18} "
            f"{d['count']:>7}  [{d['status']}]"
        )
        if d["status"] == "FAIL":
            all_safe = False
    lines.append(
        f"\n  Overall dangerous-misclassification check: "
        f"{'[PASS] No dangerous misclassifications' if all_safe else '[FAIL] See above'}"
    )

    # 5. Limitations
    h2("5. LIMITATIONS & KNOWN CONSTRAINTS")
    limits = [
        "Not validated for: pediatric patients (< 18 years)",
        "Not validated for: patients with implanted pacemakers or ICDs",
        "Not validated for: atrial flutter (can mimic AFib features)",
        "Not validated for: WPW syndrome, Brugada pattern, LQTS",
        "Performance may degrade with poor electrode contact or motion artifact",
        "Validated only on single-lead (MLII) recordings at 360 Hz",
        "Short recordings (< 30 s) provide less reliable HRV metrics",
        f"Overall accuracy ~{accuracy_pct:.0f}%; clinical judgment required for borderline cases",
        "Algorithm trained on MIT-BIH database (1975-1980); may not reflect modern demographics",
        *OPTIMISM_NOTES,
    ]
    for lim in limits:
        lines.append(f"  - {lim}")

    # 6. Disclaimers
    h2("6. REGULATORY DISCLAIMERS")
    lines.append(
        "  This device is FOR SCREENING PURPOSES ONLY and is NOT a diagnostic tool.\n"
        "  All results must be reviewed by a qualified healthcare professional before\n"
        "  any clinical decision is made.  The authors accept no liability for\n"
        "  decisions made solely on the basis of this software's output.\n\n"
        "  This is a research/education prototype. It is NOT FDA cleared, NOT a\n"
        "  medical device, and has NO substantial-equivalence predicate. The\n"
        "  report format is FDA-510(k)-inspired for educational purposes only."
    )

    h2("7. SUMMARY")
    lines.append(f"  CV samples (OOF) : {len(y_true)} windows from "
                 f"{n_patients if n_patients is not None else '?'} patients")

    def _ci_suffix(key, scale=100.0, fmt=".1f"):
        if not boot or np.isnan(boot[key]["ci_low"]):
            return ""
        return (f"  95% CI [{boot[key]['ci_low'] * scale:{fmt}}-"
                f"{boot[key]['ci_high'] * scale:{fmt}}] (patient bootstrap)")

    lines.append(f"  Overall accuracy : {accuracy_pct:.1f}%{_ci_suffix('accuracy')}")
    lines.append(f"  Macro sens       : {macro_sens_pct:.1f}%{_ci_suffix('macro_sens')}")
    lines.append(f"  Macro spec       : {macro_spec_pct:.1f}%{_ci_suffix('macro_spec')}")
    lines.append(f"  ML ROC-AUC       : {overall_roc_auc:.4f}  (Normal/AFib/PVC)"
                 f"{_ci_suffix('roc_auc', 1.0, '.3f')}")
    lines.append(f"  FNR (arr->Normal): {safety['false_negative_rate']:.1f}%{_ci_suffix('fnr')}")
    lines.append(f"  FPR (Normal->arr): {safety['false_positive_rate']:.1f}%{_ci_suffix('fpr')}")
    lines.append(f"  Performance targets met : {'YES' if targets_met else 'NO -- see above'}")
    lines.append(f"  Clinical safety  : {'PASS' if all_safe else 'FAIL'}")
    lines.append("")
    lines.append("=" * 72)
    lines.append("  END OF CLINICAL VALIDATION SUMMARY")
    lines.append("=" * 72)

    return "\n".join(lines)


# module-level variables filled in run_phase5 for use inside generate_report
accuracy_pct   = 0.0
macro_sens_pct = 0.0
macro_spec_pct = 0.0


# =============================================================================
# 5. MAIN
# =============================================================================

def run_phase5():
    """Full Phase 5 pipeline."""
    global accuracy_pct, macro_sens_pct, macro_spec_pct

    os.makedirs(PLOTS_DIR,   exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("\n" + "=" * 65)
    print("  PHASE 5 -- Clinical Validation")
    print("=" * 65)

    # ---- Load dataset ---------------------------------------------------
    # The deployed model file is NOT used here: every fold re-tunes and refits
    # its own model on that fold's training patients (nested CV below).
    if not os.path.isfile(DATASET_PATH):
        print(f"  [ERROR] Dataset cache not found: {DATASET_PATH}")
        print("  Run Phase 3 first:  python run_all.py --phase 3")
        return

    print("\n[1] Loading dataset ...")
    data  = np.load(DATASET_PATH)
    X, y  = data["X"], data["y"]
    if "record_ids" not in data.files:
        print("  [ERROR] Dataset cache has no 'record_ids' (legacy cache).")
        print("  Rebuild it:  python run_all.py --phase 3   (without --skip-build)")
        return
    record_ids = data["record_ids"]
    patients   = record_to_patient(record_ids)
    n_patients = int(len(np.unique(patients)))
    variants   = (data["variants"] if "variants" in data.files
                  else np.full(len(y), VARIANT_ORIGINAL))
    print(f"  X shape: {X.shape}  |  {len(np.unique(record_ids))} records, "
          f"{n_patients} patients  |  Classes: {np.unique(y, return_counts=True)}")

    # ---- Nested patient-level CV of the HYBRID pipeline -----------------
    # Outer loop: 5 folds grouped by PATIENT. Every window is predicted by a
    # system that never saw any window of its patient.
    # Inner loop: everything that is tuned (the Random Forest hyperparameter
    # grid, via train_model's patient-grouped GridSearchCV) is tuned on the
    # outer fold's TRAINING patients only, so no scored patient influences any
    # tuning decision. The Phase 2 rule thresholds are fixed clinical constants
    # and the ML decision is argmax, so there is no other data-tuned threshold.
    # Test windows go through the *hybrid* path (rules first, ML fallback) --
    # the same logic that ships in predict_combined.
    print("[2] Nested patient-level 5-fold CV of the hybrid pipeline "
          "(hyperparameters re-tuned inside each fold) ...")
    y_true = y
    y_pred  = np.full(len(y), -1, dtype=int)
    y_proba = np.zeros((len(y), N_CLASSES))
    fold_params = []
    shipped = np.full(len(y), INCONCLUSIVE, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr, te) in enumerate(sgkf.split(X, y, groups=patients), 1):
        assert not set(patients[tr]) & set(patients[te]), "patient leak"
        ml = np.isin(y[tr], ML_CLASSES)          # train ML on learnable classes only
        clf = train_model(X[tr][ml], y[tr][ml], groups=patients[tr][ml],
                          verbose=False)
        y_pred[te], y_proba[te], shipped[te] = hybrid_predict(X[te], clf)
        params = {k: clf.get_params()[k]
                  for k in ("n_estimators", "max_depth", "min_samples_split")}
        fold_params.append({
            "fold": fold,
            "train_patients": int(len(np.unique(patients[tr]))),
            "test_patients" : int(len(np.unique(patients[te]))),
            "test_windows"  : int(len(te)),
            "best_params"   : params,
        })
        print(f"    fold {fold}: train={int(ml.sum())} ml windows / "
              f"{len(np.unique(patients[tr]))} patients  "
              f"test={len(te)} windows / {len(np.unique(patients[te]))} patients  "
              f"params={params}")
    assert (y_pred >= 0).all()
    # Folds train on every row (original + AD8232-simulated copies, as the
    # deployed model does; both copies share a patient, so they share a fold)
    # but this report scores the original signals only. The AD8232 copies are
    # scored in outputs/reports/ecg_ad8232_eval.json.
    orig = variants == VARIANT_ORIGINAL
    y_true, y_pred, y_proba, shipped = y_true[orig], y_pred[orig], y_proba[orig], shipped[orig]
    patients = patients[orig]
    print(f"  Out-of-fold predictions: {len(y_true)} windows (original signals), "
          f"{n_patients} patients")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))

    # ---- Point estimates + patient-level bootstrap CIs -------------------
    print(f"[3] Patient-level bootstrap ({N_BOOTSTRAP} draws over "
          f"{n_patients} patients) ...")
    boot = patient_bootstrap(y_true, y_pred, y_proba, patients)
    accuracy_pct   = boot["accuracy"]["value"] * 100
    macro_sens_pct = boot["macro_sens"]["value"] * 100
    macro_spec_pct = boot["macro_spec"]["value"] * 100
    roc_auc        = boot["roc_auc"]["value"]

    class_patients = patients_per_class(y_true, patients)
    per_class_metrics = {}
    for c, cname in enumerate(CLASSES):
        per_class_metrics[cname] = {
            m: boot[f"{cname}.{m}"]
            for m in ("sensitivity", "specificity", "precision", "f1")
        }
        per_class_metrics[cname]["support"]  = int(np.sum(y_true == c))
        per_class_metrics[cname]["patients"] = class_patients[cname]

    # ---- Failure & safety analysis --------------------------------------
    print("[4] Analysing failures ...")
    confusions = failure_analysis(cm)
    dangerous  = dangerous_misclassifications(cm)
    safety     = clinical_safety_stats(y_true, y_pred)

    # ---- Generate text report -------------------------------------------
    print("[5] Generating report ...")
    report_text = generate_report(
        y_true, y_pred, y_proba, roc_auc,
        per_class_metrics, safety, confusions, dangerous, cm,
        boot=boot, n_patients=n_patients,
    )
    as_shipped = shipped_stats(y_true, shipped)
    report_text += (
        "\n\n  AS SHIPPED\n"
        "  The figures above force a best guess on every window. The tool itself\n"
        "  answers INCONCLUSIVE when unsure, counted below as not detected.\n"
        + json.dumps(as_shipped, indent=2) + "\n"
    )
    write_report(report_text, REPORT_PATH)
    print(report_text)

    # ---- Save JSON summary ----------------------------------------------
    def _r(v, nd=4):
        return None if v is None or np.isnan(v) else round(float(v), nd)

    def _ci(d):
        return {"value": _r(d["value"]), "ci_low": _r(d["ci_low"]),
                "ci_high": _r(d["ci_high"]), "n_defined": d["n_defined"]}

    json_data = {
        "timestamp"    : datetime.datetime.now().isoformat(),
        "evaluation"   : {
            "scheme": "nested 5-fold cross-validation grouped by patient "
                      "(StratifiedGroupKFold); RF hyperparameters re-tuned in "
                      "each outer fold on its training patients only",
            "ci_method": f"patient-level cluster bootstrap, {N_BOOTSTRAP} draws, "
                         "95% percentile interval",
            "n_patients": n_patients,
            "n_records" : int(len(np.unique(record_ids))),
            "folds"     : fold_params,
        },
        "notes"        : OPTIMISM_NOTES,
        "cv_samples"   : int(len(y_true)),
        "accuracy_pct" : round(accuracy_pct, 2),
        "macro_sens_pct": round(macro_sens_pct, 2),
        "macro_spec_pct": round(macro_spec_pct, 2),
        "roc_auc"      : _r(roc_auc),
        "overall_ci"   : {k: _ci(boot[k]) for k in
                          ("accuracy", "macro_sens", "macro_spec", "roc_auc",
                           "fnr", "fpr")},
        "per_class"    : {
            cname: {
                metric: _ci(vals) if isinstance(vals, dict) else vals
                for metric, vals in mdict.items()
            }
            for cname, mdict in per_class_metrics.items()
        },
        "confusion_matrix"              : cm.tolist(),
        "failure_analysis"              : confusions,
        "dangerous_misclassifications"  : dangerous,
        "clinical_safety"               : safety,
        "as_shipped"                    : as_shipped,
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"  JSON summary saved -> {REPORT_JSON}")

    # ---- Plots ----------------------------------------------------------
    _plot_bootstrap_metrics(per_class_metrics)

    print("\n" + "=" * 65)
    print("  PHASE 5 COMPLETE")
    print("=" * 65)


def _plot_bootstrap_metrics(per_class_metrics: dict) -> None:
    """Bar chart of sensitivity and specificity per class with 95 % CI error bars."""
    classes  = list(per_class_metrics.keys())
    sens_val = [per_class_metrics[c]["sensitivity"]["value"] * 100 for c in classes]
    spec_val = [per_class_metrics[c]["specificity"]["value"] * 100 for c in classes]
    sens_err = [[
        (per_class_metrics[c]["sensitivity"]["value"] -
         per_class_metrics[c]["sensitivity"]["ci_low"]) * 100
        for c in classes
    ], [
        (per_class_metrics[c]["sensitivity"]["ci_high"] -
         per_class_metrics[c]["sensitivity"]["value"]) * 100
        for c in classes
    ]]
    spec_err = [[
        (per_class_metrics[c]["specificity"]["value"] -
         per_class_metrics[c]["specificity"]["ci_low"]) * 100
        for c in classes
    ], [
        (per_class_metrics[c]["specificity"]["ci_high"] -
         per_class_metrics[c]["specificity"]["value"]) * 100
        for c in classes
    ]]

    # Undefined values/CIs (NaN) are drawn as 0 with no error bar.
    sens_val, spec_val = np.nan_to_num(sens_val), np.nan_to_num(spec_val)
    sens_err = np.clip(np.nan_to_num(np.array(sens_err)), 0, None)
    spec_err = np.clip(np.nan_to_num(np.array(spec_err)), 0, None)

    x   = np.arange(len(classes))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, sens_val, w, label="Sensitivity", color="steelblue",
           yerr=sens_err, capsize=4, error_kw={"linewidth": 1.2})
    ax.bar(x + w/2, spec_val, w, label="Specificity", color="darkorange",
           yerr=spec_err, capsize=4, error_kw={"linewidth": 1.2})
    ax.axhline(85, color="steelblue", lw=1, ls="--", alpha=0.6, label="Sens target 85%")
    ax.axhline(90, color="darkorange", lw=1, ls="--", alpha=0.6, label="Spec target 90%")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_ylabel("Metric (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title("Per-class Sensitivity & Specificity (95 % patient-bootstrap CI)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "ecg_phase5_metrics.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Bootstrap metrics chart saved -> {path}")


# =============================================================================
if __name__ == "__main__":
    run_phase5()
