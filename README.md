<div align="center">

# 🫀 Portable ECG Monitor & Arrhythmia Detector

### Record an ECG with an AD8232 and Arduino UNO, or upload a CSV, and screen it for arrhythmias

[![CI](https://github.com/Barath-1B/ecg-arrhythmia-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Barath-1B/ecg-arrhythmia-classifier/actions/workflows/ci.yml)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask_3-000000?style=for-the-badge&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![React](https://img.shields.io/badge/React_18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Arduino](https://img.shields.io/badge/Arduino_UNO-00878F?style=for-the-badge&logo=arduino&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)

*Pan–Tompkins R-peak detection · 11 clinical features · hybrid rule + Random Forest classifier · MIT-BIH*

</div>

---

## Overview

This project is a full-stack ECG screening prototype. It takes a single-lead ECG, recorded live from
an AD8232 sensor and Arduino UNO or uploaded as a CSV file, and classifies it into one of five
cardiac rhythms:

- **Normal Sinus Rhythm**
- **Atrial Fibrillation (AFib)**
- **Premature Ventricular Contraction (PVC)**
- **Bradycardia**
- **Tachycardia**

The pipeline runs Pan & Tompkins R-peak detection, extracts 11 clinical features, applies a
hybrid classifier (deterministic clinical rules first, then a Random Forest fallback), and returns
a JSON report with diagnosis, confidence score, severity, and recommended action.

A React web interface lets you record live or upload a CSV, view the results with a probability bar chart, and
browse a history of past analyses.

---

## Features

- **Live recording from an AD8232 + Arduino UNO** — 360 Hz over USB, in the browser (Web Serial)
  or from the command line, with electrode-off detection
- **Pan & Tompkins R-peak detection** — widely used QRS detection algorithm
- **11 clinical features** — heart rate (mean/std), RR coefficient of variation, RR entropy,
  SDNN, RMSSD, pNN50, QRS duration (mean/std), P-wave ratio, ST elevation
- **Hybrid classifier** — deterministic decision rules handle unambiguous cases; Random Forest
  handles the rest
- **5-class detection** — Normal, AFib, PVC, Bradycardia, Tachycardia
- **Confidence + severity scoring** — every diagnosis includes a 0–1 confidence and a
  NONE / LOW / MODERATE / HIGH severity flag
- **Flask REST API** — `POST /api/analyze` accepts a CSV upload, returns JSON
- **React + Vite web UI** — live recording, upload form, results display, probability chart, patient history
- **Phase 5 clinical validation** — nested patient-level cross-validation, patient-bootstrap 95%
  confidence intervals and a pass/fail report against stated targets (currently failing, see below)
- **Automated tests + CI** — data-free Python and frontend tests run on every push, alongside
  `ruff` and a frontend build

---

## Architecture

```
Electrodes → AD8232 → Arduino UNO (360 Hz) → USB
    │          (hardware/ecg_uno/ecg_uno.ino)
    │
Recorder ── browser Live Recording page, or src/ecg_recorder.py
    │          ADC counts → mV; stops on any gap in the data
    │
Raw ECG CSV  ←  or upload your own
    │
Phase 1 ── Pan-Tompkins R-peak detection + 11-feature extraction
    │          (src/ecg_phase1.py)
    │
Phase 2 ── Clinical decision rules
    │          AFib  : RR_CV > 0.25 AND RR_entropy > 0.75 AND P_ratio < 0.6
    │          Brady : HR < 50 AND RR_CV < 0.15 AND QRS < 120 ms
    │          Tachy : HR > 120 AND RR_CV < 0.20 AND QRS < 120 ms
    │          VT    : HR > 120 AND QRS > 130 ms
    │          (src/ecg_phase2.py)
    │
Phase 3 ── Random Forest, grid-search tuned (record-grouped folds)
    │          class_weight='balanced' | f1_weighted scoring
    │          trained on Normal/AFib/PVC only (rate classes are rule-owned)
    │          (src/ecg_phase3.py  →  models/ecg_model.joblib)
    │
Phase 5 ── Bootstrap validation report
    │          (src/ecg_phase5_validation.py)
    │
ecg_analyzer.py  ←  production CLI (Phases 1-3 combined)
    │
Flask API        ←  /api/health  |  POST /api/analyze
    │                (backend/app.py)
    │
React UI         ←  record or upload → results → probability chart → history
                     (frontend/src/)
```

---

## Hardware: AD8232 + Arduino UNO

| AD8232 | UNO |
|---|---|
| GND | GND |
| 3.3V | **3.3V (not 5V)** |
| OUTPUT | A0 |
| LO- | D11 |
| LO+ | D10 |

**Safety:** run the laptop on battery, unplugged from the mains, while electrodes are attached. Do
not use it on anyone with a pacemaker or ICD.

Read the full [build, safety and calibration guide](hardware/README.md) before connecting it to
anyone.

> **Status and limits**
> - The firmware and recorders have **not yet been verified on physical hardware**.
> - **AFib detection on this device is simulated, not measured.** The model is now trained on every
>   MIT-BIH window twice: as recorded, and after a software model of the AD8232 + UNO chain
>   (`src/ecg_ad8232.py`). In record-level cross-validation on the simulated signals, AFib
>   sensitivity rose from **32.4% to 69.1%** (forced best guess) and from 17.0% to 56.4% as shipped,
>   close to the 70.0% on the original signals. See `outputs/reports/ecg_ad8232_eval.json`
>   (regenerate with `python src/ecg_ad8232_eval.py`). In the agreement check, the number of
>   30-second windows called AFib is now 262 on simulated signals against 263 on the originals
>   (before: 100 against 259), and 91.8% of all 2,880 windows keep the same diagnosis (before:
>   84.3%; `outputs/reports/ecg_ad8232_simulation.json`, `python src/ecg_afe_check.py`). The
>   simulation has no electrode noise, motion or mains interference.
> - **ST-elevation and "Possible MI" warnings from this device are unreliable in both directions.**
>   Its filter distorts the ST segment. No warning does not rule out a heart attack.

---

## Performance Metrics

Evaluated by **nested 5-fold patient-level cross-validation** over **4,946 windows from 45
patients** (46 usable MIT-BIH records; records 201 and 202 are the same patient and are always
kept together). Two things make these numbers patient-level end to end:

- **Splits and tuning are by patient.** No patient's windows appear on both sides of a fold, and
  the Random Forest hyperparameters are re-tuned *inside* each fold by a patient-grouped grid
  search over that fold's training patients only. No scored patient influences any tuning
  decision. (The Phase 2 rule thresholds are fixed clinical constants, not fitted to the data.)
- **Confidence intervals resample patients, not windows.** Each record is cut into overlapping
  30 s windows, so one patient contributes up to ~120 near-duplicate rows. The 95% CIs come
  from a cluster bootstrap that draws *patients* with replacement (2,000 draws).

The model trains on every window twice (as recorded and after the simulated AD8232 chain; both
copies stay in the same fold), but these figures score the original MIT-BIH signals only.
**They grade the hybrid pipeline that actually ships** — Phase 2 rules first, then the Random
Forest fallback — not a bare model. They come from
`outputs/reports/ecg_clinical_validation_report.json` (regenerate with `python run_all.py`).

The classifier is split by design: the **ML model owns Normal / AFib / PVC** (all learnable,
multi-patient); the **deterministic rules own Bradycardia / Tachycardia** (rate-defined). See
[Methodology](#methodology-why-this-approach) for why.

**The tool answers "INCONCLUSIVE" when it is unsure, on 13.3% of these windows.** The first table
shows its real output, with INCONCLUSIVE counted as not detected. The tables after it force a best
guess on every window, so that all of them can be scored.

| | As shipped | Forced best guess |
|---|---|---|
| Accuracy | **74.9%** (86.4% of windows given one of the five labels) | 81.7% |
| AFib sensitivity | **56.1%** | 69.2% |
| PVC sensitivity | **50.9%** | 68.4% |
| Arrhythmia read as Normal (target < 12%) | **14.1% — FAIL** | 21.2% — FAIL |
| Normal flagged as arrhythmia (target < 8%) | **7.6% — met** | 10.6% — FAIL |

Forced best guess, in detail:

| Metric | Score | 95% CI (patient bootstrap) | Target |
|--------|-------|----------------------------|--------|
| Overall accuracy (hybrid, 5 classes) | **81.7%** | 74.1–88.6% | — |
| Macro sensitivity (5 classes) | **45.4%** | 38.7–64.4% | ≥ 85% — not met |
| Macro specificity (5 classes) | **93.0%** | 90.0–95.5% | ≥ 90% — met |
| **ML sub-model ROC-AUC** (Normal/AFib/PVC) | **0.943** | 0.906–0.971 | ≥ 0.90 — met |

Per-class results (95% patient-bootstrap CI on out-of-fold predictions). *Patients* is how many
distinct patients contribute windows to that class; it, not the window count, is the real
sample size.

| Class | Owner | Sensitivity | Specificity | Precision | F1 | Windows | Patients |
|-------|-------|-------------|-------------|-----------|-----|---------|----------|
| Normal | ML | 89.4% (82.3–95.1%) | 78.8% (64.2–90.3%) | 91.3% | 0.903 | 3,526 | 38 |
| AFib | ML | 69.2% (39.5–96.9%) | 97.7% (94.6–99.7%) | 76.6% | 0.727 | 487 | 7 |
| PVC | ML | 68.4% (46.9–84.5%) | 90.4% (83.9–95.5%) | 58.1% | 0.628 | 809 | 19 |
| Bradycardia | rules | 0.0% | 97.9% (94.7–99.8%) | 0.0% | 0.000 | 119 | 1 |
| Tachycardia | rules | 0.0% | 100.0% | n/a (never predicted) | n/a | 5 | 3 |

> **Known limitations (read this).** This is a screening prototype, not a medical device, and it
> does not meet its own safety targets.
> - **These figures are for MIT-BIH recordings, not for the AD8232 device.** See
>   [Hardware](#hardware-ad8232--arduino-uno).
> - **The intervals are wide because the patient count is small.** AFib comes from only 7
>   patients, so its sensitivity is anywhere from about 40% to 97%.
> - **Slightly optimistic:** the P-wave baseline and threshold were chosen on MIT-BIH itself.
> - **PVC in 30-second windows stays hard**: 23.5% of PVC windows are read as Normal; most missed
>   PVCs fall below the 15%-ectopy labelling threshold.
> - **Bradycardia and Tachycardia are zero, and that is the truthful number.** In MIT-BIH
>   these rhythms come from a *single* patient (record 232, ~59 bpm — borderline, above the
>   `HR < 50` rule) and *three* patients / 5 windows respectively. The rate rules mostly do
>   not fire on them. Fixing this needs a larger, balanced corpus (e.g. PTB-XL, 21,837 records).
> - **Macro sensitivity (45.4%) is low by construction**: it averages five classes, two of
>   which are the structural zeros above.

**Clinical safety checks (arrhythmia vs Normal), forced best guess:**
- False-negative rate (arrhythmia read as Normal): **21.2%** (301/1420 windows),
  95% CI 9.7–35.8% — target < 12% — **FAIL**
- False-positive rate (Normal flagged): **10.6%** (373/3526 windows), 95% CI 4.9–17.7% —
  target < 8% — **FAIL**
- Overall clinical-safety gate: **FAIL** — appropriate for a research prototype that is *not*
  FDA cleared. Do not read these numbers as clearance.

> **What changed in the latest retrain.** Two changes landed together:
> - **Patient-level evaluation.** Splits, hyperparameter tuning and the bootstrap now group by
>   patient (records 201/202 together), with the grid search re-run inside every fold. Tuning by
>   patient picks shallower trees (`max_depth` 10 in all 5 folds and in the deployed model) that
>   memorise individual patients less. The intervals are now several times wider: they describe
>   45 patients rather than 4,946 windows.
> - **AD8232 augmentation.** Each training window is also passed through the simulated AD8232 +
>   UNO chain and added as a second copy with the same label, so the model learns what AFib looks
>   like after the device's 0.5–40 Hz filter.
>
> Compared with the previous record-level figures (80.6% accuracy, 0.935 ROC-AUC, 25.1% FNR,
> 10.8% FPR on forced best guesses), missed arrhythmias fall to 21.2% and false alarms are about
> the same (10.6%); accuracy and ROC-AUC barely move (changing the fold seed alone moves accuracy
> by about ±2 points).
>
> Earlier still, the README reported 87.5% accuracy / 61.8% macro sensitivity / 0.864 ROC-AUC
> over "1,546 windows." Those predated a rhythm-code labelling correction (`(B`/`(T` are
> ventricular bigeminy/trigeminy → PVC, not brady/tachy) and are unreproducible.

---

## Methodology: Why This Approach

### Pan & Tompkins for R-peak detection
Pan & Tompkins (1985) is a standard algorithm for real-time QRS detection. It bandpass-filters
the signal (5–15 Hz), differentiates, squares, and applies moving-window integration to find
adaptive peaks. It is robust to baseline wander and muscle noise, runs in O(n) time, and does
not need a GPU. Here it runs on the computer; the UNO only samples the signal.

### Hybrid rule-based + Random Forest classifier
MIT-BIH has only 48 records, so a pure ML model would overfit easily. Clinical decision rules handle
the clearer cases (extreme heart rates, wide QRS) and are fully interpretable. The Random Forest steps in only when the rules are inconclusive, giving
the best of both worlds: determinism where possible, learned generalisation where needed.

**The two arrhythmia families are split on purpose.** Bradycardia and Tachycardia are defined by
heart *rate*, and in MIT-BIH they come from just one and three records respectively — too few to
learn under patient-grouped cross-validation (any fold holding out that patient trains on zero
examples, guaranteeing 0% recall). So they are owned by the deterministic rate rules (`HR < 50`
/ `HR > 120`), which are exactly the right tool for a rate threshold. The Random Forest trains
only on Normal / AFib / PVC, which are multi-record and genuinely learnable; leaving out the
unlearnable classes raised its ROC-AUC. The API/UI still expose all five classes
— the model's probability vector is expanded to five columns and the rules fill the rate slots.

### MIT-BIH Arrhythmia Database
MIT-BIH is the most widely cited ECG benchmark in the literature (5000+ publications). It contains
48 half-hour two-lead recordings sampled at 360 Hz, annotated beat-by-beat by cardiologists — the
closest thing to a ground truth for arrhythmia detection research.

### Random Forest over deep learning
Random Forest was chosen for three reasons:
1. **Interpretability** — feature importance reveals which clinical features drive each diagnosis,
   which is essential for building trust in a medical screening tool.
2. **Dataset size** — deep learning models (CNNs, Transformers) need tens of thousands of labelled
   recordings to outperform classical ML; MIT-BIH is too small.
3. **Portability** — the serialised model (`ecg_model.joblib`, ~2 MB) runs on any CPU; no GPU,
   no inference server, no cloud dependency.

---

## Suggested Improvements (Future Work)

| Idea | Benefit |
|------|---------|
| **Validate on real AD8232 recordings** | Confirm the simulated AFib gain (see `ecg_ad8232_eval.json`) holds with electrode noise and motion |
| **Add PhysioNet/CinC 2017 data** (single-lead handheld recordings) | More AFib patients, closer to this device |
| **Wireless recording (ESP32)** | Remove the USB cable, and the laptop, from the person |
| **12-lead ECG support** | Enable ST-segment, axis deviation, and bundle branch block detection |
| **More arrhythmia classes** | Atrial Flutter, 2nd/3rd-degree AV block, LBBB/RBBB |
| **Signal quality scoring** | Reject noisy recordings before classification |
| **Real database for history** | Replace `localStorage` with SQLite / PostgreSQL for longitudinal tracking |
| **Docker / docker-compose** | One-command startup for backend + frontend |
| **Model benchmark in CI** | Extend the existing lint/test workflow to gate on validation metrics |

---

## Project Structure

```
ecg-arrhythmia-classifier/
├── hardware/
│   ├── ecg_uno/ecg_uno.ino         # Arduino UNO firmware (360 Hz sampling)
│   └── README.md                   # Wiring, safety, calibration, troubleshooting
├── samples/
│   └── mitbih_100_30s.csv          # 30 s example recording
├── src/
│   ├── ecg_config.py               # Shared paths (data, model, outputs) and class labels
│   ├── ecg_phase1.py               # Data loading, Pan-Tompkins, feature extraction
│   ├── ecg_phase2.py               # Clinical decision-rule classifier
│   ├── ecg_phase3.py               # Random Forest training & validation
│   ├── ecg_phase5_validation.py    # Nested patient-level CV + patient-bootstrap report
│   ├── ecg_recorder.py             # Record from the UNO to CSV
│   ├── ecg_ad8232.py               # software model of the AD8232 + UNO chain
│   ├── ecg_ad8232_eval.py          # AFib before/after augmentation, on simulated signals
│   ├── ecg_afe_check.py            # AD8232 simulation check
│   └── ecg_analyzer.py             # Production CLI ("Phase 4": Phases 1-3 combined)
├── backend/
│   ├── app.py                      # Flask REST API
│   ├── config.py                   # Constants (sampling rate, model path, etc.)
│   └── requirements.txt            # -r ../requirements.txt (full deps; app.py needs them)
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # React router
│   │   ├── components/             # Header, UploadForm, ResultsDisplay, MetricsGrid,
│   │   │                           #   ProbabilityChart, HistoryDashboard
│   │   ├── pages/                  # AnalysisPage, LivePage, DashboardPage
│   │   ├── services/               # api.js (HTTP client), storage.js (history)
│   │   └── utils/                  # fileValidation.js, ecgSerial.js, serialStream.js
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── tests/                          # Pytest suite (data-free: synthetic signals + mock model)
│   ├── test_classify_ecg.py        # Phase 2 clinical decision rules
│   ├── test_predict_combined.py    # Rules ↔ ML merge and fallback logic
│   ├── test_diagnosis_mapping.py   # Rule-name → canonical-label mapping
│   ├── test_signal_processing.py   # R-peak detection, entropy
│   ├── test_signal_quality.py      # Signal-quality gating and loading
│   ├── test_recorder.py            # Serial recorder
│   ├── test_patient_level_eval.py  # Patient mapping, cluster bootstrap, fold disjointness
│   ├── test_validation_scoring.py  # As-shipped (INCONCLUSIVE) scoring
│   ├── test_ad8232_augmentation.py # AD8232 training-data augmentation
│   ├── test_config.py              # Shared paths/labels stay in one place
│   ├── fixtures/                   # Serial format shared by the Python and browser tests
│   └── test_backend_api.py         # Flask endpoints
├── models/
│   └── ecg_model.joblib            # Trained Random Forest (~2.5 MB, 3-class, included)
├── outputs/
│   ├── plots/                      # Confusion matrix, ROC curves, feature importance, CIs
│   └── reports/                    # Validation report, metrics JSON, AD8232 reports
├── .github/workflows/ci.yml        # CI: ruff + pytest + frontend tests and build
├── run_all.py                      # Master runner (Phases 1 → 2 → 3 → 5, optional AD8232)
├── conftest.py                     # Pytest bootstrap
├── pyproject.toml                  # Pytest + ruff config (puts src/ and backend/ on the path)
├── requirements.txt                # All Python dependencies
├── requirements-dev.txt            # pytest + ruff, on top of the root deps
├── LICENSE
└── README.md
```

---

## Installation & Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+

### 1. Clone the repo

```bash
git clone https://github.com/Barath-1B/ecg-arrhythmia-classifier.git
cd ecg-arrhythmia-classifier
```

### 2. Set up Python environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Download the training data (only needed to retrain)

The MIT-BIH database is not included in this repo (74 MB). Download it with one command:

```bash
python -c "import wfdb; wfdb.dl_database('mitdb', 'data/mit-bih-arrhythmia-database-1.0.0/mit-bih-arrhythmia-database-1.0.0')"
```

Or download manually from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/).

### 4. Run the full ML pipeline (optional — model already included)

```bash
python run_all.py
# or faster, reusing the cached dataset:
python run_all.py --skip-build
# also regenerate the AD8232 simulation reports:
python run_all.py --with-ad8232
```

This runs Phases 1, 2, 3 and 5 and saves a new `models/ecg_model.joblib`.

**Retraining rule:** the model and everything under `outputs/` are generated files. A pull request
that changes training should commit code only; after it merges, retrain once on `master` with
`python run_all.py --with-ad8232` and commit the regenerated model, plots, reports and README
numbers together. This keeps parallel pull requests from conflicting on the same binary files.

### 5. Analyze an ECG

```bash
python src/ecg_analyzer.py samples/mitbih_100_30s.csv --patient-id DEMO
```

The analyzer expects a single-column CSV in millivolts (default 360 Hz). It prints a summary and
saves a JSON report in the current folder; use `--out-dir` to change that.

To record your own with the [AD8232 and UNO](hardware/README.md):

```bash
python src/ecg_recorder.py --list
python src/ecg_recorder.py --port COM3 --seconds 30 --out rec.csv
python src/ecg_analyzer.py rec.csv
```

### 6. Start the backend API

```bash
cd backend
python app.py
# Server starts at http://127.0.0.1:5000
```

### 7. Start the frontend

```bash
cd frontend
npm install
npm run dev
# Opens at http://localhost:5173
```

**Live Recording** needs Chrome or Edge on a computer. Uploading works in any modern browser.

### 8. Run the tests

The test suite is data-free (synthetic signals + a mock model), so it needs
neither the MIT-BIH download nor a trained model on disk.

```bash
pip install -r requirements-dev.txt   # pytest + ruff, on top of the root deps
pytest                                 # whole suite, from the repo root
ruff check .                           # lint
pytest tests/test_classify_ecg.py      # a single file
cd frontend && npm test                # serial parsing and live recording logic
```

`pyproject.toml` puts `src/` and `backend/` on the path, so tests import the
phase modules and the Flask app directly. CI (`.github/workflows/ci.yml`) runs
`ruff` + `pytest` and the frontend tests and build on every push to `master` and every PR.

---

## API Reference

### `GET /api/health`

Liveness check. Reports whether the model loaded at startup:

```json
{ "status": "ok", "model_loaded": true, "timestamp": "2026-07-08T20:47:35.205639" }
```

### `POST /api/analyze`

Upload a raw ECG CSV for analysis.

**Request:** `multipart/form-data` with:

| Field | Required | Notes |
|-------|----------|-------|
| `file` | yes | Single-column CSV in millivolts, max 16 MB |
| `patient_id` | no | Echoed back in the report |
| `sampling_rate` | no | One of `256` / `360` / `500` (default `360`); anything else is rejected with 400 |

**Response** for `samples/mitbih_100_30s.csv`:

```json
{
  "patient_id": "DEMO",
  "timestamp": "2026-12-09T00:05:27.547539",
  "diagnosis": "Normal",
  "confidence": 0.95,
  "severity": "NONE",
  "recommendation": "No immediate action required. Routine follow-up as appropriate.",
  "warnings": [
    "Low HRV: SDNN=47.6 ms (< 50.0 ms)"
  ],
  "method": "clinical_rules",
  "metrics": {
    "hr_mean": 73.8462,
    "hr_std": 4.3698,
    "rr_cv": 0.0587,
    "rr_entropy": 0.6053,
    "sdnn": 47.5824,
    "rmssd": 74.0594,
    "pnn50": 14.2857,
    "qrs_dur_mean": 93.0931,
    "qrs_dur_std": 5.6161,
    "p_wave_ratio": 1.0,
    "st_elevation": -157.9369,
    "r_peaks_detected": 37,
    "duration_s": 30.0
  },
  "ml_probabilities": {
    "Normal": 0.9999,
    "AFib": 0.0,
    "PVC": 0.0001,
    "Bradycardia": 0.0,
    "Tachycardia": 0.0
  },
  "disclaimer": "⚠️  FOR SCREENING PURPOSES ONLY. This device is NOT a diagnostic tool. Results must be reviewed by a qualified healthcare professional before any clinical decision is made. Do not use as a substitute for professional medical advice, diagnosis, or treatment.",
  "error": null,
  "analysis_id": "6be3a7cf-14d2-4114-bbb5-a837c85e4a81"
}
```

---

## Dataset & Citation

Training data and the sample recording: **MIT-BIH Arrhythmia Database**, used under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/)

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng in Med and Biol*
> 20(3):45-50 (May-June 2001). (PMID: 11446209)

> Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet.
> *Circulation* 101(23):e215-e220. June 2000.

Available at: https://physionet.org/content/mitdb/1.0.0/

---

## Medical Disclaimer

> **IMPORTANT:** This software is for screening and educational purposes only. It is NOT a
> certified medical device and has NOT been approved by the FDA or any regulatory authority.
> Results must NOT be used for clinical diagnosis or treatment decisions without review by a
> qualified healthcare professional. The authors accept no liability for clinical outcomes arising
> from use of this software.

---

## License

MIT — see [LICENSE](LICENSE).
