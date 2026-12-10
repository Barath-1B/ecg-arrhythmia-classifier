# -*- coding: utf-8 -*-
"""
ECG Monitor - AD8232 front-end SIMULATION check
===============================================
Passes MIT-BIH recordings through a software approximation of the AD8232 +
Arduino UNO input chain and asks: does the analyzer give the same answer as it
does on the original signal?

This measures AGREEMENT between two versions of the same recording. It is not
accuracy (no annotation is used), it is not a test of real hardware (no
electrode noise, motion or mains interference), and the deployed model was
trained on these same records.

    python src/ecg_afe_check.py
"""

import json
import os
import sys
from collections import Counter

import joblib
import numpy as np
from scipy.signal import butter, lfilter

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from ecg_analyzer import predict_combined
from ecg_phase1 import FS, load_mitbih_record
from ecg_phase3 import ALL_RECORDS, MODEL_PATH

REPORT_PATH = os.path.join(ROOT, "outputs", "reports", "ecg_ad8232_simulation.json")

BAND_HZ   = (0.5, 40.0)   # nominal AD8232 monitoring band
GAIN      = 1100.0
V_MID     = 1.65          # output reference (V)
V_SUPPLY  = 3.3           # AD8232 output rails: 0 to V_SUPPLY
ADC_VREF  = 5.0           # UNO default reference
ADC_MAX   = 1023
# Same clip limits as the recorder: within 5 codes of either AD8232 rail
CLIP_LOW  = 5
CLIP_HIGH = int(V_SUPPLY / ADC_VREF * ADC_MAX) - 5
SETTLE_S  = 3             # discarded first, as the recorder does
WINDOW_S  = 30


def simulate_adc(signal_mv: np.ndarray, fs: int = FS) -> np.ndarray:
    """Electrode mV -> band-pass, gain, clipping at the rails, 10-bit ADC codes."""
    # Approximation: causal 2nd-order Butterworth at each band edge. The real
    # response depends on the board's resistor and capacitor values.
    b, a  = butter(2, BAND_HZ, btype="band", fs=fs)
    volts = V_MID + lfilter(b, a, signal_mv - signal_mv[0]) * GAIN / 1000.0
    return np.floor(np.clip(volts, 0.0, V_SUPPLY) / ADC_VREF * (ADC_MAX + 1))


def adc_to_mv(adc: np.ndarray) -> np.ndarray:
    """The recorder's conversion: scale to mV, then remove the recording's median."""
    mv = adc * ADC_VREF * 1000.0 / ADC_MAX / GAIN
    return mv - np.median(mv)


def _summary(rows: list) -> dict:
    orig, sim = [r["original"] for r in rows], [r["simulated"] for r in rows]
    agree = sum(o == s for o, s in zip(orig, sim, strict=True))
    return {
        "windows"               : len(rows),
        "same_diagnosis"        : agree,
        "changed_diagnosis"     : len(rows) - agree,
        "agreement_pct"         : round(100.0 * agree / len(rows), 1),
        "afib_calls"            : {"original": orig.count("AFib"),
                                   "simulated": sim.count("AFib"),
                                   "both": sum(o == s == "AFib" for o, s in
                                               zip(orig, sim, strict=True))},
        "mean_p_wave_ratio"     : {
            k: round(float(np.nanmean([r[f"p_{k}"] for r in rows])), 3)
            for k in ("original", "simulated")},
        "diagnoses"             : {"original": dict(Counter(orig)),
                                   "simulated": dict(Counter(sim))},
    }


def _analyse(signal: np.ndarray, model) -> tuple:
    report = predict_combined(signal, FS, model)
    p = report["metrics"].get("p_wave_ratio")
    return report["diagnosis"] or "ERROR", np.nan if p is None else p


def run_check() -> dict:
    model = joblib.load(MODEL_PATH)
    model.n_jobs = 1   # one row at a time: thread start-up costs more than it saves
    win, rows, clipped = WINDOW_S * FS, [], []
    for rec in ALL_RECORDS:
        raw, _, _ = load_mitbih_record(rec, duration_s=None)
        adc       = simulate_adc(raw)
        for start in range(SETTLE_S * FS, len(raw) - win + 1, win):
            d_o, p_o = _analyse(raw[start:start + win], model)
            d_s, p_s = _analyse(adc_to_mv(adc[start:start + win]), model)
            rows.append({"record": rec, "first": start == SETTLE_S * FS,
                         "original": d_o, "simulated": d_s,
                         "p_original": p_o, "p_simulated": p_s})
        settled = adc[SETTLE_S * FS:]
        clipped.append(np.mean((settled <= CLIP_LOW) | (settled >= CLIP_HIGH)))
        print(f"  Record {rec}: {len(rows)} windows so far")
    return {
        "_note": (
            "SIMULATION, not a hardware measurement. Agreement between the "
            "analyzer's output on original MIT-BIH signals and on the same "
            "signals passed through an approximate AD8232 + UNO chain. This is "
            "agreement, NOT accuracy: no annotations are used, and the deployed "
            "model was trained on these same records. Records 102 and 104 have "
            "no MLII lead; their first channel is used."
        ),
        "chain": {"band_hz": BAND_HZ, "filter": "causal 2nd-order Butterworth band edges",
                  "gain": GAIN, "clip_v": [0.0, V_SUPPLY], "mid_v": V_MID,
                  "adc_bits": 10, "adc_vref_v": ADC_VREF, "fs_hz": FS,
                  "settling_s": SETTLE_S, "window_s": WINDOW_S},
        "first_window_per_record": _summary([r for r in rows if r["first"]]),
        "all_windows"            : _summary(rows),
        "mean_clipped_sample_pct": round(100.0 * float(np.mean(clipped)), 3),
        "records_over_1pct_clipped": [r for r, c in zip(ALL_RECORDS, clipped, strict=True)
                                      if c > 0.01],
    }


if __name__ == "__main__":
    result = run_check()
    with open(REPORT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"  Saved -> {REPORT_PATH}")
