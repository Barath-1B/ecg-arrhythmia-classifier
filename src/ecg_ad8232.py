# -*- coding: utf-8 -*-
"""
ECG Monitor - software model of the AD8232 + Arduino UNO input chain
====================================================================
Shared by the simulation check (ecg_afe_check.py), training-data
augmentation (ecg_phase3.build_dataset) and the AD8232 evaluation
(ecg_ad8232_eval.py), so all three use exactly the same chain.

    electrode mV -> band-pass -> gain -> clip at the rails -> 10-bit ADC
                 -> recorder's conversion back to mV (minus the median)

This is an approximation: the real response depends on the board's resistor
and capacitor values, and it models no electrode noise, motion or mains
interference.
"""

import numpy as np
from scipy.signal import butter, lfilter

FS        = 360
BAND_HZ   = (0.5, 40.0)   # nominal AD8232 monitoring band
GAIN      = 1100.0
V_MID     = 1.65          # output reference (V)
V_SUPPLY  = 3.3           # AD8232 output rails: 0 to V_SUPPLY
ADC_VREF  = 5.0           # UNO default reference
ADC_MAX   = 1023
# Same clip limits as the recorder: within 5 codes of either AD8232 rail
CLIP_LOW  = 5
CLIP_HIGH = int(V_SUPPLY / ADC_VREF * ADC_MAX) - 5
SETTLE_S  = 3             # filter start-up transient, discarded as the recorder does


def simulate_adc(signal_mv: np.ndarray, fs: int = FS) -> np.ndarray:
    """Electrode mV -> band-pass, gain, clipping at the rails, 10-bit ADC codes."""
    # Approximation: causal 2nd-order Butterworth at each band edge.
    b, a  = butter(2, BAND_HZ, btype="band", fs=fs)
    volts = V_MID + lfilter(b, a, signal_mv - signal_mv[0]) * GAIN / 1000.0
    return np.floor(np.clip(volts, 0.0, V_SUPPLY) / ADC_VREF * (ADC_MAX + 1))


def adc_to_mv(adc: np.ndarray) -> np.ndarray:
    """The recorder's conversion: scale to mV, then remove the recording's median."""
    mv = adc * ADC_VREF * 1000.0 / ADC_MAX / GAIN
    return mv - np.median(mv)
