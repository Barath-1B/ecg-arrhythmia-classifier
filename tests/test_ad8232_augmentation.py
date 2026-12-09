"""The AD8232 chain model shared by the simulation check, augmentation and its evaluation."""

import numpy as np

import ecg_ad8232 as afe
import ecg_ad8232_eval as ev
import ecg_afe_check
import ecg_phase3 as p3


def _ecg_like(seconds=10, fs=afe.FS, hr=72):
    t = np.arange(int(seconds * fs)) / fs
    beat = np.exp(-((t * hr / 60) % 1 - 0.5) ** 2 / 0.0008)   # narrow peak per beat
    return 1.2 * beat + 0.3 * np.sin(2 * np.pi * 0.2 * t) + 0.5   # wander + DC offset


def test_simulated_adc_stays_inside_the_ad8232_rails():
    adc = afe.simulate_adc(_ecg_like())
    assert adc.min() >= 0
    assert adc.max() <= int(afe.V_SUPPLY / afe.ADC_VREF * (afe.ADC_MAX + 1))
    assert np.all(adc == np.floor(adc))          # integer ADC codes


def test_chain_removes_baseline_wander_and_dc():
    mv = afe.adc_to_mv(afe.simulate_adc(_ecg_like(seconds=30)))
    settled = mv[afe.SETTLE_S * afe.FS:]
    assert abs(np.median(mv)) < 1e-9
    # 0.2 Hz wander and the 0.5 mV offset are mostly gone after the 0.5 Hz high-pass
    assert abs(np.median(settled)) < 0.1


def test_simulation_check_and_training_use_the_same_chain():
    assert ecg_afe_check.simulate_adc is afe.simulate_adc
    assert ecg_afe_check.adc_to_mv is afe.adc_to_mv
    assert p3.simulate_adc is afe.simulate_adc


def test_window_features_rejects_a_flat_window():
    assert p3._window_features(np.zeros(30 * afe.FS)) is None


def test_eval_scores_afib_recall_and_counts_inconclusive_as_missed():
    afib, normal = ev.AFIB, ev.NORMAL
    y       = np.array([afib, afib, afib, afib, normal, normal])
    pred    = np.array([afib, afib, normal, afib, normal, afib])
    shipped = np.array([afib, ev.INCONCLUSIVE, normal, afib, normal, afib])
    s = ev._score(y, pred, shipped)
    assert s["afib_recall_pct"] == 75.0
    assert s["afib_recall_as_shipped_pct"] == 50.0
    assert s["inconclusive_on_afib_pct"] == 25.0
    assert s["afib_false_alarm_on_normal_pct"] == 50.0
    assert s["afib_precision_pct"] == 75.0
