"""Shared paths and labels live in ecg_config; modules must not drift from it."""

import os

import ecg_analyzer
import ecg_config
import ecg_phase3
import ecg_phase5_validation


def test_class_labels_come_from_one_place():
    assert ecg_analyzer.CLASSES is ecg_config.CLASSES
    assert ecg_phase3.CLASSES is ecg_config.CLASSES
    assert ecg_phase5_validation.CLASSES is ecg_config.CLASSES
    assert ecg_config.CLASSES == ["Normal", "AFib", "PVC", "Bradycardia", "Tachycardia"]


def test_paths_are_under_the_repo_root():
    root = os.path.dirname(os.path.dirname(os.path.abspath(ecg_config.__file__)))
    assert ecg_config.ROOT == root
    for path in (ecg_config.DB_PATH, ecg_config.DATASET_PATH, ecg_config.MODEL_PATH,
                 ecg_config.PLOTS_DIR, ecg_config.REPORTS_DIR):
        assert path.startswith(root + os.sep)
    assert os.path.isfile(ecg_config.MODEL_PATH)
