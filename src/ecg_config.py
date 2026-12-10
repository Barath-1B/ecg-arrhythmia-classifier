# -*- coding: utf-8 -*-
"""
ECG Monitor - shared paths and class labels
===========================================
Single source of truth for where data, the model and outputs live, and for
the five diagnosis labels. Every pipeline module imports from here, so a path
or label changes in one place.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR     = os.path.join(ROOT, "data")
DB_PATH      = os.path.join(DATA_DIR, "mit-bih-arrhythmia-database-1.0.0",
                            "mit-bih-arrhythmia-database-1.0.0")
DATASET_PATH = os.path.join(DATA_DIR, "ecg_dataset_cache.npz")

MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "ecg_model.joblib")

PLOTS_DIR   = os.path.join(ROOT, "outputs", "plots")
REPORTS_DIR = os.path.join(ROOT, "outputs", "reports")

# Canonical diagnosis labels. The index of each label is its class id in the
# model, the dataset cache and the API's ml_probabilities; do not reorder.
CLASSES   = ["Normal", "AFib", "PVC", "Bradycardia", "Tachycardia"]
N_CLASSES = len(CLASSES)
