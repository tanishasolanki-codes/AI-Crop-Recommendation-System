"""
Tests for the data/model pipeline (dataset, artifacts, prediction).

Run from the project root with:  python -m pytest
"""

import json
from pathlib import Path

import joblib
import pytest

import train_model as tm

BASE_DIR = Path(__file__).resolve().parent.parent


# ---- Dataset loading & validation ----------------------------------------
def test_dataset_loads_and_is_valid():
    df = tm.load_and_validate_dataset(tm.DATASET_PATH)
    assert df.shape[1] == 8
    assert df.shape[0] >= 2000
    for col in tm.FEATURE_COLUMNS + [tm.TARGET_COLUMN]:
        assert col in df.columns
    assert df.isnull().sum().sum() == 0


def test_missing_dataset_raises(tmp_path):
    missing = tmp_path / "nope.csv"
    with pytest.raises(FileNotFoundError):
        tm.load_and_validate_dataset(missing)


def test_corrupt_dataset_raises(tmp_path):
    # Simulate a failed download (the exact bug this project started with).
    bad = tmp_path / "Crop_recommendation.csv"
    bad.write_text("404: Not Found")
    with pytest.raises(ValueError):
        tm.load_and_validate_dataset(bad)


# ---- Saved artifacts exist and load ---------------------------------------
def test_model_artifacts_exist():
    assert tm.MODEL_PATH.exists(), "Run train_model.py to create the model."
    assert tm.ENCODER_PATH.exists()
    assert tm.METADATA_PATH.exists()


def test_model_and_encoder_load_and_predict():
    model = joblib.load(tm.MODEL_PATH)
    encoder = joblib.load(tm.ENCODER_PATH)
    # A known rice-like sample should predict a valid crop label.
    import pandas as pd
    row = pd.DataFrame([[90, 42, 43, 20.9, 82, 6.5, 202.9]],
                       columns=tm.FEATURE_COLUMNS)
    pred = model.predict(row)
    crop = encoder.inverse_transform(pred)[0]
    assert crop in encoder.classes_


def test_metadata_contains_real_metrics():
    with open(tm.METADATA_PATH, encoding="utf-8") as fp:
        meta = json.load(fp)
    assert meta["n_classes"] == 22
    assert set(meta["features"]) == set(tm.FEATURE_COLUMNS)
    for name, m in meta["metrics"].items():
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["f1_weighted"] <= 1.0
