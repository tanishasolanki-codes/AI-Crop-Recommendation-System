"""
train_model.py
==============================================================================
Machine Learning pipeline for the AI Crop Recommendation System.

This single script performs the complete offline ML workflow:

    Phase 2  - Exploratory Data Analysis (EDA)
    Phase 2  - Data preprocessing (features/target split, stratified split)
    Phase 3  - Model training   (Decision Tree + Random Forest)
    Phase 3  - Model evaluation (accuracy / precision / recall / F1 / CM)
    Phase 3  - Model selection + serialization (Joblib) and metadata (JSON)

Design notes
------------
* Uses only relative paths resolved from this file's location (pathlib),
  so the project is portable and never leaks absolute paths.
* No data leakage: the train/test split happens once and every metric is
  computed on the held-out test set only. Tree models need no feature
  scaling, so the only fitted preprocessing object is the target LabelEncoder,
  which is fitted on the training labels and saved separately.
* Nothing is fabricated: if the dataset is missing or malformed the script
  stops with a clear message instead of inventing data.

Run from the project root (with the virtual environment active):

    python train_model.py
==============================================================================
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

# Use a non-interactive backend so plots save to disk without opening windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow backend selection)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (all relative to this file -> portable, no hardcoded absolute paths)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "crop_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
EDA_DIR = BASE_DIR / "static" / "images" / "eda"

# Expected schema of the Crop Recommendation dataset.
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ---------------------------------------------------------------------------
# Phase 1/2 - Dataset loading and validation
# ---------------------------------------------------------------------------
def _display_path(path: Path) -> str:
    """Show a path relative to the project when possible, else as given.

    Avoids leaking absolute paths in messages while never raising when the
    path lives outside the project directory.
    """
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV and validate it before any training happens.

    Raises a clear error (instead of fabricating data) when the dataset is
    missing, empty, has the wrong columns, or contains a failed-download
    placeholder such as an HTML "404: Not Found" page.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{_display_path(path)}'.\n"
            "Download the Crop Recommendation Dataset and place it there. "
            "See the README 'Dataset' section for the exact steps."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive parse guard
        raise ValueError(
            f"Could not parse '{path.name}' as CSV. The file may be a failed "
            f"download rather than real data. Original error: {exc}"
        ) from exc

    if df.empty:
        raise ValueError(f"Dataset '{path.name}' is empty.")

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # Features must be numeric; a non-numeric cell usually means a bad file.
    non_numeric = [c for c in FEATURE_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"Feature column(s) are not numeric: {non_numeric}. "
            "The dataset file appears to be corrupted."
        )

    return df


# ---------------------------------------------------------------------------
# Phase 2 - Exploratory Data Analysis
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    """Print EDA summaries to the console and save plots under static/images/eda."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("PHASE 2 : EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(f"Dataset shape          : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Number of crops (labels): {df[TARGET_COLUMN].nunique()}")
    print(f"Missing values (total)  : {int(df.isnull().sum().sum())}")
    print(f"Duplicate rows          : {int(df.duplicated().sum())}")

    print("\nStatistical summary (features):")
    print(df[FEATURE_COLUMNS].describe().round(2).to_string())

    print("\nSamples per crop:")
    print(df[TARGET_COLUMN].value_counts().to_string())

    # 1) Crop distribution ---------------------------------------------------
    plt.figure(figsize=(11, 6))
    order = df[TARGET_COLUMN].value_counts().index
    sns.countplot(data=df, y=TARGET_COLUMN, order=order, hue=TARGET_COLUMN,
                  palette="viridis", legend=False)
    plt.title("Crop Distribution (samples per crop)")
    plt.xlabel("Number of samples")
    plt.ylabel("Crop")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "crop_distribution.png", dpi=110)
    plt.close()

    # 2) Correlation heatmap -------------------------------------------------
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[FEATURE_COLUMNS].corr(), annot=True, fmt=".2f",
                cmap="YlGnBu", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "correlation_heatmap.png", dpi=110)
    plt.close()

    # 3) Feature distributions ----------------------------------------------
    df[FEATURE_COLUMNS].hist(figsize=(12, 8), bins=30, color="#2e8b57",
                             edgecolor="white")
    plt.suptitle("Distribution of Soil & Environmental Features")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "feature_distributions.png", dpi=110)
    plt.close()

    # 4) Average nutrient profile per crop ----------------------------------
    plt.figure(figsize=(12, 7))
    nutrient_means = df.groupby(TARGET_COLUMN)[["N", "P", "K"]].mean()
    nutrient_means.plot(kind="bar", ax=plt.gca(),
                        color=["#2e8b57", "#f4a261", "#e76f51"])
    plt.title("Average N-P-K Requirement per Crop")
    plt.ylabel("Average value")
    plt.xlabel("Crop")
    plt.xticks(rotation=60, ha="right")
    plt.legend(title="Nutrient")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "npk_per_crop.png", dpi=110)
    plt.close()

    print(f"\nEDA plots saved to: {EDA_DIR.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# Phase 2 - Preprocessing
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """Clean data, split features/target, encode target, stratified split.

    Returns (X_train, X_test, y_train, y_test, label_encoder).
    The LabelEncoder is fitted on the TRAINING labels only, so no information
    from the test set is used during preprocessing.
    """
    print("\n" + "=" * 70)
    print("PHASE 2 : DATA PREPROCESSING")
    print("=" * 70)

    # Handle duplicates (the canonical dataset has none, but be defensive).
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != n_before:
        print(f"Dropped {n_before - len(df)} duplicate row(s).")

    # Drop rows with missing values if any slipped in.
    df = df.dropna().reset_index(drop=True)

    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].copy()

    # Stratified split preserves the per-crop proportions in train and test.
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_raw, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_raw
    )

    # Encode target names -> integers. Fit on training labels only.
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_raw)
    y_test = encoder.transform(y_test_raw)

    print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")
    print(f"Features : {FEATURE_COLUMNS}")
    print(f"Classes  : {len(encoder.classes_)} crops")
    print("Note: tree models are scale-invariant, so no feature scaling is applied.")

    return X_train, X_test, y_train, y_test, encoder


# ---------------------------------------------------------------------------
# Phase 3 - Training + evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test, encoder):
    """Compute and print evaluation metrics on the held-out test set."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    print(f"\n--- {name} ---")
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_,
                                zero_division=0))

    return metrics, y_pred


def save_confusion_matrix(name, y_test, y_pred, encoder, filename):
    """Save a confusion-matrix heatmap for the given model."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted crop")
    plt.ylabel("Actual crop")
    plt.tight_layout()
    plt.savefig(EDA_DIR / filename, dpi=110)
    plt.close()


# ---------------------------------------------------------------------------
# Phase 3 - Train, compare, select, save
# ---------------------------------------------------------------------------
def train_and_select(X_train, X_test, y_train, y_test, encoder, df):
    """Train both models, evaluate, pick the best, and persist artifacts."""
    print("\n" + "=" * 70)
    print("PHASE 3 : MODEL TRAINING & EVALUATION")
    print("=" * 70)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results = {}
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics, y_pred = evaluate_model(name, model, X_test, y_test, encoder)
        results[name] = {"model": model, "metrics": metrics}
        predictions[name] = y_pred
        slug = name.lower().replace(" ", "_")
        save_confusion_matrix(name, y_test, y_pred, encoder, f"cm_{slug}.png")

    # Select the best model by weighted F1 (robust, balanced dataset here).
    best_name = max(results, key=lambda n: results[n]["metrics"]["f1_weighted"])
    best_model = results[best_name]["model"]

    print("\n" + "=" * 70)
    print("MODEL SELECTION")
    print("=" * 70)
    for name in results:
        acc = results[name]["metrics"]["accuracy"]
        f1w = results[name]["metrics"]["f1_weighted"]
        print(f"{name:15s} -> accuracy={acc:.4f}, f1_weighted={f1w:.4f}")
    print(f"\nBest model selected: {best_name}")

    # ---- Persist artifacts -------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    # Per-feature ranges feed the frontend input validation and help text.
    feature_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": round(float(df[col].mean()), 2),
        }
        for col in FEATURE_COLUMNS
    }

    metadata = {
        "project": "AI Crop Recommendation System",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best_name,
        "features": FEATURE_COLUMNS,
        "n_classes": int(len(encoder.classes_)),
        "classes": list(encoder.classes_),
        "dataset_rows": int(len(df)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "metrics": {
            name: {k: round(v, 4) for k, v in results[name]["metrics"].items()}
            for name in results
        },
        "feature_ranges": feature_ranges,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    print("\nSaved artifacts:")
    print(f"  model    -> {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"  encoder  -> {ENCODER_PATH.relative_to(BASE_DIR)}")
    print(f"  metadata -> {METADATA_PATH.relative_to(BASE_DIR)}")

    return best_name, metadata


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    print("AI Crop Recommendation System - Model Training Pipeline")
    try:
        df = load_and_validate_dataset(DATASET_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    run_eda(df)
    X_train, X_test, y_train, y_test, encoder = preprocess(df)
    best_name, _ = train_and_select(X_train, X_test, y_train, y_test, encoder, df)

    print("\n" + "=" * 70)
    print(f"DONE. Best model '{best_name}' is ready for the Flask app.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
