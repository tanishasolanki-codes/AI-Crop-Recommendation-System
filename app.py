"""
app.py
==============================================================================
Flask backend for the AI Crop Recommendation System.

Responsibilities
----------------
* Load the trained model, label encoder and metadata once at startup.
* Serve the web pages (home, predict, result, about).
* Validate user input on the backend (never trust the browser alone).
* Expose a small JSON REST API at /api/predict.
* Provide friendly 404 and 500 error pages.

The model is never retrained here; this file only *uses* the artifacts
produced by train_model.py. If those artifacts are missing, prediction routes
fail gracefully with a clear message instead of crashing.
==============================================================================
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Paths (relative to this file -> portable)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "crop_model.pkl"
ENCODER_PATH = BASE_DIR / "model" / "label_encoder.pkl"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Human-friendly labels + units + sensible UI bounds for each input field.
# Bounds are a little wider than the dataset min/max so edge inputs are allowed.
FIELD_META = {
    "N":           {"label": "Nitrogen (N)",     "unit": "kg/ha", "min": 0,   "max": 150, "step": 1},
    "P":           {"label": "Phosphorus (P)",   "unit": "kg/ha", "min": 0,   "max": 150, "step": 1},
    "K":           {"label": "Potassium (K)",    "unit": "kg/ha", "min": 0,   "max": 210, "step": 1},
    "temperature": {"label": "Temperature",      "unit": "°C",    "min": 0,   "max": 55,  "step": 0.1},
    "humidity":    {"label": "Humidity",         "unit": "%",     "min": 0,   "max": 100, "step": 0.1},
    "ph":          {"label": "Soil pH",          "unit": "",      "min": 0,   "max": 14,  "step": 0.1},
    "rainfall":    {"label": "Rainfall",         "unit": "mm",    "min": 0,   "max": 350, "step": 0.1},
}

# Emoji icon + one-line description per crop (for a nicer result page).
CROP_INFO = {
    "rice": ("🌾", "A water-intensive cereal grown in warm, humid, high-rainfall regions."),
    "maize": ("🌽", "A versatile cereal (corn) suited to moderate temperature and rainfall."),
    "chickpea": ("🫛", "A protein-rich pulse that prefers cooler, drier conditions."),
    "kidneybeans": ("🫘", "A legume needing moderate warmth and well-drained soil."),
    "pigeonpeas": ("🫛", "A drought-tolerant pulse common in semi-arid areas."),
    "mothbeans": ("🫘", "A hardy, drought-resistant legume for hot, dry climates."),
    "mungbean": ("🫛", "A short-duration pulse that likes warm, moderately humid weather."),
    "blackgram": ("🫘", "A warm-season pulse valued for its high protein content."),
    "lentil": ("🫛", "A cool-season pulse grown in low-rainfall regions."),
    "pomegranate": ("🍎", "A fruit crop thriving in semi-arid, warm climates."),
    "banana": ("🍌", "A tropical fruit needing high humidity and steady warmth."),
    "mango": ("🥭", "A tropical fruit tree that likes warm temperatures."),
    "grapes": ("🍇", "A fruit crop suited to warm, dry growing seasons."),
    "watermelon": ("🍉", "A warm-season fruit requiring plenty of sunshine."),
    "muskmelon": ("🍈", "A warm-season melon preferring moderate humidity."),
    "apple": ("🍎", "A temperate fruit needing cool conditions."),
    "orange": ("🍊", "A citrus fruit grown in warm, subtropical climates."),
    "papaya": ("🪴", "A fast-growing tropical fruit that likes warmth and humidity."),
    "coconut": ("🥥", "A tropical palm crop needing high humidity and rainfall."),
    "cotton": ("☁️", "A fibre crop suited to warm climates with moderate rainfall."),
    "jute": ("🌿", "A fibre crop grown in warm, humid, high-rainfall regions."),
    "coffee": ("☕", "A plantation crop grown in warm, humid, shaded highlands."),
}

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Artifact loading (done once at import/startup)
# ---------------------------------------------------------------------------
def load_artifacts():
    """Load model, encoder and metadata. Returns (model, encoder, metadata).

    Any piece that is missing or unreadable is returned as None so the app
    can still start and show a helpful message rather than crashing.
    """
    model = encoder = metadata = None
    try:
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
        if ENCODER_PATH.exists():
            encoder = joblib.load(ENCODER_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH, encoding="utf-8") as fp:
                metadata = json.load(fp)
    except Exception as exc:  # pragma: no cover - defensive
        app.logger.error("Failed to load model artifacts: %s", exc)
    return model, encoder, metadata


MODEL, ENCODER, METADATA = load_artifacts()
MODEL_READY = MODEL is not None and ENCODER is not None


# ---------------------------------------------------------------------------
# Validation + prediction helpers
# ---------------------------------------------------------------------------
def validate_inputs(raw: dict):
    """Validate and convert the 7 raw string inputs.

    Returns (values_dict, errors_dict). ``values_dict`` maps each feature to a
    float when valid; ``errors_dict`` maps a feature to an error message when
    invalid. ``values_dict`` keeps whatever the user typed for re-display.
    """
    values = {}
    errors = {}
    for key in FEATURE_COLUMNS:
        meta = FIELD_META[key]
        raw_value = (raw.get(key) or "").strip()

        if raw_value == "":
            errors[key] = f"{meta['label']} is required."
            values[key] = ""
            continue

        try:
            num = float(raw_value)
        except ValueError:
            errors[key] = f"{meta['label']} must be a number."
            values[key] = raw_value
            continue

        if not np.isfinite(num):
            errors[key] = f"{meta['label']} must be a finite number."
            values[key] = raw_value
            continue

        if num < meta["min"] or num > meta["max"]:
            errors[key] = (
                f"{meta['label']} must be between {meta['min']} and {meta['max']}"
                f"{(' ' + meta['unit']) if meta['unit'] else ''}."
            )
            values[key] = raw_value
            continue

        values[key] = num

    return values, errors


def predict_crop(values: dict):
    """Run the model on validated numeric inputs.

    Returns a dict with the recommended crop, its icon/description and the
    model's confidence (probability of the top class, when available).
    """
    # Build a single-row DataFrame with the exact training feature order.
    row = pd.DataFrame([[values[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred_idx = MODEL.predict(row)[0]
    crop = ENCODER.inverse_transform([pred_idx])[0]

    confidence = None
    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba(row)[0]
        confidence = round(float(np.max(proba)) * 100, 2)

    icon, description = CROP_INFO.get(crop, ("🌱", "A crop suited to the given conditions."))
    return {
        "crop": crop,
        "crop_title": crop.capitalize(),
        "icon": icon,
        "description": description,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", model_ready=MODEL_READY)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Show the input form (GET) and process a submission (POST)."""
    if not MODEL_READY:
        # The model has not been trained yet.
        return render_template(
            "predict.html",
            fields=FIELD_META,
            feature_order=FEATURE_COLUMNS,
            values={},
            errors={},
            model_ready=False,
        ), 503

    if request.method == "POST":
        values, errors = validate_inputs(request.form)
        if errors:
            # Re-render the form with messages and the user's entered values.
            return render_template(
                "predict.html",
                fields=FIELD_META,
                feature_order=FEATURE_COLUMNS,
                values=values,
                errors=errors,
                model_ready=True,
            ), 400

        result = predict_crop(values)
        return render_template(
            "result.html",
            result=result,
            inputs=values,
            fields=FIELD_META,
            feature_order=FEATURE_COLUMNS,
        )

    # GET -> empty form
    return render_template(
        "predict.html",
        fields=FIELD_META,
        feature_order=FEATURE_COLUMNS,
        values={},
        errors={},
        model_ready=True,
    )


@app.route("/about")
def about():
    return render_template("about.html", metadata=METADATA, model_ready=MODEL_READY)


# ---------------------------------------------------------------------------
# JSON REST API
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict from a JSON body, e.g.

        {"N":90,"P":42,"K":43,"temperature":20.9,
         "humidity":82,"ph":6.5,"rainfall":202.9}

    Returns JSON {recommended_crop, confidence, inputs} or an errors object.
    """
    if not MODEL_READY:
        return jsonify({"error": "Model is not available. Run train_model.py first."}), 503

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    values, errors = validate_inputs({k: str(payload.get(k, "")) for k in FEATURE_COLUMNS})
    if errors:
        return jsonify({"errors": errors}), 400

    result = predict_crop(values)
    return jsonify({
        "recommended_crop": result["crop"],
        "confidence": result["confidence"],
        "inputs": {k: values[k] for k in FEATURE_COLUMNS},
        "note": "This is a model prediction based on the supplied parameters, "
                "not a guarantee of agricultural success.",
    })


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_error):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(_error):
    return render_template("500.html"), 500


if __name__ == "__main__":
    # debug=True is convenient for local development only.
    app.run(host="127.0.0.1", port=5000, debug=True)
