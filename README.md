# AI Crop Recommendation System

A machine-learning web application that recommends a suitable crop from soil
nutrient levels and local weather conditions. The user enters seven parameters —
Nitrogen, Phosphorus, Potassium, temperature, humidity, soil pH and rainfall —
and a trained **Random Forest** classifier returns the best-matched crop out of
22, served through a Flask web interface and a JSON REST API.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-2.1-013243?logo=numpy&logoColor=white">
  <img alt="Bootstrap" src="https://img.shields.io/badge/Bootstrap-5-7952B3?logo=bootstrap&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-18%20passing-brightgreen">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Machine-Learning Workflow](#machine-learning-workflow)
- [Model Performance](#model-performance)
- [Project Architecture](#project-architecture)
- [Screenshots](#screenshots)
- [Installation and Execution](#installation-and-execution)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License and Attribution](#license-and-attribution)

---

## Overview

### The problem

Choosing the right crop for a plot of land depends on soil chemistry (nutrient
content and pH) and local climate (temperature, humidity and rainfall). Getting
this wrong can waste a growing season. New or small-scale growers rarely have an
easy, data-driven way to match these measurable conditions to a well-suited crop.

### How machine learning helps

The relationship between soil/weather parameters and a suitable crop is complex
and non-linear, but it is learnable from historical data. This project trains a
supervised classifier on 2,200 labelled records spanning 22 crops. The model
learns the characteristic parameter ranges of each crop and, given a new set of
seven inputs, predicts the crop whose learned profile best matches them. The
result is a fast, repeatable, data-driven starting point for crop selection.

> **Disclaimer:** All recommendations are machine-learning predictions based
> only on the seven supplied parameters. They are decision support, not a
> guarantee of real-world agricultural outcomes, and do not account for market,
> pest, irrigation or policy factors.

---

## Features

All features listed below are implemented in this repository.

- **Crop recommendation** — predicts one of 22 crops from the seven input
  parameters using a trained Random Forest model, and reports the model's
  confidence (class probability).
- **Input validation** — both client-side (HTML5 constraints and JavaScript)
  and server-side (Flask) validation. Every field must be present, numeric,
  finite and within a sensible range; clear messages are shown otherwise.
- **Prediction results page** — displays the recommended crop, a short crop
  description, the model's confidence, and the exact inputs that were submitted.
- **Flask web interface** — Home, Predict, Result and About pages built with
  Bootstrap 5, plus a loading indicator during prediction and a browser-side
  prediction history (last 10, stored in `localStorage`).
- **REST API endpoint** — `POST /api/predict` accepts JSON and returns a JSON
  recommendation, usable independently of the web UI.
- **Model evaluation and visualization** — the training pipeline produces
  accuracy, precision, recall and F1 metrics, per-class classification reports,
  confusion matrices, and EDA plots (crop distribution, correlation heatmap,
  feature distributions, per-crop N-P-K profile). Live metrics are shown on the
  About page, read from `model/model_metadata.json`.
- **Error pages** — custom 404 and 500 pages, and graceful handling (HTTP 503)
  when the model has not been trained yet.

---

## Technology Stack

**Language**
- Python 3.12

**Machine Learning**
- scikit-learn (Random Forest Classifier, Decision Tree Classifier)
- Joblib (model serialization)

**Data and Visualization**
- pandas, NumPy
- matplotlib, seaborn

**Backend**
- Flask (web app + JSON REST API)

**Frontend**
- HTML5, CSS3, JavaScript
- Bootstrap 5

**Testing**
- pytest

---

## Dataset

The project uses the public **Crop Recommendation Dataset**.

| Property | Value |
|----------|-------|
| Records | 2,200 |
| Crop classes (target) | 22 |
| Class balance | 100 samples per crop (perfectly balanced) |
| Missing values | 0 |
| Duplicate rows | 0 |

**Input parameters (features):**

| Feature | Description | Unit |
|---------|-------------|------|
| `N` | Nitrogen content in soil | kg/ha |
| `P` | Phosphorus content in soil | kg/ha |
| `K` | Potassium content in soil | kg/ha |
| `temperature` | Ambient temperature | °C |
| `humidity` | Relative humidity | % |
| `ph` | Soil pH | — |
| `rainfall` | Rainfall | mm |

**Target:** `label` — the recommended crop (e.g. rice, maize, banana, coffee).

The dataset file lives at `dataset/Crop_recommendation.csv`. The training script
validates the file (columns, numeric types, non-empty) before training and
refuses to run on a missing or corrupt file rather than inventing data.

---

## Machine-Learning Workflow

The complete offline pipeline is implemented in `train_model.py`:

1. **Exploratory Data Analysis (EDA)** — dataset shape, missing-value and
   duplicate checks, statistical summaries, crop distribution, correlation
   heatmap, feature distributions and per-crop N-P-K profile. Plots are saved to
   `static/images/eda/`.
2. **Data preprocessing** — defensive removal of duplicates/NAs, separation of
   features and target, and target encoding with `LabelEncoder`.
3. **Train-test split** — an 80/20 **stratified** split preserves the
   per-crop balance. The `LabelEncoder` is fitted on the training labels only,
   so no test information leaks into preprocessing.
4. **Model training** — a Decision Tree and a Random Forest (200 trees) are
   trained on the training set.
5. **Model comparison** — both models are compared on held-out test data.
6. **Evaluation** — accuracy, precision, recall and F1 (macro and weighted),
   per-class classification reports and confusion matrices.
7. **Prediction** — the selected model and the label encoder are saved with
   Joblib (`crop_model.pkl`, `label_encoder.pkl`) and metrics are written to
   `model_metadata.json`. The Flask app loads these artifacts to serve
   predictions.

> Tree-based models are scale-invariant, so no feature scaling is applied — a
> deliberate, documented choice rather than an omission.

---

## Model Performance

Measured on the held-out 20% test set (440 samples, `random_state=42`). These
are the actual results produced by `train_model.py`.

| Model | Test Accuracy |
|-------|--------------:|
| **Random Forest** (selected) | **99.55%** |
| Decision Tree | 97.95% |

Detailed metrics for the selected Random Forest model (weighted averages):

| Metric | Score |
|--------|------:|
| Accuracy | 99.55% |
| Precision | 99.57% |
| Recall | 99.55% |
| F1-score | 99.55% |

> These are **test-set** results on a clean, well-separated 22-class dataset.
> They are not a guarantee of real-world agricultural outcomes. Confusion
> matrices and EDA plots are available in `static/images/eda/`.

---

## Project Architecture

```
AI-Crop-Recommendation-System/
├── dataset/
│   └── Crop_recommendation.csv      # 2,200-row validated dataset
├── model/
│   ├── crop_model.pkl               # trained Random Forest (Joblib)
│   ├── label_encoder.pkl            # target LabelEncoder (Joblib)
│   └── model_metadata.json          # metrics + feature ranges
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│       └── eda/                     # EDA + confusion-matrix plots
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   ├── about.html
│   ├── 404.html
│   └── 500.html
├── tests/
│   ├── test_app.py                  # routes, validation, API, error pages
│   └── test_pipeline.py             # dataset, artifacts, prediction
├── app.py                           # Flask backend + REST API
├── train_model.py                   # ML pipeline (EDA -> train -> evaluate -> save)
├── requirements.txt
├── README.md
└── .gitignore
```

`train_model.py` is the offline pipeline that produces the artifacts in
`model/`; `app.py` only loads and uses those artifacts at runtime.

---

## Screenshots
<img width="1886" height="910" alt="image" src="https://github.com/user-attachments/assets/c2aca52c-07af-46c4-90ba-95740f6c64c7" />
<img width="1905" height="912" alt="image" src="https://github.com/user-attachments/assets/f1479273-b902-4504-b8f7-d2d555922b6f" />
<img width="1074" height="915" alt="image" src="https://github.com/user-attachments/assets/15cfb0f5-de39-4d35-abb4-6c0e33b7a286" />
<img width="1051" height="916" alt="image" src="https://github.com/user-attachments/assets/37d04ba7-797b-47f3-b0b3-ab1d34f6c980" />

> The images below are not yet committed. Capture them from the running app and
> save them to a `docs/screenshots/` folder in the repository root (create the
> folder if it does not exist). Once the files exist at the paths below, GitHub
> will render them automatically.

| Page | Expected file path |
|------|--------------------|
| Homepage | `docs/screenshots/homepage.png` |
| Crop prediction form | `docs/screenshots/predict-form.png` |
| Prediction result | `docs/screenshots/result.png` |
| About page | `docs/screenshots/about.png` |

<!-- After capturing the screenshots, uncomment the lines below:
![Homepage](docs/screenshots/homepage.png)
![Crop prediction form](docs/screenshots/predict-form.png)
![Prediction result](docs/screenshots/result.png)
![About page](docs/screenshots/about.png)
-->

---

## Installation and Execution

These instructions are Windows-friendly (PowerShell). Python 3.12 is recommended.

**1. Clone the repository**

```powershell
git clone https://github.com/tanishasolanki-codes/AI-Crop-Recommendation-System.git
cd AI-Crop-Recommendation-System
```

**2. Create and activate a virtual environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by execution policy, allow it for this session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**3. Install the requirements**

```powershell
pip install -r requirements.txt
```

**4. (Optional) Retrain the model**

The trained artifacts are included, so this step is optional. To regenerate the
model, encoder, metadata and EDA plots:

```powershell
python train_model.py
```

**5. Run the Flask application**

```powershell
python app.py
```

**6. Open the application in a browser**

Navigate to:

```
http://127.0.0.1:5000
```

---

## API Documentation

### `POST /api/predict`

Returns a crop recommendation for a set of soil/weather parameters.

**Request**

- Method: `POST`
- Content-Type: `application/json`
- Body: all seven parameters as numbers.

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.9,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202.9
}
```

Example with curl:

```bash
curl -X POST http://127.0.0.1:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"N\":90,\"P\":42,\"K\":43,\"temperature\":20.9,\"humidity\":82,\"ph\":6.5,\"rainfall\":202.9}"
```

**Successful response — `200 OK`**

```json
{
  "recommended_crop": "rice",
  "confidence": 93.5,
  "inputs": {
    "N": 90.0,
    "P": 42.0,
    "K": 43.0,
    "temperature": 20.9,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 202.9
  },
  "note": "This is a model prediction based on the supplied parameters, not a guarantee of agricultural success."
}
```

**Validation error — `400 Bad Request`**

Returned when a field is missing, non-numeric, or out of range:

```json
{
  "errors": {
    "ph": "Soil pH must be between 0 and 14."
  }
}
```

A non-JSON body also returns `400` with `{"error": "Request body must be valid JSON."}`.

**Model not available — `503 Service Unavailable`**

Returned when the model has not been trained yet:

```json
{
  "error": "Model is not available. Run train_model.py first."
}
```

---

## Testing

The project includes an automated test suite (18 tests) covering dataset
validation, model artifacts and prediction, Flask routes, input validation, the
JSON API and error handling.

```powershell
python -m pytest
```

---

## Future Improvements

- **Live weather integration** — auto-fill temperature, humidity and rainfall
  from a weather API based on location.
- **Soil testing integration** — import N, P, K and pH directly from soil-test
  reports or IoT soil sensors.
- **More regional crop recommendations** — expand the dataset with region- and
  season-specific crops and retrain.
- **Cloud deployment** — containerize with Docker and deploy behind a production
  WSGI server (e.g. gunicorn) on a cloud platform.
- **Top-N suggestions** — return the top three crops with their probabilities.
- **Cross-validation and tuning** — k-fold cross-validation and hyperparameter
  tuning for more robust metric estimates.

---

## Author

**Tanisha Solanki**

- GitHub: [tanishasolanki-codes](https://github.com/tanishasolanki-codes)
- LinkedIn: [Tanisha Solanki](https://www.linkedin.com/in/tanisha-solanki-b7585823a/)

---

## License and Attribution

Educational / portfolio project. Dataset credit: the public Crop Recommendation
Dataset (Kaggle, Atharva Ingle). Verify the dataset's own license before any
commercial use.
