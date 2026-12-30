# 🌱 AI Crop Recommendation System

An end-to-end machine-learning web application that recommends the most suitable
crop from soil-nutrient and weather inputs. Enter **N, P, K, temperature,
humidity, soil pH and rainfall**, and a trained **Random Forest** model suggests
a crop — served through a responsive **Flask + Bootstrap 5** interface.

> **Disclaimer:** Recommendations are machine-learning predictions based only on
> the supplied parameters. They are decision support, **not** a guarantee of
> agricultural success, and do not account for market, pest, irrigation or
> policy factors.

---

## 1. Project Overview

The system maps seven measurable soil/environmental parameters to one of 22
crops using a supervised classifier trained on a public, balanced dataset. The
project covers the full ML lifecycle: EDA → preprocessing → training →
evaluation → model serialization → deployment behind a web UI and a JSON REST API.

## 2. Problem Statement

Choosing the right crop for a given plot depends on soil chemistry and local
climate. Inexperienced growers may pick sub-optimal crops. This project provides
a quick, data-driven starting point by predicting a well-matched crop from
easily measured parameters.

## 3. Objectives

- Build a reliable multi-class crop classifier.
- Compare Decision Tree and Random Forest and select the stronger model.
- Expose the model through a clean, responsive web application and a REST API.
- Follow good engineering practice: validation, error handling, tests, no data
  leakage, and no fabricated results.

## 4. Features

- Home, Predict, Result and About pages (responsive, mobile-friendly).
- Input validation on **both** the frontend (HTML5 + JS) and backend (Flask).
- Loading indicator while a prediction is processed.
- Model-confidence display on the result page.
- Prediction history stored in the browser via `localStorage` (last 10).
- "About" page shows **real** evaluation metrics read live from
  `model/model_metadata.json`.
- JSON REST API at `POST /api/predict`.
- Friendly **404** and **500** error pages.

## 5. Technology Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.12 |
| ML | scikit-learn (Decision Tree, Random Forest) |
| Data | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Backend | Flask (+ JSON REST API) |
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5 |
| Model storage | Joblib |
| Testing | pytest |

## 6. Dataset Information & Attribution

- **Name:** Crop Recommendation Dataset
- **Size:** 2,200 rows × 8 columns
- **Target:** `label` — 22 crops, perfectly balanced (100 samples each)
- **Features:** `N`, `P`, `K`, `temperature` (°C), `humidity` (%), `ph`,
  `rainfall` (mm)
- **Quality:** 0 missing values, 0 duplicate rows (validated before training)

This is the widely-used public "Crop Recommendation Dataset" (originally
published on Kaggle by Atharva Ingle, built from augmented rainfall/climate and
fertilizer data for India). Place the CSV at `dataset/Crop_recommendation.csv`.

### How to obtain the dataset

The dataset ships in this repository. If you need a fresh copy:

1. **Kaggle:** search "Crop Recommendation Dataset" (Atharva Ingle) and download
   `Crop_recommendation.csv`.
2. Confirm it has the 8 columns listed above and 2,200 rows.
3. Save it as `dataset/Crop_recommendation.csv` (overwrite the existing file).
4. Re-run `python train_model.py` to retrain on your copy.

> The training script **validates** the file first and refuses to train on a
> missing, empty or corrupt dataset (e.g. a failed download that contains an
> HTML "404" page) rather than inventing data.

## 7. Machine-Learning Workflow

1. **EDA** — shape, missing values, duplicates, statistical summary, crop
   distribution, correlation heatmap, feature distributions, per-crop N-P-K
   profile. Plots are saved to `static/images/eda/`.
2. **Preprocessing** — drop duplicates/NAs (defensive), split features/target,
   **stratified** 80/20 train/test split, `LabelEncoder` on the target fitted on
   **training labels only** (no leakage). Tree models are scale-invariant, so no
   feature scaling is applied.
3. **Training** — Decision Tree and Random Forest (200 trees).
4. **Evaluation** — accuracy, precision, recall, F1 (macro & weighted),
   per-class classification report, and confusion matrices (saved as PNGs).
5. **Selection & saving** — best model (by weighted F1) saved with Joblib;
   metrics + feature ranges written to `model/model_metadata.json`.

## 8. Model Comparison & Evaluation Results

Measured on the held-out 20% test set (440 samples, `random_state=42`). These
are the **actual** results produced by `train_model.py` — reproduce them by
running it yourself.

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|-------|---------:|---------------------:|------------------:|--------------:|
| Decision Tree | 97.95% | 98.06% | 97.95% | 97.94% |
| **Random Forest ✅ (selected)** | **99.55%** | **99.57%** | **99.55%** | **99.55%** |

**Selected model:** Random Forest. Confusion matrices and EDA plots are in
`static/images/eda/`.

> The near-perfect scores reflect this dataset: 22 well-separated classes that
> are cleanly distinguishable from the seven features. They are honest test-set
> numbers, not a claim of real-world field accuracy.

## 9. Project Architecture

```
Browser (Bootstrap 5 UI + JS validation, loading overlay, localStorage history)
      │  HTML form POST  /  JSON  POST /api/predict
      ▼
Flask app.py  ──► validate inputs ──► load model + encoder (Joblib, at startup)
      │                                   │
      │                                   ▼
      │                         Random Forest .predict() + .predict_proba()
      ▼
Rendered result page / JSON response
```

`train_model.py` is the **offline** pipeline that produces the artifacts in
`model/`. `app.py` only *consumes* those artifacts at runtime.

## 10. Folder Structure

```
AI-Crop-Recommendation/
├── dataset/
│   └── Crop_recommendation.csv        # validated 2,200-row dataset
├── model/
│   ├── crop_model.pkl                 # trained Random Forest (Joblib)
│   ├── label_encoder.pkl              # target LabelEncoder (Joblib)
│   └── model_metadata.json            # real metrics + feature ranges
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/eda/                    # EDA + confusion-matrix plots
├── templates/
│   ├── base.html  index.html  predict.html  result.html
│   ├── about.html  404.html  500.html
├── tests/
│   ├── test_pipeline.py               # dataset, artifacts, prediction
│   └── test_app.py                    # routes, validation, API, errors
├── train_model.py                     # ML pipeline (EDA→train→evaluate→save)
├── app.py                             # Flask backend + REST API
├── requirements.txt
├── INTERVIEW_NOTES.md                 # architecture & interview prep
├── README.md
└── .gitignore
```

## 11. Installation (Windows 11 + VS Code)

Open a terminal in the project root and run:

```powershell
# 1. (If starting fresh) create and enter the project folder
#    mkdir AI-Crop-Recommendation; cd AI-Crop-Recommendation

# 2. Create a virtual environment (Python 3.12)
python -m venv .venv

# 3. Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1
#    If activation is blocked, allow it for this session:
#    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 4. Install dependencies
pip install -r requirements.txt
```

## 12. How to Run

```powershell
# 5. Train the models (creates model/*.pkl, metadata, and EDA plots)
python train_model.py

# 6. Start the Flask app
python app.py

# 7. Open the application in a browser
#    http://127.0.0.1:5000
```

Run the tests any time with:

```powershell
python -m pytest
```

### REST API example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"N\":90,\"P\":42,\"K\":43,\"temperature\":20.9,\"humidity\":82,\"ph\":6.5,\"rainfall\":202.9}"
# -> {"recommended_crop":"rice","confidence":93.5, ...}
```

## 13. Screenshots

Add screenshots here after running the app locally:

- `Home page` — hero + "Get Crop Recommendation" CTA.
- `Predict page` — input form with validation.
- `Result page` — recommended crop, confidence, submitted inputs, history.
- `About page` — live model metrics table.

EDA and confusion-matrix images are generated at `static/images/eda/`.

## 14. Future Improvements

- Add more algorithms (XGBoost, SVM) and hyperparameter tuning (GridSearchCV).
- Cross-validation for more robust metric estimates.
- Top-3 crop suggestions with probabilities.
- Integrate live weather/soil APIs to pre-fill inputs.
- Containerize (Docker) and deploy behind a production WSGI server (gunicorn).
- Add internationalization and local-language crop names.

---

## 15. Author

- **Developed by:** Tanisha Solanki
- **Project:** AI-Based Crop Recommendation System

---

### License & attribution

Educational / portfolio project. Dataset credit: the public Crop Recommendation
Dataset (Kaggle, Atharva Ingle). Verify the dataset's own license before any
commercial use.
