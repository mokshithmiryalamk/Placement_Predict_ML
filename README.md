# Placement Prediction ML Research Console

An academic machine learning research study and full-stack placement prediction console built around a 100,000-record student placement dataset, SHAP feature attribution, and live LightGBM inference via a stateless FastAPI backend.

- **Live Frontend (Vercel Hobby):** https://placement-prediction-livid.vercel.app
- **Live Backend API (Render Free):** https://placement-prediction-backend-bpqm.onrender.com
- **API Health Check:** https://placement-prediction-backend-bpqm.onrender.com/health

> **Educational & Non-Hiring Disclaimer:** This application is an academic machine learning demonstration. The underlying LightGBM classifier achieved **56.37%** held-out accuracy against a **54.46%** held-out majority-class baseline (ROC-AUC: **0.567106**). Due to limited predictive signal in the dataset, outputs are **not** a validated estimate of individual employment prospects and must **not** be used for recruitment, candidate screening, hiring, or consequential employment decisions. Submitted candidate profiles are processed statelessly and never persisted.

---

## Architecture & Tech Stack

- **Frontend (`frontend/`):** Vanilla HTML5, CSS3 (Dark Graphite + Emerald/Sage design tokens), and modular JavaScript (`config.js`, `app.js`, `analytics-charts.js`, `shap-gallery.js`, `prediction-studio.js`). Hosted on **Vercel Hobby** (static).
- **Backend (`src/api/`):** Stateless **FastAPI** + **Uvicorn** inference server loading a pre-serialized **LightGBM** model (`artifacts/lgbm_placement_model.joblib`) with SHA-256 artifact integrity verification, strict Pydantic v2 input validation, 16 KB payload limit, and exact-origin CORS. Hosted on **Render Free** (Python 3.11.9).
- **Database:** None (stateless inference).

### Frontend Tabs
1. **Overview:** Dataset scale (100,000 rows, 26 attributes), ground-truth balance (54.46% placed), mean placed salary (13.32 LPA), peak model accuracy (56.37%), pipeline inventory, and system architecture.
2. **Research Analytics:** 6 interactive SVG/HTML cohort & benchmark visualizations with hover tooltips (Placement Distribution, College Tier Ratios, Branch Enrollment, Placed Salary Histogram, LightGBM vs. XGBoost Benchmark, Unsupervised Clustering Table).
3. **SHAP Explainability:** Interactive XGBoost / LightGBM Mean Absolute SHAP bar chart switcher + searchable, category-filtered 27-figure research evidence gallery with keyboard-accessible modal viewer.
4. **Prediction Studio:** 8-feature candidate profile builder, 3 presets (`High Experience`, `Balanced`, `At-Risk`), live FastAPI LightGBM prediction panel, separate client-side Exploratory Factor Score, and live REST API request/response inspector.

---

## Original ML Research & Model Details

### Experiment Inventory (`src/data/`, `src/models/`)
- `ingest.py` & `eda.py`: Schema validation and exploratory profiling across 100,000 student records.
- `xgb_lgbm.py`: Binary placement classification benchmarking **LightGBM** (`56.37%` accuracy) vs. **XGBoost** (`56.22%` accuracy) + `shap.TreeExplainer` attribution.
- `random_forest.py` & `decision_tree.py`: Ensemble OOB/feature-subsampling analysis and Gini/Entropy/CCP pruning.
- `linear_regression_ls.py` & `gradient_descent_lr.py`: Salary package regression on placed students (`salary_package_lpa > 0`).
- `ridge_regularization.py` & `logistic_regression.py`: Synthetic academic demonstrations of L2 regularization and decision boundaries.
- `clustering.py` & `kmeans_image.py`: Unsupervised K-Means / Agglomerative / DBSCAN cohort clustering and RGB image segmentation.

### Live Inference Model (`LightGBM_Classifier_v1`)
Reproduced identically from `src/models/xgb_lgbm.py` via `src/models/export_model.py`:
- **Split:** 80/20 stratified train/test split (`80,000` train / `20,000` test, `random_state=42`).
- **Hyperparameters:** `LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1, force_col_wise=True, n_jobs=1)`.
- **Preprocessing & Exact 13-Feature Order:** `college_tier` (1–3), `cgpa` (5.0–10.0), `backlogs` (0–5), `coding_skill_score` (0–100), `communication_skill_score` (0–100), `internships_count` (0–8), `projects_count` (0–9), followed by one-hot `branch_CSE`, `branch_Civil`, `branch_ECE`, `branch_EEE`, `branch_IT`, `branch_Mechanical`.
- **Reproduced Held-Out Metrics:** Accuracy `56.37%` (majority baseline `54.46%`), Precision `0.570508`, Recall `0.804535`, F1 `0.667606`, ROC-AUC `0.567106`.
- **Artifact:** `artifacts/lgbm_placement_model.joblib` (293,163 bytes, verified 0.0 max probability diff on serialization round-trip).

### ML Output vs. Client-Side Exploratory Factor Score
- **Live ML Model Prediction:** Executes `LightGBM_Classifier_v1` on the FastAPI backend. Reports `predicted_label` (`Placed` / `Not Placed`), `placement_probability` (`P(Placed = 1)`), and `class_probability` (model probability for the returned `predicted_class`).
- **Exploratory Factor Score:** Preserved client-side composite index (0–100) weighted by Mean Absolute SHAP magnitudes. It is **not** an ML model prediction and never substitutes for failed API inference.

---

## API Reference

- **`GET /health`** → Returns `200 OK` (`{"status":"healthy","model_loaded":true,"model_version":"LightGBM_Classifier_v1"}`) when verified artifacts are loaded, or `503` (`degraded`) otherwise.
- **`POST /api/v1/predict`**
  - Request:
    ```json
    {
      "branch": "CSE",
      "college_tier": 1,
      "cgpa": 8.65,
      "backlogs": 0,
      "coding_skill_score": 88,
      "communication_skill_score": 82,
      "internships_count": 3,
      "projects_count": 5
    }
    ```
  - Response:
    ```json
    {
      "status": "success",
      "model_version": "LightGBM_Classifier_v1",
      "predicted_class": 1,
      "predicted_label": "Placed",
      "class_probability": 0.685713,
      "placement_probability": 0.685713,
      "schema_version": "1.0.0"
    }
    ```

---

## Repository Structure

```text
├── artifacts/                  # Serialized LightGBM model + metadata JSON
├── frontend/                   # Static HTML/CSS/JS console (deployed to Vercel)
│   ├── assets/figures/         # 27 research PNG figures
│   ├── css/                    # Design tokens and responsive styles
│   └── js/                     # Config, charts, SHAP gallery, Prediction Studio
├── reports/figures/            # Original 27 PNGs + 4 evaluation CSVs
├── src/
│   ├── api/                    # FastAPI app, schemas, inference & integrity loader
│   ├── data/                   # ingest.py, eda.py, raw_placement_data.csv
│   └── models/                 # Original 9 ML scripts + export_model.py
├── tests/test_api.py           # 40 automated FastAPI & reliability tests
├── requirements.txt            # Original academic research dependencies
├── requirements-inference.txt  # Pinned production runtime dependencies
└── requirements-dev.txt        # Inference + pandas + pytest + httpx
```

---

## Local Setup & Testing

```powershell
# 1. Create and activate Python 3.11 virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install runtime + test dependencies
pip install -r requirements-dev.txt

# 3. Start FastAPI backend (port 8000)
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 4. In a second terminal, serve static frontend (port 5500)
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

*(On macOS/Linux, activate with `source .venv/bin/activate` and use the same `pip`, `uvicorn`, and `http.server` commands.)*

### Run Automated Tests
```bash
pytest tests/test_api.py -v
```
Verified **40 passed, 0 failed** covering health/readiness, SHA-256 artifact integrity, feature order/duplication guards, all 6 branches, all 3 presets, boundary inputs, 422/413/503/500 error handling, and CORS.

---

## Deployment & Free-Tier Notes
- **Frontend:** Vercel Hobby (`Root Directory: frontend`, Framework Preset: `Other`).
- **Backend:** Render Free (`pip install -r requirements-inference.txt`, `python -m uvicorn src.api.main:app --host 0.0.0.0 --port $PORT --workers 1`, Health Check: `/health`, `ALLOWED_ORIGINS=https://placement-prediction-livid.vercel.app`).
- **Cold Starts:** Render Free instances sleep after inactivity. The frontend uses a 60-second request timeout, displays a cold-start wake-up status, and provides a manual **Retry Inference** action while preserving the current profile.
