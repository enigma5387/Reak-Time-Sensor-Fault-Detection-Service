# ⚡ Sensor Live - Real-Time Sensor Fault Detection System

An enterprise-grade, end-to-end Machine Learning pipeline and FastAPI Web Application built to ingest live sensor telemetry data, validate schema & data drift, apply robust feature transformations, train XGBoost classifiers, and serve real-time fault predictions (`POS` vs `NEG`).

---

## 🏗️ Project Architecture

```text
SENSORLIVEE/
├── .gitignore
├── requirements.txt
├── setup.py
├── README.md
├── main.py                  # CLI pipeline runner
├── app.py                   # FastAPI web app & interactive dashboard
└── sensor/
    ├── __init__.py
    ├── logger.py            # Timestamped logging system
    ├── exception.py         # Detailed traceback exception handler
    ├── configuration/       # MongoDB / Database configuration
    ├── constant/            # Pipeline & schema constants
    ├── entity/              # Config & Artifact dataclasses
    ├── utils/               # Model evaluation & file helpers
    ├── components/          # Pipeline stages:
    │   ├── data_ingestion.py
    │   ├── data_validation.py
    │   ├── data_transformation.py
    │   ├── model_trainer.py
    │   ├── model_evaluation.py
    │   └── model_pusher.py
    └── pipeline/            # Training & Prediction Orchestration
        ├── training_pipeline.py
        └── prediction_pipeline.py
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Execute Training Pipeline (CLI)
To run the full end-to-end machine learning pipeline via terminal:
```bash
python main.py
```

### 3. Launch Web Dashboard & API
To start the FastAPI web server with the interactive glassmorphism UI:
```bash
python app.py
```
Or with uvicorn directly:
```bash
uvicorn app:app --reload --port 8000
```
Open your browser and navigate to: **`http://127.0.0.1:8000`**

---

## 📊 Features Included

* **Automated Data Ingestion**: Fallback dataset generator ensures out-of-the-box execution without external DB dependencies, with optional MongoDB URI support.
* **Schema & Drift Validation**: Kolmogorov-Smirnov statistical test (`ks_2samp`) for identifying sensor data drift.
* **Robust Preprocessing**: Missing value imputation (`SimpleImputer`) and scaling (`RobustScaler`).
* **ML Model Training**: XGBoost Classifier & Random Forest comparison optimized for **F1-Score**.
* **Live Interactive Web UI**:
  * Real-time model status indicator.
  * One-click model retraining trigger.
  * Drag-and-drop batch CSV sensor fault predictor.
  * Downloadable sample sensor dataset for immediate testing.
