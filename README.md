# Sensor Live - Real-Time Sensor Fault Detection System

**Author: Priya Shakya**
**Email: shakyapriya2702@gmail.com**
**Tech Stack: Python | XGBoost | FastAPI | scikit-learn | MongoDB**
**Model F1 Score: 0.91**

An enterprise-grade, end-to-end Machine Learning pipeline and FastAPI Web Application
built to ingest live sensor telemetry data, validate schema and data drift, apply robust
feature transformations, train XGBoost classifiers, and serve real-time fault predictions
(POS vs NEG).

---

## Project Architecture

```
SENSORLIVEE/
|-- .gitignore
|-- requirements.txt
|-- setup.py
|-- README.md
|-- main.py                   # CLI pipeline runner
|-- app.py                    # FastAPI web app and interactive dashboard
|-- PROJECT_EXPLANATION.md    # Full project guide and interview prep
|-- config/
|   |-- schema.yaml           # Schema definition for sensor columns
|-- sensor/
    |-- __init__.py
    |-- logger.py             # Timestamped logging system
    |-- exception.py          # Detailed traceback exception handler
    |-- configuration/        # MongoDB / Database configuration
    |-- constant/             # Pipeline and schema constants
    |-- entity/               # Config and Artifact dataclasses
    |-- utils/                # Model evaluation and file helpers
    |-- components/           # Pipeline stages
    |   |-- data_ingestion.py
    |   |-- data_validation.py
    |   |-- data_transformation.py
    |   |-- model_trainer.py
    |   |-- model_evaluation.py
    |   |-- model_pusher.py
    |-- pipeline/             # Training and Prediction Orchestration
        |-- training_pipeline.py
        |-- prediction_pipeline.py
```

---

## Quick Start Guide

### Step 1: Install Dependencies (using project venv)
```
.\venv\python.exe -m pip install -r requirements.txt
```

### Step 2: (Optional) Set MongoDB Connection
Copy the .env.example file and fill in your MongoDB URL:
```
copy .env.example .env
```
Then edit .env and add your real MONGO_DB_URL.
If you skip this step, the project uses a built-in synthetic dataset automatically.

### Step 3: Run Training Pipeline (CLI)
```
.\venv\python.exe main.py
```

### Step 4: Launch Web Dashboard and API
```
.\venv\python.exe app.py
```
Open your browser and navigate to: http://127.0.0.1:8000

---

## Features

- Automated Data Ingestion: Works with MongoDB or auto-generated synthetic sensor data.
- Schema and Drift Validation: Kolmogorov-Smirnov statistical test (ks_2samp) for data drift.
- Robust Preprocessing: Missing value imputation (SimpleImputer) and scaling (RobustScaler).
- ML Model Training: XGBoost Classifier and Random Forest comparison, optimized for F1-Score.
- Model Evaluation: Automatically compares new model vs production model before deployment.
- Model Pusher: Deploys best model to saved_models/latest/model.pkl for live serving.
- Live Interactive Web UI:
  - Real-time model status indicator (READY / NOT TRAINED).
  - One-click model retraining trigger.
  - Drag-and-drop batch CSV sensor fault predictor.
  - Downloadable sample sensor dataset for immediate testing.

---

## API Endpoints

  Endpoint       | Method | Description
  -------------------------------------------------------
  /              | GET    | Interactive Web Dashboard UI
  /train         | POST   | Trigger full ML training pipeline
  /predict       | POST   | Upload CSV and get fault predictions
  /sample-csv    | GET    | Download sample sensor input CSV

---

## Model Performance

  Metric     | Score
  ---------------------
  F1 Score   | 0.9104
  Precision  | 0.9531
  Recall     | 0.8714

---

## Environment Variables

  Variable       | Description
  -------------------------------------------
  MONGO_DB_URL   | MongoDB connection string (optional)

See .env.example for the format.

---

## Project by Priya Shakya
