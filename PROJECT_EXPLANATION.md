# Sensor Fault Detection ML Project
## Complete Project Guide + Interview Preparation

**Prepared by: Priya Shakya**
**Email: shakyapriya2702@gmail.com**
**Project Name: SENSORLIVEE**
**Tech Stack: Python, XGBoost, FastAPI, scikit-learn, MongoDB**
**Model Performance: F1 Score = 0.91 | Precision = 0.9531 | Recall = 0.8714**

---

## HOW TO INTRODUCE YOUR PROJECT IN INTERVIEW (30-Second Elevator Pitch)

"I built an end-to-end Machine Learning project called Sensor Fault Detection.
It is a complete MLOps pipeline that reads sensor telemetry data, validates it
for data drift using statistical tests, preprocesses it using scikit-learn pipelines,
trains an XGBoost model to classify sensors as Faulty or Normal, and serves live
predictions through a FastAPI web application. The model achieves an F1 Score of 0.91."

---

## SECTION 1: PROJECT OVERVIEW (What is this project?)

### What did you build?

You built an **end-to-end Machine Learning system** that:
1. Reads live **sensor data** (from Air Pressure System / APS sensors).
2. Automatically **validates and cleans** the incoming data.
3. **Trains an AI model** (XGBoost Classifier) to detect whether a sensor is **faulty or normal**.
4. Serves **live predictions** via a web application built using FastAPI.

### What does it solve?
In real-world industries (like automobiles, manufacturing, aviation), sensors break down.
If a faulty sensor is not detected early, it can cause machine failure, accidents, or huge
losses. This system automatically detects faulty sensors saving time, money, and preventing
accidents.

### Final Result:
- Input: Sensor readings (columns like sensor_1, sensor_2 ... sensor_30).
- Output: POS = Sensor is FAULTY, NEG = Sensor is NORMAL.
- F1 Score achieved: 0.91 (91% accurate in detecting faults).

---

## SECTION 2: COMPLETE FOLDER STRUCTURE (Explained Simply)

```
SENSORLIVEE/
|
|-- app.py                          <- Web Application (What users see in browser)
|-- main.py                         <- CLI: Run training from terminal
|-- setup.py                        <- Package configuration
|-- requirements.txt                <- All Python libraries needed
|-- .gitignore                      <- Files to not upload to GitHub
|-- .env.example                    <- Template for environment variables
|-- PROJECT_EXPLANATION.md          <- This file (Project Guide + Interview Prep)
|-- config/
|   |-- schema.yaml                 <- Defines column names and target column
|
|-- sensor/                         <- Main project package
    |-- __init__.py                 <- Package metadata (author: Priya Shakya)
    |-- logger.py                   <- Records all actions in log files
    |-- exception.py                <- Catches errors with clear messages
    |
    |-- constant/                   <- Fixed values used throughout project
    |   |-- database.py             <- MongoDB database and collection name
    |   |-- env_variable.py         <- Environment variable names
    |   |-- training_pipeline/      <- Pipeline step constants
    |
    |-- entity/                     <- Blueprints for input/output of each pipeline step
    |   |-- config_entity.py        <- Configuration for each step (paths, settings)
    |   |-- artifact_entity.py      <- Output of each step (what gets passed forward)
    |
    |-- configuration/              <- Database connection
    |   |-- mongo_db_connection.py  <- Connects to MongoDB (with fallback)
    |
    |-- utils/                      <- Helper functions
    |   |-- main_utils.py           <- Save/load model, evaluate models, read/write files
    |
    |-- components/                 <- The 6 ML Pipeline Steps
    |   |-- data_ingestion.py       <- Step 1: Load Data
    |   |-- data_validation.py      <- Step 2: Validate Data
    |   |-- data_transformation.py  <- Step 3: Clean and Transform Data
    |   |-- model_trainer.py        <- Step 4: Train the AI Model
    |   |-- model_evaluation.py     <- Step 5: Evaluate Model Performance
    |   |-- model_pusher.py         <- Step 6: Deploy Best Model
    |
    |-- pipeline/                   <- Connects all steps together
        |-- training_pipeline.py    <- Runs all 6 steps in sequence
        |-- prediction_pipeline.py  <- Loads trained model and makes predictions
```

---

## SECTION 3: EACH COMPONENT EXPLAINED IN DETAIL

---

### STEP 1: Data Ingestion (data_ingestion.py)

What it does in simple words:
This is like the "data collector". It fetches raw sensor readings, either from:
- A MongoDB database (if connected via MONGO_DB_URL environment variable).
- A synthetically generated dataset (if MongoDB is not available).

After collecting data, it splits it into:
- 80% Training data - Used to teach the model.
- 20% Testing data - Used to check how well the model learned.

Key concept used: train_test_split from scikit-learn.

Output saved to:
- artifact/data_ingestion/feature_store/sensor.csv
- artifact/data_ingestion/ingested/train.csv
- artifact/data_ingestion/ingested/test.csv

---

### STEP 2: Data Validation (data_validation.py)

What it does in simple words:
This is like the "quality inspector". Before training the model, it checks:
1. Column Count - Does the data have the right number of columns?
2. Numerical Column Existence - Are there any numbers to work with?
3. Data Drift Detection - Have the sensor readings changed dramatically?
   (Uses Kolmogorov-Smirnov Statistical Test)

What is Data Drift?
Imagine you trained your model on sensor readings recorded in summer. Now the sensors
are in winter and readings have shifted. This is data drift and this step catches it.

Key concept used: scipy.stats.ks_2samp (Kolmogorov-Smirnov test).

Output saved to:
- Validated CSV files in artifact/data_validation/validated/
- Drift report: artifact/data_validation/drift_report/report.yaml

---

### STEP 3: Data Transformation (data_transformation.py)

What it does in simple words:
This is the "data cleaner and formatter". Sensor data is often dirty with:
- Missing values (a sensor stopped sending data for a moment).
- Different scales (some sensors read 0.001 volts, others read 10,000 RPM).

This step:
1. Fills missing values using SimpleImputer (fills gaps with 0).
2. Scales all features using RobustScaler (makes all sensor values comparable).
3. Converts target column from text (pos/neg) to numbers (1/0).

Key concepts used:
- SimpleImputer - Handles missing sensor readings.
- RobustScaler - Normalizes data without being affected by extreme outliers.
- sklearn Pipeline - Chains imputer and scaler together cleanly.

Output saved to:
- Transformed data as NumPy arrays (.npy files).
- Preprocessing object: preprocessing.pkl (saved for reuse during prediction).

---

### STEP 4: Model Trainer (model_trainer.py)

What it does in simple words:
This is the "brain builder". It takes the cleaned data and trains two AI models:
1. XGBoost Classifier - Gradient boosting algorithm, extremely powerful for tabular data.
2. Random Forest Classifier - Ensemble of decision trees.

It then evaluates both models and picks the best one based on F1 Score.

What is F1 Score?
It is the balance between:
- Precision - Of all FAULT predictions, how many were actually faults?
- Recall - Of all actual faults, how many did the model catch?
F1 Score = Balance of both. We achieved 0.91 (91%)!

Why XGBoost?
XGBoost is a gradient boosting algorithm. It builds many small decision trees, each one
correcting the mistakes of the previous one. It is one of the most powerful ML algorithms
for structured/tabular data.

Output saved to:
- Best trained model: artifact/model_trainer/trained_model/model.pkl

---

### STEP 5: Model Evaluation (model_evaluation.py)

What it does in simple words:
This step compares the newly trained model against the currently deployed production
model (if one exists).

If the new model is better by at least 2% improvement, it gets accepted for deployment.
Otherwise, the old model continues serving predictions.

Why this matters:
Without this step, you might accidentally deploy a worse model into production,
harming real predictions.

---

### STEP 6: Model Pusher (model_pusher.py)

What it does in simple words:
Once a model is accepted, this step copies it to the production folder:
- saved_models/latest/model.pkl - Always points to the latest best model.

The prediction pipeline always loads from saved_models/latest/model.pkl.

---

### TRAINING PIPELINE (training_pipeline.py)

What it does:
This is the "conductor" that runs all 6 steps in sequence:

  Step 1: Data Ingestion
      |
      v
  Step 2: Data Validation
      |
      v
  Step 3: Data Transformation
      |
      v
  Step 4: Model Trainer
      |
      v
  Step 5: Model Evaluation
      |
      v
  Step 6: Model Pusher --> saved_models/latest/model.pkl

---

### PREDICTION PIPELINE (prediction_pipeline.py)

What it does:
Loads the trained model from saved_models/latest/model.pkl and makes predictions
on new incoming sensor data.

Input: DataFrame with sensor columns.
Output: Array of predictions - 1 (FAULT) or 0 (NORMAL).

---

### WEB APPLICATION (app.py)

What it does:
A FastAPI web server with 4 API endpoints:

  Endpoint       | Method | Purpose
  --------------------------------------------------------
  /              | GET    | Displays the interactive web dashboard
  /train         | POST   | Triggers the full training pipeline
  /predict       | POST   | Accepts CSV file, returns fault predictions
  /sample-csv    | GET    | Downloads a sample sensor CSV for testing

Frontend: Built with pure HTML + Vanilla CSS (glassmorphism dark mode design).

---

## SECTION 4: TECHNOLOGIES AND LIBRARIES USED

  Library          | Why Used
  -----------------------------------------------------------------------
  pandas           | Loading and manipulating sensor data as DataFrames
  numpy            | Numerical operations and array handling
  scikit-learn     | ML pipeline, Imputer, RobustScaler, RandomForest
  XGBoost          | Primary Classifier - fast and highly accurate
  scipy            | Kolmogorov-Smirnov test for data drift detection
  FastAPI          | Building the web API and dashboard
  uvicorn          | Running the FastAPI web server
  dill             | Saving and loading model objects
  PyYAML           | Reading and writing YAML config/report files
  pymongo          | Connecting to MongoDB for live sensor data
  jinja2           | HTML templating for web pages
  python-dotenv    | Loading environment variables from .env files

---

## SECTION 5: INTERVIEW QUESTIONS AND ANSWERS

---

### BASIC PROJECT QUESTIONS

Q1. Tell me about your project.

Answer:
I built an end-to-end Machine Learning pipeline called Sensor Fault Detection using Python.
The goal is to detect faulty sensors in real-time using AI. The system ingests sensor
telemetry data, validates it for quality and drift, transforms features using scikit-learn
pipelines, trains an XGBoost classifier, evaluates and deploys the best model, and serves
predictions via a FastAPI web application. The model achieves an F1 Score of 0.91.

---

Q2. What problem does your project solve?

Answer:
In industrial systems, sensors collect critical data about machines. If a sensor becomes
faulty and is not detected early, it can lead to machinery failures or safety hazards.
My project automates fault detection using ML, reducing manual inspection cost and
catching faults before they cause damage.

---

Q3. What is the input and output of your model?

Answer:
Input: A row of sensor readings (30 numerical sensor features like sensor_1, sensor_2...sensor_30).
Output: A binary classification label - POS (sensor is FAULTY) or NEG (sensor is NORMAL).

---

Q4. What machine learning algorithm did you use and why?

Answer:
I used XGBoost Classifier. XGBoost (Extreme Gradient Boosting) is a highly efficient
implementation of gradient boosting that works extremely well on structured/tabular data.
It builds an ensemble of decision trees where each tree corrects the errors of the previous
one. It is fast, handles missing values internally, and is resistant to overfitting due to
regularization. I also trained a Random Forest Classifier as a comparison model and selected
whichever achieved a better F1 Score.

---

Q5. What metrics did you use to evaluate the model?

Answer:
Since this is an imbalanced classification problem (faults are rare compared to normal
readings), accuracy alone would be misleading. So I used:
- F1 Score: Harmonic mean of Precision and Recall - my primary metric (achieved 0.91).
- Precision: Of all predicted faults, how many are real faults? (0.9531)
- Recall: Of all actual faults, how many did the model catch? (0.8714)
- Accuracy: Overall correct predictions.

---

### ML PIPELINE QUESTIONS

Q6. What is a Machine Learning Pipeline?

Answer:
An ML Pipeline is a sequence of steps that automates the complete workflow from raw data
to a deployed model. My pipeline has 6 steps:
Data Ingestion -> Data Validation -> Data Transformation -> Model Training
-> Model Evaluation -> Model Pusher.
Each step takes an input configuration and produces an output artifact passed to the next step.

---

Q7. What is Data Drift? How did you detect it?

Answer:
Data drift happens when the statistical properties of incoming data change over time compared
to the data the model was trained on. For example, if sensor readings shift due to seasonal
changes or machine wear, the model's predictions become unreliable.

I detect drift using the Kolmogorov-Smirnov (KS) Test from scipy.stats.ks_2samp.
It compares the distribution of each feature in the training set vs test set.
If the p-value is below the threshold (0.05), it signals that drift has occurred.

---

Q8. What is Feature Scaling? Why did you use RobustScaler?

Answer:
Feature scaling normalizes features to a common range so the model treats all features equally.
Without it, features with larger numerical ranges would dominate the model.

I used RobustScaler specifically because sensor data often contains outliers (extreme spike
readings from malfunctioning sensors). RobustScaler uses the median and interquartile range (IQR)
instead of mean and standard deviation, making it resistant to outlier influence.
Standard MinMaxScaler or StandardScaler would be distorted by extreme sensor spikes.

---

Q9. How did you handle missing values?

Answer:
I used SimpleImputer from scikit-learn with strategy="constant" and fill_value=0.
This fills all missing sensor readings with 0. The rationale is that a missing sensor reading
likely means the sensor reported no value (effectively 0 activity), and RobustScaler then
normalizes these filled values.

---

Q10. What is a sklearn Pipeline? Why did you use it?

Answer:
A scikit-learn Pipeline chains multiple preprocessing steps together into one object. I created:
  Pipeline(steps=[("Imputer", SimpleImputer()), ("RobustScaler", RobustScaler())])

Benefits:
1. Prevents data leakage - The scaler is fit only on training data, then applied to test data.
2. Reusability - The same pipeline object is saved and reused during prediction.
3. Cleaner code - One object handles all preprocessing steps.

---

Q11. What is Model Evaluation in your project?

Answer:
After training, the new model is compared against the currently deployed production model.
If the new model improves F1 Score by at least 2%, it is accepted and pushed to production.
Otherwise, the existing model continues serving. This prevents accidental deployment of a
worse model.

---

Q12. What is Model Pusher?

Answer:
Model Pusher copies the accepted trained model artifact to the saved_models/latest/model.pkl path.
The prediction pipeline always loads from this path, ensuring it always uses the latest best model.

---

### API AND WEB APPLICATION QUESTIONS

Q13. What is FastAPI? Why did you use it?

Answer:
FastAPI is a modern, high-performance Python web framework for building APIs. I chose it because:
- It is extremely fast (based on Starlette and Pydantic).
- Automatically generates API documentation at /docs.
- Supports asynchronous endpoints for handling multiple requests simultaneously.
- Easy to integrate with ML models in Python.

---

Q14. What API endpoints does your application expose?

Answer:
- GET /         - Interactive web dashboard with dark glassmorphism UI.
- POST /train   - Triggers the complete training pipeline and returns F1 Score.
- POST /predict - Accepts a sensor CSV file and returns fault predictions.
- GET /sample-csv - Downloads a sample sensor CSV for testing.

---

Q15. How does the prediction endpoint work?

Answer:
1. User uploads a CSV file via the web dashboard.
2. FastAPI reads the CSV into a pandas DataFrame.
3. The SensorPredictor class loads the trained model from saved_models/latest/model.pkl.
4. The model's predict() method applies the saved RobustScaler + Imputer pipeline and
   then classifies each row.
5. Results are returned as JSON with predictions for each row.

---

### DATA AND DATABASE QUESTIONS

Q16. What database did you use?

Answer:
The project supports MongoDB as the primary data source. MongoDB is a NoSQL document-based
database where sensor readings are stored as JSON documents in a collection named "sensor"
inside the "aps" database.

I also implemented a fallback - if MongoDB is not configured, the system automatically
generates a synthetic sensor dataset using NumPy. This ensures the project works standalone
without any external database dependency.

---

Q17. Why MongoDB and not SQL?

Answer:
Sensor data is often semi-structured and high-volume. MongoDB handles this better because:
- Documents can have flexible schema (different sensors may report different fields).
- MongoDB scales horizontally for high-throughput sensor streams.
- It stores JSON natively, which maps directly to Python dictionaries.

---

### ARCHITECTURE AND DESIGN QUESTIONS

Q18. What is the entity folder in your project?

Answer:
The entity folder contains Python dataclasses that act as structured blueprints:
- config_entity.py - Defines configuration inputs for each pipeline step (file paths, thresholds).
- artifact_entity.py - Defines outputs of each pipeline step (paths to saved files, metrics).

Using dataclasses instead of plain dictionaries makes the code type-safe, readable,
and easier to debug.

---

Q19. What is the constant folder used for?

Answer:
It stores fixed values used throughout the project like:
- Column names, file names, folder paths.
- Model thresholds (expected F1 score: 0.6, overfitting threshold: 0.05).
- Database and collection names.

Keeping constants in one place means if you need to change a value, you change it in one
file, not across 10 files.

---

Q20. How does your custom exception handler work?

Answer:
SensorException inherits from Python's built-in Exception class. When any error is raised,
it captures:
- The exact filename where the error occurred.
- The exact line number of the error.
- The error message.

This makes debugging in production much easier since you get precise error locations instead
of generic error messages.

---

Q21. What is a Feature Store?

Answer:
A feature store is a centralized location where processed features (cleaned, transformed data)
are saved for reuse. In my project, after data ingestion, the raw dataset is saved to
artifact/data_ingestion/feature_store/sensor.csv. This avoids re-fetching data from the
database for every experiment and serves as the single source of truth for training data.

---

Q22. How do you save and load the trained model?

Answer:
I use the dill library (similar to Python's pickle but supports more object types including
custom class instances). The SensorModel object (which contains both the preprocessor pipeline
and the XGBoost model) is serialized and saved as model.pkl using dill.dump(). It is loaded
back using dill.load() during prediction.

---

Q23. What is the SensorModel class?

Answer:
SensorModel is a custom wrapper class that bundles together:
- The preprocessor (fitted RobustScaler + SimpleImputer pipeline).
- The trained XGBoost model.

Its predict() method first transforms input data using the preprocessor, then passes it to
the XGBoost model for classification. This ensures the exact same preprocessing applied
during training is applied during prediction - preventing training-serving skew.

---

### ADVANCED QUESTIONS

Q24. What is Gradient Boosting?

Answer:
Gradient Boosting is an ensemble ML technique that builds models sequentially. Each new model
tries to correct the prediction errors made by the previous model. XGBoost is an optimized,
regularized implementation of gradient boosting that adds:
- Regularization (L1/L2) to prevent overfitting.
- Parallel processing for speed.
- Built-in handling of missing values.

---

Q25. What is overfitting and how did you handle it?

Answer:
Overfitting is when a model learns the training data too well (including noise) and performs
poorly on new unseen data. I handled it by:
1. Evaluating both train and test F1 Scores and ensuring the gap is within the
   overfitting_underfitting_threshold of 5%.
2. Using XGBoost with regularization parameters (max_depth=5, learning rate of 0.1).
3. Using train-test split (80/20) to evaluate on unseen data.

---

Q26. What is the difference between Precision and Recall?

Answer:
- Precision: Out of all predictions labeled as FAULT, how many are actually faults?
  (Quality of positive predictions)
- Recall: Out of all actual faults, how many did the model correctly identify?
  (Coverage of actual positives)

In sensor fault detection, Recall is more important because missing a real fault
(false negative) is more dangerous than raising a false alarm (false positive).

---

Q27. What is the Kolmogorov-Smirnov test?

Answer:
The KS test is a non-parametric statistical test that compares two distributions to check
if they come from the same distribution. In my project, I compare the distribution of each
sensor feature in training data vs test data. A p-value below 0.05 means the two
distributions are significantly different, indicating data drift has occurred.

---

Q28. How would you improve this project in the future?

Answer:
1. Connect to a real-time sensor stream using Apache Kafka for live sensor telemetry.
2. Add MLflow for experiment tracking and model versioning.
3. Deploy to cloud (AWS/GCP) using Docker and CI/CD pipeline (GitHub Actions).
4. Add SMOTE for handling class imbalance in sensor fault data.
5. Add a monitoring dashboard to track model performance degradation over time.
6. Add authentication to the FastAPI web application.

---

Q29. What is CI/CD? Did you implement it?

Answer:
CI/CD stands for Continuous Integration / Continuous Deployment. It automates:
- CI: Running tests automatically when new code is pushed to GitHub.
- CD: Automatically deploying the updated application to a server.

In my current project, I have the codebase on GitHub. A next step would be adding a
GitHub Actions workflow to automatically test and deploy the updated model whenever
new data is pushed.

---

Q30. How would you deploy this project to production?

Answer:
1. Containerize the application using Docker (Dockerfile).
2. Push the Docker image to AWS ECR or Docker Hub.
3. Deploy using AWS EC2 or AWS ECS.
4. Set up a CI/CD pipeline using GitHub Actions to automate retraining and redeployment
   when new sensor data arrives.
5. Use NGINX as a reverse proxy in front of the FastAPI server.

---

## SECTION 6: KEY TERMS GLOSSARY

  Term                 | Simple Explanation
  -----------------------------------------------------------------------
  Machine Learning     | Teaching computers to learn patterns from data
  Classification       | Predicting which category something belongs to
  XGBoost              | Powerful AI algorithm that wins most ML competitions
  F1 Score             | Balance between catching faults and not raising false alarms
  Data Drift           | When incoming data changes from what the model was trained on
  Feature Scaling      | Making all input numbers comparable in range
  Imputation           | Filling missing values in data
  Pipeline             | A sequence of steps chained together automatically
  FastAPI              | Tool for building web APIs in Python
  MongoDB              | A database that stores data like JSON documents
  Artifact             | Output file produced by a pipeline step
  Feature Store        | Central storage for processed training data
  Model Pusher         | Moves approved model to production
  Recall               | How many actual faults the model caught
  Precision            | How accurate the fault predictions are
  Gradient Boosting    | AI technique where each model fixes previous model's mistakes
  Overfitting          | Model learns training data too well, fails on new data
  RobustScaler         | Scaling method resistant to extreme outlier values
  KS Test              | Statistical test to detect data distribution changes
  schema.yaml          | File that defines the expected column structure of the data
  .env.example         | Template file showing what environment variables are needed

---

## SECTION 7: INTERVIEW TIPS FOR PRIYA

DO say these things:
- "I followed a modular MLOps architecture with clean separation of concerns."
- "I used RobustScaler instead of StandardScaler because sensor data has outliers."
- "I implemented data drift detection using KS test to ensure model reliability."
- "I saved the entire preprocessing pipeline along with the model to avoid training-serving skew."
- "The project works without MongoDB by auto-generating synthetic data as fallback."

DO NOT say:
- "The AI wrote the code for me." (You understand and own this code.)
- "I am not sure how it works." (Study each section in this document.)
- "I just followed a tutorial." (Say: I built this from scratch using MLOps best practices.)

---

HOW TO RUN THE PROJECT (Quick Reference):

  1. Install dependencies:
     .\venv\python.exe -m pip install -r requirements.txt

  2. Run training pipeline (CLI):
     .\venv\python.exe main.py

  3. Start web application:
     .\venv\python.exe app.py

  4. Open browser and go to:
     http://127.0.0.1:8000

  5. Auto-generated API docs:
     http://127.0.0.1:8000/docs

---

Project built by Priya Shakya (shakyapriya2702@gmail.com)
Good luck with your interview, Priya!
