import sys
import os
import io
import pandas as pd
import numpy as np
from fastapi import FastAPI, File, UploadFile, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from sensor.pipeline.training_pipeline import TrainPipeline
from sensor.pipeline.prediction_pipeline import SensorPredictor
from sensor.logger import logging

app = FastAPI(title="Sensor Live Fault Detection API", version="1.0.0")

@app.get("/", response_class=HTMLResponse)
async def home_page():
    predictor = SensorPredictor()
    model_path = predictor.get_latest_model_path()
    model_status = "READY" if (model_path and os.path.exists(model_path)) else "NOT TRAINED"
    
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Sensor Live - Real-Time Fault Detection</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-primary: #0a0e17;
                --bg-card: rgba(18, 26, 43, 0.7);
                --border-color: rgba(255, 255, 255, 0.08);
                --accent-blue: #3b82f6;
                --accent-cyan: #06b6d4;
                --accent-emerald: #10b981;
                --accent-rose: #f43f5e;
                --text-main: #f8fafc;
                --text-muted: #94a3b8;
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                font-family: 'Outfit', sans-serif;
            }

            body {
                background-color: var(--bg-primary);
                background-image: 
                    radial-gradient(at 0% 0%, rgba(59, 130, 246, 0.15) 0px, transparent 50%),
                    radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.12) 0px, transparent 50%);
                color: var(--text-main);
                min-height: 100vh;
                padding: 2rem;
            }

            .container {
                max-width: 1200px;
                margin: 0 auto;
            }

            header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 2.5rem;
                padding-bottom: 1.5rem;
                border-bottom: 1px solid var(--border-color);
            }

            .logo-group {
                display: flex;
                align-items: center;
                gap: 12px;
            }

            .logo-icon {
                width: 44px;
                height: 44px;
                background: linear-gradient(135deg, var(--accent-blue), var(--accent-cyan));
                border-radius: 12px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: bold;
                font-size: 1.4rem;
                box-shadow: 0 0 20px rgba(6, 182, 212, 0.3);
            }

            h1 {
                font-size: 1.75rem;
                font-weight: 700;
                letter-spacing: -0.02em;
            }

            .status-badge {
                padding: 6px 14px;
                border-radius: 20px;
                font-size: 0.85rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .status-badge.ready {
                background: rgba(16, 185, 129, 0.15);
                color: var(--accent-emerald);
                border: 1px solid rgba(16, 185, 129, 0.3);
            }

            .status-badge.not-trained {
                background: rgba(244, 63, 94, 0.15);
                color: var(--accent-rose);
                border: 1px solid rgba(244, 63, 94, 0.3);
            }

            .dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: currentColor;
                box-shadow: 0 0 8px currentColor;
            }

            .grid-3 {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
                gap: 1.5rem;
                margin-bottom: 2.5rem;
            }

            .card {
                background: var(--bg-card);
                backdrop-filter: blur(16px);
                border: 1px solid var(--border-color);
                border-radius: 20px;
                padding: 1.75rem;
                transition: transform 0.2s ease, border-color 0.2s ease;
            }

            .card:hover {
                transform: translateY(-2px);
                border-color: rgba(255, 255, 255, 0.18);
            }

            .card-title {
                font-size: 1.1rem;
                font-weight: 600;
                margin-bottom: 1.25rem;
                display: flex;
                align-items: center;
                gap: 10px;
            }

            .btn {
                width: 100%;
                padding: 12px 20px;
                border-radius: 12px;
                font-weight: 600;
                font-size: 0.95rem;
                cursor: pointer;
                border: none;
                transition: all 0.2s ease;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
                text-decoration: none;
            }

            .btn-primary {
                background: linear-gradient(135deg, var(--accent-blue), var(--accent-cyan));
                color: #fff;
                box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
            }

            .btn-primary:hover {
                opacity: 0.95;
                box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
            }

            .btn-secondary {
                background: rgba(255, 255, 255, 0.05);
                color: var(--text-main);
                border: 1px solid var(--border-color);
            }

            .btn-secondary:hover {
                background: rgba(255, 255, 255, 0.1);
            }

            .upload-box {
                border: 2px dashed rgba(255, 255, 255, 0.15);
                border-radius: 14px;
                padding: 2rem 1rem;
                text-align: center;
                cursor: pointer;
                transition: border-color 0.2s ease, background 0.2s ease;
                margin-bottom: 1rem;
            }

            .upload-box:hover {
                border-color: var(--accent-cyan);
                background: rgba(6, 182, 212, 0.05);
            }

            input[type="file"] {
                display: none;
            }

            #resultBox {
                margin-top: 1.5rem;
                padding: 1.25rem;
                border-radius: 14px;
                background: rgba(0, 0, 0, 0.3);
                border: 1px solid var(--border-color);
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.88rem;
                max-height: 250px;
                overflow-y: auto;
                display: none;
            }

            .result-item {
                display: flex;
                justify-content: space-between;
                padding: 8px 0;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            }

            .fault-tag {
                padding: 3px 10px;
                border-radius: 6px;
                font-weight: bold;
            }

            .fault-tag.pos {
                background: rgba(244, 63, 94, 0.2);
                color: var(--accent-rose);
            }

            .fault-tag.neg {
                background: rgba(16, 185, 129, 0.2);
                color: var(--accent-emerald);
            }

            .spinner {
                display: inline-block;
                width: 16px;
                height: 16px;
                border: 2px solid rgba(255,255,255,.3);
                border-radius: 50%;
                border-top-color: #fff;
                animation: spin 0.8s linear infinite;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <div class="logo-group">
                    <div class="logo-icon">⚡</div>
                    <div>
                        <h1>Sensor Live</h1>
                        <p style="font-size: 0.85rem; color: var(--text-muted);">Real-Time Sensor Fault Detection Engine</p>
                    </div>
                </div>
                <div class="status-badge """ + ("ready" if model_status == "READY" else "not-trained") + """">
                    <span class="dot"></span> Model Status: """ + model_status + """
                </div>
            </header>

            <div class="grid-3">
                <!-- Training Card -->
                <div class="card">
                    <div class="card-title">🤖 1. Model Training</div>
                    <p style="color: var(--text-muted); font-size: 0.9rem; margin-bottom: 1.5rem; line-height: 1.5;">
                        Train or retrain the Sensor Fault Detection pipeline (Data Ingestion, Validation, Robust Transformation, XGBoost Model).
                    </p>
                    <button class="btn btn-primary" onclick="triggerTraining()" id="trainBtn">🚀 Train Model Pipeline</button>
                    <div id="trainMsg" style="margin-top: 1rem; font-size: 0.85rem; color: var(--accent-cyan);"></div>
                </div>

                <!-- Batch Prediction Card -->
                <div class="card">
                    <div class="card-title">📊 2. Batch CSV Prediction</div>
                    <div class="upload-box" onclick="document.getElementById('csvInput').click()">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">📁</div>
                        <p style="font-size: 0.9rem; font-weight: 600;">Click to upload Sensor CSV</p>
                        <p style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;" id="fileName">Supports multi-column sensor readings</p>
                    </div>
                    <input type="file" id="csvInput" accept=".csv" onchange="handleFileSelect(event)">
                    <button class="btn btn-secondary" onclick="predictCSV()" id="predictBtn">⚡ Run Fault Detection</button>
                    <a href="/sample-csv" class="btn btn-secondary" style="margin-top: 8px;">📥 Download Sample CSV</a>
                </div>

                <!-- Quick Test Card -->
                <div class="card">
                    <div class="card-title">🔬 3. System Architecture</div>
                    <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.8;">
                        <div>• <strong>Pipeline:</strong> Ingestion → Drift Test → RobustScaler → XGBoost</div>
                        <div>• <strong>Primary Metric:</strong> F1-Score Optimization</div>
                        <div>• <strong>Target Output:</strong> POS (Fault) / NEG (Normal)</div>
                        <div>• <strong>API Endpoints:</strong> <code>/train</code>, <code>/predict</code></div>
                    </div>
                </div>
            </div>

            <!-- Prediction Results Display -->
            <div id="resultBox"></div>
        </div>

        <script>
            function triggerTraining() {
                const btn = document.getElementById('trainBtn');
                const msg = document.getElementById('trainMsg');
                btn.disabled = true;
                btn.innerHTML = '<span class="spinner"></span> Training Pipeline...';
                msg.innerText = "Initiating ML stages in background...";

                fetch('/train', { method: 'POST' })
                    .then(res => res.json())
                    .then(data => {
                        btn.disabled = false;
                        btn.innerHTML = '🚀 Retrain Model Pipeline';
                        msg.innerText = "✅ Training Complete! F1-Score: " + (data.f1_score ? data.f1_score.toFixed(4) : "OK");
                        setTimeout(() => window.location.reload(), 2500);
                    })
                    .catch(err => {
                        btn.disabled = false;
                        btn.innerHTML = '🚀 Train Model Pipeline';
                        msg.innerText = "❌ Training Error: " + err;
                    });
            }

            function handleFileSelect(e) {
                if(e.target.files.length > 0) {
                    document.getElementById('fileName').innerText = e.target.files[0].name;
                }
            }

            function predictCSV() {
                const fileInput = document.getElementById('csvInput');
                const resultBox = document.getElementById('resultBox');
                if(!fileInput.files || fileInput.files.length === 0) {
                    alert("Please select a sensor CSV file first or download the sample CSV.");
                    return;
                }

                const formData = new FormData();
                formData.append('file', fileInput.files[0]);

                resultBox.style.display = 'block';
                resultBox.innerHTML = '<div style="color: var(--accent-cyan); text-align: center;"><span class="spinner"></span> Analyzing sensor streams...</div>';

                fetch('/predict', {
                    method: 'POST',
                    body: formData
                })
                .then(res => res.json())
                .then(data => {
                    if(data.error) {
                        resultBox.innerHTML = '<div style="color: var(--accent-rose);">❌ Error: ' + data.error + '</div>';
                        return;
                    }
                    let html = '<div style="font-weight: bold; margin-bottom: 10px; color: var(--accent-cyan);">⚡ Prediction Analysis Summary:</div>';
                    html += '<div style="margin-bottom: 12px;">Total Sample Readings: <strong>' + data.total_samples + '</strong></div>';
                    
                    data.predictions.slice(0, 15).forEach((pred, idx) => {
                        const isFault = pred === 'pos' || pred === 1;
                        html += '<div class="result-item">' +
                            '<span>Sample #' + (idx+1) + '</span>' +
                            '<span class="fault-tag ' + (isFault ? 'pos' : 'neg') + '">' + (isFault ? 'FAULT (POS)' : 'NORMAL (NEG)') + '</span>' +
                        '</div>';
                    });
                    if(data.total_samples > 15) {
                        html += '<div style="color: var(--text-muted); text-align: center; margin-top: 10px; font-size: 0.8rem;">Showing first 15 of ' + data.total_samples + ' samples</div>';
                    }
                    resultBox.innerHTML = html;
                })
                .catch(err => {
                    resultBox.innerHTML = '<div style="color: var(--accent-rose);">❌ Failed to analyze file: ' + err + '</div>';
                });
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/train")
async def train_route():
    try:
        pipeline = TrainPipeline()
        results = pipeline.run_pipeline()
        return results
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/predict")
async def predict_route(file: UploadFile = File(...)):
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        
        # Drop target column if present in upload
        if "class" in df.columns:
            df = df.drop(columns=["class"])
            
        predictor = SensorPredictor()
        preds = predictor.predict(df)
        
        formatted_preds = ["pos" if p == 1 or p == "pos" else "neg" for p in preds]
        return {
            "status": "success",
            "total_samples": len(formatted_preds),
            "predictions": formatted_preds
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.get("/sample-csv")
async def download_sample_csv():
    try:
        np.random.seed(99)
        n_samples = 20
        n_features = 30
        X = np.random.randn(n_samples, n_features)
        feature_names = [f"sensor_{i+1}" for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        
        stream = io.StringIO()
        df.to_csv(stream, index=False)
        response = StreamingResponse(
            iter([stream.getvalue()]),
            media_type="text/csv"
        )
        response.headers["Content-Disposition"] = "attachment; filename=sensor_sample_input.csv"
        return response
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
