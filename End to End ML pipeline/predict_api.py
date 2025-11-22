import os
import time
import pickle
import numpy as np
from datetime import datetime
from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

MODEL_PATH = "/app/include/models/load_forecasting_model.pkl"
METADATA_PATH = "/app/include/models/metadata.pkl"

MODEL_LOAD_TIMEOUT = 300
RETRY_INTERVAL = 5

model = None
meta = None


def wait_and_load_model():
    global model, meta

    waited = 0
    while not (os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH)):
        print("[FastAPI] Model or metadata missing, waiting...")
        time.sleep(RETRY_INTERVAL)
        waited += RETRY_INTERVAL
        if waited > MODEL_LOAD_TIMEOUT:
            print("[FastAPI] Timeout waiting for model.")
            return None

    # Load model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Load metadata
    with open(METADATA_PATH, "rb") as f:
        meta = pickle.load(f)

    print("[FastAPI] Model + Metadata loaded successfully.")
    return model


# Load on startup
wait_and_load_model()

app = FastAPI()
templates = Jinja2Templates(directory="templates")


class PredictionRequest(BaseModel):
    datetime: str


@app.get("/", response_class=HTMLResponse)
def ui_home(request: Request):
    status = "Active" if model else "Inactive"
    return templates.TemplateResponse("index.html", {"request": request, "model_status": status})


@app.post("/predict")
def predict_load(request: PredictionRequest):
    if model is None or meta is None:
        return {"error": "Model not loaded yet."}

    # Parse incoming datetime
    try:
        dt = datetime.fromisoformat(request.datetime)
    except:
        return {"error": "Invalid datetime format."}

    # Compute t index
    start_ts = meta["start_timestamp"]
    freq = meta["frequency_seconds"]
    t_value = int((dt.timestamp() - start_ts) // freq)

    features = np.array([[t_value]])

    try:
        prediction = model.predict(features)[0]
    except Exception as e:
        return {"error": str(e)}

    return {
        "input_datetime": request.datetime,
        "t_feature_used": t_value,
        "predicted_energy_consumed": float(prediction)
    }
