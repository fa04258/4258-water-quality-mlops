
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Water Quality Prediction API")

# Load trained model
model = joblib.load("artifacts/best_model.joblib")


class WaterQualityInput(BaseModel):
    ph: float
    hardness: float
    solids: float
    chloramines: float
    sulfate: float
    conductivity: float
    organic_carbon: float
    trihalomethanes: float
    turbidity: float


@app.get("/")
def home():
    return {"message": "Water Quality Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: WaterQualityInput):

    values = np.array([[
        data.ph,
        data.hardness,
        data.solids,
        data.chloramines,
        data.sulfate,
        data.conductivity,
        data.organic_carbon,
        data.trihalomethanes,
        data.turbidity
    ]])

    prediction = model.predict(values)[0]

    result = (
        "potable" if prediction == 1
        else "non_potable"
    )

    return {
        "prediction": result
    }
