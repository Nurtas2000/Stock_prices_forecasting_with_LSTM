from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
from src.utils.preprocess import preprocess_data

app = FastAPI()

class ForecastRequest(BaseModel):
    ticker: str
    history: list  # Last 10 days of OHLCV + indicators

@app.post("/forecast")
async def predict(request: ForecastRequest):
    """API endpoint for 3-day forecasts"""
    # Load pre-trained model
    model = joblib.load('models/saved_models/lstm_attention.pkl')
    
    # Preprocess input
    processed = preprocess_data(request.history)
    
    # Generate forecast
    prediction = model.predict(processed)
    
    return {
        "ticker": request.ticker,
        "forecast": prediction.tolist(),
        "model": "LSTM+Attention"
    }
