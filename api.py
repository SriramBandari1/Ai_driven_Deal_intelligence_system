from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import math
import os

from nlp_engine import NLPEngine
from recommender import DealRecommender
from train import train_models

app = FastAPI(title="Deal Intelligence Agent API")

# Initialize models and engines
nlp_engine = NLPEngine()
recommender = DealRecommender()

# Load models if they exist
try:
    win_model = joblib.load('models/win_loss_model.pkl')
    strat_model = joblib.load('models/strategy_model.pkl')
    encoders = joblib.load('models/encoders.pkl')
    features = joblib.load('models/features.pkl')
except Exception as e:
    print(f"Warning: Models not loaded. Please train first. {e}")
    win_model = None

class PredictionRequest(BaseModel):
    industry: str
    deal_size: int
    calls_count: int
    emails_count: int
    meetings_count: int
    sentiment_score: float
    objections_count: int
    competitor_mentioned: str
    pricing_issue: str
    stakeholder_count: int
    days_in_pipeline: int
    last_activity_days: int
    engagement_score: int
    rep_experience: int
    won_previous_deals: int

class NLPRequest(BaseModel):
    text: str

class MemoryRequest(BaseModel):
    query: str

@app.post("/predict")
def predict_deal(request: PredictionRequest):
    if not win_model:
        raise HTTPException(status_code=500, detail="Models are not trained yet.")
        
    data = request.dict()
    df = pd.DataFrame([data])
    
    # Encode categorical
    for col in ['industry', 'competitor_mentioned', 'pricing_issue']:
        if col in encoders:
            # Handle unknown labels
            known_classes = encoders[col].classes_
            val = df[col].iloc[0]
            if val not in known_classes:
                val = known_classes[0] # Default to first known class if unknown
            df[col] = encoders[col].transform([val])[0]
            
    # Predict
    win_prob = win_model.predict_proba(df[features])[0][1]
    strat_encoded = strat_model.predict(df[features])[0]
    strat = encoders['best_strategy'].inverse_transform([strat_encoded])[0]

    # Sanitize: replace NaN/inf with safe defaults
    if math.isnan(win_prob) or math.isinf(win_prob):
        win_prob = 0.0

    return {
        "win_probability": round(float(win_prob) * 100, 2),
        "recommended_strategy": str(strat)
    }

@app.post("/analyze_notes")
def analyze_notes(request: NLPRequest):
    return nlp_engine.extract_info(request.text)

@app.post("/ask_memory")
def ask_memory(request: MemoryRequest):
    return {"response": recommender.ask_memory(request.query)}

@app.post("/sync")
def sync_data():
    try:
        # 1. Sync ChromaDB Memory
        recommender.sync_from_csv()
        
        # 2. Retrain ML Models
        train_models()
        
        # 3. Reload Models into Memory
        global win_model, strat_model, encoders, features
        win_model = joblib.load('models/win_loss_model.pkl')
        strat_model = joblib.load('models/strategy_model.pkl')
        encoders = joblib.load('models/encoders.pkl')
        features = joblib.load('models/features.pkl')
        
        return {"status": "success", "message": "Memory and models synchronized successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synchronization failed: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "healthy"}
