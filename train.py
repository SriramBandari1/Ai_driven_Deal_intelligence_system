import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

def train_models():
    data_path = 'data/deal_intelligence_dataset.csv'
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    
    # Preprocessing
    # Features
    features = [
        'industry', 'deal_size', 'calls_count', 'emails_count', 'meetings_count',
        'sentiment_score', 'objections_count', 'competitor_mentioned', 'pricing_issue',
        'stakeholder_count', 'days_in_pipeline', 'last_activity_days', 'engagement_score',
        'rep_experience', 'won_previous_deals'
    ]
    
    X = df[features].copy()
    
    # Encode categorical variables
    encoders = {}
    cat_cols = ['industry', 'competitor_mentioned', 'pricing_issue']
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        
    # Targets
    # 1. Win/Loss Predictor
    y_win = df['final_status'].apply(lambda x: 1 if x == 'Won' else 0)
    
    # 2. Strategy Recommender
    y_strategy = df['best_strategy']
    strategy_le = LabelEncoder()
    y_strategy_encoded = strategy_le.fit_transform(y_strategy)
    encoders['best_strategy'] = strategy_le
    
    # Train/Test Split
    X_train, X_test, y_win_train, y_win_test = train_test_split(X, y_win, test_size=0.2, random_state=42)
    _, _, y_strat_train, y_strat_test = train_test_split(X, y_strategy_encoded, test_size=0.2, random_state=42)
    
    # Train Models
    print("Training Win/Loss Predictor...")
    win_model = RandomForestClassifier(n_estimators=100, random_state=42)
    win_model.fit(X_train, y_win_train)
    win_acc = win_model.score(X_test, y_win_test)
    print(f"Win/Loss Predictor Accuracy: {win_acc:.2f}")
    
    print("Training Strategy Recommender...")
    strat_model = RandomForestClassifier(n_estimators=100, random_state=42)
    strat_model.fit(X_train, y_strat_train)
    strat_acc = strat_model.score(X_test, y_strat_test)
    print(f"Strategy Recommender Accuracy: {strat_acc:.2f}")
    
    # Save Models and Encoders
    os.makedirs('models', exist_ok=True)
    joblib.dump(win_model, 'models/win_loss_model.pkl')
    joblib.dump(strat_model, 'models/strategy_model.pkl')
    joblib.dump(encoders, 'models/encoders.pkl')
    
    # We will also save feature names to ensure we match them in predictions
    joblib.dump(features, 'models/features.pkl')
    
    print("Models saved successfully in 'models/' directory.")

if __name__ == '__main__':
    train_models()
