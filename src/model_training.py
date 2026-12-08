import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from src.data_preprocessing import get_preprocessor

def train_and_save_model(X_train, y_train, model_path='models/car_price_model.joblib'):
    """Trenira Random Forest model i čuva ga."""
    print("Treniranje modela...")
    pipeline = Pipeline(steps=[
        ('preprocessor', get_preprocessor()),
        ('regressor', RandomForestRegressor(n_estimators=30, max_depth = 15, random_state=42,  n_jobs=-1))
    ])
    
    pipeline.fit(X_train, y_train)
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path, compress = 3)
    print(f"Model sačuvan u: {model_path}")
    return pipeline
