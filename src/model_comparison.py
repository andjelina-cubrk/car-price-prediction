import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_cleaning import clean_data
from src.feature_engineering import add_features
from src.data_preprocessing import get_preprocessor
from src.model_training import train_and_save_model
from src.model_evaluation import evaluate_model

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline

def compare_models():
    print("Učitavanje i priprema podataka...")
    df = pd.read_csv('data/cars.csv')
    df = clean_data(df)
    df = add_features(df)
    
    X = df.drop(columns=['priceUSD'])
    y = df['priceUSD']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Modeli za poređenje
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, n_estimators = 30 , max_depth = 15, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }
    
    best_mae = float('inf')
    best_model_name = ""
    
    print("\n--- Poređenje modela ---")
    for name, regressor in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', get_preprocessor()),
            ('regressor', regressor)
        ])
        pipeline.fit(X_train, y_train)
        print(f"\nModel: {name}")
        metrics = evaluate_model(pipeline, X_test, y_test)
        
        # Čuvamo najbolji model (po MAE)
        if metrics['MAE'] < best_mae:
            best_mae = metrics['MAE']
            best_model_name = name

    print(f"\nNajbolji model je: {best_model_name} sa MAE od ${best_mae:.2f}")
    print("Treniramo i čuvamo najbolji model na celom skupu...")
    
    # Treniramo najbolji model na celom skupu pre čuvanja
    train_and_save_model(X, y)

if __name__ == "__main__":
    compare_models()
