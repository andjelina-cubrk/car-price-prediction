from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def evaluate_model(model, X_test, y_test):
    """Računa i ispisuje regresione metrike."""
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE: ${mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R2: {r2:.4f}")
    
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}