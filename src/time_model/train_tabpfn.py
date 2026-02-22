import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# Suppress XET storage warning and allow CPU large dataset
os.environ['HF_HUB_DISABLE_EXPERIMENTAL_HTTP_STREAM'] = '1'
os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler
from src.common.preprocess import load_data, preprocess_data
from src.time_model.feature_split import get_features_and_target, split_data

def main():
    print("Starting TabPFN Training...")
    
    try:
        from tabpfn import TabPFNRegressor
    except ImportError:
        print("TabPFN not installed. Installing...")
        os.system("pip install tabpfn")
        from tabpfn import TabPFNRegressor
    
    # 1. Load & Preprocess
    data_path = 'data/raw/logistics_dataset_correlated.csv'
    df = load_data(data_path)
    df = preprocess_data(df)
    
    # 2. Split
    train_df, test_df = split_data(df, test_size=0.2)
    X_train, y_train = get_features_and_target(train_df)
    X_test, y_test = get_features_and_target(test_df)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # 3. Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    save_scaler(scaler, 'models/time_tabpfn_scaler.pkl')
    
    # 4. Train TabPFN
    print("Training TabPFN model...")
    
    # TabPFN works best with smaller datasets, let's use a smaller subset for CPU
    max_samples = 1000  # Reduced for CPU compatibility
    if X_train_scaled.shape[0] > max_samples:
        indices = np.random.choice(X_train_scaled.shape[0], max_samples, replace=False)
        X_train_subset = X_train_scaled[indices]
        y_train_subset = y_train.iloc[indices].values
        print(f"Using subset of {max_samples} samples for TabPFN training (CPU limit)")
    else:
        X_train_subset = X_train_scaled
        y_train_subset = y_train.values
    
    # Initialize TabPFN
    tabpfn = TabPFNRegressor(device='cpu')
    
    # Fit model
    tabpfn.fit(X_train_subset, y_train_subset)
    
    # 5. Predictions
    print("Making predictions...")
    y_pred = tabpfn.predict(X_test_scaled)
    
    # 6. Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"TabPFN Results:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    # 7. Save model
    os.makedirs('models', exist_ok=True)
    with open('models/time_tabpfn.pkl', 'wb') as f:
        pickle.dump(tabpfn, f)
    
    print("TabPFN Model saved to models/time_tabpfn.pkl")
    
    # 8. Save results
    results = {
        "TabPFN": {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2)
        }
    }
    
    import json
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/tabpfn_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("TabPFN results saved to outputs/tabpfn_results.json")
    
    return results

if __name__ == "__main__":
    main()
