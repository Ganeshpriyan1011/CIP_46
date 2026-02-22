
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.linear_model import LogisticRegression
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import (
    calculate_rmse, calculate_mae, calculate_r2, 
    load_scaler, save_metrics, 
    plot_actual_vs_predicted, plot_error_distribution, plot_comparison_bar
)
from src.common.preprocess import load_data, preprocess_data
from src.time_model.feature_split import get_features_and_target, split_data

def create_classification_target(df):
    """Convert regression target to classification"""
    mean_deviation = df['delivery_time_deviation'].mean()
    df['delivery_time_class'] = (df['delivery_time_deviation'] >= mean_deviation).astype(int)
    return df

def main():
    print("Starting Evaluation...")
    
    # 1. Load Data
    data_path = 'data/raw/logistics_dataset_correlated.csv'
    df = load_data(data_path)
    df = preprocess_data(df)
    _, test_df = split_data(df, test_size=0.2)
    
    # Create classification target for logistic regression
    test_df = create_classification_target(test_df)
    
    X_test, y_test = get_features_and_target(test_df)
    y_true = y_test.values
    y_test_class = test_df['delivery_time_class']
    
    # 2. Load ANN
    print("Loading ANN...")
    try:
        ann_model = tf.keras.models.load_model('models/time_ann.keras')
        ann_scaler = load_scaler('models/time_ann_scaler.pkl')
        
        X_test_ann_scaled = ann_scaler.transform(X_test)
        y_pred_ann = ann_model.predict(X_test_ann_scaled).flatten()
    except Exception as e:
        print(f"Failed to load ANN: {e}")
        y_pred_ann = np.zeros_like(y_true)

    # 3. Load TabNet
    print("Loading TabNet...")
    try:
        tabnet_model = TabNetRegressor()
        tabnet_model.load_model('models/time_tabnet.zip')
        
        with open('models/time_tabnet_target_scaler.pkl', 'rb') as f:
            tabnet_target_scaler = pickle.load(f)
        with open('models/time_tabnet_feature_scaler.pkl', 'rb') as f:
            tabnet_feature_scaler = pickle.load(f)
            
        X_test_tabnet_scaled = tabnet_feature_scaler.transform(X_test.values)
        y_pred_tabnet_scaled = tabnet_model.predict(X_test_tabnet_scaled)
        y_pred_tabnet = tabnet_target_scaler.inverse_transform(y_pred_tabnet_scaled).flatten()
    except Exception as e:
        print(f"Failed to load TabNet: {e}")
        y_pred_tabnet = np.zeros_like(y_true)

    # 4. Load Logistic Regression
    print("Loading Logistic Regression...")
    try:
        with open('models/time_logistic.pkl', 'rb') as f:
            logistic_model = pickle.load(f)
        logistic_scaler = load_scaler('models/time_logistic_scaler.pkl')
        
        X_test_logistic_scaled = logistic_scaler.transform(X_test)
        y_pred_logistic = logistic_model.predict(X_test_logistic_scaled)
        logistic_accuracy = np.mean(y_pred_logistic == y_test_class)
    except Exception as e:
        print(f"Failed to load Logistic Regression: {e}")
        y_pred_logistic = np.zeros_like(y_test_class)
        logistic_accuracy = 0.0
        
    # 5. Calculate Metrics
    results = {
        "ANN": {
            "RMSE": calculate_rmse(y_true, y_pred_ann),
            "MAE": calculate_mae(y_true, y_pred_ann),
            "R2": calculate_r2(y_true, y_pred_ann)
        },
        "TabNet": {
            "RMSE": calculate_rmse(y_true, y_pred_tabnet),
            "MAE": calculate_mae(y_true, y_pred_tabnet),
            "R2": calculate_r2(y_true, y_pred_tabnet)
        },
        "LogisticRegression": {
            "Accuracy": logistic_accuracy
        }
    }
    
    print("Results:", results)
    os.makedirs('outputs', exist_ok=True)
    save_metrics(results, 'outputs/time_model_metrics.json')
    
    # 5. Generate Plots
    print("Generating plots...")
    os.makedirs('outputs/plots', exist_ok=True)
    
    plot_actual_vs_predicted(y_true, y_pred_ann, y_pred_tabnet, 'outputs/plots/actual_vs_predicted.png')
    plot_error_distribution(y_true, y_pred_ann, y_pred_tabnet, 'outputs/plots/error_distribution.png')
    plot_comparison_bar('RMSE', results['ANN']['RMSE'], results['TabNet']['RMSE'], 'outputs/plots/rmse_comparison.png')
    plot_comparison_bar('R2', results['ANN']['R2'], results['TabNet']['R2'], 'outputs/plots/r2_comparison.png')
    
    print("Evaluation Complete. Check outputs/.")

if __name__ == "__main__":
    main()
