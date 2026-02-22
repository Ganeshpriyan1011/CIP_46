
import os
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def calculate_rmse(y_true, y_pred):
    """Calculate Root Mean Squared Error"""
    return np.sqrt(mean_squared_error(y_true, y_pred))

def calculate_mae(y_true, y_pred):
    """Calculate Mean Absolute Error"""
    return mean_absolute_error(y_true, y_pred)

def calculate_r2(y_true, y_pred):
    """Calculate R-squared score"""
    return r2_score(y_true, y_pred)

def save_scaler(scaler, path):
    """Save scaler object to pickle file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)

def load_scaler(path):
    """Load scaler object from pickle file"""
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_metrics(metrics, path):
    """Save metrics dictionary to JSON file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)

def plot_actual_vs_predicted(y_true, y_pred_ann, y_pred_tabnet, save_path):
    """Plot Actual vs Predicted for both models"""
    plt.figure(figsize=(12, 6))
    plt.scatter(y_true, y_pred_ann, alpha=0.5, label='ANN', color='blue', s=10)
    plt.scatter(y_true, y_pred_tabnet, alpha=0.5, label='TabNet', color='orange', s=10)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred_ann.min(), y_pred_tabnet.min())
    max_val = max(y_true.max(), y_pred_ann.max(), y_pred_tabnet.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Delivery Time Deviation')
    plt.ylabel('Predicted Delivery Time Deviation')
    plt.title('Actual vs Predicted Comparison')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_error_distribution(y_true, y_pred_ann, y_pred_tabnet, save_path):
    """Plot error distribution histogram"""
    error_ann = y_pred_ann - y_true
    error_tabnet = y_pred_tabnet - y_true
    
    plt.figure(figsize=(12, 6))
    sns.histplot(error_ann, color='blue', alpha=0.5, label='ANN Error', kde=True)
    sns.histplot(error_tabnet, color='orange', alpha=0.5, label='TabNet Error', kde=True)
    
    plt.xlabel('Prediction Error')
    plt.title('Error Distribution Histogram')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_comparison_bar(metric_name, ann_value, tabnet_value, save_path):
    """Plot comparison bar chart for a metric"""
    models = ['ANN', 'TabNet']
    values = [ann_value, tabnet_value]
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, values, color=['blue', 'orange'])
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}',
                 ha='center', va='bottom')
                 
    plt.ylabel(metric_name)
    plt.title(f'{metric_name} Comparison')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    print("Utils module ready.")
