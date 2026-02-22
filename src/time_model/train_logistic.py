import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler
from src.common.preprocess import load_data, preprocess_data
from src.time_model.feature_split import get_features_and_target, split_data

def create_classification_target(df):
    """
    Convert regression target to classification:
    - 0: Low deviation (< mean)
    - 1: High deviation (>= mean)
    """
    mean_deviation = df['delivery_time_deviation'].mean()
    df['delivery_time_class'] = (df['delivery_time_deviation'] >= mean_deviation).astype(int)
    return df

def main():
    print("Starting Logistic Regression Training...")
    
    # 1. Load & Preprocess
    data_path = 'data/raw/logistics_dataset_correlated.csv'
    df = load_data(data_path)
    df = preprocess_data(df)
    
    # 2. Create classification target
    df = create_classification_target(df)
    
    # 3. Split
    train_df, test_df = split_data(df, test_size=0.2)
    X_train, y_train = get_features_and_target(train_df)
    X_test, y_test = get_features_and_target(test_df)
    
    # Use classification target
    y_train_class = train_df['delivery_time_class']
    y_test_class = test_df['delivery_time_class']
    
    # 4. Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    save_scaler(scaler, 'models/time_logistic_scaler.pkl')
    
    # 5. Train Logistic Regression
    model = LogisticRegression(random_state=42, max_iter=1000)
    
    print("Fitting Logistic Regression model...")
    model.fit(X_train_scaled, y_train_class)
    
    # 6. Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test_class, y_pred)
    
    print(f"Logistic Regression Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_class, y_pred))
    
    # 7. Save
    os.makedirs('models', exist_ok=True)
    with open('models/time_logistic.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    print("Logistic Regression Model saved to models/time_logistic.pkl")
    
    return accuracy, classification_report(y_test_class, y_pred)

if __name__ == "__main__":
    main()
