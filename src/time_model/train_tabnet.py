
import os
import sys
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.preprocess import load_data, preprocess_data
from src.time_model.feature_split import get_features_and_target, split_data

def main():
    print("Starting TabNet Training (Rebuild)...")
    
    # 1. Load & Preprocess
    df = load_data('data/raw/logistics_dataset_correlated.csv')
    df = preprocess_data(df)
    
    # 2. Split
    train_df, test_df = split_data(df, test_size=0.2)
    X_train, y_train = get_features_and_target(train_df)
    X_test, y_test = get_features_and_target(test_df)
    
    # 3. Prepare for TabNet
    X_train = X_train.values
    y_train = y_train.values.reshape(-1, 1)
    X_test = X_test.values
    y_test = y_test.values.reshape(-1, 1)
    
    # Normalize Target
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_test_scaled = y_scaler.transform(y_test)
    
    # Normalize Features (Optional but good)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Configure
    clf = TabNetRegressor(
        n_d=24,
        n_a=24,
        n_steps=5,
        gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=Adam,
        optimizer_params=dict(lr=0.001),
        mask_type='sparsemax'
    )
    
    # 5. Train
    print("Fitting model...")
    clf.fit(
        X_train=X_train_scaled, y_train=y_train_scaled,
        eval_set=[(X_train_scaled, y_train_scaled), (X_test_scaled, y_test_scaled)],
        eval_name=['train', 'valid'],
        eval_metric=['mse'],
        max_epochs=150,
        patience=20,
        batch_size=512,
        virtual_batch_size=64,
        num_workers=0,
        drop_last=False
    )
    
    # 6. Save
    os.makedirs('models', exist_ok=True)
    clf.save_model('models/time_tabnet')
    
    with open('models/time_tabnet_target_scaler.pkl', 'wb') as f:
        pickle.dump(y_scaler, f)
    with open('models/time_tabnet_feature_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("TabNet Model saved.")

if __name__ == "__main__":
    main()
