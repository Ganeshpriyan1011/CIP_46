
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
import pickle

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler
from src.common.preprocess import load_data, preprocess_data
from src.time_model.feature_split import get_features_and_target, split_data

def build_ann(input_dim):
    """
    Build ANN model:
    128 -> 64 -> 32 -> 1
    """
    model = Sequential([
        Dense(128, activation='relu', input_dim=input_dim),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def main():
    print("Starting ANN Training (Rebuild)...")
    
    # 1. Load & Preprocess
    data_path = 'data/raw/logistics_dataset_correlated.csv'
    df = load_data(data_path)
    df = preprocess_data(df) # Strict selection inside
    
    # 2. Split
    train_df, test_df = split_data(df, test_size=0.2)
    X_train, y_train = get_features_and_target(train_df)
    X_test, y_test = get_features_and_target(test_df)
    
    # 3. Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    save_scaler(scaler, 'models/time_ann_scaler.pkl')
    
    # 4. Train
    model = build_ann(X_train.shape[1])
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    
    print("Fitting model...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=120,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # 5. Save
    os.makedirs('models', exist_ok=True)
    model.save('models/time_ann.keras')
    print("ANN Model saved to models/time_ann.keras")

if __name__ == "__main__":
    main()
