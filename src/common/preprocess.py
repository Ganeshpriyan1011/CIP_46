
import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """Load dataset from CSV"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_csv(filepath)

def preprocess_data(df):
    """
    Preprocess the dataframe:
    - Drop missing values
    - Keep ONLY specified 8 features + target
    - Create interaction features
    - Ensure all numeric
    """
    print("Preprocessing: Filtering columns and creating features...")
    
    # 1. Drop missing
    df = df.dropna()

    # 2. Strict Column Selection
    keep_features = [
        'traffic_congestion_level',
        'weather_condition_severity',
        'route_risk_level',
        'loading_unloading_time',
        'customs_clearance_time',
        'port_congestion_level',
        'lead_time_days',
        'eta_variation_hours'
    ]
    target = 'delivery_time_deviation'
    
    # Check if we have timestamp for sorting before dropping?
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Verify all columns exist
    missing = [c for c in keep_features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
        
    # Keep only required columns
    df = df[keep_features + [target]]
    
    # 3. Create interaction features
    df['traffic_weather_index'] = df['traffic_congestion_level'] * df['weather_condition_severity']
    df['port_delay_index'] = df['port_congestion_level'] * df['customs_clearance_time']
    df['driver_risk_index'] = df['route_risk_level'] * df['eta_variation_hours']
    df['congestion_pressure'] = df['traffic_congestion_level'] * df['port_congestion_level']
    
    # 4. Ensure Numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    df = df.dropna() # Drop rows if any coercion failed
    
    print(f"Final dataframe shape: {df.shape}")
    return df

if __name__ == "__main__":
    df = load_data("data/raw/logistics_dataset_correlated.csv")
    df = preprocess_data(df)
    print(df.head())
