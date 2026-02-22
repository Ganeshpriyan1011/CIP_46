
import pandas as pd

FEATURES = [
    'traffic_congestion_level',
    'weather_condition_severity',
    'route_risk_level',
    'loading_unloading_time',
    'customs_clearance_time',
    'port_congestion_level',
    'lead_time_days',
    'eta_variation_hours',
    'traffic_weather_index',
    'port_delay_index',
    'driver_risk_index',
    'congestion_pressure'
]

TARGET = 'delivery_time_deviation'

def get_features_and_target(df):
    """
    Select specific features and target.
    """
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y

def split_data(df, test_size=0.2):
    """
    Time-based split by index (assuming sorted in preprocess).
    """
    train_size = int(len(df) * (1 - test_size))
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    return train_df, test_df
