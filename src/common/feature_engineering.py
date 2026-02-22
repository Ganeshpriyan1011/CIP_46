
import pandas as pd
import numpy as np

def create_interaction_features(df):
    """
    Create additional interaction features:
    delay_pressure = traffic_congestion_level * weather_condition_severity
    route_stress = driver_behavior_score * fatigue_monitoring_score
    port_delay_effect = port_congestion_level * lead_time_days
    risk_load = route_risk_level * disruption_likelihood_score
    geo_intensity = abs(vehicle_gps_latitude) + abs(vehicle_gps_longitude)
    """
    print("Creating interaction features...")
    
    # Ensure required columns exist, fill with 0? Or assume existence.
    # Dropping missing was done in preprocess.
    
    df['delay_pressure'] = df['traffic_congestion_level'] * df['weather_condition_severity']
    df['route_stress'] = df['driver_behavior_score'] * df['fatigue_monitoring_score']
    df['port_delay_effect'] = df['port_congestion_level'] * df['lead_time_days']
    df['risk_load'] = df['route_risk_level'] * df['disruption_likelihood_score']
    df['geo_intensity'] = abs(df['vehicle_gps_latitude']) + abs(df['vehicle_gps_longitude'])
    
    return df

if __name__ == "__main__":
    print("Feature engineering module ready.")
