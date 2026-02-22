# Delivery Time Estimation Project

This project implements a Deep Learning solution for estimating delivery time deviation using a logistics dataset.
It compares two models:
1. **ANN (Artificial Neural Network)**: A baseline dense neural network.
2. **TabNet**: An advanced deep learning model designed specifically for tabular data.

## Project Structure

```
├── data/
│   └── raw/
│       └── logistics_dataset.csv  # Dataset input
├── models/                        # Saved models and scalers
├── outputs/
│   ├── metrics/                   # JSON results
│   └── plots/                     # Comparison plots
├── src/
│   ├── common/                    # Shared modules (preprocess, utils, features)
│   └── time_model/                # Model training and evaluation scripts
├── requirements.txt
└── README.md
```

## Installation

1. Ensure you have Python installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the scripts in the following order:

1. **Train ANN Model**:
   ```bash
   python src/time_model/train_ann.py
   ```
   This script loads data, preprocesses it, trains the ANN model, and saves the model and scaler.

2. **Train TabNet Model**:
   ```bash
   python src/time_model/train_tabnet.py
   ```
   This script trains the TabNet regressor and saves the model.

3. **Evaluate and Compare**:
   ```bash
   python src/time_model/evaluate.py
   ```
   This script loads both trained models, evaluates them on the test set, generates comparison plots in `outputs/plots/`, and saves metrics to `outputs/metrics/time_results.json`.

## Features Used

- **Direct Features**: `traffic_congestion_level`, `weather_condition_severity`, `route_risk_level`, `loading_unloading_time`, etc.
- **Engineered Features**: `delay_pressure`, `route_stress`, `port_delay_effect`, `risk_load`, `geo_intensity`.

## Results

Check `outputs/metrics/time_results.json` for RMSE, MAE, and R2 scores after running the evaluation.
Visualizations are available in `outputs/plots/`.
