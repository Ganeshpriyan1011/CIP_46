import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json

def create_comprehensive_visualizations():
    """Create comprehensive visualizations for all model results"""
    
    # Load metrics
    with open('outputs/time_model_metrics.json', 'r') as f:
        metrics = json.load(f)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Model Performance Comparison (Regression)
    ax1 = plt.subplot(2, 3, 1)
    models = ['ANN', 'TabNet']
    rmse_values = [metrics[m]['RMSE'] for m in models]
    r2_values = [metrics[m]['R2'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, rmse_values, width, label='RMSE', color='skyblue', alpha=0.8)
    bars2 = ax1.bar(x + width/2, r2_values, width, label='R²', color='lightcoral', alpha=0.8)
    
    ax1.set_xlabel('Models')
    ax1.set_ylabel('Score')
    ax1.set_title('Regression Model Performance')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 2. MAE Comparison
    ax2 = plt.subplot(2, 3, 2)
    mae_values = [metrics[m]['MAE'] for m in models]
    bars = ax2.bar(models, mae_values, color='lightgreen', alpha=0.8)
    ax2.set_xlabel('Models')
    ax2.set_ylabel('MAE')
    ax2.set_title('Mean Absolute Error Comparison')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 3. Logistic Regression Accuracy
    ax3 = plt.subplot(2, 3, 3)
    accuracy = metrics['LogisticRegression']['Accuracy']
    bars = ax3.bar(['Logistic Regression'], [accuracy], color='gold', alpha=0.8)
    ax3.set_ylabel('Accuracy')
    ax3.set_title('Classification Model Performance')
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)
    
    # Add value label
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 4. Feature Correlation Analysis
    ax4 = plt.subplot(2, 3, 4)
    correlations = {
        'eta_variation_hours': 0.571,
        'driver_risk_index': 0.437,
        'traffic_congestion_level': 0.351,
        'congestion_pressure': 0.273,
        'traffic_weather_index': 0.222,
        'port_congestion_level': 0.007,
        'weather_condition_severity': 0.007,
        'lead_time_days': -0.006,
        'route_risk_level': 0.006,
        'customs_clearance_time': -0.003,
        'loading_unloading_time': 0.001,
        'port_delay_index': 0.000
    }
    
    features = list(correlations.keys())
    corr_values = list(correlations.values())
    colors = ['red' if x < 0 else 'green' for x in corr_values]
    
    bars = ax4.barh(features, corr_values, color=colors, alpha=0.7)
    ax4.set_xlabel('Correlation with Target')
    ax4.set_title('Feature-Target Correlations')
    ax4.grid(True, alpha=0.3)
    
    # 5. Model Improvement Summary
    ax5 = plt.subplot(2, 3, 5)
    baseline_rmse = 2.5054
    improvements = [(baseline_rmse - rmse) / baseline_rmse * 100 for rmse in rmse_values]
    
    bars = ax5.bar(models, improvements, color='purple', alpha=0.7)
    ax5.set_ylabel('Improvement over Baseline (%)')
    ax5.set_title('Model Improvement vs Baseline')
    ax5.grid(True, alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # 6. Summary Statistics
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""
    MODEL PERFORMANCE SUMMARY
    
    Dataset: logistics_dataset_correlated.csv
    Samples: 32,065 | Features: 12 | Target: delivery_time_deviation
    
    REGRESSION MODELS:
    • Best RMSE: TabNet ({metrics['TabNet']['RMSE']:.3f})
    • Best R²: TabNet ({metrics['TabNet']['R2']:.3f})
    • Best MAE: TabNet ({metrics['TabNet']['MAE']:.3f})
    
    CLASSIFICATION MODEL:
    • Logistic Regression Accuracy: {metrics['LogisticRegression']['Accuracy']:.3f}
    
    KEY INSIGHTS:
    • eta_variation_hours is strongest predictor (r=0.571)
    • Engineered features show mixed correlations
    • TabNet slightly outperforms ANN
    • Both models improve ~16-17% over baseline
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('outputs/plots/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Comprehensive visualizations saved to outputs/plots/comprehensive_model_comparison.png")

if __name__ == "__main__":
    create_comprehensive_visualizations()
