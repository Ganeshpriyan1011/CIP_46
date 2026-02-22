# TabPFN Integration Instructions

## Overview
TabPFN (Tabular Prior-Fitted Network) is a transformer-based model for tabular data that shows strong performance on small to medium datasets.

## Current Status
- ✅ TabPFN package installed
- ❌ Model download requires HuggingFace authentication
- ❌ Training script ready but blocked by authentication

## Setup Instructions

### Step 1: Accept Model Terms
1. Visit: https://huggingface.co/Prior-Labs/tabpfn_2_5
2. Log in to your HuggingFace account
3. Accept the terms of use for the model

### Step 2: Install HuggingFace CLI
```bash
pip install huggingface_hub
```

### Step 3: Authenticate
```bash
hf auth login
```
Follow the prompts to authenticate with your HuggingFace token.

### Alternative: Environment Variable
Set the HF_TOKEN environment variable with a read token:
```bash
export HF_TOKEN="your_token_here"
```

### Step 4: Run TabPFN Training
```bash
python src/time_model/train_tabpfn.py
```

## Expected Performance
Based on TabPFN's published results:
- Strong performance on datasets up to 10,000 samples
- Excellent for tabular data with mixed feature types
- Competitive with gradient boosting methods

## Integration Notes
- TabPFN works best with smaller datasets (≤10K samples)
- Our implementation uses random sampling for larger datasets
- Model will be saved as `models/time_tabpfn.pkl`
- Results will be saved to `outputs/tabpfn_results.json`

## Troubleshooting

### Authentication Error
If you encounter authentication errors:
1. Verify you've accepted the model terms on HuggingFace
2. Check your token has read access
3. Try logging out and back in: `hf auth logout` then `hf auth login`

### Memory Issues
TabPFN can be memory-intensive:
- Ensure sufficient RAM (8GB+ recommended)
- Use smaller subset sizes if needed
- Monitor GPU memory if using CUDA

### Performance Issues
- TabPFN is optimized for CPU inference
- Training time increases with dataset size
- Consider using subset for very large datasets

## Next Steps
Once TabPFN is successfully integrated:
1. Results will be automatically included in comparison plots
2. Performance will be benchmarked against ANN and TabNet
3. Comprehensive report will be updated

---
*For commercial usage, contact Prior Labs at sales@priorlabs.ai*
