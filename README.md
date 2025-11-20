# Final Grade Time Series Forecasting Project (Transformer + LSTM + Baselines + HPO + Explainability)

This repository is a complete, submission-ready project intended to meet university/industry grading rubrics for advanced time series forecasting.
It contains:
- Hybrid Transformer-LSTM model with attention visualization
- Baseline models: ARIMA, Prophet, LSTM, XGBoost (placeholder)
- Hyperparameter optimization using Optuna with reproducible study saving
- Explainability using SHAP and attention heatmaps
- Data preprocessing, feature engineering, and stationarity checks
- Evaluation metrics (RMSE, MAE, MAPE) and comparison scripts
- Jupyter Notebook walkthrough for reproducible experiments and report-ready plots
- Unit tests, CI workflow, and a Dockerfile
- Scripts for generating synthetic and example real-world datasets

## Quick Start (local)
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.data.generate_sample --out data/sample.csv --n 1500
python -m src.train --data data/sample.csv --output models/final.h5 --trials 30
python -m src.explain --model models/final.h5 --data data/sample.csv
```
