# Project Report (Template)
## Objective
Build an advanced time-series forecasting system, justify architecture, optimize hyperparameters, compare against baselines, and provide explainability.
## Architecture
- Transformer encoder + BiLSTM head
- Rationale: attention captures long-range dependencies; LSTM summarizes sequence for final regression
## Optimization
- Optuna used to tune d_model, num_heads, ff_dim, num_layers, lstm_units, window
## Explainability
- SHAP for input importance, attention heatmaps to show where model focuses.
## Results (fill after running experiments)
- Table of RMSE/MAE/MAPE across models
