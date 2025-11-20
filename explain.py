"""Explainability utilities: SHAP and attention visualization."""
import argparse, joblib, numpy as np, matplotlib.pyplot as plt, os
import shap
from tensorflow.keras.models import load_model
from data_loader import load_series, create_sequences, scale_series

def shap_explain(model_path, data_path, nsample=200):
    series, _ = load_series(data_path)
    scaler = joblib.load(model_path + '.scaler.pkl')
    s = scaler.transform(series.reshape(-1,1)).flatten()
    window = 60
    X, y = create_sequences(s, window)
    model = load_model(model_path)
    background = X[np.random.choice(len(X), min(nsample, len(X)), replace=False)]
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(X[:100])
    os.makedirs('explain', exist_ok=True)
    np.save('explain/shap_values.npy', shap_values)
    print('Saved explain/shap_values.npy')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    args = p.parse_args()
    shap_explain(args.model, args.data)
