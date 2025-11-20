from src.data.generate_sample import generate_series
from src.data_loader import load_series, create_sequences, scale_series
from src.models.transformer_lstm import build_model
import numpy as np

def test_generate_and_shapes():
    df = generate_series(200)
    assert 'y' in df.columns
    series = df['y'].values
    s, scaler = scale_series(series)
    X, y = create_sequences(s, 24)
    assert X.shape[0] == len(series) - 24
    model = build_model(input_shape=X.shape[1:], d_model=16, num_heads=2, ff_dim=32, num_layers=1, lstm_units=8)
    preds = model.predict(X[:2])
    assert preds.shape[0] == 2
