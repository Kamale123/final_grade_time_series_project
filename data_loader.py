import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_series(path, column='y'):
    df = pd.read_csv(path)
    if column not in df.columns:
        raise ValueError(f'Column {column} not found in CSV')
    return df[column].values.astype(float), df

def scale_series(series, scaler=None):
    from sklearn.preprocessing import MinMaxScaler
    scaler = scaler or MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1,1)).flatten()
    return scaled, scaler

def create_sequences(series, window):
    X, y = [], []
    for i in range(len(series)-window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X)[..., None]  # shape (N, window, 1)
    y = np.array(y)
    return X, y
