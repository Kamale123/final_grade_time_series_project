import numpy as np
import pandas as pd
import argparse

def generate_series(n=1200, seed=42):
    np.random.seed(seed)
    t = np.arange(n)
    seasonal = (1 + 0.3*np.sin(2 * np.pi * t / 50)) * np.sin(2 * np.pi * t / 12)
    trend = 0.005 * t + 0.0003 * (t**1.05)
    noise = 0.4 * np.random.randn(n) * (1 + 0.0008*t)
    series = 100 + trend + seasonal + noise
    return pd.DataFrame({'ds': pd.date_range(start='2010-01-01', periods=n, freq='D'), 'y': series})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/sample.csv')
    parser.add_argument('--n', type=int, default=1200)
    args = parser.parse_args()
    df = generate_series(args.n)
    df.to_csv(args.out, index=False)
    print('Saved', args.out)
