"""Train script with optional Optuna hyperparameter tuning and reproducible saving."""
import argparse, os, joblib, json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import optuna
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_loader import load_series, scale_series, create_sequences
from models.transformer_lstm import build_model
from config import Config

def evaluate_model(model, X_val, y_val, scaler=None):
    preds = model.predict(X_val).flatten()
    if scaler:
        preds = scaler.inverse_transform(preds.reshape(-1,1)).flatten()
        y_val = scaler.inverse_transform(y_val.reshape(-1,1)).flatten()
    rmse = mean_squared_error(y_val, preds, squared=False)
    return rmse

def objective(trial, series, cfg):
    units = trial.suggest_int('d_model', 16, 128)
    num_heads = trial.suggest_categorical('num_heads', [2,4,8])
    ff_dim = trial.suggest_int('ff_dim', 32, 256)
    num_layers = trial.suggest_int('num_layers', 1, 3)
    lstm_units = trial.suggest_int('lstm_units', 16, 128)
    window = trial.suggest_int('window', 24, cfg.window)
    s, scaler = scale_series(series)
    X, y = create_sequences(s, window)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = build_model(input_shape=X_train.shape[1:], d_model=units, num_heads=num_heads, ff_dim=ff_dim, num_layers=num_layers, lstm_units=lstm_units)
    es = EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=64, callbacks=[es], verbose=0)
    rmse = evaluate_model(model, X_val, y_val, scaler=scaler)
    return rmse

def run_optuna(series, cfg, trials=20):
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda t: objective(t, series, cfg), n_trials=trials)
    return study

def train_final(series, best_params, cfg, output_path='models/final.h5'):
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    window = best_params.get('window', cfg.window)
    s, scaler = scale_series(series)
    X, y = create_sequences(s, window)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = build_model(input_shape=X_train.shape[1:], d_model=best_params.get('d_model',64),
                        num_heads=best_params.get('num_heads',4), ff_dim=best_params.get('ff_dim',128),
                        num_layers=best_params.get('num_layers',2), lstm_units=best_params.get('lstm_units',64))
    chk = ModelCheckpoint(output_path, save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=cfg.patience, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=cfg.epochs, batch_size=cfg.batch_size, callbacks=[chk, es])
    joblib.dump(scaler, output_path + '.scaler.pkl')
    return model

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--optimize', action='store_true')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--output', default='models/final.h5')
    args = p.parse_args()
    cfg = Config()
    series, _ = load_series(args.data)
    if args.optimize:
        study = run_optuna(series, cfg, trials=args.trials)
        print('Best params:', study.best_params)
        with open('optuna_best.json','w') as f:
            json.dump(study.best_params, f)
        best = study.best_params
    else:
        best = {'d_model':64, 'num_heads':4, 'ff_dim':128, 'num_layers':2, 'lstm_units':64, 'window':cfg.window}
    model = train_final(series, best, cfg, output_path=args.output)
    print('Saved model to', args.output)
