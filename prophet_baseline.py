from prophet import Prophet
import pandas as pd
import numpy as np

def prophet_forecast(df, steps=30):
    # df must have columns ds, y
    m = Prophet()
    m.fit(df)
    future = m.make_future_dataframe(periods=steps)
    f = m.predict(future)
    return f[['ds','yhat']].tail(steps)
