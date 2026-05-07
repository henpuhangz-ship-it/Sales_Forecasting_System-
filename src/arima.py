import pandas as pd
import warnings
from pmdarima import auto_arima

warnings.filterwarnings('ignore')


def train_arima(df, state):
   
    state_df = df[df['State'] == state].copy()  #From the full dataset, pull only rows for the target state, 
    state_df = state_df.sort_values('Date')     #then sort chronologically so the time series is in order.

    # Train/validation split — last 8 weeks for validation
    train = state_df[:-8]
    val = state_df[-8:]

    train_sales = train['Sales'].values
    val_sales = val['Sales'].values

    # Auto select best p, d, q
    model = auto_arima(
        train_sales,
        seasonal=True,
        m=52,              # 52 weeks in a year
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore'
    )

    # Predict on validation set
    val_preds = model.predict(n_periods=8)

    # Refit on full data for final forecast
    full_model = auto_arima(        #Train a second ARIMA on all available data (train + validation). 
        state_df['Sales'].values,
        seasonal=True,
        m=52,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore'
    )

    # Forecast next 8 weeks
    forecast = full_model.predict(n_periods=8)

    # Generate future dates
    last_date = state_df['Date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=8,
        freq='W'
    )

    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_Sales': forecast,
        'State': state
    })

    return val_preds, val_sales, forecast_df, full_model