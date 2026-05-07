import pandas as pd
from prophet import Prophet
import warnings

warnings.filterwarnings('ignore')


def train_prophet(df, state):

    state_df = df[df['State'] == state].copy()
    state_df = state_df.sort_values('Date')

    # Prophet requires columns named 'ds' and 'y'
    prophet_df = state_df[['Date', 'Sales']].rename(
        columns={'Date': 'ds', 'Sales': 'y'}
    )

    # Train/validation split — last 8 weeks for validation
    train = prophet_df[:-8]
    val = prophet_df[-8:]

    # Train model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative'  # good for sales data
    )

    model.fit(train)

    # Predict on validation period
    val_future = model.make_future_dataframe(periods=8, freq='W')
    val_forecast = model.predict(val_future)

    # Extract last 8 predictions (validation)
    val_preds = val_forecast['yhat'].values[-8:]
    val_sales = val['y'].values

    # Refit on full data for final forecast
    full_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative'
    )

    full_model.fit(prophet_df)

    # Forecast next 8 weeks
    future = full_model.make_future_dataframe(periods=8, freq='W')
    forecast = full_model.predict(future)

    # Get only the future 8 weeks
    future_forecast = forecast[['ds', 'yhat']].tail(8)

    forecast_df = pd.DataFrame({
        'Date': future_forecast['ds'].values,
        'Predicted_Sales': future_forecast['yhat'].values,
        'State': state
    })

    return val_preds, val_sales, forecast_df, full_model