import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import warnings

warnings.filterwarnings('ignore')


FEATURE_COLS = [
    'lag_1', 'lag_4', 'lag_8',
    'rolling_mean_4', 'rolling_std_4',
    'month', 'quarter', 'week_of_year', 'holiday'
]


def train_xgboost(df, state):
    state_df = df[df['State'] == state].copy()
    state_df = state_df.sort_values('Date')

    # Features and target
    X = state_df[FEATURE_COLS]
    y = state_df['Sales']

    # Train/validation split — last 8 weeks for validation
    X_train, X_val = X.iloc[:-8], X.iloc[-8:]
    y_train, y_val = y.iloc[:-8], y.iloc[-8:]

    # Train model
    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # Validation predictions
    val_preds = model.predict(X_val)
    val_sales = y_val.values

    # Forecast next 8 weeks iteratively
    # We need to build future feature rows one week at a time
    history = state_df[['Date', 'Sales']].copy()
    future_rows = []
    future_dates = pd.date_range(
        start=state_df['Date'].max() + pd.Timedelta(weeks=1),
        periods=8,
        freq='W'
    )

    for future_date in future_dates:
        sales_history = history['Sales'].values

        # Build lag features from history
        lag_1 = sales_history[-1]
        lag_4 = sales_history[-4] if len(sales_history) >= 4 else lag_1
        lag_8 = sales_history[-8] if len(sales_history) >= 8 else lag_1

        # Rolling features
        rolling_mean_4 = np.mean(sales_history[-4:])
        rolling_std_4 = np.std(sales_history[-4:])

        # Date features
        month = future_date.month
        quarter = future_date.quarter
        week_of_year = future_date.isocalendar()[1]
        holiday = 0  # simplified for future dates

        row = {
            'lag_1': lag_1,
            'lag_4': lag_4,
            'lag_8': lag_8,
            'rolling_mean_4': rolling_mean_4,
            'rolling_std_4': rolling_std_4,
            'month': month,
            'quarter': quarter,
            'week_of_year': week_of_year,
            'holiday': holiday
        }

        # Predict
        X_future = pd.DataFrame([row])
        pred = model.predict(X_future)[0]

        future_rows.append({'Date': future_date, 'Predicted_Sales': pred, 'State': state})

        # Add prediction to history for next iteration
        new_row = pd.DataFrame([{'Date': future_date, 'Sales': pred}])
        history = pd.concat([history, new_row], ignore_index=True)

    forecast_df = pd.DataFrame(future_rows)

    return val_preds, val_sales, forecast_df, model