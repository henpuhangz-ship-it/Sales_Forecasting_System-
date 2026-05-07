import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings('ignore')


def create_sequences(data, seq_length=12):
   #Convert time series into sequences for LSTM input
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def train_lstm(df, state):

    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        raise ImportError("tensorflow not installed. Run: pip install tensorflow")

    state_df = df[df['State'] == state].copy()
    state_df = state_df.sort_values('Date')

    sales = state_df['Sales'].values.reshape(-1, 1)

    # Scale data to 0-1 range
    scaler = MinMaxScaler()
    sales_scaled = scaler.fit_transform(sales)

    # Create sequences
    SEQ_LENGTH = 12  # use last 12 weeks to predict next week
    X, y = create_sequences(sales_scaled, SEQ_LENGTH)

    # Train/validation split — last 8 for validation
    X_train, X_val = X[:-8], X[-8:]
    y_train, y_val = y[:-8], y[-8:]

    # Reshape for LSTM — (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))

    # Build model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQ_LENGTH, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=16,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=0
    )

    # Validation predictions
    val_preds_scaled = model.predict(X_val, verbose=0)
    val_preds = scaler.inverse_transform(val_preds_scaled).flatten()
    val_sales = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()

    # Forecast next 8 weeks iteratively
    last_sequence = sales_scaled[-SEQ_LENGTH:].flatten().tolist()
    future_preds_scaled = []

    for _ in range(8):
        input_seq = np.array(last_sequence[-SEQ_LENGTH:]).reshape(1, SEQ_LENGTH, 1)
        pred_scaled = model.predict(input_seq, verbose=0)[0][0]
        future_preds_scaled.append(pred_scaled)
        last_sequence.append(pred_scaled)

    # Inverse transform
    future_preds = scaler.inverse_transform(
        np.array(future_preds_scaled).reshape(-1, 1)
    ).flatten()

    # Generate future dates
    last_date = state_df['Date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=8,
        freq='W'
    )

    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_Sales': future_preds,
        'State': state
    })

    return val_preds, val_sales, forecast_df, model