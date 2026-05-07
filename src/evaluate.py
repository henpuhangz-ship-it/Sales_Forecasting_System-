import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from src.arima import train_arima
from src.prophet import train_prophet
from src.xgboost import train_xgboost
from src.lstm import train_lstm


def rmse(actual, predicted):
    """
    Calculate Root Mean Squared Error
    """
    return np.sqrt(mean_squared_error(actual, predicted))


def evaluate_all_models(df, state):
    """
    Train all 4 models, compare RMSE, return best forecast
    """
    print(f"\n{'='*50}")
    print(f"  Evaluating models for: {state}")
    print(f"{'='*50}")

    results = {}

    # --- ARIMA ---
    try:
        print("  Training ARIMA...")
        val_preds, val_actual, forecast_df, model = train_arima(df, state)
        score = rmse(val_actual, val_preds)
        results['ARIMA'] = {
            'rmse': score,
            'forecast': forecast_df,
            'model': model
        }
        print(f"  ARIMA RMSE: {score:,.0f}")
    except Exception as e:
        print(f"  ARIMA failed: {e}")

    # --- Prophet ---
    try:
        print("  Training Prophet...")
        val_preds, val_actual, forecast_df, model = train_prophet(df, state)
        score = rmse(val_actual, val_preds)
        results['Prophet'] = {
            'rmse': score,
            'forecast': forecast_df,
            'model': model
        }
        print(f"  Prophet RMSE: {score:,.0f}")
    except Exception as e:
        print(f"  Prophet failed: {e}")

    # --- XGBoost ---
    try:
        print("  Training XGBoost...")
        # XGBoost needs feature engineered df
        from src.feature_engg import create_features
        featured_df = create_features(df)
        val_preds, val_actual, forecast_df, model = train_xgboost(featured_df, state)
        score = rmse(val_actual, val_preds)
        results['XGBoost'] = {
            'rmse': score,
            'forecast': forecast_df,
            'model': model
        }
        print(f"  XGBoost RMSE: {score:,.0f}")
    except Exception as e:
        print(f"  XGBoost failed: {e}")

    # --- LSTM ---
    try:
        print("  Training LSTM...")
        val_preds, val_actual, forecast_df, model = train_lstm(df, state)
        score = rmse(val_actual, val_preds)
        results['LSTM'] = {
            'rmse': score,
            'forecast': forecast_df,
            'model': model
        }
        print(f"  LSTM RMSE: {score:,.0f}")
    except Exception as e:
        print(f"  LSTM failed: {e}")

    if not results:
        raise ValueError(f"All models failed for state: {state}")

    # Pick best model (lowest RMSE)
    best_model_name = min(results, key=lambda x: results[x]['rmse'])
    best_result = results[best_model_name]

    print(f"\n  Best model: {best_model_name} "
          f"(RMSE: {best_result['rmse']:,.0f})")

    # Build summary
    rmse_summary = {k: round(v['rmse'], 2) for k, v in results.items()}

    return {
        'state': state,
        'best_model': best_model_name,
        'rmse_scores': rmse_summary,
        'forecast': best_result['forecast'],
        'model_object': best_result['model']
    }


def evaluate_all_states(df):
    """
    Run evaluation for every state, return all results
    """
    all_results = {}

    for state in df['State'].unique():
        try:
            result = evaluate_all_models(df, state)
            all_results[state] = result
        except Exception as e:
            print(f"Skipping {state}: {e}")

    # Print final summary table
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"{'State':<20} {'Best Model':<12} {'RMSE':>15}")
    print(f"{'-'*50}")
    for state, result in all_results.items():
        print(f"{state:<20} {result['best_model']:<12} "
              f"{result['rmse_scores'][result['best_model']]:>15,.0f}")

    return all_results