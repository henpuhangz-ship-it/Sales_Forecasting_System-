import pandas as pd
import joblib
import os

from src.preprocessing import load_data, preprocess_data
from src.evaluate import evaluate_all_models


MODELS_DIR = "models/saved_models"


def run_and_save(df, state):
    result = evaluate_all_models(df, state)

    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{state}.pkl")

    try:
        joblib.dump({
            'model_name': result['best_model'],
            'forecast': result['forecast'],
            'rmse_scores': result['rmse_scores']
        }, model_path)
        print(f"  Saved: {model_path}")
    except Exception as e:
        print(f"  Could not save model for {state}: {e}")

    return result


def load_forecast(state):
    model_path = os.path.join(MODELS_DIR, f"{state}.pkl")

    if not os.path.exists(model_path):
        return None

    data = joblib.load(model_path)
    return data


def run_all_states(file_path):
    """
    Full pipeline — load, preprocess, train all states, save results
    """
    print("Loading data...")
    df = load_data(file_path)

    print("Preprocessing...")
    df = preprocess_data(df)

    all_results = {}

    for state in df['State'].unique():
        try:
            result = run_and_save(df, state)
            all_results[state] = result
        except Exception as e:
            print(f"Failed for {state}: {e}")

    print("\nAll states processed.")
    return all_results


if __name__ == "__main__":
    run_all_states("data/sales.xlsx")