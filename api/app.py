import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.preprocessing import load_data, preprocess_data
from src.predict import run_and_save, load_forecast

FILE_PATH = "data/sales.xlsx"

app = FastAPI(
    title="Sales Forecasting API",
    description="Forecasts next 8 weeks of sales per state using best ML model",
    version="1.0.0"
)

# Load and preprocess data once at startup
print("Loading data...")
df = load_data(FILE_PATH)
df = preprocess_data(df)
AVAILABLE_STATES = sorted(df['State'].unique().tolist())
print(f"Data loaded. {len(AVAILABLE_STATES)} states available.")


@app.get("/")
def root():
    return {
        "message": "Sales Forecasting API is running",
        "usage": "GET /forecast?state=California",
        "all_states": "GET /states"
    }


@app.get("/states")
def get_states():
    """
    List all available states
    """
    return {
        "states": AVAILABLE_STATES,
        "total": len(AVAILABLE_STATES)
    }


@app.get("/forecast")
def get_forecast(state: str):
    # Validate state
    if state not in AVAILABLE_STATES:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Use /states to see available states."
        )

    # Try loading saved forecast first
    saved = load_forecast(state)

    if saved:
        forecast_df = saved['forecast']
        return JSONResponse({
            "state": state,
            "best_model": saved['model_name'],
            "rmse_scores": saved['rmse_scores'],
            "forecast": [
                {
                    "week": str(row['Date'])[:10],
                    "predicted_sales": round(float(row['Predicted_Sales']), 2)
                }
                for _, row in forecast_df.iterrows()
            ]
        })

    # If not saved yet, train now
    print(f"No saved model for {state}, training now...")
    try:
        result = run_and_save(df, state)
        forecast_df = result['forecast']

        return JSONResponse({
            "state": state,
            "best_model": result['best_model'],
            "rmse_scores": result['rmse_scores'],
            "forecast": [
                {
                    "week": str(row['Date'])[:10],
                    "predicted_sales": round(float(row['Predicted_Sales']), 2)
                }
                for _, row in forecast_df.iterrows()
            ]
        })

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Forecasting failed for {state}: {str(e)}"
        )


@app.get("/forecast/all")
def get_all_forecasts():
    """
    Get forecasts for all states (uses saved models only)
    """
    all_forecasts = {}

    for state in AVAILABLE_STATES:
        saved = load_forecast(state)
        if saved:
            forecast_df = saved['forecast']
            all_forecasts[state] = {
                "best_model": saved['model_name'],
                "rmse_scores": saved['rmse_scores'],
                "forecast": [
                    {
                        "week": str(row['Date'])[:10],
                        "predicted_sales": round(float(row['Predicted_Sales']), 2)
                    }
                    for _, row in forecast_df.iterrows()
                ]
            }

    return JSONResponse({
        "total_states": len(all_forecasts),
        "results": all_forecasts
    })