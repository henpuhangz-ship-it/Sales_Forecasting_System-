## Setup

**1. Create virtual environment**

py -3.11 -m venv venv
```

**2. Activate virtual environment**
```bash
# Windows
.\venv\Scripts\activate

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

**Step 1 — Train all models**
```bash
python src/predict.py
```
This will:
- Load and clean the dataset
- Engineer features
- Train ARIMA, Prophet, XGBoost, LSTM for each state
- Compare models using RMSE
- Save the best model's forecast per state

**Step 2 — Start the API**
```bash
uvicorn api.app:app --reload
```

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Check API is running |
| `GET /states` | List all available states |
| `GET /forecast?state=Alabama` | Get 8 week forecast for a state |
| `GET /forecast/all` | Get forecasts for all trained states |
| `GET /docs` | Interactive API documentation |

## Example Response
```json
{
  "state": "Alabama",
  "best_model": "XGBoost",
  "rmse_scores": {
    "ARIMA": 142876862.82,
    "Prophet": 142199469.35,
    "XGBoost": 132339555.87,
    "LSTM": 138723217.28
  },
  "forecast": [
    {"week": "2023-12-10", "predicted_sales": 16976190.0},
    {"week": "2023-12-17", "predicted_sales": 27034034.0},
    {"week": "2023-12-24", "predicted_sales": 59373860.0},
    {"week": "2023-12-31", "predicted_sales": 135078000.0},
    {"week": "2024-01-07", "predicted_sales": 95113568.0},
    {"week": "2024-01-14", "predicted_sales": 94002688.0},
    {"week": "2024-01-21", "predicted_sales": 92603696.0},
    {"week": "2024-01-28", "predicted_sales": 116245024.0}
  ]
}
```

## Models Used
- **ARIMA** 
- **Prophet**
- **XGBoost**
- **LSTM** 

