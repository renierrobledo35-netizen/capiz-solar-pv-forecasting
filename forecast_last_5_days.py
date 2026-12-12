
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "capiz_daily_model_dataset.csv"

OUTPUT_DIR = BASE_DIR / "models" / "capiz" / "five_day_experiment"
MODEL_DIR = OUTPUT_DIR / "trained"
RESULT_DIR = OUTPUT_DIR / "results"

for folder in [MODEL_DIR, RESULT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "daily_pv_generation_kWh"
FORECAST_DAYS = 5
RANDOM_STATE = 42

FEATURES = [
    "ALLSKY_SFC_SW_DWN",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "WS10M",
    "PRECTOTCORR",
]

# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

required = ["date", TARGET] + FEATURES

if df[required].isnull().any().any():
    raise ValueError("Missing values detected.")

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if len(df) <= FORECAST_DAYS:
    raise ValueError("Not enough records.")

# Reserve the final five records.
train_df = df.iloc[:-FORECAST_DAYS].copy()
forecast_df = df.iloc[-FORECAST_DAYS:].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_forecast = forecast_df[FEATURES]
y_actual = forecast_df[TARGET]

print("\nFIVE-DAY FORECAST EXPERIMENT")
print("==========================================")
print("Total usable records:", len(df))
print("Training records:", len(train_df))
print("Forecast records:", len(forecast_df))
print("Training period:", train_df.date.min().date(),
      "to", train_df.date.max().date())
print("Forecast period:", forecast_df.date.min().date(),
      "to", forecast_df.date.max().date())

# ==========================================
# 3. DEFINE MODELS
# ==========================================

models = {
    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=2000,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )),
    ]),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

# ==========================================
# 4. TRAIN AND PREDICT
# ==========================================

predictions = pd.DataFrame({
    "date": forecast_df["date"].values,
    "actual_generation_kWh": y_actual.values,
})

metrics = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_forecast)

    predictions[f"{name}_prediction_kWh"] = y_pred

    mae = mean_absolute_error(y_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))

    metrics.append({
        "Model": name,
        "MAE_kWh": mae,
        "RMSE_kWh": rmse,
    })

    model_path = MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_path)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

# ==========================================
# 5. SAVE RESULTS
# ==========================================

predictions_path = RESULT_DIR / "five_day_predictions.csv"
metrics_path = RESULT_DIR / "five_day_metrics.csv"
info_path = RESULT_DIR / "experiment_info.json"

predictions.to_csv(predictions_path, index=False)

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(metrics_path, index=False)

experiment = {
    "experiment": "Five-day historical holdout",
    "training_start": str(train_df.date.min().date()),
    "training_end": str(train_df.date.max().date()),
    "forecast_start": str(forecast_df.date.min().date()),
    "forecast_end": str(forecast_df.date.max().date()),
    "training_records": len(train_df),
    "forecast_records": len(forecast_df),
    "target": TARGET,
    "features": FEATURES,
    "weather_input_type": "Historical observed weather",
    "models": list(models.keys()),
    "metrics": ["MAE", "RMSE"],
}

with open(info_path, "w", encoding="utf-8") as file:
    json.dump(experiment, file, indent=4)

print("\n==========================================")
print("FIVE-DAY PREDICTION COMPARISON")
print("==========================================")
print(predictions.round(3).to_string(index=False))

print("\nMODEL METRICS")
print(metrics_df.round(4).to_string(index=False))

print("\nSaved results to:", RESULT_DIR)
