
import json
import urllib.request
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "capiz" / "trained"

OUTPUT_DIR = BASE_DIR / "models" / "capiz" / "forecast"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "open_meteo_forecast.csv"

LATITUDE = 11.5853
LONGITUDE = 122.7511

FORECAST_DAYS = 7

FEATURES = [
    "ALLSKY_SFC_SW_DWN",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "WS10M",
    "PRECTOTCORR",
]

MODEL_FILES = {
    "MLP": "mlp.joblib",
    "XGBoost": "xgboost.joblib",
    "Random Forest": "random_forest.joblib",
}


# --------------------------------------------------
# FETCH OPEN-METEO DAILY WEATHER FORECAST
# --------------------------------------------------

def fetch_weather_forecast():

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={LATITUDE}"
        f"&longitude={LONGITUDE}"
        "&daily=temperature_2m_mean"
        ",temperature_2m_max"
        ",temperature_2m_min"
        ",relative_humidity_2m_mean"
        ",wind_speed_10m_mean"
        ",precipitation_sum"
        ",shortwave_radiation_sum"
        "&timezone=Asia%2FManila"
        f"&forecast_days={FORECAST_DAYS}"
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CapizSolarForecast/1.0"}
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)

    daily = data["daily"]

    weather = pd.DataFrame({
        "date": daily["time"],

        "ALLSKY_SFC_SW_DWN": [
            value / 3.6
            for value in daily["shortwave_radiation_sum"]
        ],

        "T2M": daily["temperature_2m_mean"],
        "T2M_MAX": daily["temperature_2m_max"],
        "T2M_MIN": daily["temperature_2m_min"],

        "RH2M": daily["relative_humidity_2m_mean"],

        "WS10M": [
            value / 3.6
            for value in daily["wind_speed_10m_mean"]
        ],

        "PRECTOTCORR": daily["precipitation_sum"],
    })

    weather["date"] = pd.to_datetime(weather["date"])

    return weather


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

def load_models():

    loaded_models = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_name} model not found: {model_path}"
            )

        print(f"Loading {model_name} model...")

        loaded_models[model_name] = joblib.load(model_path)

    print("All three models loaded successfully.")

    return loaded_models


# --------------------------------------------------
# GENERATE PV GENERATION PREDICTIONS
# --------------------------------------------------

def main():

    print("=" * 65)
    print("CAPIZ SOLAR PV GENERATION FORECAST")
    print("MLP | XGBoost | Random Forest")
    print("=" * 65)

    models = load_models()

    print("\nFetching Open-Meteo weather forecast...")

    weather = fetch_weather_forecast()

    # Exclude today to avoid incomplete daily weather.
    today = pd.Timestamp.now(tz="Asia/Manila").normalize().tz_localize(None)

    weather = weather[weather["date"] > today].copy()

    # Keep exactly five succeeding days.
    weather = weather.head(5).copy()

    if len(weather) != 5:
        raise ValueError(
            f"Expected 5 future forecast days, "
            f"but received {len(weather)}."
        )

    if weather[FEATURES].isnull().any().any():
        raise ValueError(
            "Weather forecast contains missing values."
        )

    print(f"Future weather records retrieved: {len(weather)}")

    # Use identical weather inputs for all three models.
    X = weather[FEATURES].copy()

    print("\nGenerating predictions...")

    for model_name, model in models.items():

        predictions = model.predict(X)

        # Preserve raw predictions and clip negative
        # generation values to zero for reported output.
        column_name = (
            f"{model_name.replace(' ', '_')}_prediction_kWh"
        )

        weather[f"{column_name}_raw"] = predictions

        weather[column_name] = [
            max(0, float(value))
            for value in predictions
        ]

    weather["weather_source"] = "Open-Meteo"

    # Save forecast results.
    weather.to_csv(OUTPUT_PATH, index=False)

    # --------------------------------------------------
    # DISPLAY FORECAST RESULTS
    # --------------------------------------------------

    print("\nFIVE-DAY PV GENERATION PREDICTIONS")
    print("-" * 65)

    display_columns = [
        "date",
        "MLP_prediction_kWh",
        "XGBoost_prediction_kWh",
        "Random_Forest_prediction_kWh",
    ]

    results = weather[display_columns].copy()
    results["date"] = results["date"].dt.strftime("%Y-%m-%d")

    print(results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\nFIVE-DAY TOTAL PREDICTED GENERATION")
    print("-" * 65)

    for model_name in MODEL_FILES:

        column_name = (
            f"{model_name.replace(' ', '_')}_prediction_kWh"
        )

        total = weather[column_name].sum()

        print(f"{model_name}: {total:.2f} kWh")

    print("-" * 65)

    print(f"\nForecast saved to:\n{OUTPUT_PATH}")

    print("\nForecast completed successfully.")


if __name__ == "__main__":
    main()
