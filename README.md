# Machine Learning-Based Solar Power Generation Forecasting Using Historical Weather Parameters

## Project Overview

This project develops a machine learning-based system for forecasting daily solar photovoltaic (PV) energy generation using historical weather parameters.

The system focuses on a residential rooftop PV installation in Roxas City, Capiz, Philippines. It uses historical PV generation records and meteorological data to train and evaluate three regression models: Multi-Layer Perceptron (MLP), XGBoost, and Random Forest.

A Streamlit dashboard presents historical PV generation, model performance, actual versus predicted results, and five-day future PV generation forecasts.

## Reference PV System

The project uses the following reference residential PV system specifications:

- **Location:** Roxas City, Capiz, Philippines
- **PV Array Capacity:** 5.4 kWp
- **Solar Modules:** 12 × 450 W
- **Hybrid Inverter:** 5 kW
- **Battery:** 15.36 kWh LiFePO4
- **Battery Voltage:** 51.2 V
- **Battery Capacity:** 300 Ah

## Datasets

### 1. Actual PV Generation Dataset

- Five-minute residential rooftop PV monitoring records.
- Coverage: October 26, 2024 to October 25, 2025.
- Used to calculate daily PV energy generation in kWh.

### 2. NASA POWER Weather Dataset

Historical daily weather data for Roxas City, Capiz, covering 2016–2025.

The following weather parameters are used:

| Parameter | Description |
|---|---|
| `ALLSKY_SFC_SW_DWN` | All-sky surface shortwave downward irradiance |
| `T2M` | Temperature at 2 meters |
| `T2M_MAX` | Maximum temperature |
| `T2M_MIN` | Minimum temperature |
| `RH2M` | Relative humidity at 2 meters |
| `WS10M` | Wind speed at 10 meters |
| `PRECTOTCORR` | Corrected precipitation |

### 3. Processed Dataset

The actual PV generation and historical weather datasets are combined using their overlapping dates.

The resulting dataset contains 353 usable daily records from November 1, 2024 to October 25, 2025, with seven weather input features and daily PV generation as the prediction target.

## Machine Learning Models

Three regression algorithms are trained and evaluated:

- Multi-Layer Perceptron (MLP) Regressor
- XGBoost Regressor
- Random Forest Regressor

The dataset is divided chronologically using an 80:20 training and testing split to preserve the temporal order of observations.

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

Based on the main testing results, XGBoost obtained the best overall performance among the three models. However, the models demonstrated modest predictive performance, which should be considered when interpreting their forecasts.

## Operational PV Forecasting

The project includes an operational forecasting script that:

1. Retrieves weather forecast data from the Open-Meteo API.
2. Processes the weather variables to match the model input features and expected units.
3. Loads the trained MLP, XGBoost, and Random Forest models.
4. Generates daily PV generation predictions for the succeeding five days.
5. Saves the forecast results as a CSV file.

The operational forecast excludes the current day and uses forecasted weather parameters for the succeeding five days.

The output includes separate daily predictions from all three models.

**Important:** The models were trained using historical NASA POWER weather data, while operational forecasts use Open-Meteo weather forecasts. Differences between weather sources and the models' evaluation performance should be considered. Forecasts are experimental estimates and are not guaranteed actual PV generation.

## Streamlit Dashboard

The project includes a Streamlit-based web dashboard with five main sections:

1. **Dashboard Overview** – Summary of the project and latest forecast.
2. **Historical PV Generation** – Visualization of historical daily PV energy generation.
3. **Model Performance** – Comparison of the three trained regression models.
4. **Actual vs. Predicted** – Comparison of actual PV generation and model predictions.
5. **PV Generation Forecast** – Visualization and comparison of the five-day predictions from MLP, XGBoost, and Random Forest, including forecasted weather conditions.

## Project Structure

```text
Solar-Energy/
├── data/
│   └── processed/
│       ├── capiz_daily_model_dataset.csv
│       └── capiz_daily_pv_generation.csv
├── models/
│   └── capiz/
│       ├── forecast/
│       │   └── open_meteo_forecast.csv
│       ├── plots/
│       │   └── model_comparison.png
│       ├── results/
│       │   ├── experiment_info.json
│       │   ├── model_comparison.csv
│       │   └── test_predictions.csv
│       └── trained/
│           ├── mlp.joblib
│           ├── random_forest.joblib
│           └── xgboost.joblib
├── app.py
├── forecast_capiz.py
├── forecast_last_5_days.py
├── train_capiz_models.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

Python 3.10 or a compatible Python environment is recommended.

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Solar-Energy
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### 1. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

### 2. Generate an Updated PV Forecast

```bash
python forecast_capiz.py
```

The generated forecast will be saved to:

```text
models/capiz/forecast/open_meteo_forecast.csv
```

### 3. Train the Machine Learning Models

```bash
python train_capiz_models.py
```

This script trains and evaluates the MLP, XGBoost, and Random Forest models.

### 4. Evaluate the Historical Five-Day Period

```bash
python forecast_last_5_days.py
```

This script evaluates the models using observed historical weather data for a five-day testing period. It is a historical evaluation and not an operational future forecast.

## Automated Forecast Updates

The project is designed to use GitHub Actions to execute the operational forecasting script automatically every day at 6:00 AM Philippine time.

Once configured, the workflow will:

1. Retrieve updated weather forecast data.
2. Generate five-day PV generation predictions using all three trained models.
3. Update the forecast CSV file.
4. Commit the updated forecast file to the GitHub repository.

This allows the deployed Streamlit dashboard to display updated forecast results without requiring the user's personal computer to remain powered on.

**Note:** Automated forecast updates require a configured and enabled GitHub Actions workflow.

## Deployment

The Streamlit dashboard is intended for deployment through Streamlit Community Cloud using the GitHub repository.

Once deployed, the dashboard will be accessible through its public web application URL.

## Data Sources

- **NASA POWER:** https://power.larc.nasa.gov/
- **Open-Meteo:** https://open-meteo.com/
- **Residential Rooftop PV Dataset:** https://doi.org/10.17632/6dpcc6c8cw.1

The actual PV generation data were obtained from the publicly available dataset titled *Five-minute household rooftop-PV monitoring and calibration data, Roxas City, Capiz, Philippines (October 2024–October 2025)*, published by Jeng Batacandolo through Mendeley Data.

Dataset DOI: https://doi.org/10.17632/6dpcc6c8cw.1

The dataset is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. Please retain the original dataset attribution when redistributing derived data.

## Code Attribution

This project is based on and extends the original Solar-Energy
repository developed by Alex Malainic.

**Original Repository:**  
https://github.com/Alex-Malainic/Solar-Energy

Portions of the original project's code were adapted for this
Capiz-specific solar PV forecasting application.

The original MIT License, including its copyright and permission
notice, is retained in the LICENSE file.

The additional work in this project includes:

- Integration of historical PV generation and NASA POWER weather data.
- Data preprocessing and feature engineering.
- Training and evaluation of MLP, XGBoost, and Random Forest models.
- Five-day operational forecasting using Open-Meteo.
- Development of the Streamlit forecasting dashboard.
- GitHub Actions workflow for automated forecast updates.
