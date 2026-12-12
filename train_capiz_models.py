
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "capiz_daily_model_dataset.csv"

OUTPUT_DIR = BASE_DIR / "models" / "capiz"
MODEL_DIR = OUTPUT_DIR / "trained"
RESULT_DIR = OUTPUT_DIR / "results"
PLOT_DIR = OUTPUT_DIR / "plots"

for folder in [MODEL_DIR, RESULT_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "daily_pv_generation_kWh"

FEATURES = [
    "ALLSKY_SFC_SW_DWN",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "WS10M",
    "PRECTOTCORR",
]

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ==========================================
# 2. LOAD AND VALIDATE DATASET
# ==========================================

print("\n==========================================")
print("CAPIZ SOLAR PV GENERATION MODEL TRAINING")
print("==========================================")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

required_columns = ["date", TARGET] + FEATURES

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected in required columns.")

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if not np.isfinite(df[FEATURES + [TARGET]].to_numpy()).all():
    raise ValueError("Infinite or invalid numeric values detected.")

print("\nDATASET INFORMATION")
print("------------------------------------------")
print("Total records:", len(df))
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
print("Target:", TARGET)
print("Number of weather predictors:", len(FEATURES))


# ==========================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split_index = int(len(df) * (1 - TEST_SIZE))

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df[TARGET]
y_test = test_df[TARGET]

print("\nCHRONOLOGICAL DATA SPLIT")
print("------------------------------------------")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print(
    "Training period:",
    train_df["date"].min().date(),
    "to",
    train_df["date"].max().date(),
)
print(
    "Testing period:",
    test_df["date"].min().date(),
    "to",
    test_df["date"].max().date(),
)


# ==========================================
# 4. DEFINE MACHINE LEARNING MODELS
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
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
predictions = pd.DataFrame({
    "date": test_df["date"].values,
    "actual_generation_kWh": y_test.values,
})

print("\nMODEL TRAINING")
print("==========================================")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE_kWh": mae,
        "RMSE_kWh": rmse,
        "R2": r2,
    })

    predictions[f"{name}_prediction_kWh"] = y_pred

    model_path = MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_path)

    print("MAE:", round(mae, 4), "kWh")
    print("RMSE:", round(rmse, 4), "kWh")
    print("R2:", round(r2, 4))
    print("Saved model:", model_path)


# ==========================================
# 6. SAVE EVALUATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE_kWh",
    ascending=True
).reset_index(drop=True)

results_path = RESULT_DIR / "model_comparison.csv"
predictions_path = RESULT_DIR / "test_predictions.csv"

results_df.to_csv(results_path, index=False)
predictions.to_csv(predictions_path, index=False)

print("\n==========================================")
print("MODEL PERFORMANCE COMPARISON")
print("==========================================")
print(results_df.round(4).to_string(index=False))


# ==========================================
# 7. CREATE MODEL COMPARISON CHART
# ==========================================

metrics = ["MAE_kWh", "RMSE_kWh", "R2"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric in zip(axes, metrics):

    ax.bar(results_df["Model"], results_df[metric])
    ax.set_title(metric)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle("Capiz Solar PV Generation Model Comparison")
fig.tight_layout()

chart_path = PLOT_DIR / "model_comparison.png"
fig.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close(fig)


# ==========================================
# 8. SAVE EXPERIMENT INFORMATION
# ==========================================

experiment = {
    "location": "Roxas City, Capiz, Philippines",
    "dataset": str(DATA_PATH.relative_to(BASE_DIR)),
    "total_records": len(df),
    "training_records": len(train_df),
    "testing_records": len(test_df),
    "training_start": str(train_df["date"].min().date()),
    "training_end": str(train_df["date"].max().date()),
    "testing_start": str(test_df["date"].min().date()),
    "testing_end": str(test_df["date"].max().date()),
    "target": TARGET,
    "features": FEATURES,
    "split_method": "Chronological 80:20",
    "random_state": RANDOM_STATE,
    "metrics": ["MAE", "RMSE", "R2"],
}

experiment_path = RESULT_DIR / "experiment_info.json"

with open(experiment_path, "w", encoding="utf-8") as file:
    json.dump(experiment, file, indent=4)


# ==========================================
# 9. TRAINING SUMMARY
# ==========================================

print("\n==========================================")
print("TRAINING COMPLETED")
print("==========================================")

print("\nOUTPUT LOCATIONS")
print("Trained models:", MODEL_DIR)
print("Evaluation results:", results_path)
print("Test predictions:", predictions_path)
print("Comparison chart:", chart_path)
print("Experiment information:", experiment_path)

print("\nBest model by MAE:", results_df.iloc[0]["Model"])
print("\n==========================================")
