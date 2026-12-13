
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Capiz Solar Energy Forecasting",
    page_icon="☀️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "models" / "capiz" / "results"
FORECAST_PATH = (
    BASE_DIR / "models" / "capiz" / "forecast"
    / "open_meteo_forecast.csv"
)

# GitHub repository forecast CSV
GITHUB_FORECAST_URL = (
    "https://raw.githubusercontent.com/"
    "renierrobledo35-netizen/"
    "capiz-solar-pv-forecasting/"
    "main/models/capiz/forecast/open_meteo_forecast.csv"
)

# Automatically rerun dashboard every 5 minutes
st_autorefresh(
    interval=5 * 60 * 1000,
    key="forecast_auto_refresh"
)


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    generation = pd.read_csv(
        DATA_DIR / "capiz_daily_pv_generation.csv",
        parse_dates=["date"]
    )

    model_data = pd.read_csv(
        DATA_DIR / "capiz_daily_model_dataset.csv",
        parse_dates=["date"]
    )

    predictions = pd.read_csv(
        RESULTS_DIR / "test_predictions.csv",
        parse_dates=["date"]
    )

    metrics = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    return generation, model_data, predictions, metrics


@st.cache_data(ttl=300)
def load_forecast():
    try:
        forecast = pd.read_csv(
            GITHUB_FORECAST_URL,
            parse_dates=["date"]
        )
        return forecast.sort_values("date")
    except Exception as error:
        st.warning(
            f"Unable to retrieve the latest GitHub forecast: {error}"
        )
        if FORECAST_PATH.exists():
            forecast = pd.read_csv(
                FORECAST_PATH,
                parse_dates=["date"]
            )
            return forecast.sort_values("date")
        return None


try:
    generation, model_data, predictions, metrics = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("☀️ Capiz Solar Forecasting")
st.sidebar.caption("Roxas City, Capiz, Philippines")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Historical PV Generation",
        "Model Performance",
        "Actual vs. Predicted",
        "PV Generation Forecast"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Reference PV System")
st.sidebar.write("PV Capacity: 5.4 kWp")
st.sidebar.write("Inverter: 5 kW")
st.sidebar.write("Battery: 15.36 kWh")


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.title("Solar Energy Forecasting Dashboard")

    st.write(
        "Machine learning-based daily photovoltaic "
        "generation forecasting for Roxas City, Capiz."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("PV Capacity", "5.4 kWp")
    col2.metric("Dataset Records", len(model_data))
    col3.metric("Best Model", "XGBoost")
    col4.metric(
        "Best Model MAE",
        f"{metrics.iloc[0]['MAE_kWh']:.2f} kWh"
    )

    st.subheader("Historical Daily PV Generation")

    fig = px.area(
        generation,
        x="date",
        y="daily_pv_generation_kWh",
        labels={
            "date": "Date",
            "daily_pv_generation_kWh": "Generation (kWh)"
        }
    )

    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Latest Forecast")

    forecast = load_forecast()


    if forecast is not None and not forecast.empty:

        model_columns = {
            "MLP": "MLP_prediction_kWh",
            "XGBoost": "XGBoost_prediction_kWh",
            "Random Forest": "Random_Forest_prediction_kWh",
        }

        col1, col2, col3 = st.columns(3)

        for column, (model_name, prediction_column) in zip(
            [col1, col2, col3],
            model_columns.items()
        ):
            total = forecast[prediction_column].sum()
            column.metric(
                f"{model_name} 5-Day Total",
                f"{total:.2f} kWh"
            )

        st.caption(
            f"Forecast period: "
            f"{forecast['date'].min():%b %d} to "
            f"{forecast['date'].max():%b %d, %Y}"
        )

    else:
        st.info("No forecast available. Generate a forecast first.")



# --------------------------------------------------
# HISTORICAL PV GENERATION
# --------------------------------------------------

elif page == "Historical PV Generation":

    st.title("Historical PV Generation")

    st.write(
        "Explore the daily energy generation records "
        "of the residential PV system."
    )

    min_date = generation["date"].min().date()
    max_date = generation["date"].max().date()

    date_range = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(date_range) == 2:

        start_date, end_date = date_range

        filtered = generation[
            generation["date"].between(
                pd.Timestamp(start_date),
                pd.Timestamp(end_date)
            )
        ]

        fig = px.line(
            filtered,
            x="date",
            y="daily_pv_generation_kWh",
            markers=True,
            labels={
                "date": "Date",
                "daily_pv_generation_kWh": "Generation (kWh)"
            }
        )

        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Generation",
            f"{filtered['daily_pv_generation_kWh'].sum():,.2f} kWh"
        )

        col2.metric(
            "Average Daily Generation",
            f"{filtered['daily_pv_generation_kWh'].mean():,.2f} kWh"
        )

        col3.metric("Days Recorded", len(filtered))

        st.subheader("Generation Records")

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True
        )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.write(
        "Comparison of the three machine learning models "
        "using the chronological testing dataset."
    )

    st.caption(
        f"Evaluation uses an 80:20 chronological train-test split. "
        f"The models were trained using 80% of the dataset "
        f"(282 records) and evaluated using the remaining 20% "
        f"({len(predictions)} testing records)."
    )

    # Traditional Regression Metrics
    st.subheader("Traditional Regression Metrics")

    st.dataframe(
        metrics.round(4),
        use_container_width=True,
        hide_index=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("MAE")
        st.bar_chart(
            metrics.set_index("Model")["MAE_kWh"]
        )

    with col2:
        st.subheader("RMSE")
        st.bar_chart(
            metrics.set_index("Model")["RMSE_kWh"]
        )

    with col3:
        st.subheader("R² Score")
        st.bar_chart(
            metrics.set_index("Model")["R2"]
        )

    # Prediction Error Threshold Evaluation
    st.divider()

    st.subheader("Prediction Error Threshold Evaluation")

    st.write(
        "This evaluation measures how many testing dates had "
        "an absolute prediction error below each selected threshold."
    )

    model_columns = {
        "MLP": "MLP_prediction_kWh",
        "XGBoost": "XGBoost_prediction_kWh",
        "Random Forest": "Random Forest_prediction_kWh"
    }

    thresholds = [0.5, 1.0, 2.0, 3.0]

    required_columns = [
        "actual_generation_kWh",
        *model_columns.values()
    ]

    missing_columns = [
        column for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        st.error(
            "Missing prediction columns: "
            + ", ".join(missing_columns)
        )

    elif len(predictions) == 0:
        st.warning("No testing predictions available.")

    else:
        total_dates = len(predictions)

        threshold_rows = []
        chart_rows = []

        for threshold in thresholds:

            row = {
                "Error Threshold": f"< {threshold:g} kWh"
            }

            for model_name, column in model_columns.items():

                errors = (
                    predictions["actual_generation_kWh"]
                    - predictions[column]
                ).abs()

                count = int((errors < threshold).sum())

                percentage = count / total_dates * 100

                row[model_name] = (
                    f"{count}/{total_dates} "
                    f"({percentage:.2f}%)"
                )

                chart_rows.append({
                    "Model": model_name,
                    "Error Threshold": f"< {threshold:g} kWh",
                    "Percentage": percentage
                })

            threshold_rows.append(row)

        threshold_table = pd.DataFrame(threshold_rows)

        st.dataframe(
            threshold_table,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Comparison Across Error Thresholds")

        threshold_chart = pd.DataFrame(chart_rows)

        fig = px.bar(
            threshold_chart,
            x="Error Threshold",
            y="Percentage",
            color="Model",
            barmode="group",
            text_auto=".2f",
            title="Percentage of Testing Dates Within Each Error Threshold",
            labels={
                "Percentage": "Testing Dates Within Threshold (%)",
                "Error Threshold": "Absolute Prediction Error"
            }
        )

        fig.update_layout(
            yaxis_range=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "A testing date is counted only when its absolute "
            "prediction error is strictly below the specified threshold. "
            "These are historical testing results, not future forecast accuracy."
        )


# --------------------------------------------------
# ACTUAL VS. PREDICTED
# --------------------------------------------------

elif page == "Actual vs. Predicted":

    st.title("Actual vs. Predicted PV Generation")

    st.write(
        "Comparison of actual PV generation and "
        "machine learning model predictions."
    )

    selected_model = st.selectbox(
        "Select model",
        ["XGBoost", "Random Forest", "MLP"]
    )

    prediction_column = f"{selected_model}_prediction_kWh"

    if prediction_column not in predictions.columns:

        st.error(
            f"Prediction column not found: {prediction_column}"
        )

    else:

        fig = px.line(
            predictions,
            x="date",
            y=["actual_generation_kWh", prediction_column],
            markers=True,
            labels={
                "date": "Date",
                "value": "Generation (kWh)",
                "variable": "Series"
            }
        )

        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

        comparison = predictions[
            ["date", "actual_generation_kWh", prediction_column]
        ].copy()

        comparison = comparison.rename(
            columns={
                prediction_column: "predicted_generation_kWh"
            }
        )

        st.subheader("Prediction Records")

        st.dataframe(
            comparison.round(3),
            width="stretch",
            hide_index=True
        )



# --------------------------------------------------
# PV GENERATION FORECAST
# --------------------------------------------------

elif page == "PV Generation Forecast":

    st.title("PV Generation Forecast")

    st.write(
        "Five-day daily PV generation predictions using "
        "MLP, XGBoost, and Random Forest models with "
        "Open-Meteo forecasted weather parameters."
    )

    st.caption(
        "Forecast data is automatically updated daily "
        "by GitHub Actions at 6:00 AM Philippine time. "
        "The dashboard refreshes every 5 minutes."
    )

    forecast = load_forecast()
    prediction_columns = {
        "MLP": "MLP_prediction_kWh",
        "XGBoost": "XGBoost_prediction_kWh",
        "Random Forest": "Random_Forest_prediction_kWh",
    }

    if forecast is None or forecast.empty:

        st.warning(
            "No forecast file found. Run forecast_capiz.py "
            "to generate the five-day forecast."
        )

    elif not all(
        column in forecast.columns
        for column in prediction_columns.values()
    ):

        st.error(
            "The forecast CSV does not contain all three "
            "model prediction columns. Run forecast_capiz.py again."
        )

    else:

        st.caption(
            f"Forecast period: "
            f"{forecast['date'].min():%B %d, %Y} to "
            f"{forecast['date'].max():%B %d, %Y}"
        )

        # ------------------------------------------
        # FIVE-DAY TOTALS
        # ------------------------------------------

        st.subheader("Five-Day Predicted Generation")

        columns = st.columns(3)

        for column, (model_name, prediction_column) in zip(
            columns,
            prediction_columns.items()
        ):

            total = forecast[prediction_column].sum()

            column.metric(
                f"{model_name} Total",
                f"{total:.2f} kWh"
            )

        st.divider()

        # ------------------------------------------
        # DAILY PREDICTION COMPARISON
        # ------------------------------------------

        st.subheader("Daily PV Generation Prediction Comparison")

        chart_data = forecast[
            ["date"] + list(prediction_columns.values())
        ].melt(
            id_vars="date",
            var_name="Model",
            value_name="Predicted Generation (kWh)"
        )

        chart_data["Model"] = chart_data["Model"].replace({
            "MLP_prediction_kWh": "MLP",
            "XGBoost_prediction_kWh": "XGBoost",
            "Random_Forest_prediction_kWh": "Random Forest",
        })

        fig = px.bar(
            chart_data,
            x="date",
            y="Predicted Generation (kWh)",
            color="Model",
            barmode="group",
            text_auto=".2f",
            labels={
                "date": "Forecast Date"
            }
        )

        fig.update_layout(
            hovermode="x unified",
            xaxis_title="Forecast Date",
            yaxis_title="Predicted PV Generation (kWh)"
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        # ------------------------------------------
        # DAILY PREDICTION TABLE
        # ------------------------------------------

        st.subheader("Five-Day Prediction Results")

        prediction_table = forecast[
            ["date"] + list(prediction_columns.values())
        ].rename(
            columns={
                "date": "Forecast Date",
                "MLP_prediction_kWh": "MLP (kWh)",
                "XGBoost_prediction_kWh": "XGBoost (kWh)",
                "Random_Forest_prediction_kWh": "Random Forest (kWh)",
            }
        )

        total_row = {
            "Forecast Date": "Five-Day Total",
            "MLP (kWh)": forecast["MLP_prediction_kWh"].sum(),
            "XGBoost (kWh)": forecast["XGBoost_prediction_kWh"].sum(),
            "Random Forest (kWh)": forecast["Random_Forest_prediction_kWh"].sum(),
        }

        prediction_table = pd.concat(
            [
                prediction_table,
                pd.DataFrame([total_row])
            ],
            ignore_index=True
        )

        st.dataframe(
            prediction_table.round(2),
            width="stretch",
            hide_index=True
        )

        st.divider()

        # ------------------------------------------
        # FORECAST WEATHER CONDITIONS
        # ------------------------------------------

        st.subheader("Forecast Weather Conditions")

        weather_columns = [
            "date",
            "ALLSKY_SFC_SW_DWN",
            "T2M",
            "T2M_MAX",
            "T2M_MIN",
            "RH2M",
            "WS10M",
            "PRECTOTCORR",
        ]

        weather_table = forecast[weather_columns].rename(
            columns={
                "date": "Date",
                "ALLSKY_SFC_SW_DWN": "Solar Radiation (kWh/m²)",
                "T2M": "Mean Temp (°C)",
                "T2M_MAX": "Max Temp (°C)",
                "T2M_MIN": "Min Temp (°C)",
                "RH2M": "Humidity (%)",
                "WS10M": "Wind Speed (m/s)",
                "PRECTOTCORR": "Precipitation (mm)",
            }
        )

        weather_table["Date"] = pd.to_datetime(
            weather_table["Date"]
        ).dt.strftime("%Y-%m-%d")

        st.dataframe(
            weather_table.round(2),
            width="stretch",
            hide_index=True
        )

        # ------------------------------------------
        # DOWNLOAD FORECAST CSV
        # ------------------------------------------

        csv_data = forecast.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Five-Day Forecast CSV",
            data=csv_data,
            file_name="capiz_five_day_pv_forecast.csv",
            mime="text/csv"
        )

        st.divider()

        # ------------------------------------------
        # FORECAST INFORMATION
        # ------------------------------------------

        st.subheader("Forecast Information")

        st.write("**Forecast source:** Open-Meteo")
        st.write("**Prediction models:** MLP, XGBoost, Random Forest")
        st.write("**Location:** Roxas City, Capiz")
        st.write("**PV array capacity:** 5.4 kWp")
        st.write("**Forecast duration:** Five succeeding days")

        st.warning(
            "These values are experimental model predictions, "
            "not measured or guaranteed PV generation. The models "
            "were trained using historical NASA POWER weather data, "
            "while this forecast uses Open-Meteo. Interpret the "
            "predictions cautiously."
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.subheader("Data Sources and Acknowledgment")

st.markdown(
    """
    - **NASA POWER:** Historical weather data.
    - **Open-Meteo:** Weather forecast data.

    **Actual PV Generation Dataset**

    Actual photovoltaic generation data were obtained from
    Jeng Batacandolo's publicly available dataset on Mendeley Data.

    Licensed under Creative Commons Attribution 4.0 International
    (CC BY 4.0).

    [View Original Dataset](https://doi.org/10.17632/6dpcc6c8cw.1)
    """
)

st.caption(
    "Machine Learning-Based Solar Power Generation Forecasting "
    "| Roxas City, Capiz, Philippines"
)