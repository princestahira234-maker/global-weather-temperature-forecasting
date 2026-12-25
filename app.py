import os
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image
from xgboost import XGBRegressor


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="WeatherVision AI™",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. PROFESSIONAL DASHBOARD CSS
# ==================================================
st.markdown("""
<style>
:root {
    --background: #071426;
    --sidebar: #0b1b32;
    --card: #10243d;
    --blue: #168bff;
    --cyan: #29d4e8;
    --white: #f4f8ff;
    --muted: #9aadc4;
    --border: #203b59;
}
.stApp, [data-testid="stAppViewContainer"] {background:#071426;color:#f4f8ff;}
[data-testid="stHeader"] {background:#071426;}
.block-container {max-width:1600px;padding:1.5rem 2rem 3rem;}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0b1b32,#102a48,#09182c);
    border-right:1px solid #203b59;
}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {color:white!important;}
[data-testid="stSidebar"] p {color:#b8cce1!important;}
h1,h2,h3,h4 {color:#f4f8ff!important;}
p,label {color:#c3d1e2;}
[data-testid="stCaptionContainer"] {color:#91a8c1!important;}
[data-testid="stMetric"] {
    background:linear-gradient(145deg,#142d4b,#10213a);
    border:1px solid #294663;border-radius:15px;padding:17px;min-height:112px;
}
[data-testid="stMetricLabel"] {color:#a9c0d9!important;font-weight:700;}
[data-testid="stMetricValue"] {color:#fff!important;font-weight:900;}
[data-testid="stSelectbox"]>div>div,[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background:#10243d;border-color:#294663;color:white;border-radius:10px;
}
[data-testid="stFileUploader"] {
    background:#10243d;border:1px dashed #29baff;border-radius:14px;padding:15px;
}
[data-testid="stPlotlyChart"] {
    background:#10243d;border:1px solid #294663;border-radius:14px;padding:8px;
}
[data-testid="stDataFrame"] {border:1px solid #294663;border-radius:12px;}
.stButton button,.stDownloadButton button {
    background:linear-gradient(100deg,#0878e8,#159fe8);color:white;border:none;
    border-radius:10px;font-weight:750;min-height:42px;
}
.stButton button:hover,.stDownloadButton button:hover {
    background:#0868c8;color:white;border:1px solid #29d4e8;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color:#dcecff!important;padding-top:5px;padding-bottom:5px;
}
hr {border-color:#294663!important;}
@media(max-width:900px) {.block-container{padding:1rem 1rem 2rem;}}
@media(max-width:600px) {.block-container{padding:.8rem .6rem 1.5rem;}}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. SESSION STATE INITIALIZATION
# ==================================================
DEFAULTS = {
    "prediction_df": None,
    "live_weather": None,
    "live_forecast_df": None,
    "live_hourly_df": None,
    "live_city": None,
    "live_country": None,
    "main_navigation": "🏠 Overview",
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 4. NAVIGATION CALLBACKS
# IMPORTANT: callbacks run before widgets are created
# ==================================================
def navigate_to(page_name):
    st.session_state["main_navigation"] = page_name


# ==================================================
# 5. MODEL LOADING
# ==================================================
@st.cache_resource
def load_model():
    model_path = "weather_model.json"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "weather_model.json was not found in the project root."
        )
    model = XGBRegressor()
    model.load_model(model_path)
    return model


# ==================================================
# 6. WEATHER API FUNCTIONS
# ==================================================
@st.cache_data(ttl=900, show_spinner=False)
def get_city_coordinates(city, country):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    response = requests.get(
        url,
        params={
            "name": city,
            "count": 10,
            "language": "en",
            "format": "json"
        },
        timeout=20
    )
    response.raise_for_status()
    results = response.json().get("results", [])

    if not results:
        raise ValueError("City was not found. Please check the spelling.")

    matching = [
        place for place in results
        if place.get("country", "").strip().casefold()
        == country.strip().casefold()
    ]
    if not matching:
        available = ", ".join(
            sorted({p.get("country", "Unknown") for p in results})
        )
        raise ValueError(
            f"City was not found in {country}. "
            f"Countries returned for this city: {available}"
        )

    place = matching[0]
    return (
        place["latitude"],
        place["longitude"],
        place.get("country", country),
        place.get("timezone", "auto")
    )


@st.cache_data(ttl=900, show_spinner=False)
def get_live_weather(latitude, longitude, timezone):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "is_day,precipitation,rain,cloud_cover,pressure_msl,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m,weather_code"
        ),
        "hourly": (
            "temperature_2m,precipitation_probability,"
            "relative_humidity_2m"
        ),
        "daily": (
            "temperature_2m_max,temperature_2m_min,precipitation_sum,"
            "precipitation_probability_max,wind_speed_10m_max,uv_index_max,"
            "sunrise,sunset"
        ),
        "timezone": timezone,
        "forecast_days": 7
    }
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    return response.json()


def weather_description(code):
    descriptions = {
        0: "Clear Sky", 1: "Mainly Clear", 2: "Partly Cloudy",
        3: "Overcast", 45: "Fog", 48: "Depositing Rime Fog",
        51: "Light Drizzle", 53: "Moderate Drizzle", 55: "Dense Drizzle",
        61: "Slight Rain", 63: "Moderate Rain", 65: "Heavy Rain",
        71: "Slight Snow", 73: "Moderate Snow", 75: "Heavy Snow",
        80: "Rain Showers", 81: "Moderate Rain Showers",
        82: "Violent Rain Showers", 95: "Thunderstorm",
        96: "Thunderstorm with Hail", 99: "Heavy Thunderstorm"
    }
    try:
        return descriptions.get(int(code), "Weather conditions unavailable")
    except (TypeError, ValueError):
        return "Weather conditions unavailable"


# ==================================================
# 7. CHART HELPER
# ==================================================
def style_chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#10243d",
        plot_bgcolor="#10243d",
        font=dict(color="#dcecff", family="Arial"),
        height=height,
        margin=dict(l=25, r=25, t=55, b=35),
        hovermode="x unified"
    )
    return fig


def show_image(path, label):
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{label} image not found: {path}")


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================
try:
    if os.path.exists("assets/logo.png"):
        st.sidebar.image("assets/logo.png", width=180)
    else:
        st.sidebar.markdown("# 🌦️")
except Exception:
    st.sidebar.markdown("# 🌦️")

st.sidebar.markdown("## WeatherVision AI™")
st.sidebar.caption("GLOBAL CLIMATE INTELLIGENCE")
st.sidebar.markdown("---")
st.sidebar.markdown("### PLATFORM NAVIGATION")

NAV_OPTIONS = [
    "🏠 Overview",
    "🌤️ Live Weather",
    "🤖 AI Predictions",
    "📊 Analytics",
    "📥 Downloads",
    "🧠 Model Insights"
]

# Defensive recovery if an old/invalid session value exists.
if st.session_state["main_navigation"] not in NAV_OPTIONS:
    st.session_state["main_navigation"] = NAV_OPTIONS[0]

page = st.sidebar.radio(
    "Navigate Dashboard",
    NAV_OPTIONS,
    label_visibility="collapsed",
    key="main_navigation"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("🟢 Dashboard Online")
st.sidebar.info("XGBoost Model: weather_model.json")
st.sidebar.markdown("---")
st.sidebar.markdown("**Predicting Tomorrow.**\n\nProtecting Today. 🌐")
st.sidebar.caption("WeatherVision AI™ | Portfolio Project")


# ==================================================
# 9. DASHBOARD HEADER
# ==================================================
st.title("🌦️ WeatherVision AI™")
st.subheader("Global Climate Intelligence Platform")
st.caption(
    "AI-powered temperature prediction, live weather monitoring "
    "and climate analytics."
)
st.divider()


# ==================================================
# 10. OVERVIEW
# ==================================================
if page == "🏠 Overview":
    st.markdown("## Executive Weather Overview")
    st.write(
        "Explore global weather conditions and machine learning "
        "intelligence from one dashboard."
    )
    st.markdown("### 🌍 Global Weather Intelligence")
    st.info(
        "Monitor atmospheric conditions, explore weather forecasts "
        "and generate AI-powered temperature predictions."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AI Algorithm", "XGBoost")
    col2.metric("Prediction Target", "Temperature")
    col3.metric("Weather Provider", "Open-Meteo")
    col4.metric("Forecast Horizon", "7 Days")

    st.divider()
    st.markdown("### 🚀 Platform Modules")
    module1, module2, module3 = st.columns(3)

    with module1:
        st.markdown("#### 🌤️ Live Weather")
        st.write(
            "Explore current temperature, humidity, wind, rainfall "
            "and weather forecasts."
        )
        st.button(
            "Open Live Weather",
            key="overview_open_live",
            use_container_width=True,
            on_click=navigate_to,
            args=("🌤️ Live Weather",)
        )

    with module2:
        st.markdown("#### 🤖 AI Predictions")
        st.write(
            "Upload your weather dataset and generate temperature "
            "predictions using XGBoost."
        )
        st.button(
            "Open AI Predictions",
            key="overview_open_predictions",
            use_container_width=True,
            on_click=navigate_to,
            args=("🤖 AI Predictions",)
        )

    with module3:
        st.markdown("#### 📊 Analytics")
        st.write(
            "Explore prediction trends, distributions and weather "
            "condition analytics."
        )
        st.button(
            "Open Analytics",
            key="overview_open_analytics",
            use_container_width=True,
            on_click=navigate_to,
            args=("📊 Analytics",)
        )

    st.divider()
    st.markdown("### 📈 Existing Model Performance")
    p1, p2, p3 = st.columns(3)
    p1.metric("MAE", "1.51 °C")
    p2.metric("RMSE", "2.05 °C")
    p3.metric("R² Score", "0.9532")
    st.caption(
        "Model metrics reported in the project's existing documentation."
    )
    st.divider()
    st.markdown("### 📌 Getting Started")
    st.markdown("""
    1. Open **Live Weather** to search for a city and view current weather.
    2. Open **AI Predictions** to upload your weather CSV dataset.
    3. Open **Analytics** to explore generated predictions.
    4. Open **Downloads** to export your results.
    5. Open **Model Insights** to view model development visualizations.
    """)


# ==================================================
# 11. LIVE WEATHER
# ==================================================
elif page == "🌤️ Live Weather":
    st.markdown("## 🌤️ Live Weather Intelligence")
    st.caption(
        "Search for a city anywhere in the world to explore current "
        "weather and a 7-day forecast."
    )

    city_col, country_col = st.columns(2)
    with city_col:
        city_name = st.text_input(
            "Enter City", value="Lahore", placeholder="Example: Lahore",
            key="live_city_input"
        )
    with country_col:
        country_name = st.text_input(
            "Enter Country", value="Pakistan",
            placeholder="Example: Pakistan", key="live_country_input"
        )

    if st.button("🔍 Get Live Weather", key="fetch_live_weather",
                 use_container_width=True):
        if not city_name.strip() or not country_name.strip():
            st.warning("Please enter both city and country.")
        else:
            try:
                with st.spinner("Searching city and fetching weather..."):
                    lat, lon, actual_country, timezone = get_city_coordinates(
                        city_name.strip(), country_name.strip()
                    )
                    data = get_live_weather(lat, lon, timezone)

                if "current" not in data or "daily" not in data:
                    raise ValueError("Weather provider returned incomplete data.")

                st.session_state["live_weather"] = data
                st.session_state["live_city"] = city_name.strip()
                st.session_state["live_country"] = actual_country
                st.success("Live weather successfully loaded!")
            except requests.exceptions.RequestException as error:
                st.error(f"Weather service connection error: {error}")
            except Exception as error:
                st.error(f"Unable to fetch weather: {error}")

    weather_data = st.session_state["live_weather"]

    if weather_data is None:
        st.info("Enter a city and country, then click Get Live Weather.")
    else:
        current = weather_data["current"]
        daily = weather_data["daily"]
        hourly = weather_data.get("hourly", {})
        selected_city = st.session_state["live_city"] or "Selected City"
        selected_country = st.session_state["live_country"] or ""

        st.divider()
        st.markdown(f"### 📍 {selected_city}, {selected_country}")
        st.caption(
            f"Last API update: {current.get('time', 'Unavailable')} | "
            f"Weather condition: "
            f"{weather_description(current.get('weather_code'))}"
        )

        st.markdown("### 🌡️ Current Weather Conditions")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Temperature", f"{current.get('temperature_2m', 'N/A')} °C")
        w2.metric("Feels Like", f"{current.get('apparent_temperature', 'N/A')} °C")
        w3.metric("Humidity", f"{current.get('relative_humidity_2m', 'N/A')}%")
        w4.metric("Wind Speed", f"{current.get('wind_speed_10m', 'N/A')} km/h")

        w5, w6, w7, w8 = st.columns(4)
        w5.metric("Rain", f"{current.get('rain', 'N/A')} mm")
        w6.metric("Precipitation", f"{current.get('precipitation', 'N/A')} mm")
        w7.metric("Cloud Cover", f"{current.get('cloud_cover', 'N/A')}%")
        w8.metric("Pressure", f"{current.get('pressure_msl', 'N/A')} hPa")

        st.divider()
        st.markdown("### 💨 Wind & Atmospheric Information")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Wind Direction", f"{current.get('wind_direction_10m', 'N/A')}°")
        a2.metric("Wind Gusts", f"{current.get('wind_gusts_10m', 'N/A')} km/h")
        a3.metric("Day / Night", "Day" if current.get("is_day") == 1 else "Night")
        a4.metric("Weather", weather_description(current.get("weather_code")))

        st.divider()
        st.markdown("### 📊 Atmospheric Gauges")
        gauge_columns = st.columns(3)
        gauge_items = [
            ("Humidity", current.get("relative_humidity_2m", 0), "%", 100),
            ("Cloud Cover", current.get("cloud_cover", 0), "%", 100),
            ("Wind Speed", current.get("wind_speed_10m", 0), " km/h",
             max(100, float(current.get("wind_speed_10m", 0) or 0) * 1.5))
        ]
        for container, item in zip(gauge_columns, gauge_items):
            title, value, suffix, maximum = item
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=float(value or 0),
                number={"suffix": suffix, "font": {"color": "white", "size": 28}},
                title={"text": title, "font": {"color": "#b8cce1", "size": 15}},
                gauge={
                    "axis": {"range": [0, maximum]},
                    "bar": {"color": "#29d4e8"},
                    "bgcolor": "#10243d",
                    "bordercolor": "#294663"
                }
            ))
            style_chart(fig, 260)
            container.plotly_chart(fig, use_container_width=True)

        # Hourly forecast table and charts
        if all(k in hourly for k in [
            "time", "temperature_2m",
            "precipitation_probability", "relative_humidity_2m"
        ]):
            st.divider()
            st.markdown("### ⏱️ Next 24 Hours")
            hourly_df = pd.DataFrame({
                "Time": hourly["time"],
                "Temperature": hourly["temperature_2m"],
                "Rain Probability": hourly["precipitation_probability"],
                "Humidity": hourly["relative_humidity_2m"]
            }).head(24)
            hourly_df["Time"] = pd.to_datetime(hourly_df["Time"])
            st.session_state["live_hourly_df"] = hourly_df

            temp_fig = px.line(
                hourly_df, x="Time", y="Temperature", markers=True,
                title="Hourly Temperature Forecast"
            )
            temp_fig.update_traces(line=dict(color="#29d4e8", width=3))
            style_chart(temp_fig)
            st.plotly_chart(temp_fig, use_container_width=True)

            rain_fig = px.bar(
                hourly_df, x="Time", y="Rain Probability",
                title="Hourly Rain Probability",
                labels={"Rain Probability": "Probability (%)"}
            )
            rain_fig.update_traces(marker_color="#168bff")
            style_chart(rain_fig)
            st.plotly_chart(rain_fig, use_container_width=True)

            humidity_fig = px.area(
                hourly_df, x="Time", y="Humidity",
                title="Hourly Humidity Trend"
            )
            humidity_fig.update_traces(line_color="#29d4e8")
            style_chart(humidity_fig)
            st.plotly_chart(humidity_fig, use_container_width=True)

        # Seven-day forecast
        required_daily = [
            "time", "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "precipitation_probability_max",
            "wind_speed_10m_max", "uv_index_max", "sunrise", "sunset"
        ]
        if all(k in daily for k in required_daily):
            st.divider()
            st.markdown("### 📅 7-Day Weather Forecast")
            forecast_df = pd.DataFrame({
                "Date": daily["time"],
                "Maximum Temperature (°C)": daily["temperature_2m_max"],
                "Minimum Temperature (°C)": daily["temperature_2m_min"],
                "Rainfall (mm)": daily["precipitation_sum"],
                "Rain Probability (%)": daily["precipitation_probability_max"],
                "Maximum Wind (km/h)": daily["wind_speed_10m_max"],
                "UV Index": daily["uv_index_max"],
                "Sunrise": daily["sunrise"],
                "Sunset": daily["sunset"]
            })
            st.session_state["live_forecast_df"] = forecast_df.copy()
            display_forecast = forecast_df.copy()
            display_forecast["Date"] = pd.to_datetime(
                display_forecast["Date"]
            ).dt.strftime("%d %b %Y")
            st.dataframe(display_forecast, use_container_width=True, hide_index=True)

            forecast_fig = px.line(
                display_forecast, x="Date",
                y=["Maximum Temperature (°C)", "Minimum Temperature (°C)"],
                markers=True, title="7-Day Maximum & Minimum Temperature"
            )
            style_chart(forecast_fig)
            st.plotly_chart(forecast_fig, use_container_width=True)

            daily_rain_fig = px.bar(
                display_forecast, x="Date", y="Rainfall (mm)",
                title="7-Day Precipitation Forecast"
            )
            daily_rain_fig.update_traces(marker_color="#168bff")
            style_chart(daily_rain_fig)
            st.plotly_chart(daily_rain_fig, use_container_width=True)

            uv_values = pd.to_numeric(
                pd.Series(daily["uv_index_max"]), errors="coerce"
            ).dropna()
            if not uv_values.empty:
                st.metric("Highest UV Index in Forecast", round(float(uv_values.max()), 1))

            sun1, sun2 = st.columns(2)
            sun1.metric("Today's Sunrise", str(daily["sunrise"][0]).split("T")[-1])
            sun2.metric("Today's Sunset", str(daily["sunset"][0]).split("T")[-1])

            st.download_button(
                "📥 Download Weather Forecast",
                data=forecast_df.to_csv(index=False),
                file_name="weather_forecast.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_live_forecast"
            )

        st.caption(
            "Weather data provided by Open-Meteo. "
            "Current conditions are model-based weather data."
        )


# ==================================================
# 12. AI PREDICTIONS
# ==================================================
elif page == "🤖 AI Predictions":
    st.markdown("## 🤖 XGBoost Temperature Prediction")
    st.caption(
        "Upload your existing weather CSV dataset to generate "
        "AI-powered temperature predictions."
    )

    uploaded_file = st.file_uploader(
        "Choose your Weather CSV Dataset",
        type=["csv"],
        key="prediction_upload"
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if df.empty:
                st.warning("The uploaded CSV file is empty.")
            else:
                model = load_model()
                required_features = model.get_booster().feature_names

                if not required_features:
                    raise ValueError(
                        "The model does not expose feature names. "
                        "Please verify the original trained model file."
                    )

                missing_features = [
                    feature for feature in required_features
                    if feature not in df.columns
                ]
                if missing_features:
                    st.error(
                        "Missing required model features: "
                        + ", ".join(missing_features)
                    )
                else:
                    # Preserve the original feature selection and preprocessing.
                    X = df[required_features].copy()
                    categorical_cols = [
                        "country", "location_name",
                        "condition_text", "wind_direction"
                    ]
                    for col in categorical_cols:
                        if col in X.columns:
                            X[col] = X[col].astype("category")

                    predictions = model.predict(X)
                    df["predicted_temperature_celsius"] = predictions
                    st.session_state["prediction_df"] = df.copy()

                    st.success("Temperature predictions generated successfully!")

                    st.divider()
                    st.markdown("### 📋 Dataset Overview")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Observations", len(df))
                    c2.metric("Total Columns", len(df.columns))
                    c3.metric("Model Features", len(required_features))
                    c4.metric("Predictions", len(predictions))

                    with st.expander("View Dataset Preview"):
                        st.dataframe(df.head(), use_container_width=True)

                    st.divider()
                    st.markdown("### 🌍 Country & City Explorer")

                    if "country" in df.columns and "location_name" in df.columns:
                        country_col, city_col = st.columns(2)
                        countries = sorted(
                            df["country"].dropna().astype(str).unique().tolist()
                        )

                        if countries:
                            with country_col:
                                selected_country = st.selectbox(
                                    "Select Country", countries,
                                    key="prediction_country"
                                )
                            country_df = df[
                                df["country"].astype(str) == selected_country
                            ].copy()
                            cities = sorted(
                                country_df["location_name"]
                                .dropna().astype(str).unique().tolist()
                            )
                            if cities:
                                with city_col:
                                    selected_city = st.selectbox(
                                        "Select City", cities,
                                        key="prediction_city"
                                    )
                                filtered_df = country_df[
                                    country_df["location_name"].astype(str)
                                    == selected_city
                                ].copy()
                            else:
                                selected_city = "No locations"
                                filtered_df = country_df.copy()
                                st.warning("No city/location values exist for this country.")
                        else:
                            selected_country = "All Countries"
                            selected_city = "All Locations"
                            filtered_df = df.copy()
                            st.warning("No country values found. Showing all records.")
                    else:
                        st.warning(
                            "Country or location_name column is missing. "
                            "Showing all records."
                        )
                        filtered_df = df.copy()
                        selected_country = "All Countries"
                        selected_city = "All Locations"

                    if not filtered_df.empty:
                        values = pd.to_numeric(
                            filtered_df["predicted_temperature_celsius"],
                            errors="coerce"
                        ).dropna()

                        if not values.empty:
                            avg_temp = float(values.mean())
                            max_temp = float(values.max())
                            min_temp = float(values.min())

                            st.markdown(
                                f"### 📍 {selected_city}, {selected_country}"
                            )
                            k1, k2, k3, k4 = st.columns(4)
                            k1.metric("Average Temperature", f"{avg_temp:.2f} °C")
                            k2.metric("Maximum Temperature", f"{max_temp:.2f} °C")
                            k3.metric("Minimum Temperature", f"{min_temp:.2f} °C")
                            k4.metric("Total Records", len(filtered_df))

                            low = min(-10, min_temp - 5)
                            high = max(50, max_temp + 5)
                            gauge_fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=avg_temp,
                                number={"suffix": " °C", "font": {"color": "white", "size": 38}},
                                title={"text": "AVERAGE PREDICTED TEMPERATURE"},
                                gauge={
                                    "axis": {"range": [low, high]},
                                    "bar": {"color": "#29d4e8"},
                                    "bgcolor": "#10243d"
                                }
                            ))
                            style_chart(gauge_fig, 340)
                            st.plotly_chart(gauge_fig, use_container_width=True)

                            st.divider()
                            st.markdown("### 📈 Temperature Prediction Trend")
                            chart_df = filtered_df.reset_index(drop=True).copy()
                            chart_df["Record"] = range(1, len(chart_df) + 1)
                            trend_fig = px.line(
                                chart_df, x="Record",
                                y="predicted_temperature_celsius",
                                markers=True, title="Predicted Temperature Trend"
                            )
                            trend_fig.update_traces(line=dict(color="#29d4e8", width=3))
                            style_chart(trend_fig)
                            st.plotly_chart(trend_fig, use_container_width=True)

                            st.divider()
                            st.markdown("### 📊 Temperature Distribution")
                            hist_fig = px.histogram(
                                filtered_df, x="predicted_temperature_celsius",
                                nbins=25, title="Predicted Temperature Distribution"
                            )
                            hist_fig.update_traces(marker_color="#168bff")
                            style_chart(hist_fig)
                            st.plotly_chart(hist_fig, use_container_width=True)

                            if "condition_text" in filtered_df.columns:
                                st.divider()
                                st.markdown("### ☁️ Weather Conditions")
                                condition_counts = (
                                    filtered_df["condition_text"]
                                    .fillna("Unknown").astype(str)
                                    .value_counts().rename_axis("Weather Condition")
                                    .reset_index(name="Records")
                                )
                                condition_fig = px.pie(
                                    condition_counts,
                                    names="Weather Condition",
                                    values="Records", hole=0.55,
                                    title="Weather Conditions Breakdown"
                                )
                                style_chart(condition_fig)
                                st.plotly_chart(condition_fig, use_container_width=True)

                            st.divider()
                            st.markdown("### 📋 Prediction Results")
                            st.dataframe(filtered_df.head(30), use_container_width=True)
                            st.download_button(
                                "📥 Download Selected Location Predictions",
                                data=filtered_df.to_csv(index=False),
                                file_name="weather_location_predictions.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="download_location_predictions"
                            )
                        else:
                            st.warning("Predicted temperature values are not numeric or are empty.")
                    else:
                        st.warning("No prediction records found for this location.")

                    st.divider()
                    st.markdown("### 📥 Complete Dataset Predictions")
                    st.dataframe(df.head(20), use_container_width=True)
                    st.download_button(
                        "📥 Download All Predictions",
                        data=df.to_csv(index=False),
                        file_name="weather_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key="download_all_predictions"
                    )

        except Exception as error:
            st.error(f"Prediction Error: {error}")
            st.warning(
                "Please verify that the uploaded CSV contains all required "
                "model features and compatible data types."
            )
    else:
        st.info("Upload your weather CSV dataset to start XGBoost predictions.")
        st.markdown("### Model Information")
        st.write("Algorithm: XGBoost Regressor")
        st.write("Task: Temperature Prediction")
        st.write("Model File: weather_model.json")
        st.write("Input: Original weather dataset")


# ==================================================
# 13. ANALYTICS
# ==================================================
elif page == "📊 Analytics":
    st.markdown("## 📊 Weather Analytics Center")
    df = st.session_state["prediction_df"]

    if df is None:
        st.info(
            "Please visit AI Predictions and upload your CSV dataset "
            "before viewing prediction analytics."
        )
    elif "predicted_temperature_celsius" not in df.columns:
        st.warning("Prediction column is missing. Please regenerate predictions.")
    else:
        st.success("Prediction dataset is available for analytics.")
        values = pd.to_numeric(
            df["predicted_temperature_celsius"], errors="coerce"
        ).dropna()

        if values.empty:
            st.warning("No valid numeric prediction values are available.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Average", f"{values.mean():.2f} °C")
            c2.metric("Maximum", f"{values.max():.2f} °C")
            c3.metric("Minimum", f"{values.min():.2f} °C")

            st.divider()
            st.markdown("### 📈 Complete Prediction Trend")
            trend_df = df.reset_index(drop=True).copy()
            trend_df["Record"] = range(1, len(trend_df) + 1)
            fig = px.line(
                trend_df, x="Record",
                y="predicted_temperature_celsius",
                title="Temperature Prediction Across Dataset"
            )
            fig.update_traces(line=dict(color="#29d4e8", width=2))
            style_chart(fig)
            st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.markdown("### 📊 Temperature Distribution")
            hist_fig = px.histogram(
                df, x="predicted_temperature_celsius",
                nbins=30, title="Temperature Distribution"
            )
            hist_fig.update_traces(marker_color="#168bff")
            style_chart(hist_fig)
            st.plotly_chart(hist_fig, use_container_width=True)

            if "country" in df.columns:
                st.divider()
                st.markdown("### 🌍 Country Temperature Comparison")
                country_data = (
                    df.dropna(subset=["country"])
                    .groupby("country", as_index=False)["predicted_temperature_celsius"]
                    .mean()
                    .sort_values("predicted_temperature_celsius", ascending=False)
                )
                if not country_data.empty:
                    country_fig = px.bar(
                        country_data, x="country",
                        y="predicted_temperature_celsius",
                        title="Average Predicted Temperature by Country",
                        labels={"predicted_temperature_celsius": "Average Temperature (°C)"}
                    )
                    country_fig.update_traces(marker_color="#168bff")
                    style_chart(country_fig)
                    st.plotly_chart(country_fig, use_container_width=True)

            if "location_name" in df.columns and "country" in df.columns:
                st.divider()
                st.markdown("### 🏙️ City Temperature Analytics")
                city_data = (
                    df.dropna(subset=["country", "location_name"])
                    .groupby(["country", "location_name"], as_index=False)
                    ["predicted_temperature_celsius"].mean()
                    .sort_values("predicted_temperature_celsius", ascending=False)
                    .head(20)
                )
                if not city_data.empty:
                    city_data["Location"] = (
                        city_data["location_name"].astype(str)
                        + ", " + city_data["country"].astype(str)
                    )
                    city_fig = px.bar(
                        city_data, x="Location",
                        y="predicted_temperature_celsius",
                        title="Top 20 City Average Predictions"
                    )
                    city_fig.update_traces(marker_color="#29d4e8")
                    style_chart(city_fig, 450)
                    st.plotly_chart(city_fig, use_container_width=True)

            if "condition_text" in df.columns:
                st.divider()
                st.markdown("### ☁️ Weather Condition Analytics")
                conditions = (
                    df["condition_text"].fillna("Unknown").astype(str)
                    .value_counts().rename_axis("Condition")
                    .reset_index(name="Records")
                )
                condition_fig = px.pie(
                    conditions, names="Condition", values="Records",
                    hole=0.5, title="Weather Condition Distribution"
                )
                style_chart(condition_fig)
                st.plotly_chart(condition_fig, use_container_width=True)


# ==================================================
# 14. DOWNLOADS
# ==================================================
elif page == "📥 Downloads":
    st.markdown("## 📥 Data Export Center")
    st.caption("Download your generated AI predictions and live weather reports.")

    prediction_df = st.session_state["prediction_df"]
    forecast_df = st.session_state["live_forecast_df"]

    st.markdown("### 🤖 AI Prediction Downloads")
    if prediction_df is not None:
        st.success("Prediction results are available.")
        st.metric("Available Prediction Records", len(prediction_df))
        st.download_button(
            "📥 Download Complete Prediction Dataset",
            data=prediction_df.to_csv(index=False),
            file_name="weather_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="downloads_all_predictions"
        )
    else:
        st.info("No prediction dataset available. Upload a CSV from AI Predictions first.")

    st.divider()
    st.markdown("### 🌤️ Live Weather Downloads")
    if forecast_df is not None:
        st.success("Live weather forecast is available.")
        st.download_button(
            "📥 Download 7-Day Weather Forecast",
            data=forecast_df.to_csv(index=False),
            file_name="live_weather_forecast.csv",
            mime="text/csv",
            use_container_width=True,
            key="downloads_live_forecast"
        )
    else:
        st.info("Fetch a city forecast from Live Weather first.")


# ==================================================
# 15. MODEL INSIGHTS
# ==================================================
elif page == "🧠 Model Insights":
    st.markdown("## 🧠 Model Intelligence & Insights")
    st.caption("Visualizations generated during model development.")
    st.markdown("### 📊 Model Performance")

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", "1.51 °C")
    c2.metric("RMSE", "2.05 °C")
    c3.metric("R² Score", "0.9532")
    st.caption("Performance figures reported in the project's documentation.")

    st.divider()
    st.markdown("### 🎯 Feature Importance")
    show_image("assets/feature_importance.png", "Feature importance")

    st.divider()
    st.markdown("### 🔗 Correlation Heatmap")
    show_image("assets/correlation_heatmap.png", "Correlation heatmap")

    st.divider()
    st.markdown("### 📈 Actual vs Predicted")
    show_image("assets/actual_vs_predicted.png", "Actual vs predicted")

    st.divider()
    st.markdown("### 🌡️ Temperature Distribution")
    show_image("assets/temperature_distribution.png", "Temperature distribution")

    st.divider()
    st.markdown("### ⚙️ Model Configuration")
    st.info("""
    **Algorithm:** XGBoost Regressor

    **Prediction Target:** Temperature (°C)

    **Model File:** weather_model.json

    **Prediction Pipeline:** Original trained model

    **Platform:** Streamlit
    """)


# ==================================================
# 16. FOOTER
# ==================================================
st.divider()
st.markdown("### 🌦️ WeatherVision AI™")
st.caption("Global Climate Intelligence & Temperature Prediction Platform")
st.caption("Powered by XGBoost • Streamlit • Plotly • Open-Meteo")
st.caption(
    "Weather data provided by Open-Meteo. "
    "Current conditions are model-based weather data."
)
st.caption("Predicting Tomorrow. Protecting Today.")
