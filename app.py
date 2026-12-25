
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from xgboost import XGBRegressor

# --------------------------------------------------
# PAGE CONFIG - DEPLOYMENT UNCHANGED
# --------------------------------------------------

st.set_page_config(
    page_title="WeatherVision AI™",
    page_icon="🌦️",
    layout="wide"
)

# --------------------------------------------------
# PROFESSIONAL DASHBOARD DESIGN
# --------------------------------------------------

st.markdown("""
<style>

:root {
    --bg: #071426;
    --sidebar: #0b1b32;
    --card: #10243d;
    --blue: #168bff;
    --cyan: #29d4e8;
    --white: #f4f8ff;
    --muted: #9aadc4;
    --border: #203b59;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: #071426;
    color: #f4f8ff;
}

[data-testid="stHeader"] {
    background: #071426;
}

.block-container {
    max-width: 1600px;
    padding: 1.5rem 2rem 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0b1b32,
        #102a48,
        #09182c
    );
    border-right: 1px solid #203b59;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: white !important;
}

[data-testid="stSidebar"] p {
    color: #b8cce1 !important;
}

/* TEXT */

h1, h2, h3, h4 {
    color: #f4f8ff !important;
}

p, label {
    color: #c3d1e2;
}

[data-testid="stCaptionContainer"] {
    color: #91a8c1 !important;
}

/* HERO */

.hero-container {
    background: linear-gradient(
        120deg,
        #102b49,
        #123d62,
        #0b2541
    );
    border: 1px solid #245174;
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 22px;
}

.hero-heading {
    color: white;
    font-size: 36px;
    font-weight: 900;
    letter-spacing: -1px;
}

.hero-accent {
    color: #29d4e8;
}

.hero-description {
    color: #b8cce1;
    font-size: 15px;
    line-height: 1.8;
    margin-top: 8px;
}

/* SECTION HEADINGS */

[data-testid="stMarkdownContainer"] h2 {
    color: #eaf5ff;
    font-size: 1.35rem;
    font-weight: 850;
}

[data-testid="stMarkdownContainer"] h3 {
    color: #dcecff;
    font-size: 1.1rem;
}

/* METRICS */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #142d4b,
        #10213a
    );
    border: 1px solid #294663;
    border-radius: 15px;
    padding: 17px;
    min-height: 112px;
}

[data-testid="stMetricLabel"] {
    color: #a9c0d9 !important;
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 900;
}

/* SELECTBOX */

[data-testid="stSelectbox"] > div > div {
    background: #10243d;
    border-color: #294663;
    border-radius: 10px;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #10243d;
    border: 1px dashed #29baff;
    border-radius: 14px;
    padding: 15px;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid #294663;
    border-radius: 12px;
    overflow: hidden;
}

/* CHARTS */

[data-testid="stPlotlyChart"] {
    background: #10243d;
    border: 1px solid #294663;
    border-radius: 14px;
    padding: 8px;
}

/* BUTTONS */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(
        100deg,
        #0878e8,
        #159fe8
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 750;
    min-height: 42px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #0868c8;
    color: white;
    border: 1px solid #29d4e8;
}

/* FOOTER */

.footer-text {
    color: #91a5be;
    text-align: center;
    font-size: 14px;
}

/* RESPONSIVE */

@media(max-width: 900px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    .hero-heading {
        font-size: 30px;
    }
}

@media(max-width: 600px) {
    .block-container {
        padding: .8rem .6rem 1.5rem;
    }

    .hero-heading {
        font-size: 25px;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

try:
    logo = Image.open("assets/logo.png")
    st.sidebar.image(logo, width=180)
except Exception:
    st.sidebar.markdown("# 🌦️")

st.sidebar.markdown("## WeatherVision AI™")
st.sidebar.caption("GLOBAL CLIMATE INTELLIGENCE")

st.sidebar.success("🟢 Model Status: Ready")

st.sidebar.markdown("---")

st.sidebar.markdown("### MODEL INFORMATION")

st.sidebar.info("""
**Algorithm:** XGBoost Regressor

**Task:** Temperature Prediction

**Input:** Weather CSV Dataset
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### PLATFORM FEATURES")

st.sidebar.markdown("""
🌡️ Temperature Prediction

🌍 Country & City Analytics

📊 Interactive Weather Charts

📥 Prediction Downloads

🧠 Model Insights
""")

st.sidebar.markdown("---")

st.sidebar.markdown(
    "**Predicting Tomorrow.**\n\n"
    "Protecting Today. 🌐"
)


# --------------------------------------------------
# HERO SECTION - NO BANNER IMAGE
# --------------------------------------------------

left_status, right_status = st.columns([5, 1])

with right_status:
    st.success("● System Online")

st.markdown("""
<div class="hero-container">

    <div class="hero-heading">
        🌦️ WeatherVision <span class="hero-accent">AI™</span>
    </div>

    <div class="hero-description">
        Global Climate Intelligence & Temperature Prediction Platform.
        <br>
        Transforming weather observations into actionable
        machine learning insights through XGBoost.
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL - ORIGINAL METHOD UNCHANGED
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("weather_model.json")
    return model


model = load_model()


# --------------------------------------------------
# FILE UPLOAD - ORIGINAL FUNCTIONALITY
# --------------------------------------------------

st.subheader("📂 Weather Dataset")

st.caption(
    "Upload your weather CSV dataset to generate "
    "AI-powered temperature predictions."
)

uploaded_file = st.file_uploader(
    "Choose a CSV File",
    type=["csv"]
)


# --------------------------------------------------
# MAIN PREDICTION PIPELINE
# --------------------------------------------------

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.divider()

        # ------------------------------------------
        # DATASET OVERVIEW
        # ------------------------------------------

        st.subheader("📋 Dataset Overview")

        rows, cols = df.shape

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Observations", rows)
        c2.metric("Total Columns", cols)
        c3.metric(
            "Model Input Features",
            len(model.get_booster().feature_names)
        )

        with st.expander("View Dataset Preview"):

            st.dataframe(
                df.head(),
                use_container_width=True
            )


        # ------------------------------------------
        # ORIGINAL MODEL PREPROCESSING
        # ------------------------------------------

        required_features = model.get_booster().feature_names

        X = df[required_features].copy()

        categorical_cols = [
            "country",
            "location_name",
            "condition_text",
            "wind_direction"
        ]

        for col in categorical_cols:

            if col in X.columns:
                X[col] = X[col].astype("category")

        predictions = model.predict(X)

        df["predicted_temperature_celsius"] = predictions


        # ------------------------------------------
        # COUNTRY & CITY FILTERS
        # ------------------------------------------

        st.divider()

        st.subheader("🌍 Global Weather Explorer")

        st.caption(
            "Select a country and city to explore "
            "their predicted temperature insights."
        )

        if "country" in df.columns and "location_name" in df.columns:

            country_col, city_col = st.columns(2)

            countries = sorted(
                df["country"].dropna().astype(str).unique().tolist()
            )

            with country_col:

                selected_country = st.selectbox(
                    "Select Country",
                    countries,
                    key="country_filter"
                )

            country_df = df[
                df["country"].astype(str) == selected_country
            ].copy()

            cities = sorted(
                country_df["location_name"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            with city_col:

                selected_city = st.selectbox(
                    "Select City",
                    cities,
                    key="city_filter"
                )

            filtered_df = country_df[
                country_df["location_name"].astype(str)
                == selected_city
            ].copy()

        else:

            st.warning(
                "Country or location_name column is missing. "
                "Showing complete dataset instead."
            )

            filtered_df = df.copy()

            selected_country = "All Countries"
            selected_city = "All Locations"


        # ------------------------------------------
        # SELECTED LOCATION SUMMARY
        # ------------------------------------------

        if not filtered_df.empty:

            avg_temp = round(
                filtered_df[
                    "predicted_temperature_celsius"
                ].mean(),
                2
            )

            max_temp = round(
                filtered_df[
                    "predicted_temperature_celsius"
                ].max(),
                2
            )

            min_temp = round(
                filtered_df[
                    "predicted_temperature_celsius"
                ].min(),
                2
            )

            total_records = len(filtered_df)

            st.markdown(
                f"### 📍 {selected_city}, {selected_country}"
            )

            st.caption(
                "Temperature statistics based on selected dataset records."
            )


            # --------------------------------------
            # KPI CARDS
            # --------------------------------------

            k1, k2, k3, k4 = st.columns(4)

            k1.metric(
                "Average Temperature",
                f"{avg_temp} °C"
            )

            k2.metric(
                "Maximum Temperature",
                f"{max_temp} °C"
            )

            k3.metric(
                "Minimum Temperature",
                f"{min_temp} °C"
            )

            k4.metric(
                "Total Records",
                total_records
            )


            # --------------------------------------
            # CIRCULAR TEMPERATURE GAUGE
            # --------------------------------------

            st.divider()

            st.subheader("🌡️ Temperature Intelligence")

            gauge_col, info_col = st.columns(
                [1, 1],
                gap="large"
            )

            with gauge_col:

                gauge_min = min(-10, min_temp - 5)
                gauge_max = max(50, max_temp + 5)

                gauge_fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=avg_temp,
                        number={
                            "suffix": " °C",
                            "font": {
                                "size": 38,
                                "color": "#ffffff"
                            }
                        },
                        title={
                            "text": "AVERAGE TEMPERATURE",
                            "font": {
                                "size": 16,
                                "color": "#b8cce1"
                            }
                        },
                        gauge={
                            "axis": {
                                "range": [
                                    gauge_min,
                                    gauge_max
                                ],
                                "tickcolor": "#b8cce1"
                            },
                            "bar": {
                                "color": "#29d4e8",
                                "thickness": 0.25
                            },
                            "bgcolor": "#10243d",
                            "borderwidth": 1,
                            "bordercolor": "#294663"
                        }
                    )
                )

                gauge_fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#10243d",
                    plot_bgcolor="#10243d",
                    height=330,
                    margin=dict(
                        l=30,
                        r=30,
                        t=70,
                        b=20
                    )
                )

                st.plotly_chart(
                    gauge_fig,
                    use_container_width=True
                )

            with info_col:

                st.markdown("#### AI Location Analysis")

                st.markdown(
                    f"""
                    <div style="
                        background:#10243d;
                        border:1px solid #294663;
                        border-radius:14px;
                        padding:22px;
                        margin-top:10px;
                    ">

                    <p style="color:#91a8c1;">
                    SELECTED LOCATION
                    </p>

                    <h2 style="color:#29d4e8;">
                    {selected_city}
                    </h2>

                    <p style="color:#c3d1e2;">
                    Country: {selected_country}
                    </p>

                    <hr style="border-color:#294663;">

                    <p style="color:#91a8c1;">
                    TEMPERATURE RANGE
                    </p>

                    <h3 style="color:white;">
                    {min_temp}°C — {max_temp}°C
                    </h3>

                    <hr style="border-color:#294663;">

                    <p style="color:#91a8c1;">
                    ANALYSED OBSERVATIONS
                    </p>

                    <h3 style="color:#29d4e8;">
                    {total_records:,}
                    </h3>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            # --------------------------------------
            # TEMPERATURE TREND
            # --------------------------------------

            st.divider()

            st.subheader("📈 Temperature Trend")

            st.caption(
                "Predicted temperature across the selected "
                "location's uploaded observations."
            )

            chart_df = filtered_df.reset_index(drop=True)

            trend_fig = px.line(
                chart_df,
                x=chart_df.index + 1,
                y="predicted_temperature_celsius",
                markers=True,
                title="Temperature Prediction Trend"
            )

            trend_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#10243d",
                plot_bgcolor="#10243d",
                font=dict(
                    color="#dcecff",
                    family="Arial"
                ),
                xaxis_title="Observation Sequence",
                yaxis_title="Temperature (°C)",
                margin=dict(
                    l=25,
                    r=25,
                    t=55,
                    b=35
                ),
                hovermode="x unified"
            )

            trend_fig.update_traces(
                line=dict(
                    color="#29baff",
                    width=3
                ),
                marker=dict(
                    color="#29d4e8",
                    size=6
                )
            )

            st.plotly_chart(
                trend_fig,
                use_container_width=True
            )


            # --------------------------------------
            # TEMPERATURE DISTRIBUTION
            # --------------------------------------

            st.divider()

            st.subheader("📊 Temperature Distribution")

            hist_fig = px.histogram(
                filtered_df,
                x="predicted_temperature_celsius",
                nbins=20,
                title="Predicted Temperature Distribution"
            )

            hist_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#10243d",
                plot_bgcolor="#10243d",
                font=dict(color="#dcecff"),
                xaxis_title="Temperature (°C)",
                yaxis_title="Frequency",
                margin=dict(
                    l=25,
                    r=25,
                    t=55,
                    b=35
                )
            )

            hist_fig.update_traces(
                marker_color="#168bff",
                marker_line_color="#29d4e8",
                marker_line_width=1
            )

            st.plotly_chart(
                hist_fig,
                use_container_width=True
            )


            # --------------------------------------
            # WEATHER CONDITION BREAKDOWN
            # --------------------------------------

            if "condition_text" in filtered_df.columns:

                st.divider()

                st.subheader("☁️ Weather Condition Analysis")

                condition_counts = (
                    filtered_df["condition_text"]
                    .value_counts()
                    .reset_index()
                )

                condition_counts.columns = [
                    "Weather Condition",
                    "Records"
                ]

                condition_fig = px.pie(
                    condition_counts,
                    names="Weather Condition",
                    values="Records",
                    hole=0.55,
                    title="Weather Conditions Breakdown"
                )

                condition_fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#10243d",
                    plot_bgcolor="#10243d",
                    font=dict(color="#dcecff"),
                    margin=dict(
                        l=20,
                        r=20,
                        t=55,
                        b=20
                    )
                )

                st.plotly_chart(
                    condition_fig,
                    use_container_width=True
                )


            # --------------------------------------
            # AI INSIGHTS
            # --------------------------------------

            st.divider()

            st.subheader("🤖 AI Forecast Insights")

            if max_temp == min_temp:
                temperature_range_text = (
                    "No temperature variation in the selected records."
                )
            else:
                temperature_range_text = (
                    f"Temperature varies by "
                    f"{round(max_temp - min_temp, 2)}°C "
                    f"across the selected records."
                )

            st.info(f"""
**Selected location:** {selected_city}, {selected_country}

**Average predicted temperature:** {avg_temp}°C

**Highest predicted temperature:** {max_temp}°C

**Lowest predicted temperature:** {min_temp}°C

**Temperature range:** {temperature_range_text}

**Records analysed:** {total_records}
""")


            # --------------------------------------
            # FILTERED PREDICTION RESULTS
            # --------------------------------------

            st.divider()

            st.subheader("📋 Location Prediction Results")

            st.dataframe(
                filtered_df.head(20),
                use_container_width=True
            )

            filtered_csv = filtered_df.to_csv(index=False)

            st.download_button(
                label="📥 Download Selected Location Results",
                data=filtered_csv,
                file_name="weather_location_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )


        # ------------------------------------------
        # COMPLETE DATASET RESULTS
        # ------------------------------------------

        st.divider()

        st.subheader("📥 Complete Dataset Predictions")

        st.caption(
            "Download predictions for all records in the uploaded dataset."
        )

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

        csv = df.to_csv(index=False)

        st.download_button(
            label="📥 Download All Prediction Results",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.success(
            "Predictions generated successfully!"
        )


        # ------------------------------------------
        # MODEL INSIGHTS - ORIGINAL ASSETS
        # ------------------------------------------

        st.divider()

        st.subheader("🧠 Model Intelligence & Insights")

        st.caption(
            "Visualizations generated during model development."
        )

        col1, col2 = st.columns(2, gap="large")

        try:
            with col1:
                st.image(
                    "assets/feature_importance.png",
                    caption="Feature Importance",
                    use_container_width=True
                )
        except Exception:
            pass

        try:
            with col2:
                st.image(
                    "assets/correlation_heatmap.png",
                    caption="Correlation Heatmap",
                    use_container_width=True
                )
        except Exception:
            pass

        col3, col4 = st.columns(2, gap="large")

        try:
            with col3:
                st.image(
                    "assets/actual_vs_predicted.png",
                    caption="Actual vs Predicted",
                    use_container_width=True
                )
        except Exception:
            pass

        try:
            with col4:
                st.image(
                    "assets/temperature_distribution.png",
                    caption="Temperature Distribution",
                    use_container_width=True
                )
        except Exception:
            pass


    except Exception as e:

        st.error(f"Error: {e}")

        st.warning(
            "Please verify that the uploaded CSV contains "
            "all required model features and correct data types."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer-text">

<strong>🌦️ WeatherVision AI™</strong>

<br>

Global Climate Intelligence & Temperature Prediction Platform

<br>

Powered by XGBoost • Streamlit • Machine Learning

<br><br>

Predicting Tomorrow. Protecting Today.

</div>
""", unsafe_allow_html=True)
