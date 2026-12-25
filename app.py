
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from xgboost import XGBRegressor

# --------------------------------------------------
# PAGE CONFIG - UNCHANGED
# --------------------------------------------------

st.set_page_config(
    page_title="WeatherVision AI™",
    page_icon="🌦️",
    layout="wide"
)

# --------------------------------------------------
# PROFESSIONAL DARK BLUE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* GLOBAL */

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

.stApp {
    background: #071426;
    color: #f4f8ff;
}

[data-testid="stAppViewContainer"] {
    background: #071426;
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

[data-testid="stSidebar"] hr {
    border-color: #29415e;
}

/* MAIN TEXT */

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

.hero-heading {
    color: white;
    font-size: 38px;
    font-weight: 900;
    letter-spacing: -1px;
}

.hero-accent {
    color: #29baff;
}

.hero-description {
    color: #b8cce1;
    font-size: 16px;
    line-height: 1.7;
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

[data-testid="stMetricDelta"] {
    color: #29d4e8 !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #10243d;
    border: 1px dashed #29baff;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p {
    color: #dcecff !important;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid #294663;
    border-radius: 12px;
    overflow: hidden;
}

/* PLOTLY */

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

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* DIVIDERS */

hr {
    border-color: #203b59 !important;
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
# SIDEBAR - EXISTING LOGO
# --------------------------------------------------

try:
    logo = Image.open("assets/logo.png")
    st.sidebar.image(logo, width=180)
except:
    st.sidebar.markdown("# 🌦️")

st.sidebar.markdown("## WeatherVision AI™")

st.sidebar.caption("GLOBAL CLIMATE INTELLIGENCE")

st.sidebar.success("🟢 Model Status: Ready")

st.sidebar.markdown("---")

st.sidebar.markdown("### MODEL INFORMATION")

st.sidebar.info("""
**Algorithm:** XGBoost Regressor

**Task:** Temperature Forecasting

**Deployment:** Production Ready
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### PLATFORM FEATURES")

st.sidebar.markdown("""
🌡️ Temperature Prediction

🌍 Global Weather Data

📊 Interactive Analytics

📥 Prediction Downloads

🧠 Model Insights
""")

st.sidebar.markdown("---")

st.sidebar.markdown(
    "**Predicting Tomorrow.**\n\n"
    "Protecting Today. 🌐"
)


# --------------------------------------------------
# TOP STATUS
# --------------------------------------------------

left_status, right_status = st.columns([5, 1])

with right_status:
    st.success("● System Online")


# --------------------------------------------------
# HERO SECTION - EXISTING BANNER
# --------------------------------------------------

try:
    st.image(
        "assets/banner.jpg",
        use_container_width=True
    )
except:
    pass

st.markdown(
    '<div class="hero-heading">'
    'WeatherVision <span class="hero-accent">AI™</span>'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero-description">
Intelligent Climate & Temperature Forecasting Platform.
<br>
Transforming global weather observations into actionable
machine learning insights.
</div>
""", unsafe_allow_html=True)

st.write("")

st.info(
    "🌐 AI-Powered Climate Intelligence | "
    "XGBoost Machine Learning | Global Weather Analytics"
)

st.divider()


# --------------------------------------------------
# LOAD MODEL - UNCHANGED
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("weather_model.json")
    return model

model = load_model()


# --------------------------------------------------
# FILE UPLOAD - UNCHANGED
# --------------------------------------------------

st.subheader("📂 Upload Weather Dataset")

st.caption(
    "Upload a CSV dataset containing the required weather "
    "features to generate temperature predictions."
)

uploaded_file = st.file_uploader(
    "Choose a CSV File",
    type=["csv"]
)


# --------------------------------------------------
# MAIN PIPELINE - ORIGINAL FUNCTIONALITY
# --------------------------------------------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.divider()

    st.subheader("📋 Dataset Overview")

    rows, cols = df.shape

    c1, c2 = st.columns(2)

    c1.metric("Total Observations", rows)
    c2.metric("Total Columns", cols)

    st.markdown("#### Dataset Preview")

    st.dataframe(
        df.head(),
        use_container_width=True
    )

    try:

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
        # FORECAST KPI CARDS
        # ------------------------------------------

        avg_temp = round(
            df["predicted_temperature_celsius"].mean(), 2
        )

        max_temp = round(
            df["predicted_temperature_celsius"].max(), 2
        )

        min_temp = round(
            df["predicted_temperature_celsius"].min(), 2
        )

        st.divider()

        st.subheader("🌡️ Forecast Summary")

        st.caption(
            "Key temperature indicators generated by the AI model."
        )

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Total Records",
            len(df)
        )

        k2.metric(
            "Average Temperature",
            f"{avg_temp} °C"
        )

        k3.metric(
            "Maximum Temperature",
            f"{max_temp} °C"
        )

        k4.metric(
            "Minimum Temperature",
            f"{min_temp} °C"
        )


        # ------------------------------------------
        # TEMPERATURE TREND
        # ------------------------------------------

        st.divider()

        st.subheader("📈 Temperature Forecast Trend")

        st.caption(
            "Predicted temperature across uploaded observations."
        )

        chart_df = df.reset_index()

        fig = px.line(
            chart_df,
            x=chart_df.index,
            y="predicted_temperature_celsius",
            markers=True,
            title="Predicted Temperature Trend"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10243d",
            plot_bgcolor="#10243d",
            font=dict(
                color="#dcecff",
                family="Arial"
            ),
            title_font=dict(
                size=18,
                color="#ffffff"
            ),
            xaxis_title="Observation",
            yaxis_title="Temperature (°C)",
            margin=dict(
                l=25,
                r=25,
                t=55,
                b=35
            ),
            hovermode="x unified"
        )

        fig.update_traces(
            line=dict(
                color="#29baff",
                width=3
            ),
            marker=dict(
                color="#29d4e8",
                size=5
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # ------------------------------------------
        # TEMPERATURE DISTRIBUTION
        # ------------------------------------------

        st.divider()

        st.subheader("📊 Temperature Distribution")

        st.caption(
            "Distribution of predicted temperature values."
        )

        hist_fig = px.histogram(
            df,
            x="predicted_temperature_celsius",
            nbins=20,
            title="Temperature Distribution"
        )

        hist_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10243d",
            plot_bgcolor="#10243d",
            font=dict(color="#dcecff"),
            title_font=dict(
                size=18,
                color="#ffffff"
            ),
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


        # ------------------------------------------
        # AI INSIGHTS
        # ------------------------------------------

        st.divider()

        st.subheader("🤖 AI Forecast Insights")

        st.info(f"""
**Average predicted temperature:** {avg_temp}°C

**Highest predicted temperature:** {max_temp}°C

**Lowest predicted temperature:** {min_temp}°C

**Total records analysed:** {len(df)}
""")


        # ------------------------------------------
        # PREDICTION RESULTS
        # ------------------------------------------

        st.divider()

        st.subheader("📋 Prediction Results")

        st.caption(
            "Preview of the generated temperature predictions."
        )

        st.dataframe(
            df.head(20),
            use_container_width=True
        )


        # ------------------------------------------
        # DOWNLOAD RESULTS
        # ------------------------------------------

        st.write("")

        csv = df.to_csv(index=False)

        st.download_button(
            label="📥 Download Prediction Results",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.success(
            "Predictions generated successfully!"
        )


        # ------------------------------------------
        # MODEL INSIGHTS - EXISTING ASSETS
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
        except:
            pass

        try:
            with col2:
                st.image(
                    "assets/correlation_heatmap.png",
                    caption="Correlation Heatmap",
                    use_container_width=True
                )
        except:
            pass

        col3, col4 = st.columns(2, gap="large")

        try:
            with col3:
                st.image(
                    "assets/actual_vs_predicted.png",
                    caption="Actual vs Predicted",
                    use_container_width=True
                )
        except:
            pass

        try:
            with col4:
                st.image(
                    "assets/temperature_distribution.png",
                    caption="Temperature Distribution",
                    use_container_width=True
                )
        except:
            pass

    except Exception as e:

        st.error(f"Error: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="footer-text">
        <strong>🌦️ WeatherVision AI™</strong>
        <br>
        Intelligent Climate & Temperature Forecasting Platform
        <br>
        Powered by XGBoost • Streamlit • Machine Learning
        <br><br>
        Predicting Tomorrow. Protecting Today.
    </div>
    """,
    unsafe_allow_html=True
)
