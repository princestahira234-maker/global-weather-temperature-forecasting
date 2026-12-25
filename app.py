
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
# PREMIUM ENTERPRISE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* ================= GLOBAL THEME ================= */

:root {
    --bg: #071426;
    --sidebar: #09182d;
    --card: #10233d;
    --card2: #142b49;
    --blue: #168bff;
    --cyan: #29d4e8;
    --white: #f4f8ff;
    --muted: #91a5be;
    --border: rgba(125,165,210,.16);
}

.stApp {
    background: var(--bg);
    color: var(--white);
}

[data-testid="stAppViewContainer"] {
    background: var(--bg);
}

[data-testid="stHeader"] {
    background: rgba(7,20,38,.95);
}

.block-container {
    max-width: 1550px;
    padding: 1.5rem 2.2rem 3rem;
}

/* ================= SIDEBAR ================= */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #09182d 0%,
        #0c203b 55%,
        #09182d 100%
    );
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] [data-testid="stImage"] img {
    border-radius: 13px;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #f4f8ff !important;
    font-weight: 850;
}

[data-testid="stSidebar"] p {
    color: #b7c9df !important;
    line-height: 1.6;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.12);
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(41,212,232,.2);
}

.sidebar-caption {
    color: #29d4e8;
    font-size: .72rem;
    font-weight: 850;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: .5rem;
}

/* ================= HERO ================= */

.hero-label {
    color: #29d4e8;
    font-size: .76rem;
    font-weight: 850;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: .8rem;
}

.hero-title {
    color: #ffffff;
    font-size: clamp(2.2rem, 4vw, 3.5rem);
    line-height: 1.08;
    font-weight: 900;
    letter-spacing: -1.5px;
    text-align: left;
}

.hero-title span {
    color: #29baff;
}

.hero-subtitle {
    color: #bdcce0;
    font-size: 1.05rem;
    line-height: 1.7;
    margin-top: .9rem;
    max-width: 750px;
}

.hero-note {
    display: inline-block;
    margin-top: 1.2rem;
    padding: .65rem 1.1rem;
    background: rgba(22,139,255,.16);
    border: 1px solid rgba(41,212,232,.3);
    border-radius: 30px;
    color: #e3f8ff;
    font-size: .84rem;
    font-weight: 750;
}

[data-testid="stImage"] img {
    border-radius: 16px;
}

/* ================= STATUS BAR ================= */

.top-status {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: .7rem;
    margin-bottom: 1rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    background: rgba(27,190,123,.12);
    color: #5de6ad;
    border: 1px solid rgba(27,190,123,.3);
    padding: .4rem .85rem;
    border-radius: 30px;
    font-size: .76rem;
    font-weight: 800;
}

/* ================= SECTION HEADINGS ================= */

.section-heading {
    color: #eaf4ff;
    font-size: 1.35rem;
    font-weight: 850;
    margin: 1.8rem 0 .9rem;
    padding-bottom: .65rem;
    border-bottom: 1px solid var(--border);
}

.section-subtitle {
    color: var(--muted);
    font-size: .88rem;
    margin-top: -.5rem;
    margin-bottom: 1rem;
}

.stSubheader {
    color: #eaf4ff !important;
    font-weight: 850;
}

/* ================= METRIC CARDS ================= */

.metric-container {
    background: linear-gradient(
        145deg,
        #132b49,
        #0e2038
    );
    border: 1px solid rgba(75,156,230,.2);
    border-radius: 15px;
    padding: 1.15rem 1rem;
    min-height: 112px;
    box-shadow: 0 8px 25px rgba(0,0,0,.12);
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #132b49,
        #0e2038
    );
    border: 1px solid rgba(75,156,230,.2);
    border-radius: 15px;
    padding: 1rem 1.05rem;
    min-height: 110px;
}

[data-testid="stMetricLabel"] {
    color: #a8bdd5 !important;
    font-size: .85rem;
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.7rem;
    font-weight: 900;
}

[data-testid="stMetricDelta"] {
    color: #29d4e8 !important;
}

/* ================= UPLOAD AREA ================= */

[data-testid="stFileUploader"] {
    background: #10233d;
    border: 1.5px dashed rgba(41,212,232,.5);
    border-radius: 15px;
    padding: 1rem;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p {
    color: #dcecff !important;
}

/* ================= DATA TABLES ================= */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 13px;
    overflow: hidden;
}

[data-testid="stTable"] {
    background: var(--card);
}

/* ================= CHARTS ================= */

[data-testid="stPlotlyChart"] {
    background: #10233d;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: .7rem;
}

/* ================= BUTTONS ================= */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        100deg,
        #0878e8,
        #159fe8
    );
    color: white;
    border: 1px solid rgba(41,212,232,.25);
    border-radius: 10px;
    padding: .55rem 1.1rem;
    font-weight: 800;
    transition: all .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        100deg,
        #0865c8,
        #087fca
    );
    color: white;
    border: 1px solid #29d4e8;
}

/* ================= ALERTS ================= */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* ================= DIVIDERS ================= */

hr {
    border-color: rgba(125,165,210,.17);
}

/* ================= CAPTIONS ================= */

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #91a5be !important;
}

/* ================= FOOTER ================= */

.footer {
    text-align: center;
    color: #8298b2;
    padding: 1.8rem 1rem;
    margin-top: 3rem;
    border-top: 1px solid var(--border);
    line-height: 1.9;
    font-size: .85rem;
}

.footer strong {
    color: #29d4e8;
    font-size: 1rem;
}

/* ================= RESPONSIVE ================= */

@media(max-width:900px) {
    .block-container {
        padding: 1.2rem 1rem 2rem;
    }

    .hero-title {
        font-size: 2.4rem;
    }
}

@media(max-width:600px) {
    .block-container {
        padding: .9rem .7rem 1.5rem;
    }

    .hero-title {
        font-size: 2rem;
    }

    .hero-subtitle {
        font-size: .9rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR - EXISTING FUNCTIONALITY
# --------------------------------------------------

try:
    logo = Image.open("assets/logo.png")
    st.sidebar.image(logo, width=180)
except:
    pass

st.sidebar.markdown("""
<div class="sidebar-caption">
CLIMATE INTELLIGENCE PLATFORM
</div>
""", unsafe_allow_html=True)

st.sidebar.title("WeatherVision AI™")

st.sidebar.success("✅ Model Status: Ready")

st.sidebar.info("""
**Algorithm:** XGBoost Regressor

**Task:** Temperature Forecasting

**Deployment:** Production Ready
""")

st.sidebar.markdown("---")

st.sidebar.markdown("""
### Platform Features

🌡️ AI Temperature Forecasting

🌍 Global Weather Data

📊 Interactive Analytics

📥 Download Predictions

🧠 Model Insights
""")

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    background:rgba(22,139,255,.10);
    border:1px solid rgba(41,212,232,.2);
    border-radius:13px;
    padding:1rem;
    text-align:center;
">
    <div style="font-size:2rem;">🌐</div>
    <div style="color:#ffffff;font-weight:800;">
        Predicting Tomorrow
    </div>
    <div style="color:#29d4e8;font-size:.8rem;">
        Protecting Today
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP STATUS
# --------------------------------------------------

st.markdown("""
<div class="top-status">
    <span class="status-pill">● SYSTEM ONLINE</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO BANNER - EXISTING ASSET
# --------------------------------------------------

try:
    st.image("assets/banner.jpg", use_container_width=True)
except:
    pass


st.markdown("""
<div style="
    background:linear-gradient(
        115deg,
        #102b4a,
        #0d2340 65%,
        #10365a
    );
    border:1px solid rgba(41,212,232,.22);
    border-radius:18px;
    padding:2rem 2.2rem;
    margin-top:.5rem;
    box-shadow:0 12px 35px rgba(0,0,0,.16);
">
    <div class="hero-label">
        AI-POWERED CLIMATE INTELLIGENCE
    </div>

    <div class="hero-title">
        WeatherVision <span>AI™</span>
    </div>

    <div class="hero-subtitle">
        Intelligent Climate & Temperature Forecasting Platform.
        Transforming global weather observations into
        actionable machine learning insights.
    </div>

    <div class="hero-note">
        🌍 Global Weather Analytics · Powered by XGBoost
    </div>
</div>
""", unsafe_allow_html=True)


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
# DATASET UPLOAD
# --------------------------------------------------

st.markdown("""
<div class="section-heading">
    📂 Weather Data Intelligence
</div>
<div class="section-subtitle">
    Upload your global weather dataset to generate AI-powered
    temperature predictions.
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a CSV File",
    type=["csv"]
)


# --------------------------------------------------
# MAIN PIPELINE - ORIGINAL LOGIC UNCHANGED
# --------------------------------------------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.markdown("""
    <div class="section-heading">
        📋 Dataset Overview
    </div>
    """, unsafe_allow_html=True)

    rows, cols = df.shape

    c1, c2 = st.columns(2)

    c1.metric("Total Observations", rows)
    c2.metric("Total Columns", cols)

    st.dataframe(df.head(), use_container_width=True)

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
        # KPI CARDS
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

        st.markdown("""
        <div class="section-heading">
            🌡️ AI Forecast Summary
        </div>
        <div class="section-subtitle">
            Key temperature indicators generated by the XGBoost model.
        </div>
        """, unsafe_allow_html=True)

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

        st.markdown("""
        <div class="section-heading">
            📈 Temperature Forecast Trend
        </div>
        <div class="section-subtitle">
            Visual representation of predicted temperature across observations.
        </div>
        """, unsafe_allow_html=True)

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
            paper_bgcolor="#10233d",
            plot_bgcolor="#10233d",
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
            margin=dict(l=20, r=20, t=55, b=30),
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

        st.markdown("""
        <div class="section-heading">
            📊 Temperature Distribution
        </div>
        <div class="section-subtitle">
            Understand the distribution of predicted temperature values.
        </div>
        """, unsafe_allow_html=True)

        hist_fig = px.histogram(
            df,
            x="predicted_temperature_celsius",
            nbins=20,
            title="Temperature Distribution"
        )

        hist_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10233d",
            plot_bgcolor="#10233d",
            font=dict(color="#dcecff"),
            title_font=dict(
                size=18,
                color="#ffffff"
            ),
            xaxis_title="Temperature (°C)",
            yaxis_title="Frequency",
            margin=dict(l=20, r=20, t=55, b=30)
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

        st.markdown("""
        <div class="section-heading">
            🤖 AI Forecast Insights
        </div>
        """, unsafe_allow_html=True)

        st.info(f"""
Average predicted temperature is {avg_temp}°C.

Highest predicted temperature is {max_temp}°C.

Lowest predicted temperature is {min_temp}°C.

Total records analysed: {len(df)}.
""")


        # ------------------------------------------
        # PREDICTION RESULTS
        # ------------------------------------------

        st.markdown("""
        <div class="section-heading">
            📋 Prediction Results
        </div>
        <div class="section-subtitle">
            Preview of generated AI temperature predictions.
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            df.head(20),
            use_container_width=True
        )


        # ------------------------------------------
        # DOWNLOAD PREDICTIONS
        # ------------------------------------------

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

        st.markdown("""
        <div class="section-heading">
            🧠 Model Intelligence & Insights
        </div>
        <div class="section-subtitle">
            Visual analysis generated during model development.
        </div>
        """, unsafe_allow_html=True)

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

st.markdown("""
<div class="footer">

<strong>🌦️ WeatherVision AI™</strong>

<br>

Intelligent Climate & Temperature Forecasting Platform

<br>

Powered by XGBoost • Streamlit • Machine Learning

<br>

Global Weather Intelligence | Predicting Tomorrow, Protecting Today

</div>
""", unsafe_allow_html=True)
