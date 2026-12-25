import os
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from xgboost import XGBRegressor

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="WeatherVision AI™ | Global Live Weather",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. PREMIUM DASHBOARD DESIGN
# ==================================================
st.markdown("""
<style>
:root {
    --navy:#071426; --panel:#10243d; --panel2:#142d4b;
    --cyan:#29d4e8; --blue:#168bff; --muted:#9aadc4;
}
.stApp,[data-testid="stAppViewContainer"] {background:#071426;color:#f4f8ff;}
[data-testid="stHeader"] {background:#071426;}
.block-container {max-width:1600px;padding:1.35rem 2rem 3rem;}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0b1b32,#102a48,#09182c);
    border-right:1px solid #203b59;
}
h1,h2,h3,h4 {color:#f4f8ff!important;}
p,label {color:#c3d1e2;}
[data-testid="stCaptionContainer"] {color:#91a8c1!important;}
[data-testid="stMetric"] {
    background:linear-gradient(145deg,#142d4b,#10213a);
    border:1px solid #294663;border-radius:15px;padding:16px;min-height:108px;
}
[data-testid="stMetricLabel"] {color:#a9c0d9!important;font-weight:700;}
[data-testid="stMetricValue"] {color:#fff!important;font-weight:850;}
[data-testid="stSelectbox"]>div>div,[data-testid="stTextInput"] input {
    background:#10243d;border-color:#294663;color:white;border-radius:10px;
}
[data-testid="stFileUploader"] {
    background:#10243d;border:1px dashed #29baff;border-radius:14px;padding:15px;
}
[data-testid="stPlotlyChart"] {
    background:#10243d;border:1px solid #294663;border-radius:14px;padding:7px;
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
div[data-testid="stVerticalBlockBorderWrapper"] {
    background:linear-gradient(145deg,#10243d,#0d2037);
    border:1px solid #294663;border-radius:16px;
}
.hero {
    background:linear-gradient(115deg,#0b2440 0%,#103b60 58%,#075b78 100%);
    border:1px solid #27617c;border-radius:22px;padding:28px 30px;
    margin:8px 0 20px 0;
}
.hero-kicker {color:#7deafa;font-size:12px;font-weight:800;letter-spacing:2px;}
.hero-title {color:#fff;font-size:clamp(28px,4vw,43px);font-weight:900;line-height:1.1;margin:9px 0;}
.hero-sub {color:#d4e7f5;font-size:16px;max-width:850px;line-height:1.6;}
.section-kicker {color:#42d9ec;font-size:12px;font-weight:800;letter-spacing:1.5px;}
.small-note {color:#9db3c9;font-size:12px;}
@media(max-width:900px) {.block-container{padding:1rem 1rem 2rem;}}
@media(max-width:600px) {.block-container{padding:.8rem .6rem 1.5rem;}}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. SESSION STATE
# ==================================================
DEFAULTS = {
    "prediction_df": None, "live_weather": None,
    "live_forecast_df": None, "live_hourly_df": None,
    "live_city": None, "live_country": None,
    "live_timezone": "auto", "live_place": None,
    "country_options": None, "city_results": [],
    "city_search_country": None, "city_search_query": None,
    "main_navigation": "🏠 Overview"
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

def navigate_to(page_name):
    st.session_state["main_navigation"] = page_name

# ==================================================
# 4. MODEL + LOCATION DATA
# ==================================================
@st.cache_resource
def load_model():
    model_path = "weather_model.json"
    if not os.path.exists(model_path):
        raise FileNotFoundError("weather_model.json was not found in the project root.")
    model = XGBRegressor()
    model.load_model(model_path)
    return model

@st.cache_data(ttl=86400, show_spinner=False)
def get_all_countries():
    """Fetch the complete country list and ISO-2 codes."""
    url = "https://restcountries.com/v3.1/all"
    response = requests.get(
        url, params={"fields": "name,cca2,flag"}, timeout=20
    )
    response.raise_for_status()
    records = []
    for item in response.json():
        name = item.get("name", {}).get("common")
        code = item.get("cca2")
        if name and code:
            records.append({
                "name": name, "code": code,
                "flag": item.get("flag", "🌍")
            })
    return sorted(records, key=lambda x: x["name"].casefold())

@st.cache_data(ttl=900, show_spinner=False)
def search_cities(country_code, city_query):
    """Search Open-Meteo geocoding results restricted to one country."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    response = requests.get(
        url,
        params={
            "name": city_query, "count": 100, "language": "en",
            "format": "json", "countryCode": country_code
        },
        timeout=20
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    cleaned = []
    seen = set()
    for place in results:
        identity = (
            place.get("id"), place.get("name"),
            place.get("admin1"), place.get("latitude"), place.get("longitude")
        )
        if identity in seen:
            continue
        seen.add(identity)
        cleaned.append({
            "name": place.get("name", "Unknown"),
            "admin1": place.get("admin1", ""),
            "admin2": place.get("admin2", ""),
            "country": place.get("country", ""),
            "country_code": place.get("country_code", country_code),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "timezone": place.get("timezone", "auto"),
            "population": place.get("population")
        })
    return cleaned

@st.cache_data(ttl=900, show_spinner=False)
def get_live_weather(latitude, longitude, timezone):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude, "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "is_day,precipitation,rain,cloud_cover,pressure_msl,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m,weather_code"
        ),
        "hourly": "temperature_2m,precipitation_probability,relative_humidity_2m",
        "daily": (
            "temperature_2m_max,temperature_2m_min,precipitation_sum,"
            "precipitation_probability_max,wind_speed_10m_max,uv_index_max,"
            "sunrise,sunset"
        ),
        "timezone": timezone, "forecast_days": 7
    }
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    return response.json()

def weather_description(code):
    descriptions = {
        0:"Clear Sky",1:"Mainly Clear",2:"Partly Cloudy",3:"Overcast",
        45:"Fog",48:"Depositing Rime Fog",51:"Light Drizzle",
        53:"Moderate Drizzle",55:"Dense Drizzle",61:"Slight Rain",
        63:"Moderate Rain",65:"Heavy Rain",71:"Slight Snow",
        73:"Moderate Snow",75:"Heavy Snow",80:"Rain Showers",
        81:"Moderate Rain Showers",82:"Violent Rain Showers",
        95:"Thunderstorm",96:"Thunderstorm with Hail",99:"Heavy Thunderstorm"
    }
    try:
        return descriptions.get(int(code), "Weather conditions unavailable")
    except (TypeError, ValueError):
        return "Weather conditions unavailable"

def style_chart(fig, height=370):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10243d",
        plot_bgcolor="#10243d", font=dict(color="#dcecff", family="Arial"),
        height=height, margin=dict(l=25,r=25,t=55,b=35),
        hovermode="x unified"
    )
    return fig

def show_image(path, label):
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{label} image not found: {path}")

def render_hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True
    )

# ==================================================
# 5. SIDEBAR
# ==================================================
try:
    if os.path.exists("assets/logo.png"):
        st.sidebar.image("assets/logo.png", width=180)
    else:
        st.sidebar.markdown("# 🌦️")
except Exception:
    st.sidebar.markdown("# 🌦️")

st.sidebar.markdown("## WeatherVision AI™")
st.sidebar.caption("GLOBAL LIVE WEATHER & AI PREDICTION SYSTEM")
st.sidebar.markdown("---")
st.sidebar.markdown("### PLATFORM NAVIGATION")
NAV_OPTIONS = [
    "🏠 Overview","🌤️ Live Weather","🤖 AI Predictions",
    "📊 Analytics","📥 Downloads","🧠 Model Insights"
]
if st.session_state["main_navigation"] not in NAV_OPTIONS:
    st.session_state["main_navigation"] = NAV_OPTIONS[0]
page = st.sidebar.radio(
    "Navigate Dashboard", NAV_OPTIONS,
    label_visibility="collapsed", key="main_navigation"
)
st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("🟢 Dashboard Online")
st.sidebar.info("AI Model: XGBoost Regressor")
st.sidebar.info("Weather Provider: Open-Meteo")
st.sidebar.markdown("---")
st.sidebar.markdown("**Predicting Tomorrow.**\n\n**Protecting Today. 🌐**")
st.sidebar.caption("WeatherVision AI™ | Global Climate Intelligence")

# ==================================================
# 6. GLOBAL HEADER
# ==================================================
st.title("🌦️ WeatherVision AI™")
st.subheader("Global Live Weather & AI Prediction System")
st.caption(
    "AI-powered temperature prediction, global live weather monitoring, "
    "forecast intelligence and climate analytics."
)
st.divider()

# ==================================================
# 7. EXECUTIVE OVERVIEW
# ==================================================
if page == "🏠 Overview":
    render_hero(
        "GLOBAL CLIMATE INTELLIGENCE PLATFORM",
        "See the Weather. Understand the Data. Predict with AI.",
        "Explore global weather conditions, monitor forecast patterns and "
        "generate machine-learning temperature predictions from one unified platform."
    )

    st.markdown("### 🌍 Executive Weather Overview")
    st.write(
        "A unified command center for live atmospheric conditions, "
        "weather forecasts and machine-learning insights."
    )

    # Quick live-location snapshot if a location has already been fetched
    if st.session_state["live_weather"] is not None:
        live = st.session_state["live_weather"]["current"]
        city = st.session_state["live_city"] or "Selected location"
        country = st.session_state["live_country"] or ""
        st.markdown(f"#### 📍 Latest monitored location: {city}, {country}")
        q1,q2,q3,q4 = st.columns(4)
        q1.metric("Current Temperature", f'{live.get("temperature_2m","N/A")} °C')
        q2.metric("Feels Like", f'{live.get("apparent_temperature","N/A")} °C')
        q3.metric("Humidity", f'{live.get("relative_humidity_2m","N/A")}%')
        q4.metric("Wind Speed", f'{live.get("wind_speed_10m","N/A")} km/h')
        st.caption("Snapshot from your most recently requested Open-Meteo location.")
    else:
        st.info("No live location selected yet. Open Live Weather to explore any supported city worldwide.")

    st.markdown("### ⚡ Platform Intelligence")
    a,b,c,d = st.columns(4)
    a.metric("AI Algorithm","XGBoost")
    b.metric("Prediction Target","Temperature")
    c.metric("Weather Network","Open-Meteo")
    d.metric("Forecast Horizon","7 Days")

    st.divider()
    st.markdown("### 🚀 Explore Platform Modules")
    m1,m2,m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.markdown("#### 🌤️ Live Weather")
            st.write("Search countries and cities worldwide. Explore current conditions, hourly trends and a 7-day forecast.")
            st.button("Explore Live Weather →",key="overview_live",use_container_width=True,
                      on_click=navigate_to,args=("🌤️ Live Weather",))
    with m2:
        with st.container(border=True):
            st.markdown("#### 🤖 AI Predictions")
            st.write("Upload a compatible weather dataset and generate temperature predictions with your trained XGBoost model.")
            st.button("Run AI Predictions →",key="overview_ai",use_container_width=True,
                      on_click=navigate_to,args=("🤖 AI Predictions",))
    with m3:
        with st.container(border=True):
            st.markdown("#### 📊 Analytics Center")
            st.write("Explore prediction distributions, country comparisons, city patterns and weather-condition analytics.")
            st.button("View Analytics →",key="overview_analytics",use_container_width=True,
                      on_click=navigate_to,args=("📊 Analytics",))

    st.divider()
    st.markdown("### 🧠 Trained Model Performance")
    p1,p2,p3 = st.columns(3)
    p1.metric("Mean Absolute Error","1.51 °C")
    p2.metric("Root Mean Squared Error","2.05 °C")
    p3.metric("R² Score","0.9532")
    st.caption("Reported evaluation metrics from the existing project documentation; not a live API forecast accuracy score.")

    st.markdown("### 🔎 How to Use WeatherVision AI")
    s1,s2,s3,s4 = st.columns(4)
    s1.markdown("**01 · Select Location**\n\nChoose a country and find a city.")
    s2.markdown("**02 · Explore Weather**\n\nReview current conditions and forecasts.")
    s3.markdown("**03 · Run AI Model**\n\nUpload your compatible weather CSV.")
    s4.markdown("**04 · Analyze & Export**\n\nExplore charts and download results.")

    st.divider()
    st.markdown("### 🛡️ Data & Model Transparency")
    st.caption(
        "Live weather and forecast information is provided by Open-Meteo and is model-based, "
        "not a direct reading from a local weather station. The XGBoost model currently "
        "generates predictions from uploaded datasets; it is not yet connected to live API inputs."
    )

# ==================================================
# 8. LIVE WEATHER + COUNTRY/CITY SEARCH
# ==================================================
elif page == "🌤️ Live Weather":
    render_hero(
        "WORLDWIDE WEATHER EXPLORER",
        "Live Weather Intelligence",
        "Choose a country, search for a city and explore current atmospheric conditions, "
        "hourly weather trends and a 7-day forecast."
    )

    st.markdown("### 🌐 Select Your Location")
    st.caption("Step 1: choose a country. Step 2: search for a city within that country. Step 3: select a matching location.")

    try:
        with st.spinner("Loading worldwide country directory..."):
            countries = get_all_countries()
        if not countries:
            raise ValueError("The country directory returned no results.")
        st.session_state["country_options"] = countries
    except Exception as e:
        countries = st.session_state.get("country_options") or []
        st.error(f"Unable to load the complete country directory: {e}")
        st.caption("Please retry when the country directory service is available.")

    if countries:
        country_lookup = {f'{c["flag"]}  {c["name"]}': c for c in countries}
        country_labels = list(country_lookup.keys())
        default_country_label = next(
            (label for label, item in country_lookup.items() if item["code"] == "PK"),
            country_labels[0]
        )
        saved_country = st.session_state.get("live_country")
        if saved_country:
            default_country_label = next(
                (label for label,item in country_lookup.items()
                 if item["name"] == saved_country),
                default_country_label
            )

        country_label = st.selectbox(
            "1. Select Country",
            country_labels,
            index=country_labels.index(default_country_label),
            key="global_country_selector",
            help="The directory includes countries and territories returned by the country data provider."
        )
        selected_country = country_lookup[country_label]

        left,right = st.columns([2,1])
        with left:
            city_query = st.text_input(
                "2. Search City",
                placeholder="Start typing a city name, e.g. Lahore, London, Dubai...",
                key="global_city_query"
            )
        with right:
            st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
            search_clicked = st.button(
                "🔎 Find Matching Cities",key="find_global_cities",
                use_container_width=True
            )

        if search_clicked:
            if not city_query.strip():
                st.warning("Please enter at least two characters of a city name.")
                st.session_state["city_results"] = []
            elif len(city_query.strip()) < 2:
                st.warning("Please enter at least two characters of a city name.")
                st.session_state["city_results"] = []
            else:
                try:
                    with st.spinner(f'Searching {selected_country["name"]}...'):
                        matches = search_cities(selected_country["code"],city_query.strip())
                    st.session_state["city_results"] = matches
                    st.session_state["city_search_country"] = selected_country["code"]
                    st.session_state["city_search_query"] = city_query.strip()
                    if not matches:
                        st.warning(
                            f'No matching city found in {selected_country["name"]}. '
                            "Try another spelling or a nearby larger city."
                        )
                except requests.exceptions.RequestException as e:
                    st.error(f"City search service connection error: {e}")
                except Exception as e:
                    st.error(f"Unable to search cities: {e}")

        # Clear suggestions automatically when country changes
        if st.session_state.get("city_search_country") not in (None,selected_country["code"]):
            st.session_state["city_results"] = []
            st.session_state["city_search_country"] = selected_country["code"]

        city_results = st.session_state.get("city_results",[])
        if city_results and st.session_state.get("city_search_country") == selected_country["code"]:
            def city_label(place):
                admin = place.get("admin1") or place.get("admin2") or ""
                suffix = f", {admin}" if admin and admin.casefold()!=place["name"].casefold() else ""
                return f'{place["name"]}{suffix} · {place["country"]}'
            st.markdown("#### 📍 Matching City Suggestions")
            selected_place = st.selectbox(
                "3. Select the correct city/location",
                city_results,
                format_func=city_label,
                key=f'city_suggestion_{selected_country["code"]}_{st.session_state.get("city_search_query","").strip().lower().replace(" ","_")}_{len(city_results)}',
                help="Choose the city with the correct state or province when multiple matches appear."
            )
            if selected_place:
                detail = selected_place.get("admin1") or selected_place.get("admin2") or "Administrative area not provided"
                st.caption(
                    f'Location: {selected_place["name"]} · {detail} · '
                    f'{selected_place["country"]} · '
                    f'Time zone: {selected_place.get("timezone","auto")}'
                )
                if st.button("🌤️ Get Live Weather",key="fetch_live_weather",use_container_width=True):
                    try:
                        with st.spinner("Fetching current conditions and 7-day forecast..."):
                            weather = get_live_weather(
                                selected_place["latitude"],
                                selected_place["longitude"],
                                selected_place.get("timezone","auto")
                            )
                        if "current" not in weather or "daily" not in weather:
                            raise ValueError("Weather provider returned incomplete data.")
                        st.session_state["live_weather"] = weather
                        st.session_state["live_city"] = selected_place["name"]
                        st.session_state["live_country"] = selected_place["country"]
                        st.session_state["live_timezone"] = selected_place.get("timezone","auto")
                        st.session_state["live_place"] = selected_place
                        st.success("Weather data successfully loaded.")
                    except requests.exceptions.RequestException as e:
                        st.error(f"Weather service connection error: {e}")
                    except Exception as e:
                        st.error(f"Unable to fetch weather: {e}")
        else:
            st.info("Enter a city name and select **Find Matching Cities** to see suggestions for your selected country.")

    weather_data = st.session_state["live_weather"]
    if weather_data is not None:
        current = weather_data["current"]
        daily = weather_data["daily"]
        hourly = weather_data.get("hourly",{})
        selected_city = st.session_state["live_city"] or "Selected City"
        selected_country_name = st.session_state["live_country"] or ""

        st.divider()
        st.markdown(f"### 📍 {selected_city}, {selected_country_name}")
        st.caption(
            f'Weather condition: {weather_description(current.get("weather_code"))} · '
            f'Local data time: {current.get("time","Unavailable")} · '
            f'Time zone: {weather_data.get("timezone","Unavailable")}'
        )

        st.markdown("### 🌡️ Current Weather Snapshot")
        w1,w2,w3,w4 = st.columns(4)
        w1.metric("Temperature",f'{current.get("temperature_2m","N/A")} °C')
        w2.metric("Feels Like",f'{current.get("apparent_temperature","N/A")} °C')
        w3.metric("Humidity",f'{current.get("relative_humidity_2m","N/A")}%')
        w4.metric("Wind Speed",f'{current.get("wind_speed_10m","N/A")} km/h')
        w5,w6,w7,w8 = st.columns(4)
        w5.metric("Precipitation",f'{current.get("precipitation","N/A")} mm')
        w6.metric("Rain",f'{current.get("rain","N/A")} mm')
        w7.metric("Cloud Cover",f'{current.get("cloud_cover","N/A")}%')
        w8.metric("Pressure",f'{current.get("pressure_msl","N/A")} hPa')

        st.markdown("### 🌬️ Atmospheric Conditions")
        a1,a2,a3,a4 = st.columns(4)
        a1.metric("Wind Direction",f'{current.get("wind_direction_10m","N/A")}°')
        a2.metric("Wind Gusts",f'{current.get("wind_gusts_10m","N/A")} km/h')
        a3.metric("Day / Night","Day" if current.get("is_day")==1 else "Night")
        a4.metric("Condition",weather_description(current.get("weather_code")))

        st.divider()
        st.markdown("### ⏱️ Next 24 Hours")
        if all(k in hourly for k in ["time","temperature_2m","precipitation_probability","relative_humidity_2m"]):
            hourly_df = pd.DataFrame({
                "Time":hourly["time"],
                "Temperature (°C)":hourly["temperature_2m"],
                "Rain Probability (%)":hourly["precipitation_probability"],
                "Humidity (%)":hourly["relative_humidity_2m"]
            }).head(24)
            hourly_df["Time"] = pd.to_datetime(hourly_df["Time"])
            st.session_state["live_hourly_df"] = hourly_df
            temp_fig = px.line(hourly_df,x="Time",y="Temperature (°C)",markers=True,title="Hourly Temperature Forecast")
            temp_fig.update_traces(line=dict(color="#29d4e8",width=3))
            style_chart(temp_fig)
            st.plotly_chart(temp_fig,use_container_width=True)
            h1,h2 = st.columns(2)
            rain_fig = px.bar(hourly_df,x="Time",y="Rain Probability (%)",title="Hourly Rain Probability")
            rain_fig.update_traces(marker_color="#168bff")
            style_chart(rain_fig)
            h1.plotly_chart(rain_fig,use_container_width=True)
            humidity_fig = px.area(hourly_df,x="Time",y="Humidity (%)",title="Hourly Humidity Trend")
            humidity_fig.update_traces(line_color="#29d4e8")
            style_chart(humidity_fig)
            h2.plotly_chart(humidity_fig,use_container_width=True)
        else:
            st.info("Hourly forecast details are not available for this response.")

        st.divider()
        st.markdown("### 📅 7-Day Weather Forecast")
        required_daily = [
            "time","temperature_2m_max","temperature_2m_min","precipitation_sum",
            "precipitation_probability_max","wind_speed_10m_max","uv_index_max",
            "sunrise","sunset"
        ]
        if all(k in daily for k in required_daily):
            forecast_df = pd.DataFrame({
                "Date":daily["time"],
                "Maximum Temperature (°C)":daily["temperature_2m_max"],
                "Minimum Temperature (°C)":daily["temperature_2m_min"],
                "Rainfall (mm)":daily["precipitation_sum"],
                "Rain Probability (%)":daily["precipitation_probability_max"],
                "Maximum Wind (km/h)":daily["wind_speed_10m_max"],
                "UV Index":daily["uv_index_max"],
                "Sunrise":daily["sunrise"],"Sunset":daily["sunset"]
            })
            st.session_state["live_forecast_df"] = forecast_df.copy()
            display_forecast = forecast_df.copy()
            display_forecast["Date"] = pd.to_datetime(display_forecast["Date"]).dt.strftime("%a, %d %b")
            st.dataframe(display_forecast,use_container_width=True,hide_index=True)
            forecast_fig = px.line(
                display_forecast,x="Date",
                y=["Maximum Temperature (°C)","Minimum Temperature (°C)"],
                markers=True,title="7-Day Temperature Outlook"
            )
            style_chart(forecast_fig)
            st.plotly_chart(forecast_fig,use_container_width=True)
            r1,r2 = st.columns(2)
            rain_fig = px.bar(display_forecast,x="Date",y="Rainfall (mm)",title="7-Day Precipitation Outlook")
            rain_fig.update_traces(marker_color="#168bff")
            style_chart(rain_fig)
            r1.plotly_chart(rain_fig,use_container_width=True)
            uv_fig = px.bar(display_forecast,x="Date",y="UV Index",title="Daily Maximum UV Index")
            uv_fig.update_traces(marker_color="#29d4e8")
            style_chart(uv_fig)
            r2.plotly_chart(uv_fig,use_container_width=True)
            sunrise,sunset = st.columns(2)
            sunrise.metric("Today's Sunrise",str(daily["sunrise"][0]).split("T")[-1])
            sunset.metric("Today's Sunset",str(daily["sunset"][0]).split("T")[-1])
            st.download_button(
                "📥 Download 7-Day Weather Forecast",
                data=forecast_df.to_csv(index=False),
                file_name="weather_forecast.csv",mime="text/csv",
                use_container_width=True,key="download_live_forecast"
            )
        else:
            st.warning("The weather provider returned incomplete daily forecast fields.")

        st.caption(
            "Weather data: Open-Meteo. Current conditions are model-based estimates, "
            "not direct observations from a local weather station. Data refresh is cached for up to 15 minutes."
        )

# ==================================================
# 9. AI PREDICTIONS
# ==================================================
elif page == "🤖 AI Predictions":
    st.markdown("## 🤖 XGBoost Temperature Prediction")
    st.caption("Upload your weather CSV dataset to generate temperature predictions using the existing trained model.")
    uploaded_file = st.file_uploader("Choose your Weather CSV Dataset",type=["csv"],key="prediction_upload")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if df.empty:
                st.warning("The uploaded CSV file is empty.")
            else:
                model = load_model()
                required_features = model.get_booster().feature_names
                if not required_features:
                    raise ValueError("The model does not expose feature names. Verify the trained model.")
                missing = [f for f in required_features if f not in df.columns]
                if missing:
                    st.error("Missing required model features: "+", ".join(missing))
                else:
                    X = df[required_features].copy()
                    for col in ["country","location_name","condition_text","wind_direction"]:
                        if col in X.columns:
                            X[col] = X[col].astype("category")
                    predictions = model.predict(X)
                    df["predicted_temperature_celsius"] = predictions
                    st.session_state["prediction_df"] = df.copy()
                    st.success("Temperature predictions generated successfully!")

                    st.markdown("### 📋 Dataset Overview")
                    c1,c2,c3,c4 = st.columns(4)
                    c1.metric("Observations",len(df))
                    c2.metric("Dataset Columns",len(df.columns))
                    c3.metric("Model Features",len(required_features))
                    c4.metric("Predictions",len(predictions))
                    with st.expander("View Dataset Preview"):
                        st.dataframe(df.head(),use_container_width=True)

                    st.divider()
                    st.markdown("### 🌍 Country & City Explorer")
                    if "country" in df.columns and "location_name" in df.columns:
                        country_col,city_col = st.columns(2)
                        countries_df = sorted(df["country"].dropna().astype(str).unique().tolist())
                        if countries_df:
                            with country_col:
                                selected_country = st.selectbox("Select Country",countries_df,key="prediction_country")
                            country_df = df[df["country"].astype(str)==selected_country].copy()
                            cities = sorted(country_df["location_name"].dropna().astype(str).unique().tolist())
                            if cities:
                                with city_col:
                                    selected_city = st.selectbox("Select City",cities,key="prediction_city")
                                filtered_df = country_df[country_df["location_name"].astype(str)==selected_city].copy()
                            else:
                                selected_city="No locations"; filtered_df=country_df.copy()
                                st.warning("No city/location values exist for this country.")
                        else:
                            selected_country="All Countries"; selected_city="All Locations"; filtered_df=df.copy()
                            st.warning("No country values found. Showing all records.")
                    else:
                        st.warning("Country or location_name column is missing. Showing all records.")
                        filtered_df=df.copy(); selected_country="All Countries"; selected_city="All Locations"

                    if not filtered_df.empty:
                        values = pd.to_numeric(filtered_df["predicted_temperature_celsius"],errors="coerce").dropna()
                        if not values.empty:
                            avg_temp,max_temp,min_temp = float(values.mean()),float(values.max()),float(values.min())
                            st.markdown(f"### 📍 {selected_city}, {selected_country}")
                            k1,k2,k3,k4 = st.columns(4)
                            k1.metric("Average Temperature",f"{avg_temp:.2f} °C")
                            k2.metric("Maximum Temperature",f"{max_temp:.2f} °C")
                            k3.metric("Minimum Temperature",f"{min_temp:.2f} °C")
                            k4.metric("Total Records",len(filtered_df))
                            low=min(-10,min_temp-5); high=max(50,max_temp+5)
                            gauge=go.Figure(go.Indicator(
                                mode="gauge+number",value=avg_temp,
                                number={"suffix":" °C","font":{"color":"white","size":38}},
                                title={"text":"AVERAGE PREDICTED TEMPERATURE"},
                                gauge={"axis":{"range":[low,high]},"bar":{"color":"#29d4e8"},"bgcolor":"#10243d"}
                            ))
                            style_chart(gauge,330)
                            st.plotly_chart(gauge,use_container_width=True)
                            chart_df=filtered_df.reset_index(drop=True).copy()
                            chart_df["Record"]=range(1,len(chart_df)+1)
                            trend=px.line(chart_df,x="Record",y="predicted_temperature_celsius",markers=True,title="Predicted Temperature Trend")
                            trend.update_traces(line=dict(color="#29d4e8",width=3)); style_chart(trend)
                            st.plotly_chart(trend,use_container_width=True)
                            hist=px.histogram(filtered_df,x="predicted_temperature_celsius",nbins=25,title="Predicted Temperature Distribution")
                            hist.update_traces(marker_color="#168bff"); style_chart(hist)
                            st.plotly_chart(hist,use_container_width=True)
                            if "condition_text" in filtered_df.columns:
                                counts=filtered_df["condition_text"].fillna("Unknown").astype(str).value_counts().rename_axis("Weather Condition").reset_index(name="Records")
                                pie=px.pie(counts,names="Weather Condition",values="Records",hole=.55,title="Weather Conditions Breakdown")
                                style_chart(pie); st.plotly_chart(pie,use_container_width=True)
                            st.markdown("### 📋 Prediction Results")
                            st.dataframe(filtered_df.head(30),use_container_width=True)
                            st.download_button("📥 Download Selected Location Predictions",data=filtered_df.to_csv(index=False),file_name="weather_location_predictions.csv",mime="text/csv",use_container_width=True,key="download_location_predictions")
                        else:
                            st.warning("Predicted temperature values are not numeric or are empty.")
                    else:
                        st.warning("No prediction records found for this location.")
                    st.divider()
                    st.markdown("### 📥 Complete Dataset Predictions")
                    st.dataframe(df.head(20),use_container_width=True)
                    st.download_button("📥 Download All Predictions",data=df.to_csv(index=False),file_name="weather_predictions.csv",mime="text/csv",use_container_width=True,key="download_all_predictions")
        except Exception as error:
            st.error(f"Prediction Error: {error}")
            st.warning("Verify that the uploaded CSV contains all required model features and compatible data types.")
    else:
        st.info("Upload your weather CSV dataset to start XGBoost predictions.")
        st.markdown("### Model Information")
        st.write("Algorithm: XGBoost Regressor")
        st.write("Task: Temperature Prediction")
        st.write("Model File: weather_model.json")
        st.write("Input: Original weather dataset")

# ==================================================
# 10. ANALYTICS
# ==================================================
elif page == "📊 Analytics":
    st.markdown("## 📊 Weather Analytics Center")
    df = st.session_state["prediction_df"]
    if df is None:
        st.info("Please visit AI Predictions and upload your CSV dataset before viewing prediction analytics.")
    elif "predicted_temperature_celsius" not in df.columns:
        st.warning("Prediction column is missing. Please regenerate predictions.")
    else:
        st.success("Prediction dataset is available for analytics.")
        values=pd.to_numeric(df["predicted_temperature_celsius"],errors="coerce").dropna()
        if values.empty:
            st.warning("No valid numeric prediction values are available.")
        else:
            c1,c2,c3=st.columns(3)
            c1.metric("Average",f"{values.mean():.2f} °C")
            c2.metric("Maximum",f"{values.max():.2f} °C")
            c3.metric("Minimum",f"{values.min():.2f} °C")
            trend_df=df.reset_index(drop=True).copy(); trend_df["Record"]=range(1,len(trend_df)+1)
            fig=px.line(trend_df,x="Record",y="predicted_temperature_celsius",title="Temperature Prediction Across Dataset")
            fig.update_traces(line=dict(color="#29d4e8",width=2)); style_chart(fig)
            st.plotly_chart(fig,use_container_width=True)
            hist=px.histogram(df,x="predicted_temperature_celsius",nbins=30,title="Temperature Distribution")
            hist.update_traces(marker_color="#168bff"); style_chart(hist)
            st.plotly_chart(hist,use_container_width=True)
            if "country" in df.columns:
                country_data=(df.dropna(subset=["country"]).groupby("country",as_index=False)["predicted_temperature_celsius"].mean().sort_values("predicted_temperature_celsius",ascending=False))
                if not country_data.empty:
                    country_fig=px.bar(country_data,x="country",y="predicted_temperature_celsius",title="Average Predicted Temperature by Country",labels={"predicted_temperature_celsius":"Average Temperature (°C)"})
                    country_fig.update_traces(marker_color="#168bff"); style_chart(country_fig)
                    st.plotly_chart(country_fig,use_container_width=True)
            if "location_name" in df.columns and "country" in df.columns:
                city_data=(df.dropna(subset=["country","location_name"]).groupby(["country","location_name"],as_index=False)["predicted_temperature_celsius"].mean().sort_values("predicted_temperature_celsius",ascending=False).head(20))
                if not city_data.empty:
                    city_data["Location"]=city_data["location_name"].astype(str)+", "+city_data["country"].astype(str)
                    city_fig=px.bar(city_data,x="Location",y="predicted_temperature_celsius",title="Top 20 City Average Predictions")
                    city_fig.update_traces(marker_color="#29d4e8"); style_chart(city_fig,450)
                    st.plotly_chart(city_fig,use_container_width=True)
            if "condition_text" in df.columns:
                conditions=df["condition_text"].fillna("Unknown").astype(str).value_counts().rename_axis("Condition").reset_index(name="Records")
                condition_fig=px.pie(conditions,names="Condition",values="Records",hole=.5,title="Weather Condition Distribution")
                style_chart(condition_fig); st.plotly_chart(condition_fig,use_container_width=True)

# ==================================================
# 11. DOWNLOADS
# ==================================================
elif page == "📥 Downloads":
    st.markdown("## 📥 Data Export Center")
    st.caption("Download generated AI predictions and live weather reports.")
    prediction_df=st.session_state["prediction_df"]
    forecast_df=st.session_state["live_forecast_df"]
    st.markdown("### 🤖 AI Prediction Downloads")
    if prediction_df is not None:
        st.success("Prediction results are available.")
        st.metric("Available Prediction Records",len(prediction_df))
        st.download_button("📥 Download Complete Prediction Dataset",data=prediction_df.to_csv(index=False),file_name="weather_predictions.csv",mime="text/csv",use_container_width=True,key="downloads_all_predictions")
    else:
        st.info("No prediction dataset available. Upload a CSV from AI Predictions first.")
    st.divider()
    st.markdown("### 🌤️ Live Weather Downloads")
    if forecast_df is not None:
        st.success("Live weather forecast is available.")
        st.download_button("📥 Download 7-Day Weather Forecast",data=forecast_df.to_csv(index=False),file_name="live_weather_forecast.csv",mime="text/csv",use_container_width=True,key="downloads_live_forecast")
    else:
        st.info("Fetch a city forecast from Live Weather first.")

# ==================================================
# 12. MODEL INSIGHTS
# ==================================================
elif page == "🧠 Model Insights":
    st.markdown("## 🧠 Model Intelligence & Insights")
    st.caption("Visualizations generated during model development.")
    st.markdown("### 📊 Model Performance")
    c1,c2,c3=st.columns(3)
    c1.metric("MAE","1.51 °C"); c2.metric("RMSE","2.05 °C"); c3.metric("R² Score","0.9532")
    st.caption("Performance figures reported in the project's documentation.")
    st.divider()
    st.markdown("### 🎯 Feature Importance"); show_image("assets/feature_importance.png","Feature importance")
    st.divider()
    st.markdown("### 🔗 Correlation Heatmap"); show_image("assets/correlation_heatmap.png","Correlation heatmap")
    st.divider()
    st.markdown("### 📈 Actual vs Predicted"); show_image("assets/actual_vs_predicted.png","Actual vs predicted")
    st.divider()
    st.markdown("### 🌡️ Temperature Distribution"); show_image("assets/temperature_distribution.png","Temperature distribution")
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
# 13. FOOTER
# ==================================================
st.divider()
st.markdown("### 🌦️ WeatherVision AI™")
st.caption("Global Live Weather & AI Temperature Prediction System")
st.caption("Powered by XGBoost • Streamlit • Plotly • Open-Meteo")
st.caption(
    "Weather data provided by Open-Meteo. Current conditions are model-based "
    "weather data, not direct local-station observations."
)
st.caption("Predicting Tomorrow. Protecting Today.")
