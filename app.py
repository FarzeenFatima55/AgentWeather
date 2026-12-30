import pandas as pd
import streamlit as st
from pipeline import alerts, forecast

st.set_page_config(page_title="AgentWeather Sukkur", page_icon="🌦️", layout="wide")
st.title("🌦️ AgentWeather Sukkur")
st.caption("24-hour forecast. Air quality comes from a regional atmospheric model, not a local sensor.")


@st.cache_data(ttl=3600)
def cached_forecast():
    return forecast()


try:
    f = cached_forecast()
except FileNotFoundError:
    st.error("No trained model yet. Run: python pipeline.py")
    st.stop()

for message in alerts(f):
    st.warning(message)

labels = {"us_aqi": "Air quality (US AQI)", "temperature_2m": "Temperature (°C)",
          "rain_probability": "Rain probability (%)", "precipitation": "Precipitation (mm)",
          "relative_humidity_2m": "Humidity (%)", "uv_index": "UV index",
          "wind_speed": "Wind speed (km/h)", "wind_direction": "Wind direction (° from north)"}
cols = st.columns(2)
for i, (key, label) in enumerate(labels.items()):
    cols[i % 2].subheader(label)
    cols[i % 2].line_chart(f[key])

st.subheader("Model accuracy on the last 90 days")
st.dataframe(pd.read_csv("metrics.csv"), hide_index=True)
