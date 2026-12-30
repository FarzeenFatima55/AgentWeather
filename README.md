# AgentWeather Sukkur

24-hour weather and air-quality forecasting for Sukkur, Pakistan.

## Run
    pip install -r requirements.txt
    python pipeline.py      # download data, train, print a forecast
    streamlit run app.py    # dashboard

Data: Open-Meteo (no API key needed). Air quality is modelled (CAMS), not measured in Sukkur.

## Next phases
- Hopsworks feature store and model registry
- GitHub Actions: hourly ingestion, daily training
- LangGraph agents (forecast, alert, report with Groq, drift)
- SHAP explanations
- SARIMAX and TensorFlow models for comparison
