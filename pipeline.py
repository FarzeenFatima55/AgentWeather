"""AgentWeather Sukkur: fetch data, train, forecast. Run: python pipeline.py"""
from datetime import date, timedelta
import joblib
import time
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

LOC = {"latitude": 27.7052, "longitude": 68.8574, "timezone": "Asia/Karachi"}
WEATHER_HISTORY = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_LIVE = "https://api.open-meteo.com/v1/forecast"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
W_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,surface_pressure,cloud_cover"
A_VARS = "us_aqi,pm2_5,pm10,uv_index"
TARGETS = ["us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m", "uv_index", "wind_u", "wind_v"]
HORIZONS = range(1, 25)


def get(url, variables, **params):
    for attempt in range(4):
        try:
            r = requests.get(url, params={**LOC, "hourly": variables, **params}, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            print(f"API request failed, retrying ({attempt + 1}/3)")
            time.sleep(30 * (attempt + 1))
    df = pd.DataFrame(r.json()["hourly"])
    return df.assign(time=pd.to_datetime(df["time"])).set_index("time")


def load(live=False):
    if live:
        params = {"past_days": 7, "forecast_days": 1}
        df = get(WEATHER_LIVE, W_VARS, **params).join(get(AIR, A_VARS, **params))
        now = pd.Timestamp.now(tz=LOC["timezone"]).tz_localize(None)
        df = df[df.index <= now]
    else:
        params = {"start_date": "2022-09-01", "end_date": str(date.today() - timedelta(days=2))}
        df = get(WEATHER_HISTORY, W_VARS, **params).join(get(AIR, A_VARS, **params))
    df = df.astype(float).interpolate(limit=6, limit_area="inside")
    # Direction is circular (359 is next to 0), so model it as two components
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = df["wind_speed_10m"] * np.sin(rad)
    df["wind_v"] = df["wind_speed_10m"] * np.cos(rad)
    return df.drop(columns="wind_direction_10m")


def features(df, target, h):
    """Only information known at forecast time, plus the clock time being predicted."""
    X = df.copy()
    for lag in (1, 3, 24):
        X[f"lag{lag}"] = df[target].shift(lag)
    X["mean24"] = df[target].rolling(24).mean()
    X["naive"] = df[target].shift(24 - h)  # same hour on the previous day
    when = df.index + pd.Timedelta(hours=h)
    X["hour"], X["dayofyear"], X["h"] = when.hour, when.dayofyear, h
    return X


def dataset(df, target):
    parts = [features(df, target, h).assign(y=df[target].shift(-h)) for h in HORIZONS]
    return pd.concat(parts).dropna(subset=["y", "naive"]).sort_index()


def score(y, p):
    return {"rmse": mean_squared_error(y, p) ** 0.5, "mae": mean_absolute_error(y, p), "r2": r2_score(y, p)}


def train():
    df = load()
    cut = df.index.max() - pd.Timedelta(days=90)
    models, report = {}, []
    for target in TARGETS:
        data = dataset(df, target)
        tr = data[data.index < cut - pd.Timedelta(hours=24)]  # gap stops leakage
        te = data[data.index >= cut]
        model = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=42)
        model.fit(tr.drop(columns="y"), tr["y"])
        ml = score(te["y"], model.predict(te.drop(columns="y")))
        naive = score(te["y"], te["naive"])
        use_model = ml["rmse"] < naive["rmse"]
        models[target] = model if use_model else None
        if use_model:
         model.fit(data.drop(columns="y"), data["y"])
        report.append({"target": target, **ml, "naive_rmse": naive["rmse"], "used": "model" if use_model else "naive"})

    data = dataset(df, "precipitation")
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42)
    clf.fit(data.drop(columns="y"), data["y"] > 0.1)
    models["rain"] = clf
    joblib.dump(models, "models.joblib")
    table = pd.DataFrame(report).round(3)
    table.to_csv("metrics.csv", index=False)
    print(table.to_string(index=False))


def forecast():
    models, df = joblib.load("models.joblib"), load(live=True)
    last = df.index.max()
    out = pd.DataFrame(index=pd.DatetimeIndex([last + pd.Timedelta(hours=h) for h in HORIZONS], name="time"))
    for target in TARGETS:
        X = pd.concat([features(df, target, h).iloc[[-1]] for h in HORIZONS])
        out[target] = X["naive"].values if models[target] is None else models[target].predict(X)
        if target == "precipitation":
            out["rain_probability"] = models["rain"].predict_proba(X)[:, 1] * 100
    out["wind_speed"] = np.hypot(out["wind_u"], out["wind_v"])
    out["wind_direction"] = np.rad2deg(np.arctan2(out["wind_u"], out["wind_v"])) % 360
    for col in ("us_aqi", "precipitation", "uv_index"):
        out[col] = out[col].clip(lower=0)
    out["relative_humidity_2m"] = out["relative_humidity_2m"].clip(0, 100)
    return out.drop(columns=["wind_u", "wind_v"])


def alerts(f):
    rules = [("us_aqi", 150, "Unhealthy air: limit outdoor activity"),
             ("temperature_2m", 45, "Extreme heat: stay indoors and drink water"),
             ("uv_index", 8, "Very high UV: cover up and avoid midday sun"),
             ("precipitation", 10, "Heavy rain: watch for waterlogging"),
             ("wind_speed", 40, "Strong wind: secure loose objects")]
    return [f"{msg} (from {f.index[f[c] >= limit][0]:%a %H:%M})" for c, limit, msg in rules if (f[c] >= limit).any()]


if __name__ == "__main__":
    train()
    print(forecast().round(1).to_string())
