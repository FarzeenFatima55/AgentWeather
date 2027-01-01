"""Drift agent: monitor data and model performance, retrain if needed. Run: python drift.py"""
import json
from datetime import datetime
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents import log
from pipeline import TARGETS, dataset, load, train

DATA_COLUMNS = ["us_aqi", "temperature_2m", "relative_humidity_2m", "uv_index", "wind_speed_10m"]


class State(TypedDict, total=False):
    data_drift: dict
    degraded: dict


def psi(old, new):
    """Population Stability Index. Above 0.2 means the distribution has shifted."""
    edges = np.unique(np.quantile(old, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.clip(np.histogram(old, edges)[0] / len(old), 1e-4, None)
    b = np.clip(np.histogram(new, edges)[0] / len(new), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def monitor(state: State):
    df, models = load(), joblib.load("models.joblib")
    end = df.index.max()

    # Compare with the same season last year, so normal seasonal change is not flagged
    recent = df[df.index > end - pd.Timedelta(days=30)]
    year = pd.Timedelta(days=365)
    before = df[(df.index > end - year - pd.Timedelta(days=30)) & (df.index <= end - year)]
    drifted = {}
    for column in DATA_COLUMNS:
        value = psi(before[column].dropna(), recent[column].dropna())
        if value > 0.2:
            drifted[column] = round(value, 2)

    baseline = pd.read_csv("metrics.csv").set_index("target")["rmse"]
    degraded = {}
    for target in TARGETS:
        if models[target] is None:
            continue
        data = dataset(df, target)
        when = data.index + pd.to_timedelta(data["h"], unit="h")
        data = data[when > end - pd.Timedelta(days=14)]
        error = models[target].predict(data.drop(columns="y")) - data["y"]
        rmse = float(np.sqrt(np.mean(error ** 2)))
        if rmse > 1.5 * baseline[target]:
            degraded[target] = round(rmse, 2)

    event = {"time": datetime.now().isoformat(timespec="seconds"),
             "data_drift": drifted, "degraded_models": degraded}
    with open("drift_log.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")
    log("drift", "ok", f"data drift: {len(drifted)}, degraded models: {len(degraded)}")
    return {"data_drift": drifted, "degraded": degraded}


def retrain(state: State):
    try:
        train()
        log("drift", "ok", "models retrained")
    except Exception as error:
        log("drift", "failed", str(error))
        raise
    return {}


graph = StateGraph(State)
graph.add_node("monitor", monitor)
graph.add_node("retrain", retrain)
graph.add_edge(START, "monitor")
graph.add_conditional_edges("monitor", lambda s: "retrain" if s["degraded"] else END, ["retrain", END])
graph.add_edge("retrain", END)
drift_workflow = graph.compile()


if __name__ == "__main__":
    result = drift_workflow.invoke({})
    print("Data drift:", result["data_drift"] or "none")
    print("Degraded models:", result["degraded"] or "none")