"""Forecast -> Alert -> Weather Report agents. Run: python agents.py"""
import json
import os
from datetime import datetime
from typing import TypedDict

from dotenv import load_dotenv
from prompt_toolkit import prompt
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from pipeline import alerts, forecast

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class State(TypedDict, total=False):
    summary: dict
    alerts: list
    report: str


def log(agent, status, detail=""):
    entry = {"time": datetime.now().isoformat(timespec="seconds"),
             "agent": agent, "status": status, "detail": detail}
    with open("agent_log.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def forecast_agent(state: State):
    f = forecast()
    summary = {c: {"min": round(float(f[c].min()), 1), "max": round(float(f[c].max()), 1)}
               for c in f.columns if c != "wind_direction"}
    log("forecast", "ok")
    return {"summary": summary, "alerts": alerts(f)}


def alert_agent(state: State):
    found = state["alerts"] or ["No hazards expected in the next 24 hours."]
    log("alert", "ok", f"{len(state['alerts'])} alert(s)")
    return {"alerts": found}


def report_agent(state: State):
    prompt = (
        "Write a short news-style weather report for Sukkur, Pakistan, for the next 24 hours. "
        "Use only the numbers and alerts below and do not invent anything. Under 150 words. "
        "Units: temperature C, wind speed km/h, precipitation mm, humidity and rain probability %, "
        "AQI is US AQI. Only min and max are given, so do not say when they happen.\n"
        f"Forecast ranges: {json.dumps(state['summary'])}\nAlerts: {state['alerts']}"
    )
    try:
        report = ChatGroq(model=MODEL, temperature=0.3, max_retries=2).invoke(prompt).content
        log("report", "ok")
    except Exception as error:
        log("report", "failed", str(error))
        report = "Report unavailable. " + " ".join(state["alerts"])
    return {"report": report}


graph = StateGraph(State)
graph.add_node("forecast_agent", forecast_agent)
graph.add_node("alert_agent", alert_agent)
graph.add_node("report_agent", report_agent)
graph.add_edge(START, "forecast_agent")
graph.add_edge("forecast_agent", "alert_agent")
graph.add_edge("alert_agent", "report_agent")
graph.add_edge("report_agent", END)
workflow = graph.compile()


if __name__ == "__main__":
    result = workflow.invoke({})
    print("\n".join(result["alerts"]))
    print()
    print(result["report"])