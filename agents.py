"""Multi-agent orchestration with LangGraph + Gemini.

Graph:  sensor_monitor -> anomaly_analyst -> (healthy? -> healthy_report -> END)
                                          -> failure_predictor -> maintenance_advisor -> END
"""
import os
from typing import TypedDict

import pandas as pd
from langgraph.graph import StateGraph, END

from data_generator import SENSORS
from ml_models import MaintenanceModels


class MaintState(TypedDict, total=False):
    equipment_id: int
    history: pd.DataFrame
    sensor_report: dict
    anomaly_report: dict
    prediction: dict
    recommendation: str
    final_report: str


class GeminiClient:
    """Thin wrapper; falls back to deterministic text when no API key / API error."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.enabled = bool(key)
        self.client = None
        if self.enabled:
            from google import genai
            self.client = genai.Client(api_key=key)

    def generate(self, prompt: str, fallback: str) -> str:
        if not self.enabled:
            return fallback
        try:
            resp = self.client.models.generate_content(model=self.model, contents=prompt)
            return (resp.text or fallback).strip()
        except Exception as e:  # network / quota / safety
            return f"{fallback}\n\n_(LLM unavailable, showing rule-based output: {e})_"


GUARDRAIL = (
    "You are a reliability engineer assistant. Use ONLY the data provided below. "
    "Do not invent sensor values, part numbers or statistics. If the data is insufficient, say so. "
    "Be concise.\n\n"
)


def risk_level(p: float) -> str:
    return "CRITICAL" if p >= 0.7 else "HIGH" if p >= 0.4 else "MEDIUM" if p >= 0.15 else "LOW"


class MaintenanceAgentSystem:
    def __init__(self, models: MaintenanceModels, llm: GeminiClient):
        self.models, self.llm = models, llm
        self.graph = self._build()

    # ---------------- agents (graph nodes) ----------------
    def sensor_monitor(self, state: MaintState) -> dict:
        h, base = state["history"], self.models.baseline
        recent = h.tail(10)[SENSORS].mean()
        z = {s: float((recent[s] - base["mean"][s]) / base["std"][s]) for s in SENSORS}
        flagged = [s for s, v in z.items() if abs(v) > 3]
        return {"sensor_report": {"latest": h.iloc[-1][SENSORS].to_dict(), "z_scores": z, "flagged": flagged}}

    def anomaly_analyst(self, state: MaintState) -> dict:
        scored = self.models.score(state["history"])
        last = scored.tail(20)
        ratio = float(last["is_anomaly"].mean())
        z = state["sensor_report"]["z_scores"]
        top = sorted(z, key=lambda s: abs(z[s]), reverse=True)[:3]
        flagged = state["sensor_report"]["flagged"]
        severity = ("high" if ratio >= 0.6 else "medium" if ratio >= 0.2
                    else "low" if (ratio > 0 or flagged) else "none")
        report = {"severity": severity, "anomaly_ratio": ratio, "top_sensors": top,
                  "mean_anomaly_score": float(last["anomaly_score"].mean())}
        if severity != "none":
            fallback = (f"Anomalous behaviour in {ratio:.0%} of the last 20 readings; "
                        f"largest deviations in {', '.join(top)}.")
            prompt = (GUARDRAIL + "Explain the likely cause of this anomaly in 3 sentences.\n"
                      f"Equipment {state['equipment_id']}. Z-scores vs healthy baseline: {z}. "
                      f"Anomaly ratio (last 20 steps): {ratio:.2f}. Severity: {severity}.")
            report["explanation"] = self.llm.generate(prompt, fallback)
        else:
            report["explanation"] = "All sensors within normal operating range."
        return {"anomaly_report": report}

    def route_after_anomaly(self, state: MaintState) -> str:
        return "healthy" if state["anomaly_report"]["severity"] == "none" else "predict"

    def _predict(self, history: pd.DataFrame) -> dict:
        row = self.models.score(history).iloc[-1]
        p = float(row["failure_prob"])
        return {"failure_probability": p, "rul_estimate": float(row["rul_pred"]), "risk_level": risk_level(p)}

    def failure_predictor(self, state: MaintState) -> dict:
        return {"prediction": self._predict(state["history"])}

    def maintenance_advisor(self, state: MaintState) -> dict:
        pred, anom = state["prediction"], state["anomaly_report"]
        fallback = {
            "CRITICAL": "- Stop or derate the machine immediately.\n- Inspect "
                        + ", ".join(anom["top_sensors"]) + "-related components.\n- Schedule emergency repair.",
            "HIGH": "- Schedule maintenance within 24-48 hours.\n- Increase monitoring frequency.",
            "MEDIUM": "- Plan inspection at the next maintenance window.\n- Watch sensor trends.",
            "LOW": "- Continue normal operation; keep monitoring.",
        }[pred["risk_level"]]
        prompt = (GUARDRAIL + "Give a prioritized maintenance plan (max 5 bullets) with urgency.\n"
                  f"Equipment {state['equipment_id']}. Failure probability (next 48 steps): "
                  f"{pred['failure_probability']:.2f}. Estimated RUL: {pred['rul_estimate']:.0f} steps. "
                  f"Risk: {pred['risk_level']}. Anomaly analysis: {anom['explanation']} "
                  f"Most deviating sensors: {anom['top_sensors']}.")
        return {"recommendation": self.llm.generate(prompt, fallback),
                "final_report": ""}

    def healthy_report(self, state: MaintState) -> dict:
        pred = self._predict(state["history"])
        return {"prediction": pred,
                "recommendation": "- No action required. Continue routine monitoring."}

    def report_writer(self, state: MaintState) -> dict:
        s, a, p = state["sensor_report"], state["anomaly_report"], state["prediction"]
        z_lines = "\n".join(f"| {k} | {s['latest'][k]:.2f} | {s['z_scores'][k]:+.2f} |" for k in SENSORS)
        report = f"""# Maintenance Report - Equipment {state['equipment_id']}

**Risk level:** {p['risk_level']}  |  **Failure probability (next 48 steps):** {p['failure_probability']:.1%}  |  **Est. RUL:** {p['rul_estimate']:.0f} steps

## Sensor status
| Sensor | Latest | Z-score vs baseline |
|---|---|---|
{z_lines}

Flagged sensors: {', '.join(s['flagged']) or 'none'}

## Anomaly analysis (severity: {a['severity']})
{a['explanation']}

## Recommended actions
{state['recommendation']}
"""
        return {"final_report": report}

    # ---------------- graph ----------------
    def _build(self):
        g = StateGraph(MaintState)
        g.add_node("sensor_monitor", self.sensor_monitor)
        g.add_node("anomaly_analyst", self.anomaly_analyst)
        g.add_node("healthy_report", self.healthy_report)
        g.add_node("failure_predictor", self.failure_predictor)
        g.add_node("maintenance_advisor", self.maintenance_advisor)
        g.add_node("report_writer", self.report_writer)

        g.set_entry_point("sensor_monitor")
        g.add_edge("sensor_monitor", "anomaly_analyst")
        g.add_conditional_edges("anomaly_analyst", self.route_after_anomaly,
                                {"healthy": "healthy_report", "predict": "failure_predictor"})
        g.add_edge("failure_predictor", "maintenance_advisor")
        g.add_edge("maintenance_advisor", "report_writer")
        g.add_edge("healthy_report", "report_writer")
        g.add_edge("report_writer", END)
        return g.compile()

    def run(self, equipment_id: int, history: pd.DataFrame) -> MaintState:
        return self.graph.invoke({"equipment_id": equipment_id, "history": history})
