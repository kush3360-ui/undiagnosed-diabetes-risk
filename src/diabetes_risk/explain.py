"""Turn a prediction into plain reasons a quiz taker can follow."""

import pandas as pd

from .modeling import predict

# The lower-risk answer each reason is compared with.
REFERENCE = {"age": 35, "bmi": 23, "hypertension": 0, "family_history": 0, "gestational": 0, "active": 1,
             "high_cholesterol": 0, "ever_smoked": 0, "general_health": 2, "sleep_hours": 7.5, "male": 0}
LABELS = {"age": "Your age", "bmi": "Your weight for your height", "hypertension": "High blood pressure",
          "family_history": "Diabetes in your close family", "gestational": "Diabetes during a pregnancy",
          "active": "Little physical activity", "high_cholesterol": "High cholesterol", "ever_smoked": "Smoking history",
          "general_health": "How you rate your health", "sleep_hours": "Your sleep", "male": "Being male"}


def risk(bundle, answers: dict) -> float:
    return float(predict(bundle["model"], bundle["columns"], pd.DataFrame([answers], columns=bundle["columns"]))[0])


def reasons(bundle, answers: dict, top=4):
    """How far risk would drop if one answer were the lower-risk one, others unchanged."""
    now = risk(bundle, answers)
    out = []
    for c in bundle["columns"]:
        if answers.get(c) is None or pd.isna(answers[c]) or answers[c] == REFERENCE[c]:
            continue
        drop = now - risk(bundle, {**answers, c: REFERENCE[c]})
        if drop > 0.0005:
            out.append((LABELS[c], drop))
    return sorted(out, key=lambda r: -r[1])[:top]
