"""One-minute undiagnosed diabetes risk quiz."""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diabetes_risk import config as cfg  # noqa: E402
from diabetes_risk.dataset import ada_quiz_score  # noqa: E402
from diabetes_risk.explain import reasons, risk  # noqa: E402

st.set_page_config(page_title="Could you have diabetes and not know it?", page_icon="🩸")


@st.cache_resource
def load_bundle():
    return joblib.load(cfg.MODELS / "model.joblib")


bundle = load_bundle()
YES_NO = {"No": 0, "Yes": 1, "Not sure": None}
HEALTH = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}

st.title("Could you have diabetes and not know it?")
st.write("Answer a few questions to see how often people like you turned out to have diabetes "
         "that nobody had told them about, based on blood tests from the CDC's national health survey.")
st.caption("A student learning project, not medical advice or a diagnosis. Your answers are not saved. "
           "For adults 20 and older who have never been told they have diabetes and are not pregnant.")

sex = st.radio("Sex at birth", ["Female", "Male"], horizontal=True)  # outside the form so the pregnancy question can follow it
with st.form("quiz"):
    a, b, c = st.columns(3)
    age = a.number_input("Age", 20, 100, 45)
    feet = b.selectbox("Height (feet)", [4, 5, 6, 7], index=1)
    inches = c.selectbox("Height (inches)", list(range(12)), index=6)
    pounds = a.number_input("Weight (pounds)", 70, 600, 170)
    sleep = b.number_input("Hours of sleep on a weeknight", 2.0, 14.0, 7.0, 0.5)
    health = c.selectbox("How is your health in general?", list(HEALTH), index=2)
    family = a.radio("Parent, brother or sister with diabetes?", list(YES_NO))
    pressure = b.radio("Ever told you have high blood pressure?", list(YES_NO))
    cholesterol = c.radio("Ever told you have high cholesterol?", list(YES_NO))
    active = a.radio("Do you exercise or play sports in a typical week?", ["Yes", "No"])
    smoked = b.radio("Smoked 100 or more cigarettes in your life?", list(YES_NO))
    pregnancy = c.radio("Told you had diabetes during a pregnancy?", list(YES_NO)) if sex == "Female" else "No"
    go = st.form_submit_button("See my risk", type="primary")

if go:
    height = feet * 12 + inches
    answers = {"age": min(age, 80),  # the survey records everyone 80 and older as 80
               "male": int(sex == "Male"), "bmi": 703 * pounds / height**2, "sleep_hours": sleep,
               "general_health": HEALTH[health], "family_history": YES_NO[family], "hypertension": YES_NO[pressure],
               "high_cholesterol": YES_NO[cholesterol], "active": YES_NO[active], "ever_smoked": YES_NO[smoked],
               "gestational": YES_NO[pregnancy]}
    p, avg = risk(bundle, answers), bundle["average_risk"]
    score = int(ada_quiz_score(pd.DataFrame([answers]).astype(float)).iloc[0])
    st.divider()
    left, right = st.columns(2)
    left.metric("Estimated chance of undiagnosed diabetes", "Under 1%" if p < 0.01 else f"{p:.0%}")
    right.metric("ADA risk test score", f"{score} of 10", help="The American Diabetes Association counts 5 or higher as increased risk.")
    n = "fewer than 1" if p < 0.01 else f"about {round(p * 100)}"
    st.write(f"Out of 100 people with answers like yours, **{n}** would have diabetes without knowing it. "
             f"The average for adults who were never told is about {avg * 100:.0f} in 100.")
    if p >= bundle["cutoff"] or score >= cfg.QUIZ_CUTOFF:
        st.warning("This is in the range where a blood test is worth asking a doctor about. An A1C test is a simple blood draw.")
    else:
        st.info("This is below the range the model flags. If you have symptoms or concerns, ask a doctor anyway.")
    st.caption("In testing, the estimate ran about half of the true rate for Asian adults. "
               "Doctors also use a lower weight cutoff (BMI 23) for Asian adults, so consider asking about a test sooner.")
    why = reasons(bundle, answers)
    if why:
        st.subheader("What raises your estimate most")
        for label, drop in why:
            st.write(f"- **{label}**: about {drop * 100:.1f} percentage points higher than with a lower-risk answer")
        st.caption("Each line changes one answer and keeps the rest. These are patterns in survey data, "
                   "so changing a habit will not necessarily change your risk by this much.")
