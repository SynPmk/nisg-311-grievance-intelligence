"""Streamlit local demo for NYC 311 agency routing."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "agency_router.joblib"
DATA_PATH = ROOT / "data" / "processed" / "nyc_311_clean.csv"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: py src/train.py")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_examples():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    data = pd.read_csv(DATA_PATH)
    if "text" not in data:
        return pd.DataFrame()
    return data


st.set_page_config(
    page_title="NISG Grievance Intelligence",
    page_icon="🏛",
    layout="wide",
)

st.title("NISG Grievance Intelligence")
st.caption(
    "AI/ML portfolio demo: triage a citizen-style request and route it to an agency "
    "using an interpretable TF-IDF + Logistic Regression classifier."
)

st.warning(
    "This demo is trained on New York City's public 311 records. "
    "It is a US/NYC dataset and is not an official Indian or NISG service."
)

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

examples = load_examples()

col1, col2 = st.columns([2, 1])
with col1:
    default_text = "Water leaking from a street main"
    if not examples.empty:
        default_row = examples.iloc[0]
        default_text = str(default_row["text"])
    grievance = st.text_area(
        "Describe the citizen grievance",
        value=default_text,
        height=140,
        max_chars=500,
    )

    if st.button("Analyze grievance", type="primary", use_container_width=True):
        clean_text = " ".join(grievance.strip().split())
        if len(clean_text) < 5:
            st.error("Please enter at least five characters.")
        else:
            probabilities = model.predict_proba([clean_text])[0]
            classes = model.classes_
            ranked = sorted(
                zip(classes, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )
            predicted_agency = ranked[0][0]

            st.subheader("Triage result")
            st.success(f"Recommended routing: **{predicted_agency}**")
            st.progress(min(max(float(ranked[0][1]), 0.0), 1.0))
            st.caption(f"Model confidence: {ranked[0][1]:.1%}")

            ranking = pd.DataFrame(
                [(agency, f"{prob:.1%}", float(prob)) for agency, prob in ranked[:5]],
                columns=["Agency", "Confidence", "_confidence"],
            )
            st.dataframe(
                ranking[["Agency", "Confidence"]],
                hide_index=True,
                use_container_width=True,
            )
            st.info(
                "Decision-support only: final routing should be reviewed by a trained "
                "service-desk operator."
            )

with col2:
    st.subheader("Try an example")
    demo_examples = [
        "No heat in apartment during winter",
        "Large pothole in the road",
        "Trash not collected for two weeks",
        "Illegal construction noise from a building",
        "Noise from a commercial property",
    ]
    for example in demo_examples:
        st.caption(f"• {example}")

st.divider()
st.subheader("Dataset and model context")
data_available = DATA_PATH.exists()
model_available = MODEL_PATH.exists()
st.write(
    f"**Data prepared:** {'Yes' if data_available else 'No'}  "
    f"| **Model trained:** {'Yes' if model_available else 'No'}"
)
