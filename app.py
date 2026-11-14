from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "purchase_intent_pipeline.joblib"
st.set_page_config(page_title="Shopper Purchase Intent", page_icon="🛍️", layout="wide")
st.title("🛍️ Will This Visitor Buy?")
st.caption("A machine-learning decision-support demo for e-commerce session conversion.")
if not MODEL_PATH.exists():
    st.error("Model not found. First run: python src/train.py")
    st.stop()
model = joblib.load(MODEL_PATH)

with st.sidebar:
    st.header("Visitor session")
    st.info("Enter session-level browsing and context information. These are model inputs, not personal identifiers.")
    month = st.selectbox("Month", ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"])
    visitor = st.selectbox("Visitor type", ["Returning_Visitor","New_Visitor","Other"])
    weekend = st.checkbox("Weekend session")
    special_day = st.slider("Closeness to special day", 0.0, 1.0, 0.0, 0.2)
    operating_system = st.number_input("Operating system code", 1, 8, 2)
    browser = st.number_input("Browser code", 1, 13, 2)
    region = st.number_input("Region code", 1, 9, 1)
    traffic = st.number_input("Traffic type code", 1, 20, 2)

left, right = st.columns(2)
with left:
    st.subheader("Pages visited")
    administrative = st.number_input("Administrative pages", 0, 100, 0)
    administrative_duration = st.number_input("Administrative duration (seconds)", 0.0, 50000.0, 0.0)
    informational = st.number_input("Informational pages", 0, 100, 0)
    informational_duration = st.number_input("Informational duration (seconds)", 0.0, 50000.0, 0.0)
    product_related = st.number_input("Product-related pages", 0, 1000, 5)
    product_duration = st.number_input("Product-related duration (seconds)", 0.0, 100000.0, 120.0)
with right:
    st.subheader("Engagement signals")
    bounce = st.slider("Bounce rate", 0.0, 1.0, 0.02)
    exit_rate = st.slider("Exit rate", 0.0, 1.0, 0.05)
    page_values = st.number_input("PageValues", 0.0, 1000.0, 0.0)
    st.caption("PageValues is a Google Analytics-derived metric. In real-time use, confirm that it is available before the purchase occurs.")

if st.button("Predict purchase likelihood", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Administrative":administrative, "Administrative_Duration":administrative_duration,
        "Informational":informational, "Informational_Duration":informational_duration,
        "ProductRelated":product_related, "ProductRelated_Duration":product_duration,
        "BounceRates":bounce, "ExitRates":exit_rate, "PageValues":page_values,
        "SpecialDay":special_day, "Month":month, "OperatingSystems":operating_system,
        "Browser":browser, "Region":region, "TrafficType":traffic,
        "VisitorType":visitor, "Weekend":weekend
    }])
    probability = float(model.predict_proba(row)[0,1])
    st.subheader("Prediction")
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    st.progress(probability)
    if probability >= 0.65:
        st.success("High purchase likelihood — consider prioritizing helpful support or relevant product recommendations.")
    elif probability >= 0.30:
        st.warning("Moderate purchase likelihood — consider a low-cost engagement action, such as assistance or product guidance.")
    else:
        st.info("Low purchase likelihood — avoid automatically offering a discount; consider improving the browsing experience.")
    st.caption("This is a model estimate, not a guarantee. Validate recommendations with controlled experiments and business costs.")
