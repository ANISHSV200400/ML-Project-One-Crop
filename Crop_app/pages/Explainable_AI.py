from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Explainable AI", page_icon="🔍")

# Model files live in the parent folder (next to app.py)
BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "Crop_model.pkl")
    scaler = joblib.load(BASE_DIR / "Crop_scaler.pkl")
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer


model, scaler, explainer = load_artifacts()

LABELS = {
    0: "rice", 1: "maize", 2: "chickpea", 3: "kidneybeans", 4: "pigeonpeas",
    5: "mothbeans", 6: "mungbean", 7: "blackgram", 8: "lentil",
    9: "pomegranate", 10: "banana", 11: "mango", 12: "grapes",
    13: "watermelon", 14: "muskmelon", 15: "apple", 16: "orange",
    17: "papaya", 18: "coconut", 19: "cotton", 20: "jute", 21: "coffee",
}

COLUMNS = [
    "N - ratio of Nitrogen",
    "P - ratio of Phosphorus",
    "K - ratio of Potassium",
    "Temperature (Celsius)",
    "Humidity (%)",
    "ph value",
    "Rainfall (mm)",
]
SHORT = ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"]


def shap_for_class(sv, class_index):
    """1-D SHAP values (one per feature) for one class.
    Handles both old (list of arrays) and new (3-D array) SHAP outputs."""
    if isinstance(sv, list):
        return np.array(sv[class_index])[0]
    sv = np.array(sv)
    if sv.ndim == 3:
        return sv[0, :, class_index]
    return sv[0]


st.title("🔍 Explainable Crop Recommendation")
st.write("Get a recommendation and see **why** the model chose it.")

col1, col2 = st.columns(2)
with col1:
    n = st.number_input("Nitrogen (N)", 0, 140, 50)
    p = st.number_input("Phosphorus (P)", 5, 145, 50)
    k = st.number_input("Potassium (K)", 5, 205, 50)
    ph = st.number_input("Soil pH", 3.5, 9.9, 6.5, step=0.1)
with col2:
    temp = st.number_input("Temperature (°C)", 8.0, 44.0, 25.0, step=0.1)
    humidity = st.number_input("Humidity (%)", 14.0, 100.0, 70.0, step=0.1)
    rainfall = st.number_input("Rainfall (mm)", 20.0, 300.0, 100.0, step=1.0)

if st.button("Recommend & Explain"):
    raw_values = [n, p, k, temp, humidity, ph, rainfall]
    features = pd.DataFrame([raw_values], columns=COLUMNS)
    scaled = scaler.transform(features)

    pred = int(model.predict(scaled)[0])
    class_index = list(model.classes_).index(pred)
    crop = LABELS[pred].title()
    st.success(f"Recommended crop: **{crop}**")

    probs = model.predict_proba(scaled)[0]
    top = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)[:3]
    st.subheader("Top 3 matches")
    for cls, pr in top:
        st.write(f"{LABELS[int(cls)].title()}: {pr:.1%}")

    st.subheader(f"Why {crop}?")
    sv = explainer.shap_values(scaled)
    values = shap_for_class(sv, class_index)

    order = np.argsort(np.abs(values))  # biggest ends up on top
    labels = [f"{SHORT[i]} = {raw_values[i]:g}" for i in order]
    colors = ["#2e9e5b" if values[i] > 0 else "#d9534f" for i in order]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, values[order], color=colors)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel(f"Impact on the model's score for {crop}")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(
        "Green bars pushed the model TOWARD this crop. "
        "Red bars pushed it AWAY. Longer bar = stronger influence."
    )

    best = int(np.argmax(values))
    st.info(
        f"Biggest driver: **{SHORT[best]} = {raw_values[best]:g}** "
        f"supports {crop} the most."
    )

with st.expander("Global feature importance (whole model)"):
    imp = pd.Series(model.feature_importances_, index=SHORT).sort_values()
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.barh(imp.index, imp.values, color="#4a7bd0")
    ax2.set_xlabel("Importance")
    fig2.tight_layout()
    st.pyplot(fig2)
    st.caption("Which inputs matter most to the model across all crops.")