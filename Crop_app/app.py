import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Recommendation", page_icon="🌾")


@st.cache_resource
def load_artifacts():
    model = joblib.load("Crop_model.pkl")
    scaler = joblib.load("Crop_scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()

# Same mapping used in the notebook when encoding the labels
LABELS = {
    0: "rice", 1: "maize", 2: "chickpea", 3: "kidneybeans", 4: "pigeonpeas",
    5: "mothbeans", 6: "mungbean", 7: "blackgram", 8: "lentil",
    9: "pomegranate", 10: "banana", 11: "mango", 12: "grapes",
    13: "watermelon", 14: "muskmelon", 15: "apple", 16: "orange",
    17: "papaya", 18: "coconut", 19: "cotton", 20: "jute", 21: "coffee",
}

# Must match the training column names and order exactly
COLUMNS = [
    "N - ratio of Nitrogen",
    "P - ratio of Phosphorus",
    "K - ratio of Potassium",
    "Temperature (Celsius)",
    "Humidity (%)",
    "ph value",
    "Rainfall (mm)",
]

st.title("🌾 Crop Recommendation System")
st.write("Enter your soil and weather conditions to get a crop suggestion.")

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

if st.button("Recommend Crop"):
    features = pd.DataFrame([[n, p, k, temp, humidity, ph, rainfall]], columns=COLUMNS)
    scaled = scaler.transform(features)
    pred = int(model.predict(scaled)[0])
    st.success(f"Recommended crop: **{LABELS[pred].title()}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(scaled)[0]
        top = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)[:3]
        st.subheader("Top 3 matches")
        for cls, pr in top:
            st.write(f"{LABELS[int(cls)].title()}: {pr:.1%}")