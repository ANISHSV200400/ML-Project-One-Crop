from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent

# Accuracy scores recorded in the training notebook (One Crop.ipynb)
SCORES = pd.DataFrame(
    {
        "Algorithm": ["SVM", "Decision Tree", "Random Forest", "XGBoost", "Voting"],
        "Training accuracy (%)": [98.81, 100.00, 100.00, 100.00, 100.00],
        "Test accuracy (%)": [96.82, 98.41, 99.32, 98.64, 99.09],
    }
).set_index("Algorithm")
SCORES["Gap (points)"] = SCORES["Training accuracy (%)"] - SCORES["Test accuracy (%)"]

LABELS = [
    "rice", "maize", "chickpea", "kidneybeans", "pigeonpeas", "mothbeans",
    "mungbean", "blackgram", "lentil", "pomegranate", "banana", "mango",
    "grapes", "watermelon", "muskmelon", "apple", "orange", "papaya",
    "coconut", "cotton", "jute", "coffee",
]

st.title("📊 Model Performance")

c1, c2, c3 = st.columns(3)
c1.metric("Chosen model", "Random Forest")
c2.metric("Test accuracy", "99.32%")
c3.metric("Train-test gap", "0.68 points")

st.subheader("Comparison of all algorithms")
st.dataframe(SCORES.style.format("{:.2f}"))

fig, ax = plt.subplots(figsize=(10, 4))
SCORES[["Training accuracy (%)", "Test accuracy (%)"]].plot(
    kind="barh", ax=ax, color=["#2e9e5b", "#d99a2b"]
)
ax.set_xlim(0, 100)
ax.set_xlabel("Accuracy (%)")
ax.set_ylabel("")
ax.invert_yaxis()
ax.legend(loc="lower left")
fig.tight_layout()
st.pyplot(fig)

st.subheader("Why Random Forest?")
st.markdown(
    "- Highest test accuracy of the five models\n"
    "- Smallest gap between training and test accuracy\n"
    "- Works well with SHAP for explanations"
)

# ---------- Detailed test results (needs Crop.csv) ----------
st.subheader("Detailed test results (Random Forest)")

csv_path = next(
    (p for p in (BASE_DIR / "Crop.csv", BASE_DIR.parent / "Crop.csv") if p.exists()),
    None,
)

if csv_path is None:
    st.info("Copy Crop.csv next to app.py to see the confusion matrix and per-crop scores.")
else:
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report
    from sklearn.model_selection import train_test_split

    data = pd.read_csv(csv_path)
    X = data.drop(columns=["Label"])
    y = data["Label"].map({name: i for i, name in enumerate(LABELS)})

    # Same split as the notebook, so these are rows the model did not train on
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(BASE_DIR / "Crop_model.pkl")
    scaler = joblib.load(BASE_DIR / "Crop_scaler.pkl")
    y_pred = model.predict(scaler.transform(X_test))

    fig2, ax2 = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=list(range(len(LABELS))), display_labels=LABELS,
        ax=ax2, cmap="Greens", xticks_rotation=90, colorbar=False,
    )
    fig2.tight_layout()
    st.pyplot(fig2)

    report = classification_report(
        y_test, y_pred, labels=list(range(len(LABELS))),
        target_names=LABELS, output_dict=True, zero_division=0,
    )
    per_crop = pd.DataFrame(report).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]]
    st.write("Per-crop scores")
    st.dataframe(per_crop.style.format(
        {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
    ))