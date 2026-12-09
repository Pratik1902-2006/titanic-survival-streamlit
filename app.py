import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")


@st.cache_resource
def load_model():
    """Load the trained Scikit-Learn Decision Tree model once and cache it."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


# --- Header ---
st.title("🚢 Would This Passenger Have Survived?")
st.write(
    "An interactive machine learning web app powered by a Scikit-Learn Decision Tree "
    "trained on historical Titanic passenger data."
)

st.divider()

# --- User Input Controls ---
st.subheader("Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Ticket Class",
        options=[1, 2, 3],
        index=1,
        format_func=lambda x: {
            1: "1st Class (Upper)",
            2: "2nd Class (Middle)",
            3: "3rd Class (Lower)",
        }[x],
    )
    age = st.slider(
        "Age (years)",
        min_value=1,
        max_value=80,
        value=29,
        step=1,
    )

with col2:
    sex = st.radio(
        "Biological Sex",
        options=["female", "male"],
        index=0,
        horizontal=True,
    )
    fare = st.slider(
        "Ticket Fare (£)",
        min_value=0.0,
        max_value=515.0,
        value=32.0,
        step=1.0,
    )

st.divider()

# --- Prediction & Validation ---
if st.button("Predict Survival Probability", type="primary", use_container_width=True):
    # Validate inputs cleanly before running inference
    if pclass not in [1, 2, 3] or not (0 <= age <= 100) or fare < 0:
        st.warning("Please enter valid passenger values within the allowed ranges.")
        st.stop()

    try:
        model = load_model()
    except FileNotFoundError:
        st.error(
            "⚠️ The trained model file (`model.joblib`) is missing. "
            "Please run the training notebook to generate `model.joblib` and place it in the app folder."
        )
        st.stop()
    except Exception as exc:
        st.error(f"⚠️ Unable to load the model due to an unexpected error: {exc}")
        st.stop()

    # Build a single-row DataFrame preserving exact training feature order
    sex_encoded = 1 if sex == "female" else 0
    input_row = pd.DataFrame(
        [[pclass, sex_encoded, float(age), float(fare)]],
        columns=FEATURES,
    )

    try:
        survival_prob = float(model.predict_proba(input_row)[0][1])
        predicted_class = int(model.predict(input_row)[0])
    except Exception as exc:
        st.error(f"⚠️ Prediction failed due to invalid input format: {exc}")
        st.stop()

    # Display metric and outcome banner
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.metric(
            label="Estimated Chance of Survival",
            value=f"{survival_prob:.1%}",
        )
    with res_col2:
        outcome_text = "Likely Survived" if predicted_class == 1 else "Likely Did Not Survive"
        st.metric(
            label="Model Classification",
            value=outcome_text,
        )

    st.progress(min(max(survival_prob, 0.0), 1.0))

    st.caption(
        "ℹ️ **About this prediction:** This estimate comes from a Decision Tree Classifier "
        "(`max_depth=4`) trained on the historical Titanic passenger dataset using ticket class, "
        "sex, age, and fare. It is an educational machine learning demonstration only and not real-world advice."
    )
