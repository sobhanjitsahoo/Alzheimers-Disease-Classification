
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Alzheimer's Disease Prediction",
    page_icon="🧠",
    layout="wide"
)

# Load model
MODEL_PATH = Path(__file__).parent / "xgb_model.pkl"
model = joblib.load(MODEL_PATH)

# Features in the exact training order
selected_features = [
    'FunctionalAssessment',
    'ADL',
    'MemoryComplaints',
    'MMSE',
    'BehavioralProblems',
    'SleepQuality',
    'EducationLevel',
    'CholesterolHDL',
    'Hypertension',
    'FamilyHistoryAlzheimers',
    'CholesterolLDL',
    'Diabetes',
    'CardiovascularDisease',
    'BMI',
    'Disorientation'
]

st.title("🧠 Alzheimer's Disease Classification")
st.write("Enter the patient information below.")

st.warning(
    "Educational project only. This model is not a medical diagnostic tool."
)

# Input fields
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        FunctionalAssessment = st.number_input(
            "Functional Assessment", value=5.0
        )
        ADL = st.number_input("ADL", value=5.0)
        MemoryComplaints = st.selectbox("Memory Complaints", [0, 1])
        MMSE = st.number_input("MMSE", value=20.0)
        BehavioralProblems = st.selectbox("Behavioral Problems", [0, 1])
        SleepQuality = st.number_input("Sleep Quality", value=5.0)
        EducationLevel = st.selectbox("Education Level", [0, 1, 2, 3])

        CholesterolHDL = st.number_input("Cholesterol HDL", value=50.0)

    with col2:
        Hypertension = st.selectbox("Hypertension", [0, 1])
        FamilyHistoryAlzheimers = st.selectbox(
            "Family History of Alzheimer's", [0, 1]
        )
        CholesterolLDL = st.number_input("Cholesterol LDL", value=100.0)
        Diabetes = st.selectbox("Diabetes", [0, 1])
        CardiovascularDisease = st.selectbox(
            "Cardiovascular Disease", [0, 1]
        )
        BMI = st.number_input("BMI", value=25.0)
        Disorientation = st.selectbox("Disorientation", [0, 1])

    submit = st.form_submit_button("Predict")

if submit:

    input_data = pd.DataFrame([{
        'FunctionalAssessment': FunctionalAssessment,
        'ADL': ADL,
        'MemoryComplaints': MemoryComplaints,
        'MMSE': MMSE,
        'BehavioralProblems': BehavioralProblems,
        'SleepQuality': SleepQuality,
        'EducationLevel': EducationLevel,
        'CholesterolHDL': CholesterolHDL,
        'Hypertension': Hypertension,
        'FamilyHistoryAlzheimers': FamilyHistoryAlzheimers,
        'CholesterolLDL': CholesterolLDL,
        'Diabetes': Diabetes,
        'CardiovascularDisease': CardiovascularDisease,
        'BMI': BMI,
        'Disorientation': Disorientation
    }])

    input_data = input_data[selected_features]

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Model prediction: Diagnosis class 1")
    else:
        st.success("Model prediction: Diagnosis class 0")

    st.write(f"Model probability for class 1: {probability:.2%}")
