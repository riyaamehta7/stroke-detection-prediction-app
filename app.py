# app.py

import streamlit as st
import joblib
from sklearn.preprocessing import LabelEncoder

# Load the trained model
model = joblib.load("model.pkl")

# Streamlit app title
st.title("🧠 Stroke Risk Prediction App")
st.write("Enter patient details to predict stroke risk:")

# ------------------------------
# 1️⃣ Input fields for user
# ------------------------------

age = st.number_input("Age", min_value=0, max_value=120, value=30)
hypertension = st.selectbox("Hypertension (0 = No, 1 = Yes)", [0, 1])
heart_disease = st.selectbox("Heart Disease (0 = No, 1 = Yes)", [0, 1])
avg_glucose_level = st.number_input("Average Glucose Level", min_value=50.0, max_value=300.0, value=100.0)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)

# Categorical inputs
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
ever_married = st.selectbox("Ever Married?", ["Yes", "No"])
work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
smoking_status = st.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

# ------------------------------
# 2️⃣ Encode categorical variables
# ------------------------------
encoder = LabelEncoder()

gender = encoder.fit(["Male", "Female", "Other"]).transform([gender])[0]
ever_married = encoder.fit(["Yes", "No"]).transform([ever_married])[0]
work_type = encoder.fit(["Private", "Self-employed", "Govt_job", "children", "Never_worked"]).transform([work_type])[0]
residence_type = encoder.fit(["Urban", "Rural"]).transform([residence_type])[0]
smoking_status = encoder.fit(["formerly smoked", "never smoked", "smokes", "Unknown"]).transform([smoking_status])[0]

# ------------------------------
# 3️⃣ Prepare input for prediction
# ------------------------------
X_input = [[
    gender, age, hypertension, heart_disease, ever_married,
    work_type, residence_type, avg_glucose_level, bmi, smoking_status
]]

# ------------------------------
# 4️⃣ Prediction
# ------------------------------
if st.button("Predict"):
    result = model.predict(X_input)[0]
    if result == 1:
        st.error("⚠️ High risk of stroke! Consult a doctor immediately.")
    else:
        st.success("✅ Low risk of stroke. Keep healthy!")
