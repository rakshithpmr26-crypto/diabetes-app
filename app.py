# -------- IMPORTS --------
import streamlit as st
import pandas as pd
import pickle

# -------- PAGE CONFIG --------
st.set_page_config(page_title="Diabetes Risk Analyzer", layout="wide")

# -------- LOAD MODEL --------
model = pickle.load(open("Rak.pkl", "rb"))

# -------- HEADER --------
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>Diabetes Risk Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>AI-powered health risk prediction system</p>", unsafe_allow_html=True)

# -------- LAYOUT --------
col1, col2 = st.columns([1,2])

# -------- INPUT SECTION --------
with col1:
    st.subheader("🩺 Patient Inputs")

    preg = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 120)
    bp = st.number_input("Blood Pressure", 0, 150, 70)
    skin = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("DPF", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 1, 120, 30)

    predict_btn = st.button("🚀 Analyze")

# -------- OUTPUT SECTION --------
with col2:
    st.subheader("📊 Prediction Output")

    if predict_btn:

        input_data = pd.DataFrame({
            "Pregnancies":[preg],
            "Glucose":[glucose],
            "BloodPressure":[bp],
            "SkinThickness":[skin],
            "Insulin":[insulin],
            "BMI":[bmi],
            "DiabetesPedigreeFunction":[dpf],
            "Age":[age]
        })

        result = model.predict(input_data)[0]

        # Probability (if available)
        try:
            prob = model.predict_proba(input_data)[0][1]
        except:
            prob = None

        # Display input
        st.write("### 🧾 Input Summary")
        st.dataframe(input_data)

        # Result
        if result == 1:
            st.error("⚠️ High Risk of Diabetes")
        else:
            st.success("✅ Low Risk of Diabetes")

        # Probability display
        if prob is not None:
            st.write(f"### 📈 Risk Probability: {round(prob*100,2)}%")
            st.progress(int(prob*100))

# -------- FOOTER --------
st.markdown("---")
st.markdown("💡 *This prediction is based on Machine Learning and should not replace medical advice.*")