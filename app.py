 #G ender 1 Female 0 Male
# Churn 1 Yes 0 No
# Scaler is exported as scaler.pkl
#Model is exported as model.pkl
#Order of the x ['Age', 'Gender', 'Tenure', 'MonthlyCharges']


import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("customer_churn_model.pkl")


st.title("Customer Churn Prediction")

st.divider()

st.write("Please provide the following details to predict customer churn.")

st.divider()

age = st.number_input("Age", min_value=10, max_value=100, value=30)

tenure = st.number_input("Tenure ", min_value=0, max_value=130)

monthly_charges = st.number_input("Monthly Charges", min_value=30.0, max_value=150.0)

gender = st.selectbox("Gender Please",["Male","Female"])

st.divider()



predictbutton = st.button("Predict!")

if predictbutton:
    gender_selected = 1 if gender == "Female" else 0

    x= [age,gender_selected,tenure,monthly_charges]

    x1 = np.array(x)

    x_array = scaler.transform([x1])

    prediction = model.predict(x_array)[0]

    predicted = "Yes" if prediction == 1 else "No"

    st.write(f"Predicted:{predicted}")

else:
    st.write("Click on Predict button to get the result.")    