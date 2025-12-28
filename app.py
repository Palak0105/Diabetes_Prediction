import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# Load the dataset
diabetes_dataset = pd.read_csv("diabetes.csv")

# Separating data and labels
X = diabetes_dataset.drop(columns="Outcome", axis=1)
Y = diabetes_dataset["Outcome"]

# Data Standardization
scaler = StandardScaler()
scaler.fit(X)
X = scaler.transform(X)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Training the SVM Classifier
classifier = svm.SVC(kernel="linear")
classifier.fit(X_train, Y_train)

# Streamlit UI
st.title("Diabetes Prediction App")

st.write("Enter the following details to predict diabetes:")

pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0, step=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=200, value=100, step=1)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70, step=1)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20, step=1)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80, step=1)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
age = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)

if st.button("Predict Diabetes"):
    # Prepare input data
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]])
    
    # Standardize the input data
    std_data = scaler.transform(input_data)
    
    # Make prediction
    prediction = classifier.predict(std_data)
    
    if prediction[0] == 0:
        st.success("The person is not diabetic.")
    else:
        st.error("The person is diabetic.")