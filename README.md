# Diabetes Prediction App

This is a Streamlit web app for predicting diabetes based on the PIMA Diabetes Dataset using an SVM classifier.

## Setup

1. Ensure you have Python installed.
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Running the App

To run the app locally:

```
streamlit run app.py
```

The app will open in your browser. Enter the required health metrics and click "Predict Diabetes" to get the result.

## Dataset

The app uses the `diabetes.csv` file, which should be in the same directory.

## Model

The model is trained on the fly using SVM with a linear kernel. Data is standardized before training and prediction.