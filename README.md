
# Diabetes Prediction Using Artificial Neural Network

## Project Description
This project is an AI-based Diabetes Prediction Web Application developed using Python, Flask, and an Artificial Neural Network (ANN).

The model was trained using the Diabetes Prediction Dataset from Kaggle. Users enter health-related feature values through a web form, and the trained ANN predicts whether diabetes is likely to be present.

## Dataset
- Name: Diabetes Prediction Dataset
- Platform: Kaggle
- Link: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
- Problem Type: Binary Classification
- Target: diabetes

## Technologies Used
- Python
- TensorFlow / Keras
- Flask
- NumPy
- Pandas
- Scikit-learn
- HTML and CSS
- Docker
- Hugging Face Spaces

## Project Files
- app.py: Flask application and prediction logic.
- diabetes_ann_model.keras: Trained ANN model.
- diabetes_scaler.pkl: Saved feature scaler.
- feature_names.json: Original feature order.
- templates/: HTML pages.
- static/: CSS styling.
- requirements.txt: Python dependencies.
- Dockerfile: Deployment configuration.

## Installation

1. Install Python.
2. Open a terminal in the project folder.
3. Install dependencies:

   pip install -r requirements.txt

## Run the Application

Run:

   python app.py

Open this address in your browser:

   http://127.0.0.1:7860

## How to Use
1. Open the web application.
2. Enter the required health-related values.
3. Select gender and smoking history.
4. Click Predict Diabetes.
5. View the ANN prediction result.

## Model Integration
The Flask application loads the trained Keras ANN model and saved StandardScaler. It converts the selected categorical values into the same encoded feature structure used during training. The scaler transforms the input before it is passed to the ANN model.

## Disclaimer
This application is developed for educational purposes. Its predictions are not a medical diagnosis.
