
import json
import joblib
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained ANN model and preprocessing files
model = tf.keras.models.load_model("diabetes_ann_model.keras")
scaler = joblib.load("diabetes_scaler.pkl")

with open("feature_names.json", "r") as file:
    feature_names = json.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read and validate numerical inputs
        age = float(request.form["age"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        bmi = float(request.form["bmi"])
        hba1c = float(request.form["hba1c"])
        glucose = float(request.form["glucose"])

        gender = request.form["gender"]
        smoking = request.form["smoking"]

        if not all(np.isfinite(v) for v in [age, bmi, hba1c, glucose]):
            raise ValueError("Please enter valid numbers.")

        if age <= 0 or age > 120:
            raise ValueError("Age must be between 1 and 120.")

        if bmi <= 0 or hba1c <= 0 or glucose <= 0:
            raise ValueError("BMI, HbA1c and glucose must be positive.")

        if hypertension not in [0, 1] or heart_disease not in [0, 1]:
            raise ValueError("Select valid Yes or No values.")

        if gender not in ["Female", "Male", "Other"]:
            raise ValueError("Select a valid gender.")

        if smoking not in [
            "never", "current", "ever", "former", "not current", "No Info"
        ]:
            raise ValueError("Select a valid smoking history.")

        # Create encoded input using training feature names
        input_data = {feature: 0 for feature in feature_names}

        input_data["age"] = age
        input_data["hypertension"] = hypertension
        input_data["heart_disease"] = heart_disease
        input_data["bmi"] = bmi
        input_data["HbA1c_level"] = hba1c
        input_data["blood_glucose_level"] = glucose

        if gender == "Male":
            input_data["gender_Male"] = 1
        elif gender == "Other":
            input_data["gender_Other"] = 1

        smoking_column = "smoking_history_" + smoking
        if smoking_column in input_data:
            input_data[smoking_column] = 1

        # Arrange features in exact training order
        values = np.array(
            [[input_data[name] for name in feature_names]],
            dtype=float
        )

        # Apply the saved scaler
        scaled_values = scaler.transform(values)

        # ANN prediction
        probability = float(model.predict(scaled_values, verbose=0)[0][0])

        if not np.isfinite(probability):
            raise ValueError("The model could not produce a valid prediction.")

        prediction = "Diabetes Predicted" if probability >= 0.5 else "No Diabetes Predicted"

        return render_template(
            "result.html",
            prediction=prediction,
            probability=round(probability * 100, 2)
        )

    except (ValueError, KeyError, TypeError) as error:
        return render_template("index.html", error=str(error))

    except Exception:
        return render_template(
            "index.html",
            error="Something went wrong. Please check your inputs and try again."
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
