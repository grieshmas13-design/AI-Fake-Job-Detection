
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)

# Load the trained machine learning model
MODEL_PATH = "model/fake_job_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return """
    <h1>AI Fake Job Detection API</h1>
    <p>Backend is running successfully!</p>
    <p>Send a POST request to /predict to analyze a job posting.</p>
    """


@app.route("/predict", methods=["POST"])
def predict():

    # Read the JSON data sent by the website
    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "Please provide job details."
        }), 400

    # Get job details
    title = str(data.get("title", "") or "")
    company = str(data.get("company", "") or "")
    description = str(data.get("description", "") or "")

    # Combine the details in the same format used during training
    job_text = (
        "Title: " + title + " "
        "Company: " + company + " "
        "Description: " + description
    )

    if not job_text.strip():
        return jsonify({
            "error": "Job description cannot be empty."
        }), 400

    # Predict the class
    prediction = int(model.predict([job_text])[0])

    # Get the model's estimated probability
    probabilities = model.predict_proba([job_text])[0]

    fake_index = list(model.classes_).index(1)
    fake_probability = float(probabilities[fake_index])

    # Generate a result
    if prediction == 1:
        result = "Potentially Fake"
        message = (
            "The model detected patterns associated "
            "with fraudulent job postings."
        )
    else:
        result = "Potentially Genuine"
        message = (
            "The model detected patterns associated "
            "with genuine job postings."
        )

    return jsonify({
        "prediction": prediction,
        "result": result,
        "fake_probability": round(fake_probability * 100, 2),
        "message": message
    })


if __name__ == "__main__":
    app.run(debug=True)
