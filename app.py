
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load the trained machine learning model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fake_job_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)


# Display the frontend website
@app.route("/")
def home():
    return render_template("index.html")


# Predict whether a job posting is fake or genuine
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "Please provide job details."
        }), 400

    title = str(data.get("title", "") or "").strip()
    company = str(data.get("company", "") or "").strip()
    description = str(data.get("description", "") or "").strip()

    if not any([title, company, description]):
        return jsonify({
            "error": "Job description cannot be empty."
        }), 400

    job_text = (
        "Title: " + title + " "
        "Company: " + company + " "
        "Description: " + description
    )

    prediction = int(model.predict([job_text])[0])

    probabilities = model.predict_proba([job_text])[0]
    fake_index = list(model.classes_).index(1)
    fake_probability = float(probabilities[fake_index])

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
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
