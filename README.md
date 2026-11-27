# AI Fake Job Detection System

## Project Overview
The **AI Fake Job Detection System** is a machine learning-based web application designed to identify potentially fraudulent job postings. It analyzes job descriptions and predicts whether a job posting is potentially genuine or fake.

The system aims to help job seekers recognize suspicious job advertisements and make safer employment decisions.

## Features
- Analyze job postings using machine learning.
- Predict whether a job posting is potentially fake or genuine.
- Display the probability of a posting being fake.
- Provide instant prediction results.
- Maintain prediction history during the current page session.
- Simple and user-friendly web interface.

## Technologies Used

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python
- Flask
- Flask-CORS

**Machine Learning**
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib

## Project Structure

```text
AI-Fake-Job-Detection/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model/
│   └── fake_job_model.pkl
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    └── script.js
```

## Machine Learning Workflow

1. Load and preprocess the job posting dataset.
2. Convert textual information into numerical features using TF-IDF.
3. Train a Logistic Regression classification model.
4. Save the trained model using Joblib.
5. Load the model into the Flask backend.
6. Accept job posting details from the frontend.
7. Predict whether the posting is potentially fake or genuine.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/grieshmas