import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load the dataset
df = pd.read_csv("fake_job_postings.csv")

# Confirm that the dataset has the expected target column
if "fraudulent" not in df.columns:
    raise ValueError("The dataset must contain a 'fraudulent' column.")

# Combine available text columns into one text field
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

available_columns = [col for col in text_columns if col in df.columns]

if not available_columns:
    raise ValueError("No expected text columns were found in the CSV.")

df[available_columns] = df[available_columns].fillna("")

df["job_text"] = df[available_columns].astype(str).agg(" ".join, axis=1)

# Remove rows without text or a valid label
df = df[df["job_text"].str.strip() != ""]
df = df[df["fraudulent"].isin([0, 1])]

X = df["job_text"]
y = df["fraudulent"].astype(int)

print("Dataset rows:", len(df))
print("Label counts:")
print(y.value_counts())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build and train the model
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate on the held-out test set
predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# Save the trained model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/fake_job_model.pkl")

print("\nModel saved to model/fake_job_model.pkl")