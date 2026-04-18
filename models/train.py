import pandas as pd
import joblib

from utils import clean_text

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import classification_report, confusion_matrix

from sklearn.model_selection import cross_val_score

import matplotlib.pyplot as plt
import seaborn as sns


# =========================
# Load Dataset
# =========================

df = pd.read_csv("data/reviews.csv")

print("Dataset Loaded")
print(df.head())


# =========================
# Clean Text
# =========================

df["clean_text"] = df["review_text"].apply(clean_text)


# =========================
# Features & Labels
# =========================

X = df["clean_text"]

y = df["sentiment"]


# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# =========================
# Build Pipeline
# =========================

pipeline = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2), max_features=5000, min_df=1, max_df=0.9
            ),
        ),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)


# =========================
# Train Model
# =========================

pipeline.fit(X_train, y_train)

print("Model Trained")


# =========================
# Predictions
# =========================

y_pred = pipeline.predict(X_test)


# =========================
# Evaluation
# =========================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")

print(cm)


# =========================
# Confusion Matrix Plot
# =========================

plt.figure()

sns.heatmap(cm, annot=True, fmt="d")

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# =========================
# Cross Validation
# =========================

scores = cross_val_score(pipeline, X, y, cv=5)

print("\nCross Validation Accuracy:", scores.mean())


# =========================
# Top Words Extraction
# =========================

feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()


coefficients = pipeline.named_steps["model"].coef_[0]


top_positive = sorted(zip(coefficients, feature_names), reverse=True)[:10]


top_negative = sorted(zip(coefficients, feature_names))[:10]


print("\nTop Positive Words:\n")

for coef, word in top_positive:
    print(word, coef)


print("\nTop Negative Words:\n")

for coef, word in top_negative:
    print(word, coef)


# =========================
# Save Model
# =========================

joblib.dump(pipeline, "models/sentiment_model.joblib")

print("\nModel Saved Successfully!")
