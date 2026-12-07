
import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from models.train_ml import extract_features

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "ecg_dataset.npz"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "saved_model", "cardioai_model.pkl"
)


def evaluate_model():

    dataset = np.load(DATA_PATH)

    X = dataset["X"]
    y = dataset["y"]

    X = np.array([
        extract_features(signal)
        for signal in X
    ])

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion Matrix:")

    print(confusion_matrix(
        y_test,
        predictions
    ))

    return accuracy


if __name__ == "__main__":
    evaluate_model()
# evaluate_model.py
