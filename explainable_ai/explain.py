
import os
import joblib
import numpy as np

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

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


def explain_model():

    data = np.load(DATA_PATH)

    X = np.array([
        extract_features(signal)
        for signal in data["X"]
    ])

    y = data["y"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    print("Feature importance:")

    for index, value in enumerate(
        result.importances_mean
    ):
        print(
            f"Feature {index + 1}: {value:.5f}"
        )


if __name__ == "__main__":
    explain_model()
# explain.py
