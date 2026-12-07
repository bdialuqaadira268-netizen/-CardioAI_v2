
import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "ecg_dataset.npz"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "saved_model"
)

os.makedirs(MODEL_DIR, exist_ok=True)


def extract_features(signal):

    features = [
        np.mean(signal),
        np.std(signal),
        np.min(signal),
        np.max(signal),
        np.median(signal),
        np.var(signal),
        np.ptp(signal),
        np.sqrt(np.mean(signal ** 2))
    ]

    features.extend(np.percentile(
        signal,
        [10, 25, 50, 75, 90]
    ))

    fft = np.abs(np.fft.rfft(signal))

    features.extend(
        fft[:30]
    )

    return np.array(features, dtype=np.float32)


def train_model():

    dataset = np.load(DATA_PATH)

    X = dataset["X"]
    y = dataset["y"]

    X_features = np.array([
        extract_features(signal)
        for signal in X
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X_features,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    )

    print("Training AI model...")

    model.fit(X_train, y_train)

    model_path = os.path.join(
        MODEL_DIR,
        "cardioai_model.pkl"
    )

    joblib.dump(model, model_path)

    print("Model trained and saved!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return model, X_test, y_test


if __name__ == "__main__":
    train_model()
# train_ml.py
