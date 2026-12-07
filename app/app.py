
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

from models.train_ml import extract_features
from database.database import (
    create_tables,
    save_prediction
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "saved_model",
    "cardioai_model.pkl"
)

CLASS_NAMES = [
    "Normal",
    "Supraventricular",
    "Ventricular",
    "Fusion",
    "Unknown"
]


st.set_page_config(
    page_title="CardioAI",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ CardioAI")
st.subheader("ECG-Based Heart Arrhythmia Analysis")

st.write(
    "Educational ECG signal classification system."
)

st.warning(
    "This application is for educational research "
    "and does not provide medical diagnosis."
)

if not os.path.exists(MODEL_PATH):

    st.error(
        "Model not found. Please train the model first."
    )

else:

    model = joblib.load(MODEL_PATH)

    uploaded_file = st.file_uploader(
        "Upload ECG CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            numeric_df = df.select_dtypes(
                include=[np.number]
            )

            signal = numeric_df.iloc[:, 0].dropna().to_numpy(
                dtype=np.float32
            )

            if len(signal) != 360:

                st.error(
                    "Please upload a CSV containing "
                    "exactly 360 ECG samples in one column."
                )

            else:

                st.line_chart(signal)

                if st.button("Analyze ECG"):

                    features = extract_features(signal)

                    features = features.reshape(1, -1)

                    prediction = int(
                        model.predict(features)[0]
                    )

                    probabilities = model.predict_proba(
                        features
                    )[0]

                    confidence = float(
                        probabilities[prediction]
                    )

                    result = CLASS_NAMES[prediction]

                    st.success(
                        f"Model classification: {result}"
                    )

                    st.metric(
                        "Model confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    create_tables()

                    save_prediction(
                        result,
                        confidence
                    )

                    st.info(
                        "This is a model prediction, "
                        "not a medical diagnosis."
                    )

        except Exception as error:

            st.error(
                f"Could not process file: {error}"
            )
# app.py
