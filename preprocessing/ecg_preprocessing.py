from pathlib import Path
import numpy as np

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
def prepare_dataset():
    project_root = Path(__file__).resolve().parent.parent
    raw_csv = project_root / "data" / "raw" / "ecg_dataset.csv"
    processed_dir = Path(PROCESSED_DIR)
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "ecg_dataset.npz"

    if raw_csv.exists():
        import pandas as pd

        df = pd.read_csv(raw_csv)
        if df.empty or "label" not in df.columns:
            raise ValueError("No ECG segments were created.")

        feature_cols = [c for c in df.columns if c != "label"]
        X = df[feature_cols].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy(dtype=np.int64)

        if len(X) == 0:
            raise ValueError("No ECG segments were created.")

        np.savez_compressed(str(output_path), X=X, y=y)
        return str(output_path)

    all_segments = []
    all_labels = []

    for record_name in RECORDS:
        try:
            signal, annotation = load_record(record_name)
            clean_signal = preprocess_signal(signal)
            segments, labels = extract_segments(clean_signal, annotation)
            all_segments.extend(segments)
            all_labels.extend(labels)
        except Exception as error:
            print("Error:", record_name, error)

    X = np.array(all_segments, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    if len(X) == 0:
        raise ValueError("No ECG segments were created.")

    np.savez_compressed(str(output_path), X=X, y=y)
    return str(output_path)