from pathlib import Path
import numpy as np
import pandas as pd


def _get_raw_dir() -> Path:
    raw_dir = Path(__file__).resolve().parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir


def generate_fallback_ecg_dataset(n_samples: int = 500, signal_length: int = 180, fs: int = 360) -> Path:
    rng = np.random.default_rng(42)
    t = np.linspace(0, signal_length / fs, signal_length)
    rows = []

    for _ in range(n_samples):
        label = int(rng.choice([0, 1], p=[0.6, 0.4]))
        hr = rng.uniform(60, 90) if label == 0 else rng.uniform(100, 150)
        freq = hr / 60.0
        period = 1.0 / freq
        phase = (t % period) / period

        qrs = 1.15 * np.exp(-((phase - 0.25)  **2) / 0.0012) - 0.25 * np.exp(-((phase - 0.21) ** 2) / 0.0008)
        t_wave = 0.32 * np.exp(-((phase - 0.48) ** 2) / 0.006)
        baseline = 0.1 * np.sin(2 * np.pi * freq * t)
        noise = rng.normal(0, 0.04 if label == 0 else 0.11, signal_length)

        signal = baseline + qrs + t_wave + noise
        row = {f"s_{i}": float(signal[i]) for i in range(signal_length)}
        row["label"] = label
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = _get_raw_dir() / "ecg_dataset.csv"
    df.to_csv(out_path, index=False)
    return out_path


def download_dataset() -> Path:
    return generate_fallback_ecg_dataset()


def main():
    path = download_dataset()
    print(f"Dataset ready at: {path}")


if 'name' == "main":
    main()