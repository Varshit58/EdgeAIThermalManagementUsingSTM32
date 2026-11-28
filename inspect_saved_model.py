
import time
from collections import deque
from pathlib import Path

import joblib
import pandas as pd

# ---------------- CONFIGURATION ----------------

CSV_PATH = r"C:\Users\saiva\Desktop\live_sensors.CSV"

# Load the model from the same folder as this Python script.
MODEL_PATH = Path(__file__).resolve().parent / "cpu_temp_model.joblib"

TEMP_COLUMN = "CPU (Tctl/Tdie) [°C]"
USAGE_COLUMN = "Core Usage (avg) [%]"

SAMPLE_INTERVAL = 1.0
HISTORY_LENGTH = 10

# -----------------------------------------------

print("Loading saved model...")

saved = joblib.load(MODEL_PATH)

# The saved file is a dictionary containing the estimator and its features.
model = saved["model"]
feature_cols = saved["feature_cols"]

print("Model loaded:", type(model).__name__)
print("Number of expected features:", len(feature_cols))

if len(feature_cols) != HISTORY_LENGTH * 2:
    raise ValueError(
        f"Expected 20 features, but model expects {len(feature_cols)}."
    )

history = deque(maxlen=HISTORY_LENGTH)


def read_latest_values():
    """Read the latest valid CPU temperature and usage from HWiNFO CSV."""

    df = pd.read_csv(
        CSV_PATH,
        encoding="cp1252",
        on_bad_lines="skip",
        low_memory=False
    )

    # Remove accidental whitespace from CSV headers.
    df.columns = df.columns.astype(str).str.strip()

    if TEMP_COLUMN not in df.columns or USAGE_COLUMN not in df.columns:
        raise ValueError(
            "Could not find the required sensor columns.\n"
            f"Expected temperature: {TEMP_COLUMN}\n"
            f"Expected usage: {USAGE_COLUMN}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df[TEMP_COLUMN] = pd.to_numeric(
        df[TEMP_COLUMN], errors="coerce"
    )
    df[USAGE_COLUMN] = pd.to_numeric(
        df[USAGE_COLUMN], errors="coerce"
    )

    valid = df.dropna(subset=[TEMP_COLUMN, USAGE_COLUMN])

    if valid.empty:
        return None

    row = valid.iloc[-1]

    return (
        float(row[TEMP_COLUMN]),
        float(row[USAGE_COLUMN])
    )


def build_features(history_values):
    """Build features in the exact order expected by the saved model."""

    features = {}

    # Ten temperature readings.
    for i, (temp, usage) in enumerate(history_values):
        features[f"temp_t{i:02d}_c"] = temp

    # Ten CPU usage readings.
    for i, (temp, usage) in enumerate(history_values):
        features[f"usage_t{i:02d}_pct"] = usage

    # Use the model's saved feature list to enforce feature order.
    missing = [col for col in feature_cols if col not in features]

    if missing:
        raise ValueError(f"Missing model features: {missing}")

    return pd.DataFrame(
        [[features[col] for col in feature_cols]],
        columns=feature_cols
    )


def main():
    print("\nReading live HWiNFO sensor data.")
    print("Press Ctrl+C to stop.\n")

    last_sample = None

    while True:
        try:
            values = read_latest_values()

            if values is not None and values != last_sample:
                temp, usage = values

                history.append((temp, usage))
                last_sample = values

                if len(history) < HISTORY_LENGTH:
                    print(
                        f"Collecting history: "
                        f"{len(history)}/{HISTORY_LENGTH} readings"
                    )

                else:
                    X = build_features(list(history))

                    prediction = float(model.predict(X)[0])
                    latest_temp = history[-1][0]

                    print(
                        f"Current CPU: {latest_temp:.1f} °C | "
                        f"Predicted in 5 s: {prediction:.1f} °C | "
                        f"Baseline prediction: {latest_temp:.1f} °C"
                    )

            time.sleep(SAMPLE_INTERVAL)

        except PermissionError:
            print(
                "HWiNFO CSV is temporarily busy. Retrying..."
            )
            time.sleep(1)

        except pd.errors.EmptyDataError:
            print("HWiNFO CSV is temporarily empty. Retrying...")
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        print(f"\nError: {error}")
