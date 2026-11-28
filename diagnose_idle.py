
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "laptop_temp_5s_regression_windows (1).csv"
MODEL = BASE / "cpu_temp_model.joblib"

df = pd.read_csv(DATA)
saved = joblib.load(MODEL)
model = saved["model"]
cols = saved["feature_cols"]

idle = df[df["session"].astype(str).str.lower() == "idle"].dropna(
    subset=cols + ["target_temp_5s_c"]
).copy()

X = idle[cols]
actual = idle["target_temp_5s_c"].to_numpy()
pred = model.predict(X)
latest = idle["temp_t09_c"].to_numpy()

print("Idle rows:", len(idle))
print("Latest temperature range:", np.min(latest), "to", np.max(latest))
print("Target temperature range:", np.min(actual), "to", np.max(actual))
print("Prediction range:", np.min(pred), "to", np.max(pred))

idle["prediction"] = pred
idle["baseline"] = latest
idle["absolute_error"] = np.abs(actual - pred)
idle["baseline_error"] = np.abs(actual - latest)

print("\nWorst 10 idle predictions:")
print(
    idle.nlargest(10, "absolute_error")[
        ["temp_t09_c", "target_temp_5s_c", "prediction",
         "baseline", "absolute_error", "baseline_error"]
    ].to_string(index=False)
)
