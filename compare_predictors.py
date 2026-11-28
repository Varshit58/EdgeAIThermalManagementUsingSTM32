
import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

DATA_PATH = "laptop_temp_5s_regression_windows_clean.csv"
MODEL_PATH = "cpu_temp_model_clean.joblib"

df = pd.read_csv(DATA_PATH)

feature_cols = (
    [f"temp_t{i:02d}_c" for i in range(10)]
    + [f"usage_t{i:02d}_pct" for i in range(10)]
)

df = df.dropna(
    subset=feature_cols + ["target_temp_5s_c", "session"]
).copy()

X = df[feature_cols]
y = df["target_temp_5s_c"]
groups = df["session"]

# Use exactly the same held-out session as the previous experiment.
train_idx, test_idx = next(
    GroupShuffleSplit(
        n_splits=1, test_size=1, random_state=42
    ).split(X, y, groups)
)

test = X.iloc[test_idx]
actual = y.iloc[test_idx].to_numpy()

latest = test["temp_t09_c"].to_numpy()

# Estimate the recent temperature trend.
# The last five samples span four seconds.
recent_trend_per_second = (
    test["temp_t09_c"].to_numpy()
    - test["temp_t05_c"].to_numpy()
) / 4.0

trend_prediction = latest + 5.0 * recent_trend_per_second

# Load the existing Random Forest.
saved = joblib.load(MODEL_PATH)
forest_prediction = saved["model"].predict(test[saved["feature_cols"]])

def evaluate(name, predicted):
    print(f"\n{name}")
    print(f"MAE:  {mean_absolute_error(actual, predicted):.3f} °C")
    print(f"RMSE: {mean_squared_error(actual, predicted) ** 0.5:.3f} °C")
    print(f"R²:   {r2_score(actual, predicted):.3f}")

print("Test session:", groups.iloc[test_idx].iloc[0])
print("Test examples:", len(test))

evaluate("Latest-temperature baseline", latest)
evaluate("Linear temperature-trend predictor", trend_prediction)
evaluate("Random Forest", forest_prediction)
