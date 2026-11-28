
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "laptop_temp_5s_regression_windows (1).csv"
MODEL_PATH = BASE_DIR / "cpu_temp_model.joblib"

TARGET = "target_temp_5s_c"
GROUP = "session"

# Load the original dataset and saved model.
df = pd.read_csv(DATA_PATH)
saved = joblib.load(MODEL_PATH)
feature_cols = saved["feature_cols"]

df = df.dropna(subset=feature_cols + [TARGET, GROUP]).copy()

X = df[feature_cols]
y = df[TARGET]
groups = df[GROUP]

# Each session is held out in turn.
logo = LeaveOneGroupOut()
results = []

print("Leave-one-session-out evaluation")
print("=" * 55)

for train_idx, test_idx in logo.split(X, y, groups):
    test_session = groups.iloc[test_idx].iloc[0]

    # Train a fresh model without seeing the held-out session.
    fresh_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    fresh_model.fit(X.iloc[train_idx], y.iloc[train_idx])

    actual = y.iloc[test_idx].to_numpy()
    predicted = fresh_model.predict(X.iloc[test_idx])

    # Baseline: predict that temperature stays at its latest value.
    baseline = X.iloc[test_idx]["temp_t09_c"].to_numpy()

    model_mae = mean_absolute_error(actual, predicted)
    model_rmse = np.sqrt(mean_squared_error(actual, predicted))
    model_r2 = r2_score(actual, predicted)

    baseline_mae = mean_absolute_error(actual, baseline)
    baseline_rmse = np.sqrt(mean_squared_error(actual, baseline))

    results.append({
        "session": test_session,
        "samples": len(test_idx),
        "model_MAE_C": model_mae,
        "model_RMSE_C": model_rmse,
        "model_R2": model_r2,
        "baseline_MAE_C": baseline_mae,
        "baseline_RMSE_C": baseline_rmse
    })

    print(f"\nHeld-out session: {test_session}")
    print(f"Samples: {len(test_idx)}")
    print(f"Model MAE: {model_mae:.3f} °C")
    print(f"Model RMSE: {model_rmse:.3f} °C")
    print(f"Model R²: {model_r2:.3f}")
    print(f"Baseline MAE: {baseline_mae:.3f} °C")
    print(f"Baseline RMSE: {baseline_rmse:.3f} °C")

results_df = pd.DataFrame(results)

print("\n" + "=" * 55)
print("MEAN ACROSS HELD-OUT SESSIONS")
print(results_df.select_dtypes(include="number").mean().round(3))

output_path = BASE_DIR / "evaluation_results.csv"
results_df.to_csv(output_path, index=False)
print(f"\nDetailed results saved to: {output_path}")
