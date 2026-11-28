
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("laptop_temp_5s_regression_windows (1).csv")

temp_cols = [f"temp_t{i:02d}_c" for i in range(10)]
usage_cols = [f"usage_t{i:02d}_pct" for i in range(10)]
features = temp_cols + usage_cols
target = "target_temp_5s_c"

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=features + [target, "session"]).copy()

# Learn the change from the latest temperature to the future temperature
latest_temp = df["temp_t09_c"].to_numpy()
delta_target = df[target].to_numpy() - latest_temp

X = df[features]
groups = df["session"].astype(str)
logo = LeaveOneGroupOut()

all_actual, all_pred, all_baseline = [], [], []

for train_idx, test_idx in logo.split(X, delta_target, groups):
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X.iloc[train_idx], delta_target[train_idx])

    predicted_delta = model.predict(X.iloc[test_idx])
    predicted_temp = latest_temp[test_idx] + predicted_delta
    actual_temp = df[target].to_numpy()[test_idx]
    baseline_temp = latest_temp[test_idx]

    model_mae = mean_absolute_error(actual_temp, predicted_temp)
    baseline_mae = mean_absolute_error(actual_temp, baseline_temp)

    session_name = groups.iloc[test_idx[0]]
    print(f"\nHeld-out session: {session_name}")
    print(f"Delta model MAE: {model_mae:.2f} °C")
    print(f"Latest-temp baseline MAE: {baseline_mae:.2f} °C")

    all_actual.extend(actual_temp)
    all_pred.extend(predicted_temp)
    all_baseline.extend(baseline_temp)

print("\nOverall:")
print(f"Delta model MAE: {mean_absolute_error(all_actual, all_pred):.2f} °C")
print(f"Baseline MAE:    {mean_absolute_error(all_actual, all_baseline):.2f} °C")
