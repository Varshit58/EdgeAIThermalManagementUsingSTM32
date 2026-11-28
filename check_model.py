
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

X = df[features]
y = df[target]
groups = df["session"].astype(str)

print("Examples:", len(df))
print("\nExamples per session:")
print(df.groupby("session").size())

logo = LeaveOneGroupOut()
all_true, all_pred, all_baseline = [], [], []

for train_idx, test_idx in logo.split(X, y, groups):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    pred = model.predict(X.iloc[test_idx])
    actual = y.iloc[test_idx].to_numpy()

    # Predict using only the most recent historical temperature
    baseline = df.iloc[test_idx]["temp_t09_c"].to_numpy()

    print(f"\nHeld-out session: {groups.iloc[test_idx[0]]}")
    print(f"Model MAE:    {mean_absolute_error(actual, pred):.2f} °C")
    print(f"Baseline MAE: {mean_absolute_error(actual, baseline):.2f} °C")

    all_true.extend(actual)
    all_pred.extend(pred)
    all_baseline.extend(baseline)

print("\nOverall across held-out sessions:")
print(f"Model MAE:    {mean_absolute_error(all_true, all_pred):.2f} °C")
print(f"Baseline MAE: {mean_absolute_error(all_true, all_baseline):.2f} °C")
