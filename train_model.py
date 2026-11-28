
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor

DATA_PATH = "laptop_temp_5s_regression_windows_clean.csv"
MODEL_PATH = "cpu_temp_model_clean.joblib"

df = pd.read_csv(DATA_PATH)

feature_cols = (
    [f"temp_t{i:02d}_c" for i in range(10)]
    + [f"usage_t{i:02d}_pct" for i in range(10)]
)

target_col = "target_temp_5s_c"

required = feature_cols + [target_col, "session"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=required).copy()

X = df[feature_cols]
y = df[target_col]
groups = df["session"]

# Hold out complete sessions to reduce data leakage.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=1,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Training sessions:", sorted(groups.iloc[train_idx].unique()))
print("Test sessions:", sorted(groups.iloc[test_idx].unique()))
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

# Simple baseline: predict the latest observed temperature.
latest_temp = X_test["temp_t09_c"].to_numpy()

pred = model.predict(X_test)
baseline_mean_pred = baseline.predict(X_test)

def report(name, actual, predicted):
    print(f"\n{name}")
    print(f"MAE:  {mean_absolute_error(actual, predicted):.3f} °C")
    print(f"RMSE: {mean_squared_error(actual, predicted) ** 0.5:.3f} °C")
    print(f"R²:   {r2_score(actual, predicted):.3f}")

report("Random Forest", y_test, pred)
report("Latest-temperature baseline", y_test, latest_temp)
report("Mean-temperature baseline", y_test, baseline_mean_pred)

# Save the trained model and feature order.
joblib.dump(
    {
        "model": model,
        "feature_cols": feature_cols
    },
    MODEL_PATH
)

print(f"\nSaved model to: {MODEL_PATH}")
print("\n session count:")
print(df["session"].value_counts())
