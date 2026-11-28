import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.dummy import DummyRegressor


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_PATH = "laptop_temp_5s_regression_windows_clean.csv"
MODEL_PATH = "cpu_temp_model_clean.joblib"


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Total rows:", len(df))


# ============================================================
# 3. DEFINE FEATURES AND TARGET
# ============================================================

feature_cols = (
    [f"temp_t{i:02d}_c" for i in range(10)]
    + [f"usage_t{i:02d}_pct" for i in range(10)]
)

target_col = "target_temp_5s_c"

required = feature_cols + [
    target_col,
    "session",
    "target_time"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")


# ============================================================
# 4. CLEAN DATA
# ============================================================

df = df.dropna(subset=required).copy()

# Ensure timestamps are properly interpreted
df["target_time"] = pd.to_datetime(
    df["target_time"],
    errors="coerce"
)

df = df.dropna(subset=["target_time"])

# Sort readings chronologically within each session
df = df.sort_values(
    ["session", "target_time"]
).reset_index(drop=True)

print("\nSession counts:")
print(df["session"].value_counts())


# ============================================================
# 5. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_parts = []
val_parts = []
test_parts = []

# Assumes approximately 1-second-spaced samples
# and overlapping input windows.
gap = 15

for session_name, session_df in df.groupby(
    "session",
    sort=False
):

    session_df = session_df.reset_index(drop=True)

    n = len(session_df)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # Training: first 70%
    train_part = session_df.iloc[
        :train_end - gap
    ]

    # Validation: next 15%
    val_part = session_df.iloc[
        train_end + gap:val_end - gap
    ]

    # Testing: final 15%
    test_part = session_df.iloc[
        val_end + gap:
    ]

    train_parts.append(train_part)
    val_parts.append(val_part)
    test_parts.append(test_part)


# Combine all workload conditions
train_df = pd.concat(
    train_parts,
    ignore_index=True
)

val_df = pd.concat(
    val_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)


# Extract features and targets
X_train = train_df[feature_cols]
y_train = train_df[target_col]

X_val = val_df[feature_cols]
y_val = val_df[target_col]

X_test = test_df[feature_cols]
y_test = test_df[target_col]


# Display split information
print("\nTraining sessions:")
print(sorted(train_df["session"].unique()))

print("\nValidation sessions:")
print(sorted(val_df["session"].unique()))

print("\nTesting sessions:")
print(sorted(test_df["session"].unique()))

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))


# ============================================================
# 6. TRAIN RANDOM FOREST REGRESSION MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nRandom Forest training completed.")


# ============================================================
# 7. TRAIN BASELINE MODEL
# ============================================================

baseline = DummyRegressor(
    strategy="mean"
)

baseline.fit(X_train, y_train)


# ============================================================
# 8. GENERATE PREDICTIONS
# ============================================================

# Random Forest predictions
pred = model.predict(X_test)

# Mean-temperature baseline predictions
baseline_mean_pred = baseline.predict(X_test)

# Latest-temperature baseline
latest_temp = X_test[
    "temp_t09_c"
].to_numpy()


# ============================================================
# 9. PERFORMANCE METRICS
# ============================================================

def report(name, actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        actual,
        predicted
    )

    print(f"\n{name}")

    print(f"MAE:  {mae:.3f} °C")
    print(f"MSE:  {mse:.3f} °C²")
    print(f"RMSE: {rmse:.3f} °C")
    print(f"R²:   {r2:.3f}")


# Evaluate Random Forest
report(
    "Random Forest",
    y_test,
    pred
)

# Evaluate latest-temperature baseline
report(
    "Latest-temperature baseline",
    y_test,
    latest_temp
)

# Evaluate mean-temperature baseline
report(
    "Mean-temperature baseline",
    y_test,
    baseline_mean_pred
)


# ============================================================
# 10. SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    {
        "model": model,
        "feature_cols": feature_cols
    },
    MODEL_PATH
)

print(f"\nSaved model to: {MODEL_PATH}")


# ============================================================
# 11. SAVE TEST PREDICTIONS TO CSV
# ============================================================

results_df = test_df[
    ["session", "target_time", target_col]
].copy()

results_df["predicted_temp_5s_c"] = pred

results_df["prediction_error_c"] = (
    results_df[target_col]
    - results_df["predicted_temp_5s_c"]
)

results_df.to_csv(
    "temperature_prediction_results.csv",
    index=False
)

print(
    "\nTest predictions saved to "
    "temperature_prediction_results.csv"
)


# ============================================================
# 12. FINAL DATASET INFORMATION
# ============================================================

print("\nFinal session counts:")
print(df["session"].value_counts())

print("\nEvaluation completed successfully.")