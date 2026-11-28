
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("laptop_temp_5s_regression_windows_clean.csv")
df["input_start"] = pd.to_datetime(df["input_start"])

target = "target_temp_5s_c"

# Temperature and CPU usage features
features = [
    c for c in df.columns
    if c.startswith("temp_t") or c.startswith("usage_t")
] + ["session"]

# 2. Chronological split within each session
train_ids = []
test_ids = []

for _, group in df.sort_values("input_start").groupby("session"):
    ids = group.index.tolist()
    split = int(len(ids) * 0.8)

    # Leave a 10-row gap to reduce window overlap
    train_ids.extend(ids[:max(0, split - 10)])
    test_ids.extend(ids[split:])

X_train = df.loc[train_ids, features]
y_train = df.loc[train_ids, target]

X_test = df.loc[test_ids, features]
y_test = df.loc[test_ids, target]

# 3. Encode session category
preprocessor = ColumnTransformer(
    [
        (
            "session_encoder",
            OneHotEncoder(handle_unknown="ignore"),
            ["session"]
        )
    ],
    remainder="passthrough"
)

# 4. Define models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.08,
        l2_regularization=1.0,
        random_state=42
    )
}

# 5. Train, predict and evaluate
results = {}
trained_models = {}

for name, model in models.items():
    pipeline = make_pipeline(preprocessor, model)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE_C": mae,
        "RMSE_C": rmse,
        "R2_percent": r2 * 100
    }
    trained_models[name] = pipeline

# 6. Compare against a simple baseline
baseline = df.loc[test_ids, "temp_t09_c"].to_numpy()

print("\nBaseline: use the latest temperature reading")
print("MAE:", round(mean_absolute_error(y_test, baseline), 3))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, baseline)), 3))
print("R2:", round(r2_score(y_test, baseline) * 100, 2), "%")

print("\nModel comparison")
results_df = pd.DataFrame(results).T
print(results_df.round(3).sort_values("MAE_C"))

# 7. Select model with the lowest MAE
best_name = results_df["MAE_C"].idxmin()
best_model = trained_models[best_name]

joblib.dump(best_model, "best_laptop_temperature_model.pkl")

print("\nBest model by MAE:", best_name)
print("Saved as best_laptop_temperature_model.pkl")
