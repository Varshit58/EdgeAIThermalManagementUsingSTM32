
from pathlib import Path
import pandas as pd

DATA_PATH = (
    Path(__file__).resolve().parent
    / "laptop_temp_5s_regression_windows (1).csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset columns:")
print(df.columns.tolist())

for session_name in df["session"].unique():
    part = df[df["session"] == session_name].copy()

    print(f"\n{'=' * 50}")
    print("SESSION:", session_name)
    print("Rows:", len(part))

    # Inspect the largest rises between the latest history value
    # and the five-second-ahead target.
    part["latest_temp"] = part["temp_t09_c"]
    part["target_change"] = (
        part["target_temp_5s_c"] - part["latest_temp"]
    )

    print("\nLargest positive temperature changes:")
    cols = [
        "input_start", "input_end", "target_time",
        "latest_temp", "target_temp_5s_c", "target_change"
    ]

    available_cols = [c for c in cols if c in part.columns]

    print(
        part.nlargest(10, "target_change")[available_cols]
        .to_string(index=False)
    )
