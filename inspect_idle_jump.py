
import pandas as pd

CSV_PATH = r"C:\Users\saiva\Desktop\idle.CSV"

df = pd.read_csv(
    CSV_PATH,
    encoding="cp1252",
    on_bad_lines="skip"
)

print("Available columns:")
print(df.columns.tolist())

temp_col = "CPU (Tctl/Tdie) [°C]"
usage_col = "Core Usage (avg) [%]"

if temp_col not in df.columns:
    print("\nTemperature column not found.")
    raise SystemExit

df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce")

if usage_col in df.columns:
    df[usage_col] = pd.to_numeric(df[usage_col], errors="coerce")

# Display raw readings around the reported jump.
# These are the approximate timestamps from your dataset.
time_col = next(
    (c for c in df.columns
     if "time" in c.lower() or "date" in c.lower()),
    None
)

if time_col:
    print("\nTime column:", time_col)
    print(
        df[[time_col, temp_col] +
           ([usage_col] if usage_col in df.columns else [])]
        .to_string(index=False)
    )
else:
    print("\nNo obvious time column found.")
    print(df[[temp_col] +
             ([usage_col] if usage_col in df.columns else [])]
          .iloc[1980:2020].to_string(index=True))
