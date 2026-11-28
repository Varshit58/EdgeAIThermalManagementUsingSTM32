
import pandas as pd
import time
from pathlib import Path

CSV_PATH = Path(r"C:\Users\saiva\Desktop\live_sensors.CSV")

TEMP_COLUMN = "CPU (Tctl/Tdie) [°C]"
USAGE_COLUMN = "Core Usage (avg) [%]"

print("Reading HWiNFO log. Press Ctrl+C to stop.")

while True:
    try:
        df = pd.read_csv(CSV_PATH, encoding="cp1252")

        # Convert both sensor columns to numbers.
        df[TEMP_COLUMN] = pd.to_numeric(df[TEMP_COLUMN], errors="coerce")
        df[USAGE_COLUMN] = pd.to_numeric(df[USAGE_COLUMN], errors="coerce")

        # Ignore incomplete rows and find the newest valid sample.
        valid = df.dropna(subset=[TEMP_COLUMN, USAGE_COLUMN])

        if valid.empty:
            print("Waiting for valid sensor readings...")
        else:
            row = valid.iloc[-1]
            temp = row[TEMP_COLUMN]
            usage = row[USAGE_COLUMN]

            print(
                f"CPU temperature: {temp:.1f} °C | "
                f"CPU usage: {usage:.1f}%"
            )

        time.sleep(1)

    except PermissionError:
        print("CSV is busy. Retrying...")
        time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped.")
        break
    except Exception as e:
        print("Error:", e)
        time.sleep(2)
