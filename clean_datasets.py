import os
import pandas as pd

INPUT_FILES = {
    "idle": "idle.CSV",
    "gaming": "gaming.CSV",
    "normal": "normal.CSV",
}
OUTPUT_DIR = "fixed_cpu_datasets"
TEMP_COL = "CPU (Tctl/Tdie) [°C]"
USAGE_COL = "Core Usage (avg) [%]"

os.makedirs(OUTPUT_DIR, exist_ok=True)
all_windows = []
report_lines = []

for session, path in INPUT_FILES.items():
    if not os.path.exists(path):
        print(f"SKIP: {path} not found. Put it beside this script or edit INPUT_FILES.")
        continue

    df = pd.read_csv(path, encoding="cp1252", low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    # HWiNFO may append a repeated header at the end of a log.
    df = df[df["Date"].astype(str).str.strip().str.lower() != "date"].copy()
    timestamp = pd.to_datetime(
        df["Date"].astype(str).str.strip() + " " +
        df["Time"].astype(str).str.strip(),
        dayfirst=True, errors="coerce"
    )
    df["timestamp"] = timestamp
    df["temp"] = pd.to_numeric(df[TEMP_COL], errors="coerce")
    df["usage"] = pd.to_numeric(df[USAGE_COL], errors="coerce")
    df = df.dropna(subset=["timestamp", "temp", "usage"])
    df = df[df["temp"].between(20, 110) & df["usage"].between(0, 100)]
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    # Average readings within each second. Never fill missing seconds.
    sec = df.set_index("timestamp")[["temp", "usage"]].resample("1s").mean()
    windows = []
    for end_time in sec.index:
        start_time = end_time - pd.Timedelta(seconds=9)
        target_time = end_time + pd.Timedelta(seconds=5)
        required = pd.date_range(start_time, target_time, freq="1s")
        chunk = sec.reindex(required)

        # Keep only complete, uninterrupted 15-second spans.
        if chunk.isna().any().any():
            continue

        history_times = pd.date_range(start_time, end_time, freq="1s")
        history = sec.loc[history_times]
        row = {
            "session": session,
            "input_start": start_time.isoformat(),
            "input_end": end_time.isoformat(),
            "target_time": target_time.isoformat(),
        }
        for i, value in enumerate(history["temp"].tolist()):
            row[f"temp_t{i:02d}_c"] = float(value)
        for i, value in enumerate(history["usage"].tolist()):
            row[f"usage_t{i:02d}_pct"] = float(value)
        row["target_temp_5s_c"] = float(sec.loc[target_time, "temp"])
        windows.append(row)

    out = pd.DataFrame(windows)
    out.to_csv(os.path.join(OUTPUT_DIR, f"{session}_windows_clean.csv"), index=False)
    all_windows.append(out)

    diff = sec["temp"].diff()
    report_lines.append(
        f"{session}: valid raw rows={len(df)}, complete windows={len(out)}, "
        f"largest +1-second change={diff.max():.1f} C, "
        f"largest -1-second change={diff.min():.1f} C"
    )

if all_windows:
    combined = pd.concat(all_windows, ignore_index=True)
    combined.to_csv(
        os.path.join(OUTPUT_DIR, "laptop_temp_5s_regression_windows_clean.csv"),
        index=False
    )
    report_lines.append(f"Combined rows: {len(combined)}")
    report_lines.append(
        "Columns preserve the model format: 10 temperature samples, 10 usage samples, "
        "and temperature target 5 seconds after the final input sample."
    )

with open(os.path.join(OUTPUT_DIR, "cleaning_report.txt"), "w", encoding="utf-8") as f:
    f.write("\\n".join(report_lines) + "\\n")
print("\\n".join(report_lines))
