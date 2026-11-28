"""
================================================================================
Edge AI-Based Intelligent Thermal Management System for Computing Devices
================================================================================
Real-Time Predictive Inference Engine: live_predict.py
================================================================================
Key Capabilities:
1. Loads trained model (cpu_temp_model_final.joblib) and feature schemas.
2. Timestamp-based sample identification: Processes valid new samples even when
   temperature and CPU usage remain identical across consecutive seconds.
3. Stale data detection: Monitors telemetry freshness and issues warnings when
   HWiNFO log timestamps cease advancing.
4. Robust sliding window history: Maintains a 10-sample rolling buffer (1 Hz).
5. Forecasts CPU temperature 5 seconds into the future with ensemble uncertainty.
6. Clean separation of live HWiNFO monitoring from validated simulation mode.
================================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import deque

# Reconfigure console encoding for Windows consoles
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import joblib

# Default file paths
DEFAULT_MODEL_PATHS = [
    Path("outputs") / "cpu_temp_model_final.joblib",
    Path("cpu_temp_model_clean.joblib")
]

# Possible default locations for live HWiNFO sensor CSV
CANDIDATE_HWINFO_PATHS = [
    Path("live_sensors.CSV"),
    Path(r"C:\Users\saiva\Desktop\live_sensors.CSV")
]

TEMP_COLUMN = "CPU (Tctl/Tdie) [°C]"
USAGE_COLUMN = "Core Usage (avg) [%]"

HISTORY_LENGTH = 10
PREDICTION_HORIZON_S = 5.0
SAMPLE_INTERVAL_S = 1.0
TARGET_COL = "target_temp_5s_c"
DEFAULT_STALE_TIMEOUT_S = 5.0


def resolve_default_hwinfo_path():
    """Returns the first existing default HWiNFO CSV location."""
    for p in CANDIDATE_HWINFO_PATHS:
        if p.exists():
            return p
    return CANDIDATE_HWINFO_PATHS[0]


class ThermalPredictor:
    """
    Encapsulates trained model loading, feature construction, validation,
    and real-time inference with ensemble uncertainty estimation.
    """

    def __init__(self, model_path=None):
        self.model_path = self._locate_model(model_path)
        print(f"[INIT] Loading model artifact from: '{self.model_path}'")

        try:
            saved = joblib.load(self.model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model file '{self.model_path}': {e}")

        if not isinstance(saved, dict) or "model" not in saved or "feature_cols" not in saved:
            raise ValueError(f"Model file '{self.model_path}' is missing 'model' or 'feature_cols' keys.")

        self.model = saved["model"]
        self.feature_cols = saved["feature_cols"]
        self.model_name = saved.get("model_name", type(self.model).__name__)
        self.horizon_s = saved.get("prediction_horizon_s", PREDICTION_HORIZON_S)

        # Enforce exact feature count
        if len(self.feature_cols) != HISTORY_LENGTH * 2:
            raise ValueError(
                f"Feature list count mismatch: Expected {HISTORY_LENGTH * 2} features, "
                f"got {len(self.feature_cols)}."
            )

        print(f"[INIT] Model loaded: '{self.model_name}' ({type(self.model).__name__})")
        print(f"[INIT] Expected features ({len(self.feature_cols)}): {self.feature_cols[:2]} ... {self.feature_cols[-2:]}")
        print(f"[INIT] Forecast horizon: {self.horizon_s:.1f} seconds")

    @staticmethod
    def _locate_model(custom_path):
        if custom_path and Path(custom_path).exists():
            return Path(custom_path)
        for p in DEFAULT_MODEL_PATHS:
            if p.exists():
                return p
        raise FileNotFoundError(
            f"No valid model file found. Checked: {[str(p) for p in DEFAULT_MODEL_PATHS]}"
        )

    def validate_input_sequence(self, history_values):
        """
        Validates the sliding window sequence:
        - Must contain exactly HISTORY_LENGTH (10) pairs of (temp, usage).
        - Temperature must fall within physically possible bounds: [15.0°C, 115.0°C].
        - CPU usage must fall within bounds: [0.0%, 100.0%].
        """
        if len(history_values) != HISTORY_LENGTH:
            raise ValueError(
                f"Invalid input length: Expected {HISTORY_LENGTH} readings, got {len(history_values)}."
            )

        validated = []
        for i, item in enumerate(history_values):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise TypeError(f"Item {i} must be a (temp, usage) tuple/list. Got: {item}")

            temp, usage = item
            try:
                temp = float(temp)
                usage = float(usage)
            except (ValueError, TypeError):
                raise ValueError(f"Non-numeric values at index {i}: temp={temp}, usage={usage}")

            if np.isnan(temp) or np.isinf(temp) or temp < 15.0 or temp > 115.0:
                raise ValueError(f"Temperature value out of physical bounds [15°C, 115°C] at step {i}: {temp}°C")

            if np.isnan(usage) or np.isinf(usage) or usage < 0.0 or usage > 100.0:
                raise ValueError(f"CPU usage value out of physical bounds [0%, 100%] at step {i}: {usage}%")

            validated.append((temp, usage))

        return validated

    def build_feature_dataframe(self, validated_history):
        """
        Constructs DataFrame strictly ordered according to self.feature_cols.
        """
        features = {}
        for i, (temp, usage) in enumerate(validated_history):
            features[f"temp_t{i:02d}_c"] = temp
            features[f"usage_t{i:02d}_pct"] = usage

        missing = [c for c in self.feature_cols if c not in features]
        if missing:
            raise ValueError(f"Constructed features missing required columns: {missing}")

        row = [features[c] for c in self.feature_cols]
        return pd.DataFrame([row], columns=self.feature_cols)

    def predict(self, history_values):
        """
        Executes prediction and calculates uncertainty.
        Returns dictionary of results.
        """
        validated_history = self.validate_input_sequence(history_values)
        X = self.build_feature_dataframe(validated_history)

        pred_temp = float(self.model.predict(X)[0])
        current_temp, current_usage = validated_history[-1]

        # Calculate prediction uncertainty if ensemble trees are available
        uncertainty_std = None
        if hasattr(self.model, "estimators_") and len(self.model.estimators_) > 0:
            tree_preds = np.array([tree.predict(X.values)[0] for tree in self.model.estimators_])
            uncertainty_std = float(np.std(tree_preds))

        pred_delta = pred_temp - current_temp

        return {
            "timestamp": datetime.now().isoformat(),
            "current_temp_c": current_temp,
            "current_usage_pct": current_usage,
            "predicted_temp_5s_c": pred_temp,
            "predicted_delta_5s_c": pred_delta,
            "uncertainty_std_c": uncertainty_std,
            "prediction_horizon_s": self.horizon_s,
            "model_name": self.model_name
        }


def read_latest_hwinfo_sample(csv_path: Path):
    """
    Reads the newest valid CPU temperature and usage values from live HWiNFO CSV,
    along with its unique row timestamp for reliable freshness identification.
    
    Returns:
    - dict with keys: 'timestamp_id', 'temp', 'usage', 'row_idx', 'date', 'time'
    - 'BUSY' if file is locked during write
    - None if file is absent or incomplete
    """
    if not csv_path.exists():
        return None

    try:
        df = pd.read_csv(
            csv_path,
            encoding="cp1252",
            on_bad_lines="skip",
            low_memory=False
        )
    except (PermissionError, pd.errors.EmptyDataError):
        return "BUSY"

    # Normalize column names
    df.columns = df.columns.astype(str).str.strip()
    if TEMP_COLUMN not in df.columns or USAGE_COLUMN not in df.columns:
        return None

    # Filter out repeated HWiNFO header lines if logging was restarted
    if "Date" in df.columns:
        df = df[df["Date"].astype(str).str.strip().str.lower() != "date"]

    df[TEMP_COLUMN] = pd.to_numeric(df[TEMP_COLUMN], errors="coerce")
    df[USAGE_COLUMN] = pd.to_numeric(df[USAGE_COLUMN], errors="coerce")
    valid = df.dropna(subset=[TEMP_COLUMN, USAGE_COLUMN])

    if valid.empty:
        return None

    row = valid.iloc[-1]
    row_idx = len(valid) - 1

    date_val = str(row["Date"]).strip() if "Date" in row else ""
    time_val = str(row["Time"]).strip() if "Time" in row else ""

    if date_val or time_val:
        timestamp_id = f"{date_val} {time_val}".strip()
    else:
        # Fallback if Date/Time column header is missing
        timestamp_id = f"row_{row_idx}"

    return {
        "timestamp_id": timestamp_id,
        "date": date_val,
        "time": time_val,
        "temp": float(row[TEMP_COLUMN]),
        "usage": float(row[USAGE_COLUMN]),
        "row_idx": row_idx
    }


def run_live_prediction(predictor: ThermalPredictor, csv_path: Path, stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S):
    """
    Continuous monitoring loop reading live HWiNFO telemetry.
    Uses timestamp identifiers so identical sensor readings are NOT dropped,
    and flags stale sensor data when timestamps cease advancing.
    """
    print(f"\n[LIVE MODE] Monitoring HWiNFO telemetry at: '{csv_path}'")
    print(f"[LIVE MODE] Freshness check: Timestamps must advance within {stale_timeout_s:.1f}s.")
    print("Press Ctrl+C to stop.\n")

    history = deque(maxlen=HISTORY_LENGTH)
    last_timestamp_id = None
    last_new_sample_time = time.time()
    stale_warned = False
    processed_count = 0

    while True:
        try:
            sample_data = read_latest_hwinfo_sample(csv_path)

            if sample_data == "BUSY":
                time.sleep(0.3)
                continue

            if sample_data is None:
                print(f"[WAIT] Waiting for valid sensor data in: '{csv_path}'...")
                time.sleep(1.0)
                continue

            curr_timestamp_id = sample_data["timestamp_id"]
            temp = sample_data["temp"]
            usage = sample_data["usage"]

            # Check if a new chronological sample was logged
            if curr_timestamp_id != last_timestamp_id:
                # NEW SAMPLE ARRIVED
                last_timestamp_id = curr_timestamp_id
                last_new_sample_time = time.time()
                stale_warned = False
                processed_count += 1

                # Append to rolling history
                history.append((temp, usage))

                if len(history) < HISTORY_LENGTH:
                    print(f"  [BUFFERING #{len(history):02d}/{HISTORY_LENGTH}] "
                          f"Timestamp: {curr_timestamp_id} | "
                          f"Current: {temp:5.1f}°C, {usage:4.1f}% usage")
                else:
                    res = predictor.predict(list(history))
                    uncert = res["uncertainty_std_c"]
                    uncert_str = f" ± {uncert:.2f}°C" if uncert is not None else ""
                    delta = res["predicted_delta_5s_c"]
                    trend = "▲" if delta > 0.5 else ("▼" if delta < -0.5 else "■")

                    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                          f"Log: {curr_timestamp_id} | "
                          f"Current: {temp:5.1f}°C ({usage:4.1f}%) | "
                          f"5s Forecast: {res['predicted_temp_5s_c']:5.1f}°C{uncert_str} "
                          f"({trend} {delta:+4.1f}°C)")

            else:
                # SAME TIMESTAMP: No new row written yet by HWiNFO
                elapsed_stale = time.time() - last_new_sample_time
                if elapsed_stale >= stale_timeout_s and not stale_warned:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [STALE TELEMETRY WARNING] "
                          f"No new sensor samples logged for {elapsed_stale:.1f}s. "
                          f"Last valid timestamp: '{last_timestamp_id}'. "
                          f"Verify HWiNFO logging is active.")
                    stale_warned = True

            time.sleep(SAMPLE_INTERVAL_S)

        except KeyboardInterrupt:
            print("\n[STOP] Live monitoring terminated by user.")
            break
        except Exception as e:
            print(f"[ERROR] Live prediction loop exception: {e}")
            time.sleep(1.0)


def run_simulation(predictor: ThermalPredictor, sample_count: int = 25):
    """
    Simulation mode streaming real test samples from dataset in strict chronological order.
    Clearly labeled as SIMULATED.
    """
    print("\n" + "=" * 80)
    print(" [SIMULATION MODE] STREAMING VALIDATED HISTORICAL SAMPLES IN CHRONOLOGICAL ORDER")
    print(" (Clearly Labeled as Simulated — Never Transmitted to Real Hardware)")
    print("=" * 80)

    dataset_path = Path("laptop_temp_5s_regression_windows_clean.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Cannot run simulation: '{dataset_path}' not found.")

    df = pd.read_csv(dataset_path)

    # Use a contiguous chronological sequence from normal (browsing) session
    sim_stream = df[df["session"] == "normal"].sort_values("target_time").reset_index(drop=True)
    total_avail = len(sim_stream)
    limit = min(sample_count, total_avail)

    print(f"Streaming {limit} chronological sliding samples from Browsing session...")

    history = deque(maxlen=HISTORY_LENGTH)

    for i in range(limit):
        row = sim_stream.iloc[i]
        timestamp = str(row.get("target_time", f"Step_{i+1}"))

        # In sliding windows, row[i] contains the latest reading at temp_t09_c and usage_t09_pct
        current_reading = (float(row["temp_t09_c"]), float(row["usage_t09_pct"]))
        actual_future = float(row[TARGET_COL])

        if len(history) < HISTORY_LENGTH:
            # Seed initial buffer with the historical window of row 0
            for j in range(HISTORY_LENGTH):
                history.append((float(row[f"temp_t{j:02d}_c"]), float(row[f"usage_t{j:02d}_pct"])))
        else:
            # Advance rolling buffer chronologically on every step
            history.append(current_reading)

        res = predictor.predict(list(history))
        uncert = res["uncertainty_std_c"]
        uncert_str = f" ± {uncert:.2f}°C" if uncert else ""
        error = actual_future - res["predicted_temp_5s_c"]

        print(f"[SIMULATED #{i+1:02d}/{limit:02d}] "
              f"Time: {timestamp[11:19] if len(timestamp) >= 19 else timestamp} | "
              f"Current: {res['current_temp_c']:5.1f}°C ({res['current_usage_pct']:4.1f}% usage) | "
              f"Predicted: {res['predicted_temp_5s_c']:5.1f}°C{uncert_str} | "
              f"Actual 5s: {actual_future:5.1f}°C | Error: {error:+5.2f}°C")
        time.sleep(0.08)

    print("\n[SIMULATION] Demonstration completed successfully.")


def main():
    parser = argparse.ArgumentParser(description="Real-Time Predictive Thermal Inference Engine")
    parser.add_argument("--model-path", type=str, default=None, help="Path to joblib model artifact")
    parser.add_argument("--csv-path", type=str, default=None, help="Path to live HWiNFO CSV file")
    parser.add_argument("--simulate", action="store_true", help="Run simulation stream using historical dataset")
    parser.add_argument("--samples", type=int, default=25, help="Number of samples to run in simulation mode")
    parser.add_argument("--stale-timeout", type=float, default=DEFAULT_STALE_TIMEOUT_S,
                        help="Seconds of unchanged log timestamps before flagging stale telemetry")

    args = parser.parse_args()

    predictor = ThermalPredictor(model_path=args.model_path)

    if args.simulate:
        run_simulation(predictor, sample_count=args.samples)
    else:
        # Determine CSV path
        if args.csv_path:
            csv_file = Path(args.csv_path)
        else:
            csv_file = resolve_default_hwinfo_path()

        if not csv_file.exists():
            print(f"\n[FATAL ERROR] Live HWiNFO sensor CSV not found at: '{csv_file}'")
            print("To run live prediction:")
            print("  1. Launch HWiNFO on your PC.")
            print("  2. Enable Sensor Logging (CSV) to this directory or Desktop.")
            print("  3. Pass the path via: --csv-path <path_to_csv>")
            print("To run in simulation mode without live sensors, explicitly pass --simulate:")
            print("  python live_predict.py --simulate\n")
            sys.exit(1)
        else:
            run_live_prediction(predictor, csv_file, stale_timeout_s=args.stale_timeout)


if __name__ == "__main__":
    main()
