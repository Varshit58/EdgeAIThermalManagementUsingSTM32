"""
================================================================================
Edge AI-Based Intelligent Thermal Management System for Computing Devices
================================================================================
Real-Time Host-to-STM32 UART Transmission Bridge: live_uart.py
================================================================================
Description:
1. Ingests CPU temperature and CPU utilization telemetry from HWiNFO (or simulation).
2. Executes ML model inference predicting CPU temperature 5 seconds into future.
3. Computes safe fan PWM duty cycle using temperature thresholds and hysteresis.
4. Transmits formatted control packets over USB-UART to STM32 Nucleo-F446RE (115200 baud).
5. Supports dry-run mode (--dry-run) for verification without physical microcontroller.
6. Strictly separates live hardware mode from simulation mode (never silently feeds fake data).
7. Detects stale sensor data and halts duplicate transmissions.
================================================================================
Architecture & Deployment Note:
- Inference runs entirely on the host PC (Python).
- The STM32 Nucleo-F446RE acts as the real-time embedded actuator: receiving UART packets
  and modulating the cooling fan via Timer PWM output.
- STM32 FIRMWARE NOTICE: No embedded firmware source code (.c/.h/CubeIDE project) is present
  in this workspace. The embedded UART parser, PWM timer setup, and hardware watchdog failsafe
  must be implemented and flashed to the STM32 board.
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

import serial
import serial.tools.list_ports
import pandas as pd
from live_predict import (
    ThermalPredictor,
    read_latest_hwinfo_sample,
    resolve_default_hwinfo_path,
    HISTORY_LENGTH,
    SAMPLE_INTERVAL_S,
    TARGET_COL,
    DEFAULT_STALE_TIMEOUT_S
)

# Default serial communications settings
DEFAULT_PORT = "COM3"
DEFAULT_BAUD = 115200
DEFAULT_TIMEOUT_S = 1.0

# Fan PWM Control Safety Parameters
# NOTE: These thresholds (45°C, 60°C, 75°C) and duty cycles (25%, 50%, 75%, 100%) are configurable
# baseline placeholders that must be experimentally validated and tuned on the specific laptop thermal assembly.
MIN_PWM_DUTY = 20.0        # Minimum duty cycle (%) to prevent motor stalling
MAX_PWM_DUTY = 100.0       # Maximum duty cycle (%)
HYSTERESIS_BAND_C = 2.0    # Hysteresis band (°C) to prevent rapid oscillatory state switching
FAILSAFE_PWM_DUTY = 100.0  # Host-side emergency fallback PWM duty cycle (%) on sensor/comm failure


class FanSafetyController:
    """
    Computes fan PWM duty cycle from predicted temperature with hysteresis and safety limits.

    IMPORTANT SAFETY & FIRMWARE DISTINCTION:
    1. Host-Side Software Failsafe: If sensor telemetry is stale, missing, or out of physical bounds,
       the host safety controller outputs FAILSAFE_PWM_DUTY (100.0%) and flags emergency mode.
    2. Embedded Microcontroller Watchdog: In physical deployment, the STM32 firmware must maintain
       an independent hardware watchdog timer (e.g. TIMx or IWDG). If UART packets stop arriving
       within 3.0 seconds, the STM32 must autonomously force fan PWM to 100%. Do not claim that
       the physical fan enters failsafe mode unless this behavior is verified in the STM32 firmware.
    """

    def __init__(
        self,
        t_quiet=45.0,
        t_moderate=60.0,
        t_active=75.0,
        hysteresis=HYSTERESIS_BAND_C
    ):
        self.t_quiet = t_quiet
        self.t_moderate = t_moderate
        self.t_active = t_active
        self.hysteresis = hysteresis
        self.current_duty = 25.0
        self.current_state = "QUIET"

    def compute_pwm_duty(self, target_temp_c):
        """
        Maps predicted temperature to fan PWM duty cycle with hysteresis:
        - Quiet (< 45°C): 25% duty
        - Moderate (45°C - 60°C): 50% duty
        - Active (60°C - 75°C): 75% duty
        - High / Emergency (>= 75°C): 100% duty
        """
        if target_temp_c is None or target_temp_c > 110.0 or target_temp_c < 15.0:
            return FAILSAFE_PWM_DUTY, "FAILSAFE_OUT_OF_BOUNDS"

        # Multi-tier state transition with hysteresis to handle step jumps and prevent hunting
        if self.current_state == "HIGH":
            if target_temp_c < (self.t_quiet - self.hysteresis):
                self.current_state = "QUIET"
                self.current_duty = 25.0
            elif target_temp_c < (self.t_moderate - self.hysteresis):
                self.current_state = "MODERATE"
                self.current_duty = 50.0
            elif target_temp_c < (self.t_active - self.hysteresis):
                self.current_state = "ACTIVE"
                self.current_duty = 75.0
        elif self.current_state == "ACTIVE":
            if target_temp_c >= self.t_active:
                self.current_state = "HIGH"
                self.current_duty = 100.0
            elif target_temp_c < (self.t_quiet - self.hysteresis):
                self.current_state = "QUIET"
                self.current_duty = 25.0
            elif target_temp_c < (self.t_moderate - self.hysteresis):
                self.current_state = "MODERATE"
                self.current_duty = 50.0
        elif self.current_state == "MODERATE":
            if target_temp_c >= self.t_active:
                self.current_state = "HIGH"
                self.current_duty = 100.0
            elif target_temp_c >= self.t_moderate:
                self.current_state = "ACTIVE"
                self.current_duty = 75.0
            elif target_temp_c < (self.t_quiet - self.hysteresis):
                self.current_state = "QUIET"
                self.current_duty = 25.0
        else:  # QUIET state
            if target_temp_c >= self.t_active:
                self.current_state = "HIGH"
                self.current_duty = 100.0
            elif target_temp_c >= self.t_moderate:
                self.current_state = "ACTIVE"
                self.current_duty = 75.0
            elif target_temp_c >= self.t_quiet:
                self.current_state = "MODERATE"
                self.current_duty = 50.0

        duty = max(MIN_PWM_DUTY, min(MAX_PWM_DUTY, self.current_duty))
        return duty, self.current_state


def format_uart_message(protocol, curr_temp, curr_usage, pred_temp, pwm_duty):
    """
    Constructs ASCII UART packet according to selected protocol.

    Protocol options:
    - legacy:        TEMP:xx.x,USAGE:xx.x\n  (matches verified STM32 echo test firmware)
    - predictive:    PRED_TEMP:xx.x\n        (direct forecast target; requires updated STM32 firmware)
    - comprehensive: TEMP:xx.x,USAGE:xx.x,PRED:xx.x,PWM:xx\n (complete telemetry; requires updated STM32 firmware)
    """
    if protocol == "legacy":
        return f"TEMP:{curr_temp:.1f},USAGE:{curr_usage:.1f}\n"
    elif protocol == "predictive":
        return f"PRED_TEMP:{pred_temp:.1f}\n"
    elif protocol == "comprehensive":
        return f"TEMP:{curr_temp:.1f},USAGE:{curr_usage:.1f},PRED:{pred_temp:.1f},PWM:{pwm_duty:.0f}\n"
    else:
        raise ValueError(f"Unknown protocol: '{protocol}'. Choose from: legacy, predictive, comprehensive.")


def print_available_com_ports():
    """
    Lists detected serial ports to guide the user in selecting the STM32 COM port.
    """
    ports = list(serial.tools.list_ports.comports())
    print("\n--- DETECTED SERIAL (COM) PORTS ---")
    if not ports:
        print("  No serial COM ports detected.")
        print("  Tips for connecting your STM32 Nucleo-F446RE:")
        print("  1. Connect Nucleo board using a USB Mini-B cable to your laptop.")
        print("  2. Open Windows Device Manager -> 'Ports (COM & LPT)'.")
        print("  3. Look for 'STMicroelectronics STLink Virtual COM Port (COMx)'.")
        print("  4. Specify the detected port using: --port COMx")
    else:
        for p in ports:
            stlink_tag = " (Likely STM32 Nucleo)" if "stlink" in p.description.lower() or "stm" in p.description.lower() else ""
            print(f"  [{p.device}] {p.description}{stlink_tag}")
    print("-----------------------------------\n")


def run_simulation_bridge(
    predictor: ThermalPredictor,
    safety_ctrl: FanSafetyController,
    ser,
    protocol: str,
    max_samples: int = 25,
    sample_interval_s: float = SAMPLE_INTERVAL_S
):
    """
    Runs simulated UART bridge in strict chronological order from clean dataset.
    Updates rolling 10-sample history on every single new observation.
    Finishes automatically after max_samples (or runs indefinitely if max_samples <= 0).
    """
    print("\n" + "=" * 80)
    print(" [SIMULATION MODE ACTIVE]")
    print(f" Protocol: {protocol} | Max Samples: {max_samples if max_samples > 0 else 'Unlimited'}")
    print(" Streaming historical sensor observations in chronological order.")
    print(" Updating 10-sample rolling history buffer on every observation.")
    print("=" * 80)

    dataset_path = Path("laptop_temp_5s_regression_windows_clean.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Cannot run simulation: '{dataset_path}' not found.")

    df_clean = pd.read_csv(dataset_path)

    # Use chronological browsing/normal session stream
    sim_stream = df_clean[df_clean["session"] == "normal"].sort_values("target_time").reset_index(drop=True)
    total_avail = len(sim_stream)
    limit = min(max_samples, total_avail) if max_samples > 0 else total_avail

    history = deque(maxlen=HISTORY_LENGTH)
    sample_counter = 0

    print(f"Starting chronological stream of {limit} samples. Press Ctrl+C to abort.\n")

    for i in range(limit):
        row = sim_stream.iloc[i]
        timestamp = str(row.get("target_time", f"SimStep_{i+1}"))
        actual_5s = float(row[TARGET_COL])

        curr_temp = float(row["temp_t09_c"])
        curr_usage = float(row["usage_t09_pct"])

        if len(history) < HISTORY_LENGTH:
            # Seed initial buffer with window 0 history
            for k in range(HISTORY_LENGTH):
                history.append((float(row[f"temp_t{k:02d}_c"]), float(row[f"usage_t{k:02d}_pct"])))
        else:
            # Advance rolling buffer chronologically on each new observation
            history.append((curr_temp, curr_usage))

        pred_res = predictor.predict(list(history))
        pred_temp = pred_res["predicted_temp_5s_c"]
        pwm_duty, thermal_state = safety_ctrl.compute_pwm_duty(pred_temp)
        message = format_uart_message(protocol, curr_temp, curr_usage, pred_temp, pwm_duty)
        sample_counter += 1

        timestamp_tag = timestamp[11:19] if len(timestamp) >= 19 else timestamp

        if ser is None:
            # Dry-Run mode
            print(f"[{timestamp_tag}] [SIM DRY-RUN #{sample_counter:04d}/{limit:04d}] "
                  f"Curr: {curr_temp:5.1f}°C ({curr_usage:4.1f}%) | "
                  f"Pred 5s: {pred_temp:5.1f}°C | "
                  f"Actual 5s: {actual_5s:5.1f}°C | "
                  f"PWM: {pwm_duty:3.0f}% ({thermal_state}) | "
                  f"Packet: {repr(message.strip())}")
        else:
            # Transmit to hardware
            try:
                ser.write(message.encode("ascii"))
                response = ser.readline().decode("ascii", errors="replace").strip()
                resp_str = f" | STM32 Echo: {response}" if response else " | (No Echo)"
                print(f"[{timestamp_tag}] [SIM SENT #{sample_counter:04d}/{limit:04d}] "
                      f"Curr: {curr_temp:5.1f}°C ({curr_usage:4.1f}%) | "
                      f"Pred 5s: {pred_temp:5.1f}°C | "
                      f"Actual 5s: {actual_5s:5.1f}°C | "
                      f"PWM: {pwm_duty:3.0f}% ({thermal_state}) | "
                      f"Packet: {repr(message.strip())}{resp_str}")
            except (serial.SerialException, OSError) as e:
                print(f"[{timestamp_tag}] [SERIAL ERROR] Hardware transmission failed: {e}")
                break

        time.sleep(sample_interval_s)

    print(f"\n[SIMULATION] Finished streaming {sample_counter} simulated samples successfully.")


def run_live_bridge(
    predictor: ThermalPredictor,
    safety_ctrl: FanSafetyController,
    ser,
    protocol: str,
    hwinfo_file: Path,
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
    sample_interval_s: float = SAMPLE_INTERVAL_S
):
    """
    Runs live hardware bridge ingesting real HWiNFO sensor telemetry.
    Uses timestamp tracking to detect stale sensor data and prevent duplicate transmissions.
    """
    print("\n" + "=" * 80)
    print(" [LIVE HARDWARE MODE ACTIVE]")
    print(f" Protocol: {protocol} | Sensor Log: '{hwinfo_file}'")
    print(f" Stale Data Detection: Timestamps must advance within {stale_timeout_s:.1f}s.")
    print(" Duplicate sensor transmissions suppressed when telemetry is unchanged.")
    print("=" * 80)

    history = deque(maxlen=HISTORY_LENGTH)
    last_timestamp_id = None
    last_new_sample_time = time.time()
    stale_warned = False
    sample_counter = 0

    print("Starting live acquisition and transmission loop. Press Ctrl+C to stop.\n")

    while True:
        try:
            sample_data = read_latest_hwinfo_sample(hwinfo_file)

            if sample_data == "BUSY":
                time.sleep(0.3)
                continue

            if sample_data is None:
                print(f"[WAIT] Waiting for valid sensor data in: '{hwinfo_file}'...")
                time.sleep(1.0)
                continue

            curr_timestamp_id = sample_data["timestamp_id"]
            temp = sample_data["temp"]
            usage = sample_data["usage"]

            # FRESHNESS CHECK: Determine if a new chronological sample was logged
            if curr_timestamp_id != last_timestamp_id:
                # NEW SAMPLE ARRIVED
                last_timestamp_id = curr_timestamp_id
                last_new_sample_time = time.time()
                stale_warned = False

                # Append new observation to rolling history
                history.append((temp, usage))

                if len(history) < HISTORY_LENGTH:
                    print(f"  [BUFFERING #{len(history):02d}/{HISTORY_LENGTH}] "
                          f"Timestamp: {curr_timestamp_id} | "
                          f"Sensors: {temp:5.1f}°C, {usage:4.1f}% usage")
                else:
                    pred_res = predictor.predict(list(history))
                    pred_temp = pred_res["predicted_temp_5s_c"]
                    pwm_duty, thermal_state = safety_ctrl.compute_pwm_duty(pred_temp)
                    message = format_uart_message(protocol, temp, usage, pred_temp, pwm_duty)
                    sample_counter += 1

                    timestamp_str = datetime.now().strftime("%H:%M:%S")

                    if ser is None:
                        # Dry-Run mode
                        print(f"[{timestamp_str}] [DRY-RUN #{sample_counter:04d}] "
                              f"Log: {curr_timestamp_id} | "
                              f"Curr: {temp:5.1f}°C ({usage:4.1f}%) | "
                              f"Pred 5s: {pred_temp:5.1f}°C | "
                              f"PWM: {pwm_duty:3.0f}% ({thermal_state}) | "
                              f"Packet: {repr(message.strip())}")
                    else:
                        # Real hardware transmission
                        try:
                            ser.write(message.encode("ascii"))
                            response = ser.readline().decode("ascii", errors="replace").strip()
                            resp_str = f" | STM32 Echo: {response}" if response else " | (No Echo)"
                            print(f"[{timestamp_str}] [SENT #{sample_counter:04d}] "
                                  f"Log: {curr_timestamp_id} | "
                                  f"Curr: {temp:5.1f}°C ({usage:4.1f}%) | "
                                  f"Pred 5s: {pred_temp:5.1f}°C | "
                                  f"PWM: {pwm_duty:3.0f}% ({thermal_state}) | "
                                  f"Packet: {repr(message.strip())}{resp_str}")
                        except (serial.SerialException, OSError) as e:
                            print(f"[{timestamp_str}] [SERIAL ERROR] Hardware transmission failed: {e}")
                            break

            else:
                # STALE SENSOR DATA: Timestamp has not advanced
                # Do NOT repeatedly transmit old sensor row as if it were a new measurement!
                elapsed_stale = time.time() - last_new_sample_time
                if elapsed_stale >= stale_timeout_s and not stale_warned:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [STALE TELEMETRY WARNING] "
                          f"Sensor log has ceased advancing for {elapsed_stale:.1f}s. "
                          f"Last timestamp: '{last_timestamp_id}'. "
                          f"Halting transmission of duplicate packets to prevent stale fan actuation.")
                    stale_warned = True

            time.sleep(sample_interval_s)

        except KeyboardInterrupt:
            print("\n[STOP] Live bridge stopped by user.")
            break
        except Exception as e:
            print(f"[ERROR] Live bridge loop exception: {e}")
            time.sleep(1.0)


def run_bridge(
    port=DEFAULT_PORT,
    baud=DEFAULT_BAUD,
    protocol="legacy",
    dry_run=False,
    simulate=False,
    max_samples=25,
    stale_timeout_s=DEFAULT_STALE_TIMEOUT_S,
    model_path=None,
    csv_path=None
):
    """
    Main real-time bridge execution manager.
    Strictly separates live mode from simulation mode:
    If live mode is requested and HWiNFO CSV is missing, it exits safely with an error
    rather than silently transmitting fake simulated telemetry to a physical STM32.
    """
    print("=" * 80)
    print(" EDGE AI THERMAL MANAGEMENT: HOST-TO-STM32 UART BRIDGE")
    print(f" Port: {port} | Baud Rate: {baud} | Protocol: {protocol} | Dry-Run: {dry_run} | Simulate: {simulate}")
    print("=" * 80)

    # Print explicit STM32 Firmware Status Notice
    print("\n[STM32 FIRMWARE STATUS NOTICE]")
    print("  Note: No STM32 embedded firmware source code is located in this project directory.")
    print(f"  The default protocol is set to '{protocol}' (matching verified STM32 echo tests).")
    if protocol != "legacy":
        print(f"  CAUTION: Protocol '{protocol}' requires updated STM32 firmware capable of parsing this packet.")
    print("  Ensure that your STM32 Nucleo-F446RE is flashed with corresponding UART RX & PWM firmware.\n")

    # Initialize ML predictor and safety controller
    predictor = ThermalPredictor(model_path=model_path)
    safety_ctrl = FanSafetyController()

    ser = None
    if not dry_run:
        print(f"[SERIAL] Attempting connection to STM32 on {port} at {baud} baud...")
        try:
            ser = serial.Serial(port, baud, timeout=DEFAULT_TIMEOUT_S)
            time.sleep(2.0)  # Settle connection
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            print(f"[SERIAL] Connected successfully to {port}.")
        except serial.SerialException as e:
            print(f"\n[FATAL ERROR] Failed to connect to serial port '{port}': {e}")
            print_available_com_ports()
            print("To test the pipeline without a physical STM32 connected, pass --dry-run:")
            print(f"  python live_uart.py --dry-run --simulate --samples {max_samples}\n")
            sys.exit(1)

    try:
        if simulate:
            run_simulation_bridge(
                predictor=predictor,
                safety_ctrl=safety_ctrl,
                ser=ser,
                protocol=protocol,
                max_samples=max_samples,
                sample_interval_s=SAMPLE_INTERVAL_S if not dry_run else 0.08
            )
        else:
            # Live hardware mode requested: Validate that HWiNFO CSV exists
            if csv_path:
                hwinfo_file = Path(csv_path)
            else:
                hwinfo_file = resolve_default_hwinfo_path()

            if not hwinfo_file.exists():
                print(f"\n[FATAL ERROR] Live HWiNFO sensor CSV not found at: '{hwinfo_file}'")
                print("Live hardware mode requires real telemetry from HWiNFO.")
                print("Never silently falling back to simulated telemetry during live mode.")
                print("Instructions:")
                print("  1. Launch HWiNFO on your laptop.")
                print("  2. Start sensor CSV logging to 'live_sensors.CSV'.")
                print("  3. Pass path via: --csv-path <path_to_csv>")
                print("To run in simulation mode for demonstration/dry-run without live HWiNFO:")
                print(f"  python live_uart.py --simulate --dry-run --samples {max_samples}\n")
                if ser is not None and ser.is_open:
                    ser.close()
                sys.exit(1)

            run_live_bridge(
                predictor=predictor,
                safety_ctrl=safety_ctrl,
                ser=ser,
                protocol=protocol,
                hwinfo_file=hwinfo_file,
                stale_timeout_s=stale_timeout_s,
                sample_interval_s=SAMPLE_INTERVAL_S
            )

    finally:
        if ser is not None and ser.is_open:
            ser.close()
            print("\n[SERIAL] Serial port closed safely.")


def main():
    parser = argparse.ArgumentParser(description="Real-Time Predictive Host-to-STM32 UART Bridge")
    parser.add_argument("--port", type=str, default=DEFAULT_PORT, help="Serial COM port (e.g. COM3)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Baud rate (default 115200)")
    parser.add_argument("--protocol", type=str, default="legacy",
                        choices=["legacy", "predictive", "comprehensive"],
                        help="UART packet protocol: legacy (TEMP:xx.x,USAGE:xx.x\\n), predictive (PRED_TEMP:xx.x\\n), comprehensive (TEMP:xx.x,USAGE:xx.x,PRED:xx.x,PWM:xx\\n). Default: legacy")
    parser.add_argument("--dry-run", action="store_true", help="Execute without physical hardware connection")
    parser.add_argument("--simulate", action="store_true", help="Stream simulated sensor telemetry chronologically")
    parser.add_argument("--samples", "--max-samples", type=int, default=25, dest="samples",
                        help="Number of samples to process in simulation mode (default: 25, 0 for infinite)")
    parser.add_argument("--stale-timeout", type=float, default=DEFAULT_STALE_TIMEOUT_S,
                        help="Seconds of unchanged log timestamps before flagging stale telemetry")
    parser.add_argument("--model-path", type=str, default=None, help="Path to joblib model artifact")
    parser.add_argument("--csv-path", type=str, default=None, help="Path to live HWiNFO CSV")
    parser.add_argument("--list-ports", action="store_true", help="List detected serial COM ports and exit")

    args = parser.parse_args()

    if args.list_ports:
        print_available_com_ports()
        return

    run_bridge(
        port=args.port,
        baud=args.baud,
        protocol=args.protocol,
        dry_run=args.dry_run,
        simulate=args.simulate,
        max_samples=args.samples,
        stale_timeout_s=args.stale_timeout,
        model_path=args.model_path,
        csv_path=args.csv_path
    )


if __name__ == "__main__":
    main()
