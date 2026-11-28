
import serial
import time

PORT = "COM3"
BAUD = 115200

try:
    with serial.Serial(PORT, BAUD, timeout=2) as ser:
        time.sleep(2)
        print(f"Connected to STM32 on {PORT}")
        print("Waiting for messages...")

        while True:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print("STM32:", line)

except serial.SerialException as e:
    print("Serial error:", e)
except KeyboardInterrupt:
    print("\nStopped.")
