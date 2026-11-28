
import serial
import time

PORT = "COM3"
BAUD = 115200

with serial.Serial(PORT, BAUD, timeout=2) as ser:
    time.sleep(2)
    ser.reset_input_buffer()

    message = "TEMP:71.1,USAGE:7.6\n"
    ser.write(message.encode("ascii"))
    print("Sent:", message.strip())

    response = ser.readline().decode("ascii", errors="replace").strip()
    print("Received:", response if response else "(no response)")
