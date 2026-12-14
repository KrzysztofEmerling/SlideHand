"""Fake device for testing until the ESP32-S3 is connected: a TCP server sending
"millis,c1,c2,...\\n" lines (random noise + sine waves) in the format expected by SensorStream.

    .venv/bin/python -m slidehand.sensor.fake_device --port 5555 --hz 100 --channels 6

In the notebook: SENSOR_TIME_COL = 0 (the first column is millis). Ctrl+C - quit.
"""

from __future__ import annotations

import argparse
import math
import random
import socket
import time

from ..core.config import SENSOR_HOST, SENSOR_PORT


def serve(
    host: str = SENSOR_HOST,
    port: int = SENSOR_PORT,
    hz: float = 100,
    channels: int = 6,
    batch: int = 5,
):
    """batch - how many readings to send at once (like the ESP over Wi-Fi)."""
    srv = socket.create_server((host, port))
    print(f"Fake device: tcp://{host}:{port}, {hz:.0f} Hz, {channels} channels")
    t0 = time.monotonic()
    try:
        while True:
            conn, addr = srv.accept()
            print(f"Connected: {addr}")
            n, buf, tc = 0, [], time.monotonic()
            try:
                while True:
                    t = time.monotonic() - t0
                    vals = [
                        math.sin(2 * math.pi * (0.5 + k * 0.3) * t)
                        + random.gauss(0, 0.05)
                        for k in range(channels)
                    ]
                    buf.append(f"{int(t * 1000)}," + ",".join(f"{v:.4f}" for v in vals))
                    n += 1
                    if len(buf) >= batch:
                        conn.sendall(("\n".join(buf) + "\n").encode())
                        buf = []
                    time.sleep(max(0.0, tc + n / hz - time.monotonic()))
            except (BrokenPipeError, ConnectionResetError):
                print("Client disconnected, waiting for the next one")
            finally:
                conn.close()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=SENSOR_HOST)
    ap.add_argument("--port", type=int, default=SENSOR_PORT)
    ap.add_argument("--hz", type=float, default=100)
    ap.add_argument("--channels", type=int, default=6)
    a = ap.parse_args()
    serve(a.host, a.port, a.hz, a.channels)
