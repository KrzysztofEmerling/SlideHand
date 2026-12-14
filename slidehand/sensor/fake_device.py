"""Udawane urządzenie do testów, dopóki ESP32-S3 nie jest podłączone: serwer TCP wysyłający
linie "millis,c1,c2,...\\n" (losowy szum + sinusy) w formacie oczekiwanym przez SensorStream.

    .venv/bin/python -m slidehand.sensor.fake_device --port 5555 --hz 100 --channels 6

W notatniku: SENSOR_TIME_COL = 0 (pierwsza kolumna to millis). Ctrl+C - zakończ.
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
    """batch - ile odczytów wysyłać naraz (jak ESP po Wi-Fi)."""
    srv = socket.create_server((host, port))
    print(f"Udawane urządzenie: tcp://{host}:{port}, {hz:.0f} Hz, {channels} kanałów")
    t0 = time.monotonic()
    try:
        while True:
            conn, addr = srv.accept()
            print(f"Połączono: {addr}")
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
                print("Klient rozłączony, czekam na kolejnego")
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
