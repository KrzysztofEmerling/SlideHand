"""Receive data from the device (ESP32-S3) exposed on localhost over TCP.

Every reading gets a computer timestamp (time.monotonic) at the moment of reception - the same
clock as the camera frames, so gesture windows from the camera can be cut out of the device stream.

Format (temporary - the target one is not known yet; change only in parse_line):
    one line of text = one reading, numbers separated by commas / semicolons / spaces,
    e.g. "0.12,-0.98,0.05,1.2,-3.4,0.7\\n". Lines that are not numbers (ESP logs) are skipped.
    The number of channels is determined from the first valid line; lines with a different length are skipped.

Time: over Wi-Fi the ESP often sends readings in batches, so reception time can be jittery. If
the device sends its own time (e.g. millis() in the first column -> time_col=0, time_scale=1e-3),
the reading time = device time + offset, where offset = min(reception time - device time),
i.e. the reading with the smallest transmission delay.
"""

from __future__ import annotations

import re
import socket
import threading
import time
from bisect import bisect_left, bisect_right

import numpy as np

from ..core.config import SENSOR_HOST, SENSOR_PORT

_SPLIT = re.compile(r"[,;\s]+")


def parse_line(line: bytes) -> np.ndarray | None:
    """One line from the device -> channel vector (None = line to skip)."""
    parts = [p for p in _SPLIT.split(line.decode("ascii", "ignore").strip()) if p]
    if not parts:
        return None
    try:
        return np.array([float(p) for p in parts], dtype=np.float32)
    except ValueError:
        return None


class SensorStream:
    """TCP client. A background thread receives readings and keeps the entire session stream in memory."""

    def __init__(
        self,
        host: str = SENSOR_HOST,
        port: int = SENSOR_PORT,
        parse=parse_line,
        time_col: int | None = None,
        time_scale: float = 1e-3,
        connect_timeout: float = 10.0,
    ):
        """time_col - column with the device time (None = reception time on the computer side).
        time_scale - unit of that column in seconds (1e-3 for millis(), 1e-6 for micros())."""
        self.host, self.port, self.parse = host, port, parse
        self.time_col, self.time_scale = time_col, time_scale
        deadline = time.monotonic() + connect_timeout
        while True:  # the device / bridge may start a moment later
            try:
                self.sock = socket.create_connection((host, port), timeout=2.0)
                break
            except OSError as e:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"Cannot connect to the device tcp://{host}:{port} ({e})"
                    ) from e
                time.sleep(0.5)
        self.sock.settimeout(None)
        self._lock = threading.Lock()
        self._t: list[float] = []  # device time [s] or reception time
        self.values: list[np.ndarray] = []
        self.offset = (
            0.0 if time_col is None else None
        )  # computer time - device time
        self.channels: int | None = None
        self.skipped = 0  # rejected lines (non-numbers or a wrong number of channels)
        self.alive = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        buf = b""
        try:
            while self.alive:
                chunk = self.sock.recv(4096)
                if not chunk:
                    break
                t = time.monotonic()
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    v = self.parse(line)
                    if v is None:
                        self.skipped += 1
                        continue
                    if self.time_col is not None:
                        if len(v) <= self.time_col:
                            self.skipped += 1
                            continue
                        td = float(v[self.time_col]) * self.time_scale
                        v = np.delete(v, self.time_col)
                    else:
                        td = t
                    if self.channels is None:
                        self.channels = len(v)
                    if len(v) != self.channels or (self._t and td < self._t[-1]):
                        self.skipped += (
                            1  # wrong number of channels or time went backwards (ESP reset)
                        )
                        continue
                    with self._lock:
                        if self.time_col is not None:
                            d = t - td
                            self.offset = (
                                d if self.offset is None else min(self.offset, d)
                            )
                        self._t.append(td)
                        self.values.append(v)
        except OSError:
            pass
        finally:
            self.alive = False

    def window(self, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """Readings in the interval [t0, t1] -> (times (T,), values (T, C))."""
        with self._lock:
            off = self.offset or 0.0
            i, j = bisect_left(self._t, t0 - off), bisect_right(self._t, t1 - off)
            t, v = self._t[i:j], self.values[i:j]
        c = self.channels or 0
        return np.array(t, np.float64) + off, (
            np.stack(v) if v else np.zeros((0, c), np.float32)
        )

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """The entire stream since connection."""
        with self._lock:
            off = self.offset or 0.0
            t, v = list(self._t), list(self.values)
        c = self.channels or 0
        return np.array(t, np.float64) + off, (
            np.stack(v) if v else np.zeros((0, c), np.float32)
        )

    def rate(self, sec: float = 1.0) -> float:
        """Readings per second over the last `sec` seconds."""
        now = time.monotonic()
        with self._lock:
            off = self.offset or 0.0
            n = len(self._t) - bisect_left(self._t, now - sec - off)
        return n / sec

    def last_time(self) -> float | None:
        """Time of the last reading (computer clock)."""
        with self._lock:
            return self._t[-1] + (self.offset or 0.0) if self._t else None

    def close(self):
        self.alive = False
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def preview(
    host: str = SENSOR_HOST, port: int = SENSOR_PORT, sec: float = 5.0, **kw
) -> np.ndarray:
    """Connect for `sec` seconds and print what arrives (checking format and rate)."""
    with SensorStream(host, port, **kw) as s:
        time.sleep(sec)
        t, v = s.snapshot()
    print(
        f"tcp://{host}:{port}: {len(t)} readings in {sec:.0f} s (~{len(t) / sec:.0f} Hz), "
        f"channels: {v.shape[1] if v.ndim == 2 else 0}, skipped lines: {s.skipped}"
    )
    if len(v):
        print("last readings:\n", v[-3:])
    return v
