"""Odbiór danych z urządzenia (ESP32-S3) wystawionych na localhoście przez TCP.

Każdy odczyt dostaje znacznik czasu komputera (time.monotonic) w chwili odbioru - ten sam
zegar co klatki kamery, więc okna gestów z kamery można wyciąć ze strumienia urządzenia.

Format (tymczasowy - docelowego jeszcze nie znamy; zmiana tylko w parse_line):
    jedna linia tekstu = jeden odczyt, liczby rozdzielone przecinkiem / średnikiem / spacją,
    np. "0.12,-0.98,0.05,1.2,-3.4,0.7\\n". Linie, które nie są liczbami (logi ESP), są pomijane.
    Liczba kanałów jest ustalana z pierwszej poprawnej linii; linie o innej długości są pomijane.

Czas: ESP po Wi-Fi często wysyła odczyty paczkami, więc czas odbioru bywa poszarpany. Jeśli
urządzenie wysyła własny czas (np. millis() w pierwszej kolumnie -> time_col=0, time_scale=1e-3),
czas odczytu = czas urządzenia + przesunięcie, gdzie przesunięcie = min(czas odbioru - czas
urządzenia), czyli odczyt z najmniejszym opóźnieniem transmisji.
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
    """Jedna linia z urządzenia -> wektor kanałów (None = linia do pominięcia)."""
    parts = [p for p in _SPLIT.split(line.decode("ascii", "ignore").strip()) if p]
    if not parts:
        return None
    try:
        return np.array([float(p) for p in parts], dtype=np.float32)
    except ValueError:
        return None


class SensorStream:
    """Klient TCP. Wątek w tle odbiera odczyty i trzyma cały strumień sesji w pamięci."""

    def __init__(
        self,
        host: str = SENSOR_HOST,
        port: int = SENSOR_PORT,
        parse=parse_line,
        time_col: int | None = None,
        time_scale: float = 1e-3,
        connect_timeout: float = 10.0,
    ):
        """time_col - kolumna z czasem urządzenia (None = czas odbioru po stronie komputera).
        time_scale - jednostka tej kolumny w sekundach (1e-3 dla millis(), 1e-6 dla micros())."""
        self.host, self.port, self.parse = host, port, parse
        self.time_col, self.time_scale = time_col, time_scale
        deadline = time.monotonic() + connect_timeout
        while True:  # urządzenie / mostek może wystartować chwilę później
            try:
                self.sock = socket.create_connection((host, port), timeout=2.0)
                break
            except OSError as e:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"Brak połączenia z urządzeniem tcp://{host}:{port} ({e})"
                    ) from e
                time.sleep(0.5)
        self.sock.settimeout(None)
        self._lock = threading.Lock()
        self._t: list[float] = []  # czas urządzenia [s] albo czas odbioru
        self.values: list[np.ndarray] = []
        self.offset = (
            0.0 if time_col is None else None
        )  # czas komputera - czas urządzenia
        self.channels: int | None = None
        self.skipped = 0  # linie odrzucone (nie-liczby albo zła liczba kanałów)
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
                            1  # zła liczba kanałów albo czas się cofnął (reset ESP)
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
        """Odczyty z przedziału [t0, t1] -> (czasy (T,), wartości (T, C))."""
        with self._lock:
            off = self.offset or 0.0
            i, j = bisect_left(self._t, t0 - off), bisect_right(self._t, t1 - off)
            t, v = self._t[i:j], self.values[i:j]
        c = self.channels or 0
        return np.array(t, np.float64) + off, (
            np.stack(v) if v else np.zeros((0, c), np.float32)
        )

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Cały strumień od połączenia."""
        with self._lock:
            off = self.offset or 0.0
            t, v = list(self._t), list(self.values)
        c = self.channels or 0
        return np.array(t, np.float64) + off, (
            np.stack(v) if v else np.zeros((0, c), np.float32)
        )

    def rate(self, sec: float = 1.0) -> float:
        """Odczyty na sekundę z ostatnich `sec` sekund."""
        now = time.monotonic()
        with self._lock:
            off = self.offset or 0.0
            n = len(self._t) - bisect_left(self._t, now - sec - off)
        return n / sec

    def last_time(self) -> float | None:
        """Czas ostatniego odczytu (zegar komputera)."""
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
    """Połącz się na `sec` sekund i wypisz, co przychodzi (sprawdzenie formatu i częstotliwości)."""
    with SensorStream(host, port, **kw) as s:
        time.sleep(sec)
        t, v = s.snapshot()
    print(
        f"tcp://{host}:{port}: {len(t)} odczytów w {sec:.0f} s (~{len(t) / sec:.0f} Hz), "
        f"kanały: {v.shape[1] if v.ndim == 2 else 0}, pominięte linie: {s.skipped}"
    )
    if len(v):
        print("ostatnie odczyty:\n", v[-3:])
    return v
