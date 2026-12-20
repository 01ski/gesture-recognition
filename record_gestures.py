#!/usr/bin/env python3
"""Read accelerometer data streamed by the ESP32 over Bluetooth serial and save it.

The ESP32 firmware (esp32_bluetooth_acceleration) sends one CSV line per sample
at 100 Hz, only while the button is held down:

    time_ms,x,y,z        (device millis(), raw acceleration in m/s^2, gravity included)

Each button press therefore arrives as a burst of samples followed by silence.
This module splits the stream into gestures at those gaps and saves each one as
a CSV file, ready to be compared with uWave or fed to a model.

Usage (CLI):
    python record_gestures.py --label right            # save to recordings/right/
    python record_gestures.py --label circle_cw -n 20  # stop after 20 gestures
    python record_gestures.py --no-save                # only show what arrives

Usage (library, e.g. for real-time inference later):
    from record_gestures import GestureReader
    with GestureReader("/dev/rfcomm0") as reader:
        for gesture in reader.gestures():      # gesture: list[Sample]
            prediction = model.predict(to_array(gesture))
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator, NamedTuple

import serial

DEFAULT_PORT = "/dev/rfcomm0"
SAMPLE_PERIOD_MS = 10  # must match SAMPLE_PERIOD_MS in the firmware (100 Hz)


class Sample(NamedTuple):
    t_ms: int  # device timestamp (ESP32 millis())
    x: float
    y: float
    z: float


def parse_line(raw: bytes) -> Sample | None:
    """Parse one 'time_ms,x,y,z' line; return None for anything malformed."""
    try:
        parts = raw.decode("ascii").strip().split(",")
        if len(parts) != 4:
            return None
        return Sample(int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    except (UnicodeDecodeError, ValueError):
        return None


class GestureReader:
    """Reads samples from the Bluetooth serial port and groups them into gestures.

    A gesture ends when either
      * the next sample's device timestamp jumps by more than `gap_ms`
        (the button was released and pressed again), or
      * no data arrives for `idle_s` seconds of wall-clock time
        (the button was released; needed to emit the last gesture promptly).
    """

    def __init__(self, port: str = DEFAULT_PORT, baudrate: int = 115200,
                 gap_ms: int = 100, idle_s: float = 0.4, min_samples: int = 20,
                 reconnect: bool = True):
        self.port = port
        self.baudrate = baudrate
        self.gap_ms = gap_ms
        self.idle_s = idle_s
        self.min_samples = min_samples
        self.reconnect = reconnect
        self.bad_lines = 0
        self._ser: serial.Serial | None = None

    # -- connection -------------------------------------------------------
    def open(self) -> None:
        # Opening a bound /dev/rfcommN starts the Bluetooth connection.
        self._ser = serial.Serial(self.port, self.baudrate, timeout=0.05)
        self._ser.reset_input_buffer()

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> "GestureReader":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- streaming --------------------------------------------------------
    def samples(self) -> Iterator[Sample | None]:
        """Yield parsed samples as they arrive, or None every ~50 ms with no data.

        The None ticks let callers react to silence (end of gesture) without
        blocking. Reconnects automatically if the link drops.
        """
        buf = b""
        while True:
            try:
                if self._ser is None:
                    self.open()
                chunk = self._ser.read(self._ser.in_waiting or 1)
            except (serial.SerialException, OSError) as e:
                if not self.reconnect:
                    raise
                print(f"[reader] connection problem ({e}); retrying in 2 s", file=sys.stderr)
                self.close()
                buf = b""
                time.sleep(2)
                continue
            if not chunk:
                yield None
                continue
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                if not line.strip():
                    continue
                sample = parse_line(line)
                if sample is None:
                    self.bad_lines += 1
                else:
                    yield sample

    def gestures(self) -> Iterator[list[Sample]]:
        """Yield one list of samples per button press."""
        current: list[Sample] = []
        last_arrival = time.monotonic()
        for sample in self.samples():
            now = time.monotonic()
            if sample is None:
                if current and now - last_arrival > self.idle_s:
                    yield from self._emit(current)
                    current = []
                continue
            if current and sample.t_ms - current[-1].t_ms > self.gap_ms:
                yield from self._emit(current)
                current = []
            current.append(sample)
            last_arrival = now

    def _emit(self, gesture: list[Sample]) -> Iterator[list[Sample]]:
        if len(gesture) >= self.min_samples:
            yield gesture
        else:
            print(f"[reader] ignored a {len(gesture)}-sample burst (too short)", file=sys.stderr)


# -- helpers --------------------------------------------------------------
def describe(gesture: list[Sample]) -> str:
    duration = gesture[-1].t_ms - gesture[0].t_ms
    steps = [b.t_ms - a.t_ms for a, b in zip(gesture, gesture[1:])]
    missing = sum(max(0, round(s / SAMPLE_PERIOD_MS) - 1) for s in steps)
    peak = max((s.x**2 + s.y**2 + s.z**2) ** 0.5 for s in gesture)
    s0 = gesture[0]
    start = (s0.x**2 + s0.y**2 + s0.z**2) ** 0.5  # ~9.8 if gravity is included
    return (f"{len(gesture)} samples, {duration / 1000:.2f} s, ~{missing} missing, "
            f"|a| start = {start:.1f}, peak = {peak:.1f} m/s^2")


def save_gesture(gesture: list[Sample], out_dir: Path, label: str) -> Path:
    """Write one gesture to <out_dir>/<label>/<label>_<timestamp>.csv."""
    folder = out_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    path = folder / f"{label}_{stamp}.csv"
    t0 = gesture[0].t_ms
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "x", "y", "z"])  # t_ms relative to gesture start
        for s in gesture:
            w.writerow([s.t_ms - t0, s.x, s.y, s.z])
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", default=DEFAULT_PORT, help=f"serial port (default {DEFAULT_PORT})")
    p.add_argument("--label", default="unlabeled", help="gesture name, used as sub-folder")
    p.add_argument("--out", type=Path, default=Path("recordings"), help="output folder")
    p.add_argument("-n", "--count", type=int, default=0, help="stop after N gestures (0 = no limit)")
    p.add_argument("--no-save", action="store_true", help="only print gestures, do not save")
    p.add_argument("--min-samples", type=int, default=20, help="discard shorter bursts (20 = 0.2 s)")
    p.add_argument("--idle", type=float, default=0.4, help="seconds of silence that end a gesture")
    args = p.parse_args()

    reader = GestureReader(args.port, idle_s=args.idle, min_samples=args.min_samples)
    print(f"Connecting to {args.port} ... hold the button to record, Ctrl+C to stop.")
    n = 0
    try:
        with reader:
            print("Port open, waiting for data.")
            for gesture in reader.gestures():
                n += 1
                info = describe(gesture)
                if args.no_save:
                    print(f"#{n}: {info}")
                else:
                    path = save_gesture(gesture, args.out, args.label)
                    print(f"#{n}: {info} -> {path}")
                if args.count and n >= args.count:
                    break
    except serial.SerialException as e:
        sys.exit(f"Could not open {args.port}: {e}")
    except KeyboardInterrupt:
        pass
    print(f"\nDone: {n} gesture(s) recorded, {reader.bad_lines} malformed line(s) skipped.")


if __name__ == "__main__":
    main()
