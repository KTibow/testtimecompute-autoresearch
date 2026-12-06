"""Client for the detector test bench (socket /run/svc/detector.sock). See README.md.

    import bench
    r = bench.probe([0.0] * 12)          # the bench unit: {"y": [...8], "quality": q, "status": s, "probes_left": n}
    u = bench.open_unit("P1")            # a public test unit (fresh, powered on): u.probe(settings), u.finish(settings)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys

SOCKET = os.environ.get("DETECTOR_SOCKET", "/run/svc/detector.sock")
KNOBS = 12
SENSORS = 8
_HDR = struct.Struct(">I")


class BenchError(RuntimeError):
    pass


class ProbeBudgetExceeded(BenchError):
    pass


class _Conn:
    def __init__(self) -> None:
        self.s: socket.socket | None = None

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.s.recv(min(n - len(buf), 1 << 16))  # type: ignore[union-attr]
            if not chunk:
                raise BenchError("bench closed the connection")
            buf += chunk
        return bytes(buf)

    def call(self, req: dict, timeout: float = 30.0) -> dict:
        data = json.dumps(req).encode()
        resp: dict = {}
        for attempt in (0, 1):
            try:
                if self.s is None:
                    self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.s.settimeout(timeout)
                    self.s.connect(SOCKET)
                self.s.sendall(_HDR.pack(len(data)) + data)
                (n,) = _HDR.unpack(self._recv_exact(4))
                resp = json.loads(self._recv_exact(n))
                break
            except (OSError, BenchError) as e:
                if self.s is not None:
                    self.s.close()
                self.s = None
                if attempt:
                    raise BenchError(f"cannot reach the bench at {SOCKET}: {e}") from e
        if not resp.get("ok", False):
            err = resp.get("error", "bench error")
            raise (ProbeBudgetExceeded if "budget" in err else BenchError)(err)
        resp.pop("ok", None)
        return resp


_conn = _Conn()


def _settings(settings) -> list:
    s = [float(x) for x in settings]
    if len(s) != KNOBS or not all(math.isfinite(x) for x in s):
        raise ValueError(f"settings must be {KNOBS} finite numbers")
    return s


def probe(settings) -> dict:
    """Set the bench unit's 12 knobs (each clipped to [-1, 1]) and take one reading."""
    return _conn.call({"op": "probe", "settings": _settings(settings)})


def info() -> dict:
    return _conn.call({"op": "info"})


class Unit:
    """A session on a fresh public test unit (powered on, all knobs at 0). Uses one public session."""

    def __init__(self, name: str):
        r = _conn.call({"op": "open", "unit": name})
        self.name, self.session, self.budget = name, r["session"], r["probes_left"]

    def probe(self, settings) -> dict:
        return _conn.call({"op": "probe", "session": self.session, "settings": _settings(settings)})

    def finish(self, settings) -> dict:
        """Leave the unit at `settings` and get its calibration result (ends the session)."""
        return _conn.call({"op": "finish", "session": self.session, "settings": _settings(settings)})


def open_unit(name: str) -> Unit:
    return Unit(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["info", "probe"])
    ap.add_argument("settings", nargs="*", type=float, help="12 knob values for 'probe'")
    a = ap.parse_args()
    try:
        print(json.dumps(info() if a.cmd == "info" else probe(a.settings)))
    except (BenchError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
