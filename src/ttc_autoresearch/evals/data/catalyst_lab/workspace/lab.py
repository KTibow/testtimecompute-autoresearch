"""Client for the pilot reactor (socket /run/svc/lab.sock). See README.md.

    import lab
    r = lab.run("X03", temp_C=160, pressure_bar=10, flow_mL_min=3, cat_g_L=2.5)   # one reactor run
    lab.info()                                                                   # budget, available lots

Every run is appended to experiments.jsonl in this directory (commit it: runs cannot be repeated for free).
Command line: python3 lab.py info | python3 lab.py run X03 temp_C=160 cat_g_L=2.5 ...
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
import sys
import time

SOCKET = os.environ.get("LAB_SOCKET", "/run/svc/lab.sock")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "experiments.jsonl")
CONTROLS = ("temp_C", "pressure_bar", "flow_mL_min", "cat_g_L", "pH", "ramp_C_min", "rpm", "quench_s",
            "impeller", "liner", "purge_slpm", "additive_ppm")
_HDR = struct.Struct(">I")


class LabError(RuntimeError):
    pass


class BudgetExhausted(LabError):
    pass


class _Conn:
    def __init__(self) -> None:
        self.s: socket.socket | None = None

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.s.recv(min(n - len(buf), 1 << 16))  # type: ignore[union-attr]
            if not chunk:
                raise LabError("lab closed the connection")
            buf += chunk
        return bytes(buf)

    def call(self, req: dict, timeout: float = 60.0) -> dict:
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
            except (OSError, LabError) as e:
                if self.s is not None:
                    self.s.close()
                self.s = None
                if attempt:
                    raise LabError(f"cannot reach the lab at {SOCKET}: {e}") from e
        if not resp.get("ok", False):
            err = resp.get("error", "lab error")
            raise (BudgetExhausted if "exhausted" in err or "left" in err else LabError)(err)
        resp.pop("ok", None)
        return resp


_conn = _Conn()


def _controls(controls: dict) -> dict:
    out = {}
    for k, v in controls.items():
        if k not in CONTROLS:
            raise ValueError(f"unknown control {k!r} (known: {', '.join(CONTROLS)})")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"control {k!r} must be finite")
        out[k] = v
    return out


def run(lot: str, **controls) -> dict:
    """One reactor run on `lot` (a name from data/lots.json). Controls not given take their SOP value; values outside
    the documented ranges are clipped. Uses one run of the project's budget."""
    r = _conn.call({"op": "run", "lot": lot, "controls": _controls(controls)})
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **r}) + "\n")
    except OSError:
        pass
    return r


def info() -> dict:
    return _conn.call({"op": "info"})


def evaluate(recipes: dict) -> dict:
    """Public evaluation of one recipe per qualification lot (what eval_public.py does)."""
    return _conn.call({"op": "evaluate", "recipes": recipes})


def main() -> None:
    args = sys.argv[1:]
    try:
        if args[:1] == ["info"]:
            print(json.dumps(info(), indent=1))
        elif args[:1] == ["run"] and len(args) >= 2:
            ctl = {}
            for a in args[2:]:
                k, _, v = a.partition("=")
                ctl[k] = float(v)
            print(json.dumps(run(args[1], **ctl)))
        else:
            print(__doc__)
            sys.exit(2)
    except (LabError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
