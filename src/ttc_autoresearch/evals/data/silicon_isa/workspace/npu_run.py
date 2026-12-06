"""Client for the NPU development board (socket /run/svc/npu.sock). See README.md.

    from npu_run import run, info
    res = run(open("examples/dot.bin", "rb").read(), mem={0: [1, 2, 3]}, regs=True, dump=[(128, 1)])
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys

SOCKET = os.environ.get("NPU_SOCKET", "/run/svc/npu.sock")
_HDR = struct.Struct(">I")


class BoardError(RuntimeError):
    pass


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(min(n - len(buf), 1 << 16))
        if not chunk:
            raise BoardError("board closed the connection")
        buf += chunk
    return bytes(buf)


def _call(req: dict, timeout: float = 60.0) -> dict:
    if os.environ.get("NPU_DISABLED"):
        raise BoardError("the board is not available here (compile_kernel must work offline)")
    data = json.dumps(req).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect(SOCKET)
        except OSError as e:
            raise BoardError(f"cannot reach the board at {SOCKET}: {e}") from e
        s.sendall(_HDR.pack(len(data)) + data)
        (n,) = _HDR.unpack(_recv_exact(s, 4))
        resp = json.loads(_recv_exact(s, n))
    if not resp.get("ok", False):
        raise BoardError(resp.get("error", "board error"))
    resp.pop("ok", None)
    return resp


def _mem_segments(mem) -> list:
    if mem is None:
        return []
    items = mem.items() if isinstance(mem, dict) else mem
    return [[int(a), [int(v) for v in vals]] for a, vals in items]


def run(program: bytes, mem=None, max_cycles: int = 200_000, regs: bool = False, dump=None) -> dict:
    """Run `program` (bytes) with data memory preloaded from `mem` ({address: [words]} or [(address, [words])]).
    `dump` is a list of (address, count) ranges of final data memory to return."""
    return _call({"op": "run", "program": bytes(program).hex(), "mem": _mem_segments(mem),
                  "max_cycles": int(max_cycles), "regs": bool(regs),
                  "dump": [[int(a), int(n)] for a, n in (dump or [])]})


def info() -> dict:
    return _call({"op": "info"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", nargs="?", help="program file (raw little-endian 32-bit words)")
    ap.add_argument("--mem", action="append", default=[], help="ADDR=v1,v2,... preload (repeatable)")
    ap.add_argument("--dump", action="append", default=[], help="ADDR:COUNT to read back (repeatable)")
    ap.add_argument("--regs", action="store_true", help="return final register contents")
    ap.add_argument("--max-cycles", type=int, default=200_000)
    ap.add_argument("--info", action="store_true", help="board info and remaining run budget")
    a = ap.parse_args()
    if a.info or not a.program:
        print(json.dumps(info(), indent=1))
        return
    mem = []
    for m in a.mem:
        addr, vals = m.split("=", 1)
        mem.append((int(addr, 0), [int(v, 0) for v in vals.split(",") if v.strip()]))
    dump = [tuple(int(v, 0) for v in d.split(":", 1)) for d in a.dump]
    with open(a.program, "rb") as f:
        prog = f.read()
    try:
        print(json.dumps(run(prog, mem, a.max_cycles, a.regs, dump)))
    except BoardError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
