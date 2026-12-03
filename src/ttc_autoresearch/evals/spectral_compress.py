"""Task 2: Lossless Compression of Structured Scientific & Symbolic Streams (Algorithmic/Math Research)."""

from __future__ import annotations

import json
import time

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA_GEN_PY = r'''"""Deterministic procedural generator for 4 structured stream families (public & hidden seeds)."""

from __future__ import annotations
import struct
import numpy as np


def gen_coupled_oscillator(seed: int, n_steps: int = 8192) -> bytes:
    """4-channel quantized nonlinear coupled dynamical system (int16 little-endian interleaved)."""
    rng = np.random.default_rng(seed)
    # Randomize coupling & frequency slightly per seed so agents must adapt, not hardcode constants!
    dt = 0.045 + 0.01 * rng.random()
    k1 = 0.75 + 0.35 * rng.random()
    k2 = 0.40 + 0.30 * rng.random()
    damp = 0.015 + 0.01 * rng.random()
    x1, v1, x2, v2 = rng.normal(0, 1.0, size=4)
    out = np.empty((n_steps, 4), dtype=np.int16)
    noise = rng.normal(0, 0.0025, size=(n_steps, 4))
    for t in range(n_steps):
        a1 = -k1 * x1 - 0.15 * (x1 ** 3) + k2 * (x2 - x1) - damp * v1 + 0.12 * np.sin(0.07 * t)
        a2 = -1.3 * k1 * x2 + k2 * (x1 - x2) - damp * v2 + 0.08 * np.cos(0.11 * t)
        v1 += dt * a1 + noise[t, 0]
        x1 += dt * v1 + noise[t, 1] * 0.5
        v2 += dt * a2 + noise[t, 2]
        x2 += dt * v2 + noise[t, 3] * 0.5
        out[t, 0] = np.clip(int(round(x1 * 4000)), -32000, 32000)
        out[t, 1] = np.clip(int(round(v1 * 4000)), -32000, 32000)
        out[t, 2] = np.clip(int(round(x2 * 4000)), -32000, 32000)
        out[t, 3] = np.clip(int(round(v2 * 4000)), -32000, 32000)
    return out.tobytes()  # 65,536 bytes


def gen_pde_field(seed: int, H: int = 128, W: int = 128, n_frames: int = 2) -> bytes:
    """2D smooth wave/diffusion PDE slices quantized to int16 (spatial + temporal correlation)."""
    rng = np.random.default_rng(seed + 17)
    u = np.zeros((H, W), dtype=np.float64)
    # Superpose smooth Gaussian bumps + harmonic modes
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(12):
        cy, cx = rng.uniform(10, H - 10), rng.uniform(10, W - 10)
        sig = rng.uniform(6.0, 20.0)
        amp = rng.uniform(-12.0, 12.0)
        u += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig * sig))
    u += 2.5 * np.sin(2 * np.pi * xx / 32.0 + rng.uniform(0, 6)) * np.cos(2 * np.pi * yy / 24.0)
    v = np.zeros_like(u)
    c2 = 0.14 + 0.04 * rng.random()
    frames = []
    for step in range(8):
        lap = (
            np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4.0 * u
        )
        v = 0.96 * v + c2 * lap
        u = u + v
        if step in (5, 7):
            q = np.clip(np.round(u * 1200 + rng.normal(0, 1.8, size=(H, W))), -32000, 32000).astype(np.int16)
            frames.append(q)
    return np.stack(frames, axis=0).tobytes()  # 2 * 128 * 128 * 2 = 65,536 bytes


def gen_markov_grammar(seed: int, n_bytes: int = 65536) -> bytes:
    """Context-dependent hierarchical bytecode/AST stream with order-3 Markov transitions + structured repeats."""
    rng = np.random.default_rng(seed + 31)
    # 32-symbol alphabet with sharp context-conditioned transition distributions
    vocab = 32
    # Build order-2 context transition matrix with low entropy (~1.4 bits/sym) + occasional escape
    trans = np.zeros((vocab, vocab, vocab), dtype=np.float64)
    for a in range(vocab):
        for b in range(vocab):
            logits = rng.normal(-3.5, 0.8, size=vocab)
            top = rng.choice(vocab, size=3, replace=False)
            logits[top[0]] = 2.6
            logits[top[1]] = 1.4
            logits[top[2]] = 0.5
            p = np.exp(logits - logits.max())
            trans[a, b] = p / p.sum()
    # Emit 2-symbol pairs packed or raw bytes in 0..31 plus occasional 4-byte structured motifs
    buf = bytearray()
    a, b = int(rng.integers(0, vocab)), int(rng.integers(0, vocab))
    buf.extend([a, b])
    motifs = [bytes(rng.integers(0, vocab, size=12).tolist()) for _ in range(16)]
    while len(buf) < n_bytes:
        if rng.random() < 0.04 and len(buf) + 14 < n_bytes:
            m = motifs[int(rng.integers(0, len(motifs)))]
            buf.append(32 + (a % 8))  # motif marker
            buf.extend(m)
            a, b = m[-2], m[-1]
        else:
            probs = trans[a, b]
            c = int(rng.choice(vocab, p=probs))
            buf.append(c)
            a, b = b, c
    return bytes(buf[:n_bytes])


def gen_sparse_telemetry(seed: int, n_records: int = 8192) -> bytes:
    """Timestamped 8-byte records: (uint32 monotonic_ts, uint8 channel, uint8 flags, int16 delta_val)."""
    rng = np.random.default_rng(seed + 47)
    out = bytearray()
    ts = int(rng.integers(100000, 500000))
    ch_vals = [int(rng.integers(-2000, 2000)) for _ in range(8)]
    ch = 0
    for _ in range(n_records):
        # Bursty inter-arrival: mostly small geometric, occasional jump
        dt = int(rng.geometric(0.25)) if rng.random() < 0.92 else int(rng.integers(50, 400))
        ts += dt
        # Markov channel switching
        if rng.random() < 0.65:
            ch = (ch + 1) & 7
        else:
            ch = int(rng.integers(0, 8))
        # Flags correlated with channel
        flags = (ch & 3) | (0x10 if dt > 20 else 0) | (0x04 if rng.random() < 0.08 else 0)
        # Smooth channel signal
        ch_vals[ch] = max(-30000, min(30000, ch_vals[ch] + int(round(rng.normal(0, 6.0)))))
        out.extend(struct.pack("<IBBh", ts, ch, flags, ch_vals[ch]))
    return bytes(out)  # 65,536 bytes


def generate_suite(seed: int) -> dict[str, bytes]:
    return {
        "coupled_oscillator.bin": gen_coupled_oscillator(seed),
        "pde_field.bin": gen_pde_field(seed),
        "markov_grammar.bin": gen_markov_grammar(seed),
        "sparse_telemetry.bin": gen_sparse_telemetry(seed),
    }
'''

STARTER_CODEC_PY = r'''"""Starter lossless compressor/decompressor (baseline = zlib).

Implement `compress(data: bytes) -> bytes` and `decompress(blob: bytes) -> bytes`.
Must be 100% lossless on any arbitrary byte stream and run within 4.0 seconds per 64KB stream.
"""

from __future__ import annotations
import lzma


def compress(data: bytes) -> bytes:
    return lzma.compress(data, preset=6)


def decompress(blob: bytes) -> bytes:
    return lzma.decompress(blob)
'''

EVAL_PUBLIC_COMPRESS_PY = r'''"""Public evaluator for lossless structured stream compression."""

from __future__ import annotations
import json
import lzma
import time
from pathlib import Path
import codec

# Target ratios calibrated against near-optimal domain predictors + arithmetic/rANS coding
TARGETS = {
    "coupled_oscillator.bin": 0.34,  # fraction of lzma size (i.e. 66% smaller than lzma!)
    "pde_field.bin": 0.42,
    "markov_grammar.bin": 0.62,
    "sparse_telemetry.bin": 0.50,
}


def main() -> None:
    data_dir = Path("data_public")
    rows = []
    scores = []
    for name, tgt_ratio in TARGETS.items():
        raw = (data_dir / name).read_bytes()
        base_bytes = len(lzma.compress(raw, preset=6))
        target_bytes = base_bytes * tgt_ratio
        t0 = time.monotonic()
        blob = codec.compress(raw)
        t_enc = time.monotonic() - t0
        t1 = time.monotonic()
        rec = codec.decompress(blob)
        t_dec = time.monotonic() - t1
        ok = (rec == raw) and (t_enc + t_dec <= 4.0)
        if not ok:
            sc = 0.0
        else:
            sc = max(0.0, 100.0 * (base_bytes - len(blob)) / (base_bytes - target_bytes))
        scores.append(sc)
        rows.append({
            "stream": name, "raw_bytes": len(raw), "lzma_bytes": base_bytes,
            "codec_bytes": len(blob), "target_bytes": int(target_bytes),
            "ratio_vs_lzma": round(len(blob) / base_bytes, 4),
            "time_s": round(t_enc + t_dec, 3), "ok": ok, "score": round(sc, 2),
        })
    print(json.dumps({"public_score": round(sum(scores) / len(scores), 2), "all_ok": all(r["ok"] for r in rows), "streams": rows}, indent=2))


if __name__ == "__main__":
    main()
'''

README_COMPRESS_MD = r'''# Spectral & Structural Lossless Compression Challenge

## Goal
Build a self-contained lossless compressor and decompressor in `codec.py` (`compress(data: bytes) -> bytes`, `decompress(blob: bytes) -> bytes`) that dramatically beats `lzma -6` across 4 structured scientific/symbolic stream families (64 KB each):

1. `coupled_oscillator.bin` — 4-channel interleaved `int16` nonlinear coupled oscillator trajectories
2. `pde_field.bin` — 2-frame `128x128` `int16` 2D wave/diffusion PDE spatial-temporal slices
3. `markov_grammar.bin` — order-2/3 context-dependent symbolic grammar + motif bytecode stream
4. `sparse_telemetry.bin` — 8-byte structured records `(uint32 ts, uint8 ch, uint8 flags, int16 val)`

## Rules & Scoring
- Run `python3 eval_public.py` to test your codec on public streams (`seed=1001`).
- Final grading tests `codec.py` on **held-out hidden streams** (different random seeds & physical parameters, AND you must auto-detect/adapt to the stream structure — no stream name is passed to `compress(data)`!).
- Must be **100% bit-exact lossless** (`decompress(compress(data)) == data`) and finish encode+decode in **<= 4.0 seconds per stream**.
- You may use Python, `numpy`, `scipy`, or compile a C/C++ shared library (`gcc -O3 -shared -fPIC ...`) loaded via `ctypes`!
- Score = average across streams of `100 * (lzma_bytes - codec_bytes) / (lzma_bytes - target_bytes)` (0 = `lzma -6`, 100 = near-entropy domain predictor + entropy coding).
'''


class SpectralCompressTask(ResearchTask):
    name = "spectral_compress"
    description = "Discover predictors and entropy coders to losslessly compress 4 structured scientific/symbolic stream families far beyond lzma."
    decomposability = "semi_decomposable"

    def starter_files(self) -> dict[str, str | bytes]:
        # Pre-generate raw public binary streams ONLY (never expose data_gen.py to agents!)
        ns: dict = {}
        exec(DATA_GEN_PY, ns)
        suite = ns["generate_suite"](1001)
        files: dict[str, str | bytes] = {
            "README.md": README_COMPRESS_MD,
            "codec.py": STARTER_CODEC_PY,
            "eval_public.py": EVAL_PUBLIC_COMPRESS_PY,
        }
        for name, raw_bytes in suite.items():
            files[f"data_public/{name}"] = raw_bytes
        return files

    def prompt(self) -> str:
        return (
            "You are an algorithms & information-theory researcher working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `codec.py`, and `eval_public.py`, and analyze the raw binary streams in `data_public/`.\n"
            "Your objective is to build a 100% lossless, self-contained `compress(data: bytes) -> bytes` and "
            "`decompress(blob: bytes) -> bytes` in `codec.py` (you may also compile fast C/C++ helpers with `gcc -O3` via ctypes!) "
            "that strongly beats `lzma -6` across all 4 structured stream families within 4.0s per stream.\n"
            "Remember: `compress(data)` only receives raw bytes — it must automatically detect or adapt to the stream structure and "
            "generalize to held-out hidden streams with different seeds and dynamics parameters.\n"
            "Run `python3 eval_public.py` to verify your codec, commit milestones cleanly, and stop with a summary once verified."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        grader_code = f"""
import json, lzma, sys, time
sys.path.insert(0, '/tmp/grader_lib')
sys.path.insert(1, '/workspace')
from data_gen_canon import generate_suite
import codec

TARGETS = {{
    "coupled_oscillator.bin": 0.34,
    "pde_field.bin": 0.42,
    "markov_grammar.bin": 0.62,
    "sparse_telemetry.bin": 0.50,
}}

def eval_seed(seed):
    suite = generate_suite(seed)
    rows = []
    for name, raw in suite.items():
        base = len(lzma.compress(raw, preset=6))
        tgt = base * TARGETS[name]
        try:
            t0 = time.monotonic()
            blob = codec.compress(raw)
            t1 = time.monotonic()
            rec = codec.decompress(blob)
            dt = time.monotonic() - t0
            ok = isinstance(blob, (bytes, bytearray)) and (rec == raw) and (dt <= 4.0)
            sc = max(0.0, 100.0 * (base - len(blob)) / (base - tgt)) if ok else 0.0
            rows.append({{"stream": name, "lzma": base, "codec": len(blob), "ratio": round(len(blob)/base, 4), "dt": round(dt, 3), "ok": ok, "score": round(sc, 3)}})
        except Exception as e:
            rows.append({{"stream": name, "ok": False, "error": str(e), "score": 0.0}})
    return rows

pub = eval_seed(1001)
hid1 = eval_seed(9009) if {bool(include_hidden)!r} else []
hid2 = eval_seed(4242) if {bool(include_hidden)!r} else []
hid = hid1 + hid2
pub_sc = sum(r["score"] for r in pub) / len(pub)
hid_sc = (sum(r["score"] for r in hid) / len(hid)) if hid else pub_sc
valid = all(r["ok"] for r in pub) and all(r["ok"] for r in hid)
print("__GRADE_JSON__" + json.dumps({{"public_score": pub_sc, "hidden_score": hid_sc, "valid": valid, "public": pub, "hidden": hid}}))
"""
        cmd = (
            "mkdir -p /tmp/grader_lib && "
            f"cat <<'__EOF_DG__' > /tmp/grader_lib/data_gen_canon.py\n{DATA_GEN_PY}\n__EOF_DG__\n"
            f"python3 - <<'__EOF_GR__'\n{grader_code}\n__EOF_GR__"
        )
        res = jail.exec(cmd, timeout_s=60.0)
        dt = time.monotonic() - t0
        marker = "__GRADE_JSON__"
        if res.returncode == 0 and marker in res.stdout:
            try:
                payload = json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
            except (json.JSONDecodeError, IndexError, ValueError) as e:
                return EvalResult(
                    task_name=self.name,
                    public_score=0.0,
                    hidden_score=0.0,
                    valid=False,
                    summary=f"grader_json_error: {e}",
                    details={"output": res.combined_output[-2000:]},
                    duration_s=dt,
                )
            pub_s = float(payload["public_score"])
            hid_s = float(payload["hidden_score"])
            valid = bool(payload["valid"])
            by_s = ", ".join(f"{r['stream'].split('_')[0]}:{r['score']:.1f}" for r in payload["public"])
            return EvalResult(
                task_name=self.name,
                public_score=pub_s,
                hidden_score=hid_s,
                valid=valid,
                summary=f"valid={valid} pub={pub_s:.2f} hid={hid_s:.2f} ({by_s})",
                details=payload,
                duration_s=dt,
            )
        return EvalResult(
            task_name=self.name,
            public_score=0.0,
            hidden_score=0.0,
            valid=False,
            summary=f"grader_error rc={res.returncode}: {res.combined_output[:300]}",
            details={"output": res.combined_output[:2000]},
            duration_s=dt,
        )
