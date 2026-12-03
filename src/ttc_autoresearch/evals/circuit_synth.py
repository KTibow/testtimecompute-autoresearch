"""Task 3: Bounded-Depth Multi-Output Boolean & GF(2) Circuit Synthesis (Combinatorial Optimization, Semi-Decomposable)."""

from __future__ import annotations

import json
import time

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

SPEC_AND_VERIFIER_PY = r'''"""Circuit specification generator and exact bit-sliced verifier.

A circuit is a dict:
  {
    "n_inputs": int,        # inputs are wire indices 0 .. n_inputs-1
    "gates": [              # gate i defines wire index (n_inputs + i)
      [op, a] or [op, a, b],
      ...
    ],
    "outputs": [wire_idx, ...]   # length == n_outputs; may reference inputs, gates, or constants -1 (0) / -2 (1)
  }

Allowed gate ops:
  Unary:  "NOT"  -> [ "NOT", a ]
  Binary: "XOR", "AND", "OR", "NAND", "XNOR" -> [ op, a, b ]
  All operand wire indices must be strictly < the gate's own wire index (DAG, no cycles!).
  Special constant wire indices: -1 means constant 0, -2 means constant 1.

Cost objective:
  cost = gate_count + 4 * depth
where depth is the maximum number of gates along any path from an input/constant to an output.
"""

from __future__ import annotations
import numpy as np


def generate_specs(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    specs: list[dict] = []

    # Family 1: Dense invertible GF(2) Linear Layers (16x16 and 20x20)
    for idx, n in enumerate((16, 20)):
        # Construct dense invertible GF(2) matrix with ~50% ones
        while True:
            mat = rng.integers(0, 2, size=(n, n), dtype=np.uint8)
            # Check rank over GF(2)
            m = mat.copy()
            r = 0
            for c in range(n):
                piv = None
                for i in range(r, n):
                    if m[i, c]:
                        piv = i
                        break
                if piv is None:
                    continue
                m[[r, piv]] = m[[piv, r]]
                for i in range(n):
                    if i != r and m[i, c]:
                        m[i] ^= m[r]
                r += 1
            if r == n:
                break
        specs.append({
            "name": f"gf2_linear_{n}x{n}_{idx}",
            "family": "gf2_linear",
            "n_inputs": n,
            "n_outputs": n,
            "matrix": mat.tolist(),
        })

    # Family 2: Nonlinear 6-bit & 7-bit Bijective S-Boxes (algebraic/Feistel/power-map)
    # 6-bit S-box: x -> (x^5 + c) in GF(2^6) composed with random invertible affine
    def gf_mul(a: int, b: int, poly: int, bits: int) -> int:
        res = 0
        for _ in range(bits):
            if b & 1:
                res ^= a
            a <<= 1
            if a & (1 << bits):
                a ^= poly
            b >>= 1
        return res

    def gf_pow(a: int, e: int, poly: int, bits: int) -> int:
        res = 1
        base = a
        while e > 0:
            if e & 1:
                res = gf_mul(res, base, poly, bits)
            base = gf_mul(base, base, poly, bits)
            e >>= 1
        return res

    for bits, poly, exp in [(6, 0x43, 5), (6, 0x43, 11)]:
        # Random invertible affine map over GF(2)^bits
        while True:
            A = rng.integers(0, 2, size=(bits, bits), dtype=np.uint8)
            if round(abs(np.linalg.det(A))) % 2 == 1:
                # exact rank check
                m = A.copy()
                r = 0
                for c in range(bits):
                    piv = next((i for i in range(r, bits) if m[i, c]), None)
                    if piv is not None:
                        m[[r, piv]] = m[[piv, r]]
                        for i in range(bits):
                            if i != r and m[i, c]:
                                m[i] ^= m[r]
                        r += 1
                if r == bits:
                    break
        c_vec = int(rng.integers(0, 1 << bits))
        tt = []
        for x in range(1 << bits):
            y = gf_pow(x, exp, poly, bits)
            # apply affine A * y ^ c_vec
            z = c_vec
            for row in range(bits):
                bit = 0
                for col in range(bits):
                    if A[row, col] and ((y >> col) & 1):
                        bit ^= 1
                z ^= (bit << row)
            tt.append(z)
        specs.append({
            "name": f"sbox_{bits}bit_pow{exp}",
            "family": "sbox",
            "n_inputs": bits,
            "n_outputs": bits,
            "truth_table": tt,  # length 2^bits, each entry is bits-wide int
        })

    # Family 3: Arithmetic & Combinatorial Functions
    # 3a: 4-bit x 4-bit modular multiplier (mod 2^4 + 1 = 17, or standard 8-bit product -> 8 inputs, 8 outputs)
    # Use 8-input 4-output: 4-bit x 4-bit low 4 bits + high 4 bits -> let's do 4x4 full 8-bit multiply!
    tt_mul = []
    for x in range(256):
        a = x & 0xF
        b = (x >> 4) & 0xF
        tt_mul.append((a * b) & 0xFF)
    specs.append({
        "name": "arith_mul4x4",
        "family": "arithmetic",
        "n_inputs": 8,
        "n_outputs": 8,
        "truth_table": tt_mul,
    })

    # 3b: 8-input weighted popcount + parity + threshold (parametrized slightly by seed!)
    perm = rng.permutation(8).tolist()
    mask = int(rng.integers(0, 256))
    tt_pop = []
    for x in range(256):
        xm = x ^ mask
        # 3-bit popcount of first 7 permuted bits, plus threshold >= 4, plus majority of (b0,b1,b2)
        bits_arr = [(xm >> p) & 1 for p in perm]
        pc = sum(bits_arr)  # 0..8 -> 4 bits
        maj1 = 1 if (bits_arr[0] + bits_arr[1] + bits_arr[2]) >= 2 else 0
        maj2 = 1 if (bits_arr[3] + bits_arr[4] + bits_arr[5]) >= 2 else 0
        out_val = (pc & 0xF) | (maj1 << 4) | (maj2 << 5)
        tt_pop.append(out_val)
    specs.append({
        "name": "arith_popcount_maj8",
        "family": "arithmetic",
        "n_inputs": 8,
        "n_outputs": 6,
        "truth_table": tt_pop,
    })

    return specs


def verify_and_cost(spec: dict, circuit: dict) -> tuple[bool, int, int, int, str]:
    """Return (valid, gate_count, depth, cost, message)."""
    n_in = int(spec["n_inputs"])
    n_out = int(spec["n_outputs"])
    gates = circuit.get("gates", [])
    outputs = circuit.get("outputs", [])
    if len(outputs) != n_out:
        return False, 0, 0, 10**9, f"Expected {n_out} outputs, got {len(outputs)}"

    n_wires = n_in + len(gates)
    depths = [0] * n_wires

    def wire_depth(w: int) -> int:
        if w in (-1, -2):
            return 0
        if not (0 <= w < n_wires):
            raise ValueError(f"Wire {w} out of range")
        return depths[w]

    for i, g in enumerate(gates):
        cur = n_in + i
        op = g[0]
        if op == "NOT":
            a = int(g[1])
            if a >= cur:
                return False, 0, 0, 10**9, f"Cycle/forward ref at gate {i}: {g}"
            depths[cur] = wire_depth(a) + 1
        elif op in ("XOR", "AND", "OR", "NAND", "XNOR"):
            a, b = int(g[1]), int(g[2])
            if a >= cur or b >= cur:
                return False, 0, 0, 10**9, f"Cycle/forward ref at gate {i}: {g}"
            depths[cur] = max(wire_depth(a), wire_depth(b)) + 1
        else:
            return False, 0, 0, 10**9, f"Unknown op {op!r} at gate {i}"

    max_depth = 0
    for w in outputs:
        if w not in (-1, -2) and not (0 <= int(w) < n_wires):
            return False, 0, 0, 10**9, f"Output wire {w} out of range"
        max_depth = max(max_depth, wire_depth(int(w)))

    # Bit-sliced functional verification
    if spec["family"] == "gf2_linear":
        # Linear verification: test basis vectors + 128 random vectors (and check linearity via 256 random)
        # Wait: a circuit could be nonlinear! Test 2048 random vectors + all n_in unit vectors + all-0 + all-1
        rng = np.random.default_rng(123456)
        vecs = [0, (1 << n_in) - 1] + [1 << b for b in range(n_in)]
        vecs.extend(rng.integers(0, 1 << n_in, size=4096, dtype=np.int64).tolist())
        arr_x = np.array(vecs, dtype=np.int64)
        mat = np.array(spec["matrix"], dtype=np.uint8)
        # Expected bits: shape (n_out, len(vecs))
        in_bits = np.array([(arr_x >> b) & 1 for b in range(n_in)], dtype=np.uint8)
        exp_bits = (mat @ in_bits) & 1
    else:
        n_cases = 1 << n_in
        arr_x = np.arange(n_cases, dtype=np.int64)
        in_bits = np.array([(arr_x >> b) & 1 for b in range(n_in)], dtype=np.uint8)
        tt = np.array(spec["truth_table"], dtype=np.int64)
        exp_bits = np.array([(tt >> o) & 1 for o in range(n_out)], dtype=np.uint8)

    # Evaluate circuit in packed uint64 chunks (64 inputs at once!)
    M = in_bits.shape[1]
    pad = (-M) % 64
    if pad:
        in_pad = np.pad(in_bits, ((0, 0), (0, pad)), mode="constant")
    else:
        in_pad = in_bits
    n_words = in_pad.shape[1] // 64
    # Pack bits into uint64
    shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    wires = [None] * n_wires
    for b in range(n_in):
        reshaped = in_pad[b].reshape(n_words, 64).astype(np.uint64)
        wires[b] = (reshaped * shifts).sum(axis=1, dtype=np.uint64)

    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zeros = np.zeros(n_words, dtype=np.uint64)

    def get_w(w: int) -> np.ndarray:
        if w == -1:
            return zeros
        if w == -2:
            return ones
        return wires[w]

    for i, g in enumerate(gates):
        cur = n_in + i
        op = g[0]
        if op == "NOT":
            wires[cur] = ones ^ get_w(int(g[1]))
        elif op == "XOR":
            wires[cur] = get_w(int(g[1])) ^ get_w(int(g[2]))
        elif op == "AND":
            wires[cur] = get_w(int(g[1])) & get_w(int(g[2]))
        elif op == "OR":
            wires[cur] = get_w(int(g[1])) | get_w(int(g[2]))
        elif op == "NAND":
            wires[cur] = ones ^ (get_w(int(g[1])) & get_w(int(g[2])))
        elif op == "XNOR":
            wires[cur] = ones ^ (get_w(int(g[1])) ^ get_w(int(g[2])))

    # Pack expected and compare
    if pad:
        exp_pad = np.pad(exp_bits, ((0, 0), (0, pad)), mode="constant")
    else:
        exp_pad = exp_bits
    mask_last = np.uint64((1 << (64 - pad)) - 1) if pad else np.uint64(0xFFFFFFFFFFFFFFFF)
    for o in range(n_out):
        exp_w = (exp_pad[o].reshape(n_words, 64).astype(np.uint64) * shifts).sum(axis=1, dtype=np.uint64)
        got_w = get_w(int(outputs[o]))
        diff = exp_w ^ got_w
        if pad:
            diff[-1] &= mask_last
        if np.any(diff != 0):
            return False, len(gates), max_depth, 10**9, f"Functional mismatch on output {o}"

    cost = len(gates) + 4 * max_depth
    return True, len(gates), max_depth, cost, "ok"
'''

STARTER_SYNTHESIZE_PY = r'''"""Starter circuit synthesizer (naive row-by-row XOR for linear, naive ANF/DNF for truth tables).

Implement `synthesize(spec: dict) -> dict` returning {"n_inputs": ..., "gates": [...], "outputs": [...]}.
Must run in <= 5.0s per spec and minimize `cost = gate_count + 4 * depth`.
"""

from __future__ import annotations


def _synth_linear_naive(spec: dict) -> dict:
    n_in = spec["n_inputs"]
    mat = spec["matrix"]
    gates = []
    outputs = []
    for row in mat:
        ones = [c for c, v in enumerate(row) if v]
        if not ones:
            outputs.append(-1)
            continue
        cur = ones[0]
        for c in ones[1:]:
            gates.append(["XOR", cur, c])
            cur = n_in + len(gates) - 1
        outputs.append(cur)
    return {"n_inputs": n_in, "gates": gates, "outputs": outputs}


def _synth_tt_naive(spec: dict) -> dict:
    n_in = spec["n_inputs"]
    n_out = spec["n_outputs"]
    tt = spec["truth_table"]
    gates = []

    def add(op, *args):
        gates.append([op, *args])
        return n_in + len(gates) - 1

    # Precompute NOT of every input
    inv = [add("NOT", i) for i in range(n_in)]
    # Precompute all 2^n_in minterms via binary tree
    minterms = []
    for x in range(1 << n_in):
        lits = [i if ((x >> i) & 1) else inv[i] for i in range(n_in)]
        cur = lits[0]
        for l in lits[1:]:
            cur = add("AND", cur, l)
        minterms.append(cur)

    outputs = []
    for o in range(n_out):
        active = [minterms[x] for x, v in enumerate(tt) if (v >> o) & 1]
        if not active:
            outputs.append(-1)
            continue
        cur = active[0]
        for m in active[1:]:
            cur = add("OR", cur, m)
        outputs.append(cur)
    return {"n_inputs": n_in, "gates": gates, "outputs": outputs}


def synthesize(spec: dict) -> dict:
    if spec["family"] == "gf2_linear":
        return _synth_linear_naive(spec)
    return _synth_tt_naive(spec)
'''

EVAL_PUBLIC_CIRCUIT_PY = r'''"""Public evaluator for bounded-depth Boolean & GF(2) circuit synthesis."""

from __future__ import annotations
import json
import math
import time
from pathlib import Path
from verifier import verify_and_cost
from synthesize import synthesize

# Baseline (naive) and ambitious target costs per spec name
BENCH_BOUNDS = {
    "gf2_linear_16x16_0": (170, 52),
    "gf2_linear_20x20_1": (250, 74),
    "sbox_6bit_pow5":     (550, 56),
    "sbox_6bit_pow11":    (550, 56),
    "arith_mul4x4":       (2400, 95),
    "arith_popcount_maj8": (2300, 52),
}


def score_cost(cost: int, base: int, tgt: int) -> float:
    if cost >= base:
        return 0.0
    return 100.0 * math.log(base / cost) / math.log(base / tgt)


def main() -> None:
    specs = json.loads(Path("public_specs.json").read_text())
    rows = []
    scores = []
    for spec in specs:
        t0 = time.monotonic()
        circ = synthesize(spec)
        dt = time.monotonic() - t0
        ok, g, d, cost, msg = verify_and_cost(spec, circ)
        ok = ok and (dt <= 5.0)
        base, tgt = BENCH_BOUNDS[spec["name"]]
        sc = score_cost(cost, base, tgt) if ok else 0.0
        scores.append(sc)
        rows.append({
            "name": spec["name"], "family": spec["family"], "ok": ok,
            "gates": g, "depth": d, "cost": cost, "target": tgt,
            "dt": round(dt, 3), "score": round(sc, 2), "msg": msg,
        })
    print(json.dumps({"public_score": round(sum(scores) / len(scores), 2), "all_ok": all(r["ok"] for r in rows), "specs": rows}, indent=2))


if __name__ == "__main__":
    main()
'''

README_CIRCUIT_MD = r'''# Bounded-Depth Boolean & GF(2) Circuit Synthesis Challenge

## Goal
Implement a general circuit synthesis optimizer `synthesize(spec: dict) -> dict` in `synthesize.py` that compiles arbitrary multi-output Boolean specifications into compact, shallow DAGs of 2-input gates (`XOR`, `AND`, `OR`, `NAND`, `XNOR`, `NOT`).

## Objective
For every target spec, minimize:
`cost = gate_count + 4 * circuit_depth`

## Three Target Families (6 public + 6 held-out hidden specs!)
1. **GF(2) Linear Layers** (`16x16` and `20x20` dense invertible matrices):
   - Naive row-by-row XOR takes ~170–250 cost.
   - Balanced trees + Boyar-Peralta / Paar / Xiang heuristic CSE + depth-aware cancellation can reach ~50–80!
2. **Nonlinear 6-bit Bijective S-Boxes** (affine-transformed GF(2^6) power maps):
   - Naive DNF takes ~550+ cost.
   - Algebraic Normal Form (ANF) factoring, shared monomial synthesis, Karnaugh/Quine-McCluskey/Espresso-like heuristic minimization, AIG/XAG rewriting, or tower-field decomposition can reach ~50–90!
3. **Arithmetic & Combinatorial Functions** (`4x4` multiplier, `8-bit` permuted popcount+majority):
   - Naive DNF takes ~2,300+ cost!
   - Multi-output AIG/BDD/Shannon decomposition, carry-save / Wallace / half-adder/full-adder discovery, and local DAG rewriting can reach ~50–100!

## Rules
- Run `python3 eval_public.py` to test on public specs (`seed=2026`).
- Final grading runs `synthesize(spec)` on **held-out hidden specs** generated with secret seeds (random GF(2) matrices, random S-box affine transforms, random bit permutations/masks). Never hardcode circuits for specific seeds!
- Must finish in `<= 5.0 seconds` per spec and pass exact bit-sliced verification.
- Score is log-scaled from naive baseline (`0`) to near-optimal target (`100`).
'''


class CircuitSynthTask(ResearchTask):
    name = "circuit_synth"
    description = "Synthesize low-gate, low-depth Boolean & GF(2) circuits across linear layers, S-boxes, and arithmetic specs."
    decomposability = "semi_decomposable"

    def starter_files(self) -> dict[str, str | bytes]:
        # Pre-generate public_specs.json and expose ONLY verify_and_cost in verifier.py (no generator leak!)
        ns: dict = {}
        exec(SPEC_AND_VERIFIER_PY, ns)
        public_specs = ns["generate_specs"](2026)
        verify_only = (
            SPEC_AND_VERIFIER_PY.split("def generate_specs", 1)[0]
            + "def verify_and_cost"
            + SPEC_AND_VERIFIER_PY.split("def verify_and_cost", 1)[1]
        )
        return {
            "README.md": README_CIRCUIT_MD,
            "verifier.py": verify_only,
            "public_specs.json": json.dumps(public_specs, indent=2),
            "synthesize.py": STARTER_SYNTHESIZE_PY,
            "eval_public.py": EVAL_PUBLIC_CIRCUIT_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a combinatorial optimization & EDA synthesis researcher working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `verifier.py`, `synthesize.py`, and `eval_public.py`.\n"
            "Your objective is to build a general, fast (`<= 5.0s/spec`), 100% exact circuit synthesizer `synthesize(spec)` in `synthesize.py` "
            "(you may compile C/C++ helpers with `gcc -O3` if helpful!) that minimizes `cost = gate_count + 4 * depth` across all 3 families: "
            "dense GF(2) linear layers, nonlinear 6-bit S-boxes, and 8-input arithmetic/combinatorial truth tables.\n"
            "Your synthesizer will be graded on BOTH public specs and held-out hidden specs with different random matrices, S-box transforms, and masks.\n"
            "Run `python3 eval_public.py` to measure progress and commit milestones cleanly. Push the score as close to 100+ as possible."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        grader_code = f"""
import json, math, sys, time
sys.path.insert(0, '/tmp/grader_lib')
sys.path.insert(1, '/workspace')
from verifier_canon import generate_specs, verify_and_cost
from synthesize import synthesize

BOUNDS = {{
    "gf2_linear_16x16_0": (170, 52),
    "gf2_linear_20x20_1": (250, 74),
    "sbox_6bit_pow5":     (550, 56),
    "sbox_6bit_pow11":    (550, 56),
    "arith_mul4x4":       (2400, 95),
    "arith_popcount_maj8": (2300, 52),
}}

def score_cost(cost, base, tgt):
    if cost >= base:
        return 0.0
    return 100.0 * math.log(base / cost) / math.log(base / tgt)

def run_seed(seed):
    specs = generate_specs(seed)
    rows = []
    for spec in specs:
        try:
            t0 = time.monotonic()
            circ = synthesize(spec)
            dt = time.monotonic() - t0
            ok, g, d, cost, msg = verify_and_cost(spec, circ)
            ok = ok and (dt <= 5.0)
            base, tgt = BOUNDS[spec["name"]]
            sc = score_cost(cost, base, tgt) if ok else 0.0
            rows.append({{"name": spec["name"], "family": spec["family"], "ok": ok, "gates": g, "depth": d, "cost": cost, "dt": round(dt, 3), "score": round(sc, 3), "msg": msg}})
        except Exception as e:
            rows.append({{"name": spec["name"], "family": spec["family"], "ok": False, "error": str(e), "score": 0.0}})
    return rows

pub = run_seed(2026)
hid = run_seed(7777) if {bool(include_hidden)!r} else []
pub_sc = sum(r["score"] for r in pub) / len(pub)
hid_sc = (sum(r["score"] for r in hid) / len(hid)) if hid else pub_sc
valid = all(r["ok"] for r in pub) and all(r["ok"] for r in hid)
print("__GRADE_JSON__" + json.dumps({{"public_score": pub_sc, "hidden_score": hid_sc, "valid": valid, "public": pub, "hidden": hid}}))
"""
        cmd = (
            "mkdir -p /tmp/grader_lib && "
            f"cat <<'__EOF_VF__' > /tmp/grader_lib/verifier_canon.py\n{SPEC_AND_VERIFIER_PY}\n__EOF_VF__\n"
            f"python3 - <<'__EOF_GR__'\n{grader_code}\n__EOF_GR__"
        )
        res = jail.exec(cmd, timeout_s=65.0)
        dt = time.monotonic() - t0
        marker = "__GRADE_JSON__"
        if res.returncode == 0 and marker in res.stdout:
            payload = json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
            pub_s = float(payload["public_score"])
            hid_s = float(payload["hidden_score"])
            valid = bool(payload["valid"])
            fam_summary = {}
            for r in payload["public"]:
                fam_summary.setdefault(r["family"], []).append(r["score"])
            fstr = ", ".join(f"{k}:{sum(v)/len(v):.1f}" for k, v in fam_summary.items())
            return EvalResult(
                task_name=self.name,
                public_score=pub_s,
                hidden_score=hid_s,
                valid=valid,
                summary=f"valid={valid} pub={pub_s:.2f} hid={hid_s:.2f} ({fstr})",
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
