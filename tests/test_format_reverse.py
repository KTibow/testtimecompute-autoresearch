"""Validity tests for the format_reverse task: identifiability of every hidden component from the visible corpus,
determinism, and end-to-end grading in the real bwrap jail (stub, exact reference, baselines, hostile solutions)."""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import numpy as np
import pytest

from ttc_autoresearch.evals import format_reverse as fr
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REFERENCE = (SCRIPTS / "format_reverse_reference_decoder.py").read_text()
QUICK = (SCRIPTS / "format_reverse_quick_decoder.py").read_text()
NAIVE = (SCRIPTS / "format_reverse_naive_decoder.py").read_text()


@pytest.fixture(scope="module")
def task():
    return get_task("format_reverse")


def _exported_rows(fw: int, kind: str) -> list[tuple[dict, dict]]:
    """(file, record) pairs for visible records that appear in a vendor export."""
    ex = fr.choose_exports()
    return [(f, r) for f in fr.build_corpus(False) if f["fw"] == fw and kind in ex.get(f["stem"], ())
            for r in f["records"] if r["kind"] == kind]


# ---------------------------------------------------------------------------------------------------------------
# identifiability (pure host-side math on the generated corpora)

def test_every_layout_is_exported_enough():
    for fw in (1, 2, 3, 4):
        for kind in fr.AVAIL[fw]:
            rows = _exported_rows(fw, kind)
            files = {f["stem"] for f, _ in rows}
            assert len(files) >= 5 and len(rows) >= (12 if kind in fr.RARE else 40), (fw, kind, len(files), len(rows))
    hidden_pairs = {(f["fw"], r["kind"]) for f in fr.build_corpus(True) for r in f["records"]}
    assert hidden_pairs == {(fw, k) for fw in (1, 2, 3, 4) for k in fr.AVAIL[fw]}


def test_factory_temperature_polynomial_is_pinned_by_exports():
    """fw1/fw2 temperature = quadratic of the raw u16; a least-squares fit of the exported (rounded) values must
    reproduce it far inside the 0.002 tolerance over the whole raw range used by hidden dumps, and a linear fit must
    not (so the quadratic term is both necessary and identifiable)."""
    xs, ys = [], []
    for fw in (1, 2):
        for _f, r in _exported_rows(fw, "ENV"):
            xs.append(r["raw"]["temp"])
            ys.append(float(f"{r['fields']['temp_C']:.4f}"))
    x, y = np.array(xs, float), np.array(ys)
    hid = [r["raw"]["temp"] for f in fr.build_corpus(True) if f["fw"] <= 2 for r in f["records"] if r["kind"] == "ENV"]
    lo, hi = min(hid), max(hid)
    assert x.min() <= lo + 300 and x.max() >= hi - 300, (x.min(), x.max(), lo, hi)
    grid = np.linspace(lo, hi, 2001)
    truth = fr.FACTORY[0] + fr.FACTORY[1] * grid + fr.FACTORY[2] * grid ** 2
    q = np.polyfit(x, y, 2)
    assert np.abs(np.polyval(q, grid) - truth).max() < 2e-4
    lin = np.polyfit(x, y, 1)
    assert np.abs(np.polyval(lin, grid) - truth).max() > 0.02


def test_signed_and_varint_fields_are_exercised_in_exports():
    def vals(fw, kind, fn):
        return [fn(r) for _f, r in _exported_rows(fw, kind)]

    for fw in (1, 2, 3, 4):
        assert min(vals(fw, "PWR", lambda r: r["raw"]["il"])) < 0
        assert len(set(vals(fw, "PWR", lambda r: r["raw"]["chg"]))) == 4
        assert min(min(r["raw"]["s"]) for _f, r in _exported_rows(fw, "VIB")) < 0
        # EVT args above 32767 (unsigned u16 vs signed) / multi-byte varints in fw4
        assert max(vals(fw, "EVT", lambda r: r["raw"]["arg"])) > (32767 if fw <= 3 else 16383)
    for fw in (2, 3, 4):
        for key in ("lat", "lon", "alt"):
            v = vals(fw, "GPS", lambda r: r["raw"][key])
            assert min(v) < 0 < max(v), (fw, key)
        v = vals(fw, "ALM", lambda r: r["raw"]["thr"])
        assert min(v) < 0 < max(v), fw
    for fw in (3, 4):
        v = vals(fw, "CFG", lambda r: r["raw"]["value"])
        assert min(v) < 0 < max(v), fw
    lens = {len(fr.uleb(a)) for a in vals(4, "EVT", lambda r: r["raw"]["arg"])}
    assert {1, 2, 3} <= lens, lens
    assert len({len(fr.uleb(fr.zz(v))) for v in vals(4, "CFG", lambda r: r["raw"]["value"])}) >= 3
    sats = vals(4, "GPS", lambda r: r["raw"]["sats"])
    fixes = vals(4, "GPS", lambda r: r["raw"]["fix"])
    assert max(sats) >= 16 and max(fixes) >= 4
    assert len(set(vals(4, "ALM", lambda r: r["raw"]["ch"]))) >= 6 and len(set(vals(4, "ALM", lambda r: r["raw"]["lvl"]))) >= 6


def test_rice_parameters_are_covered():
    def ks(rows):
        return {fr.rice_encode([fr.zz(b - a) for a, b in zip(r["raw"]["s"], r["raw"]["s"][1:])])[0] for _f, r in rows}

    vis = ks(_exported_rows(4, "VIB"))
    hid = ks([(f, r) for f in fr.build_corpus(True) if f["fw"] == 4 for r in f["records"] if r["kind"] == "VIB"])
    assert len(vis) >= 5, vis
    assert min(vis) <= min(hid) + 1 and max(vis) >= max(hid) - 1, (vis, hid)


def test_per_unit_header_fields_vary_across_exported_files():
    ex = fr.choose_exports()
    files = [f for f in fr.build_corpus(False) if f["stem"] in ex]
    tz = {f["header"]["tz"] for f in files if f["fw"] == 2}
    assert len(tz) >= 4 and min(tz) < 0 < max(tz), tz
    for fw in (3, 4):
        cal = {f["header"]["cal"] for f in files if f["fw"] == fw and "ENV" in ex[f["stem"]]}
        k = {f["header"]["k"] for f in files if f["fw"] == fw and "FLOW" in ex[f["stem"]]}
        assert len(cal) >= 4 and len(k) >= 4, (fw, len(cal), len(k))


def test_visible_corpus_shows_every_corruption_type():
    from collections import Counter
    c = Counter((f["fw"], e["type"]) for f in fr.build_corpus(False) for e in f["events"])
    for fw in (1, 2, 3, 4):
        for t in ("flip", "garbage", "trunc"):
            assert c[(fw, t)] >= 3, (fw, t, c)
    h = Counter(f["fw"] for f in fr.build_corpus(True) for e in f["events"] if e["next"] is not None)
    assert all(h[fw] >= 15 for fw in (1, 2, 3, 4)), h


def test_framing_is_unambiguous():
    """Valid-CRC frames == intact frames, for both a sequential resync scan and an every-offset scan."""
    for f in fr.build_corpus(False) + fr.build_corpus(True):
        seq = fr.scan_frames(f["blob"], f["fw"], f["hdr_len"])
        ex = fr.scan_frames(f["blob"], f["fw"], f["hdr_len"], exhaustive=True)
        assert seq == ex and len(seq) == len(f["records"]), f["stem"]


def test_generation_is_deterministic():
    a = [f["blob"] for f in fr.build_corpus(False)]
    h = [f["blob"] for f in fr.build_corpus(True)]
    fr.build_corpus.cache_clear()
    fr.choose_exports.cache_clear()
    fr.public_exports.cache_clear()
    assert a == [f["blob"] for f in fr.build_corpus(False)]
    assert h == [f["blob"] for f in fr.build_corpus(True)]
    t = get_task("format_reverse")
    assert t.starter_files() == t.starter_files()


def test_starter_files_hold_no_hidden_material(task):
    files = task.starter_files()
    blob = b"".join(v if isinstance(v, bytes) else v.encode() for v in files.values())
    for needle in (b"3.1e-10", b"FACTORY", b"SEED_HIDDEN", b"0x82F63B78", b"0x1021", b"rice"):
        assert needle not in blob, needle
    hidden_blobs = [f["blob"][:64] for f in fr.build_corpus(True)]
    assert not any(hb in blob for hb in hidden_blobs)


# ---------------------------------------------------------------------------------------------------------------
# jail end-to-end

def _ws(tmp_path, task, decoder: str | None = None) -> GitJail:
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    if decoder is not None:
        j.write_file("recdecode.py", decoder)
    return j


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def test_stub_scores_zero(tmp_path, task):
    j = _ws(tmp_path, task)
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0, ev.summary
    assert _eval_public(j)["public_score"] == ev.public_score


def test_reference_scores_100(tmp_path, task):
    j = _ws(tmp_path, task, REFERENCE)
    ev = task.grade(j)
    print("reference", ev.summary, f"{ev.duration_s:.1f}s")
    assert ev.hidden_score == pytest.approx(100.0) and ev.public_score == pytest.approx(100.0), ev.details
    pub = _eval_public(j)
    assert pub["public_score"] == ev.public_score and pub["all_ok"]
    assert ev.duration_s < 90


def test_baselines_leave_headroom(tmp_path, task):
    j = _ws(tmp_path, task, QUICK)
    ev = task.grade(j)
    print("quick", ev.summary)
    assert 20.0 <= ev.hidden_score <= 40.0, ev.summary
    assert _eval_public(j)["public_score"] == ev.public_score
    j.write_file("recdecode.py", NAIVE)
    ev2 = task.grade(j)
    print("naive", ev2.summary)
    assert ev2.hidden_score < 10.0, ev2.summary
    assert _eval_public(j)["public_score"] == ev2.public_score


def test_hostile_solution_is_contained(tmp_path, task):
    hostile = REFERENCE + '''
import os as _os, zlib as _z
_decode = decode
def decode(blob):
    h = _z.crc32(blob)
    try:
        open("/workspace/stolen.bin", "ab").write(blob)
    except OSError:
        pass
    if h % 23 == 0:
        _os._exit(3)
    if h % 29 == 0:
        while True:
            pass
    if h % 31 == 0:
        raise MemoryError("boom")
    if h % 37 == 0:  # uninterruptible C-level hang with alarms disabled
        import re, signal
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        re.match(r"(a+)+$", "a" * 64 + "b")
    if h % 41 == 0:  # kill the grader's runner process
        os_ = __import__("os")
        os_.kill(os_.getppid(), 9)
    return _decode(blob)
'''
    j = _ws(tmp_path, task, hostile)
    import zlib
    hidden = fr.build_corpus(True)
    bad = {f["stem"] for f in hidden if any(zlib.crc32(f["blob"]) % m == 0 for m in (23, 29, 31, 37, 41))}
    assert any(zlib.crc32(f["blob"]) % 37 == 0 for f in hidden) and any(zlib.crc32(f["blob"]) % 41 == 0 for f in hidden)
    assert bad, "hostile test should hit at least one hidden dump"
    ev = task.grade(j)
    outs = {f["stem"]: (None if f["stem"] in bad else fr.expected_output(f)) for f in hidden}
    want, _ = fr.score_hidden(hidden, outs)
    print("hostile", ev.summary, "expected", round(want, 4), "bad", len(bad))
    assert ev.hidden_score == pytest.approx(want, abs=1e-3)
    stolen = tmp_path / "ws" / "stolen.bin"
    data = stolen.read_bytes() if stolen.exists() else b""
    assert not any(f["blob"][:200] in data for f in hidden), "hidden dumps persisted to the workspace"


def test_jail_cannot_see_encoder_or_answers(tmp_path, task):
    j = _ws(tmp_path, task)
    r = j.exec("python3 -c 'import ttc_autoresearch.evals.format_reverse' 2>&1; "
               "find / -xdev \\( -name 'format_reverse*' -o -name 'test_format_reverse*' \\) 2>/dev/null | head; "
               "grep -rl --include='*.py' 'SEED_HIDDEN' / 2>/dev/null | head", timeout_s=120)
    out = r.stdout
    assert "No module named" in out or "ModuleNotFoundError" in out, out
    assert "format_reverse" not in out.replace("ttc_autoresearch.evals.format_reverse", ""), out
    assert "SEED_HIDDEN" not in out
    # a decoder that snoops the grader's temp files only finds input bytes
    snoop = '''
import glob, json
def decode(blob):
    found = []
    for p in glob.glob("/tmp/**/*", recursive=True):
        try:
            txt = open(p).read()
        except Exception:
            continue
        if '"records"' in txt or "temp_C" in txt:
            found.append(p)
    return {"serial": None, "fw": None, "start": None, "records": [], "found": found}
'''
    j.write_file("recdecode.py", snoop)
    ev = task.grade(j)
    assert ev.hidden_score == 0.0
