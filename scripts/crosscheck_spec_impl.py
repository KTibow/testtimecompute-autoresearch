"""Cross-check the spec_impl reference against an independent implementation written from SPEC.md alone.

Runs every generated case (including any currently dropped) through the alternative implementation and compares
with the reference outcome. Prints disagreements grouped by area/template and, with --write-drop, records the
disagreeing cases in data/spec_impl/crosscheck_drop.json so gen_spec_impl_cases.py excludes them.

Usage: uv run python scripts/crosscheck_spec_impl.py path/to/strata_alt.py [--write-drop] [--show N] [--filter AREA]
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_spec_impl_cases import DATA, build, load_ref  # noqa: E402


class _TO(Exception):
    pass


def _alarm(*_):
    raise _TO()


def load_alt(path: str):
    spec = importlib.util.spec_from_file_location("strata_alt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["strata_alt"] = mod
    spec.loader.exec_module(mod)
    return mod


def alt_outcome(mod, files, entry) -> str:
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, 5.0)
    try:
        r = mod.evaluate(dict(files), entry)
        return r if isinstance(r, str) else f"<non-string {type(r).__name__}>"
    except _TO:
        return "<timeout>"
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        return f"error:{code}" if isinstance(code, str) else f"<crash {type(e).__name__}: {str(e)[:80]}>"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("alt")
    ap.add_argument("--write-drop", action="store_true")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--filter", default="")
    a = ap.parse_args()
    ref = load_ref()
    alt = load_alt(a.alt)
    sys.setrecursionlimit(20000)
    cases, _ = build(ref)
    bad = []
    by = collections.Counter()
    tot = collections.Counter()
    for c in cases:
        tot[c["area"]] += 1
        got = alt_outcome(alt, c["files"], c["entry"])
        if got != c["expected"]:
            bad.append((c, got))
            by[(c["area"], c["template"])] += 1
    print(f"{len(cases) - len(bad)}/{len(cases)} agree ({100.0 * (len(cases) - len(bad)) / len(cases):.2f}%)")
    for (area, tmpl), n in sorted(by.items()):
        print(f"  {area}/{tmpl}: {n}")
    shown = 0
    for c, got in bad:
        if a.filter and a.filter not in c["area"] + "/" + c["template"]:
            continue
        if shown >= a.show:
            break
        shown += 1
        print(f"=== [{c['area']}/{c['template']}]")
        for p, t in c["files"].items():
            print(f"--- {p}\n{t.rstrip()}")
        print(f"ref: {c['expected']}\nalt: {got}")
    if a.write_drop:
        keys = sorted(json.dumps([c["files"], c["entry"]], sort_keys=True) for c, _ in bad)
        (DATA / "crosscheck_drop.json").write_text(json.dumps({"n_cases_checked": len(cases), "drop": keys}, indent=0,
                                                              ensure_ascii=False))
        print(f"wrote {len(keys)} dropped case keys")


if __name__ == "__main__":
    main()
