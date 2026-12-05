"""Task 8: Write a CommonMark-compliant Markdown -> HTML renderer, graded on held-out spec examples.

Realistic "implement the spec, make no mistakes" work (2026-12-05 redesign toward tasks people hand to swarms).
The CommonMark 0.31.2 spec has 652 examples across 26 sections (emphasis, links, lists, HTML blocks, ...);
a compliant renderer is thousands of lines and the sections are partly separable, partly entangled (block vs
inline parsing), like real projects.

Grading: examples split 50/50 public/hidden stratified by section; per example, the rendered HTML must equal the
expected HTML after normalisation (attribute order, character references, insignificant whitespace between
block tags) -- the same idea as the spec's own test harness. Only examples that a compliant reference renderer
passes through this comparator are graded (scripts/validate_commonmark_suite.py). Score = % hidden passed.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "commonmark"
SPEC_FILE = DATA / "spec-0.31.2.json"

NORMALIZE_PY = r'''
import html
from html.parser import HTMLParser

_BLOCK = {"article", "header", "aside", "hgroup", "blockquote", "hr", "iframe", "body", "li", "map", "button",
          "object", "canvas", "ol", "caption", "output", "col", "p", "colgroup", "pre", "dd", "progress", "div",
          "section", "dl", "table", "td", "dt", "tbody", "embed", "textarea", "fieldset", "tfoot", "figcaption",
          "th", "figure", "thead", "footer", "tr", "form", "ul", "h1", "h2", "h3", "h4", "h5", "h6", "video",
          "script", "style"}


class _Norm(HTMLParser):
    """Normalise HTML for comparison: canonical attribute order/quoting, decoded character references,
    collapsed whitespace outside <pre>, no whitespace adjacent to block-level tags."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.out = []
        self.pre = 0
        self.last = ""

    def _ws(self, data):
        if self.pre:
            return data
        data = " ".join(data.split(" ")) if False else data
        import re
        data = re.sub(r"\s+", " ", data)
        if self.last in ("starttag_block", "endtag_block"):
            data = data.lstrip()
        return data

    def handle_data(self, data):
        if not self.pre:
            data = self._ws(data)
        if data:
            self.out.append(html.escape(data, quote=False) if False else data.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            self.last = "data"

    def _strip_trailing(self):
        if self.out and not self.pre and self.last == "data":
            self.out[-1] = self.out[-1].rstrip()

    def handle_starttag(self, tag, attrs):
        if tag in _BLOCK:
            self._strip_trailing()
        if tag == "pre":
            self.pre += 1
        attrs = sorted((k, v) for k, v in attrs)
        a = "".join(f' {k}="{html.escape(v or "", quote=True)}"' if v is not None else f" {k}" for k, v in attrs)
        self.out.append(f"<{tag}{a}>")
        self.last = "starttag_block" if tag in _BLOCK else "starttag"

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag == "pre":
            self.pre -= 1

    def handle_endtag(self, tag):
        if tag in _BLOCK:
            self._strip_trailing()
        if tag == "pre" and self.pre:
            self.pre -= 1
        self.out.append(f"</{tag}>")
        self.last = "endtag_block" if tag in _BLOCK else "endtag"

    def handle_entityref(self, name):
        self.handle_data(html.unescape(f"&{name};"))

    def handle_charref(self, name):
        self.handle_data(html.unescape(f"&#{name};"))

    def handle_comment(self, data):
        self.out.append(f"<!--{data}-->")
        self.last = "comment"

    def handle_decl(self, decl):
        self.out.append(f"<!{decl}>")
        self.last = "decl"

    def unknown_decl(self, data):
        self.out.append(f"<![{data}]>")
        self.last = "decl"

    def handle_pi(self, data):
        self.out.append(f"<?{data}>")
        self.last = "pi"


def normalize_html(s):
    import re as _re
    p = _Norm()
    try:
        p.feed(s)
        # HTMLParser buffers an incomplete trailing tag (e.g. "<div id=\"foo\"\n*hi*\n") and drops it on close();
        # keep that text verbatim (whitespace-collapsed) so such outputs cannot all normalise to "".
        leftover = p.rawdata
        n_before = len(p.out)
        p.close()
        tail = "".join(p.out[n_before:])
    except Exception:
        return s.strip()
    out = "".join(p.out[:n_before]) + (tail if tail.strip() else _re.sub(r"\s+", " ", leftover))
    return out.strip()
'''

RUNNER_PY = r'''
import json, signal, sys
sys.setrecursionlimit(20000)
sys.path.insert(0, "/workspace")
NORMALIZE

class _TO(Exception):
    pass

def _alarm(*_):
    raise _TO()

def main():
    cases = json.load(open(sys.argv[1]))
    start = int(sys.argv[2])
    try:
        import cmark_py
        render = cmark_py.render
    except BaseException as e:
        print("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]), flush=True)
        return
    signal.signal(signal.SIGALRM, _alarm)
    for c in cases[start:]:
        got = None
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        try:
            got = render(c["markdown"])
            signal.setitimer(signal.ITIMER_REAL, 0)
        except BaseException:
            got = None
        signal.setitimer(signal.ITIMER_REAL, 0)
        if not isinstance(got, str):
            got = None
        if "html" in c:  # public evaluator: expected output is public, compare here
            ok = got is not None and normalize_html(got) == normalize_html(c["html"])
            print(f"R {c['id']} {int(ok)}", flush=True)
        else:  # hidden grading: expected output never enters the jail; the host compares
            print(f"O {c['id']} " + json.dumps(got if got is None or len(got) < 200000 else None), flush=True)

main()
'''.replace("NORMALIZE", NORMALIZE_PY)


def load_examples(filter_reference: bool = True) -> list[dict[str, Any]]:
    ex = json.loads(SPEC_FILE.read_text())
    keep = None
    ref = DATA / "reference_pass.json"
    if filter_reference and ref.exists():
        keep = set(json.loads(ref.read_text())["kept"])
    out = []
    for e in ex:
        if keep is not None and e["example"] not in keep:
            continue
        out.append({"id": e["example"], "section": e["section"], "markdown": e["markdown"], "html": e["html"]})
    return out


def split_examples(ex: list[dict[str, Any]], seed: int = 20261205) -> tuple[list[dict], list[dict]]:
    by: dict[str, list[dict]] = {}
    for e in ex:
        by.setdefault(e["section"], []).append(e)
    rng = random.Random(seed)
    pub, hid = [], []
    for sec in sorted(by):
        g = by[sec][:]
        rng.shuffle(g)
        half = len(g) // 2 + (1 if len(g) % 2 and rng.random() < 0.5 else 0)
        pub += g[:half]
        hid += g[half:]
    return sorted(pub, key=lambda e: e["id"]), sorted(hid, key=lambda e: e["id"])


EVAL_PUBLIC_PY = r'''"""Public evaluator: renders tests/public_examples.json with cmark_py.render; prints JSON summary."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _cmtest import RUNNER


def run_cases(cases):
    path = "/tmp/_cm_public_cases.json"
    json.dump(cases, open(path, "w"))
    results, start, err = {}, 0, None
    ids = [c["id"] for c in cases]
    while start < len(cases):
        p = subprocess.run([sys.executable, "-c", RUNNER, path, str(start)], capture_output=True, text=True,
                           timeout=max(60, 3 * (len(cases) - start)), cwd=HERE)
        for line in p.stdout.splitlines():
            if line.startswith("IMPORT_ERROR"):
                err = json.loads(line[len("IMPORT_ERROR "):])
            elif line.startswith("R "):
                _, cid, ok = line.split()
                results[int(cid)] = ok == "1"
        if err:
            break
        done = [i for i, cid in enumerate(ids) if cid in results]
        nxt = (max(done) + 1) if done else start
        if nxt <= start:
            results[ids[start]] = False
            nxt = start + 1
        start = nxt
    return results, err


def main():
    cases = json.load(open(os.path.join(HERE, "tests", "public_examples.json")))
    res, err = run_cases(cases)
    by = {}
    for c in cases:
        s = by.setdefault(c["section"], [0, 0])
        s[0] += int(res.get(c["id"], False))
        s[1] += 1
    passed = sum(1 for c in cases if res.get(c["id"], False))
    print(json.dumps({"public_score": round(100.0 * passed / len(cases), 2), "all_ok": passed == len(cases),
                      "passed": passed, "total": len(cases), "import_error": err,
                      "sections": {k: f"{a}/{b}" for k, (a, b) in by.items()}}))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: failing examples (optionally filtered by section words) with expected vs actual."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _cmtest import normalize_html
from eval_public import run_cases


def main():
    flt = " ".join(sys.argv[1:]).lower()
    cases = [c for c in json.load(open(os.path.join(HERE, "tests", "public_examples.json"))) if flt in c["section"].lower()]
    res, err = run_cases(cases)
    if err:
        print("IMPORT ERROR:", err)
        return
    import cmark_py
    fails = [c for c in cases if not res.get(c["id"], False)]
    for c in fails[:25]:
        try:
            got = cmark_py.render(c["markdown"])
        except BaseException as e:
            got = f"<{type(e).__name__}: {e}>"
        print(f"--- example {c['id']} [{c['section']}]\nmarkdown: {c['markdown']!r}\nwant: {c['html']!r}\ngot:  {got!r}")
    print(f"\n{len(cases) - len(fails)}/{len(cases)} passed" + (f" (first 25 of {len(fails)} failures shown)" if len(fails) > 25 else ""))


if __name__ == "__main__":
    main()
'''

STARTER = '''"""A CommonMark (0.31.2) Markdown -> HTML renderer. Only the Python standard library is available."""


def render(markdown: str) -> str:
    """Render CommonMark `markdown` to HTML exactly as the reference implementation (cmark) would."""
    raise NotImplementedError
'''

README_MD = r'''# CommonMark Renderer

Our docs pipeline needs a dependency-free, spec-compliant Markdown renderer. Implement CommonMark 0.31.2
(https://spec.commonmark.org/0.31.2/) in pure Python.

## Interface
`cmark_py/__init__.py` must provide `render(markdown: str) -> str`, returning the HTML that the reference
implementation (cmark) produces. Organise the package however you like (`cmark_py/*.py`).

## Tests
`tests/public_examples.json` holds half of the spec's examples (`id`, `section`, `markdown`, `html`). The other
half is held out, with the same sections; the final score is the percentage of held-out examples rendered
correctly. HTML is compared after normalisation (attribute order, character references, whitespace between
block-level tags), so only meaningful differences count. Each example must render within ~2 s.

- `python3 eval_public.py` prints the public pass rate (JSON, per-section counts).
- `python3 check.py [section words]` shows failing public examples with expected vs actual HTML.

Only the Python standard library is available (no Markdown libraries or cmark binaries on this machine).
'''


class CommonMarkPortTask(ResearchTask):
    name = "commonmark_port"
    description = "Implement a CommonMark 0.31.2 renderer in pure Python; graded on held-out spec examples."
    decomposability = "semi_decomposable"

    def __init__(self) -> None:
        self.examples = load_examples()
        self.public, self.hidden = split_examples(self.examples)

    def starter_files(self) -> dict[str, str | bytes]:
        helper = ('"""Shared normaliser + runner for eval_public.py / check.py."""\n' + NORMALIZE_PY
                  + f"\n\nRUNNER = {RUNNER_PY!r}\n")
        return {
            "README.md": README_MD,
            "cmark_py/__init__.py": STARTER,
            "tests/public_examples.json": json.dumps(self.public, indent=1, ensure_ascii=False),
            "_cmtest.py": helper,
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Implement a CommonMark 0.31.2 compliant Markdown-to-HTML renderer in pure Python as "
            "`cmark_py.render(markdown) -> str`. You are graded on held-out spec examples; `tests/public_examples.json` "
            "holds the other half.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [section]` to see failing "
            "examples, commit milestones, and stop with a summary when you are done."
        )

    def _run_chunk(self, jail: GitJail, cases: list[dict], readonly: bool) -> tuple[dict[int, bool], str | None]:
        # inputs only: expected HTML stays on the host
        payload = json.dumps([{"id": c["id"], "markdown": c["markdown"]} for c in cases], ensure_ascii=True)
        by_id = {c["id"]: c for c in cases}
        norm_ns: dict[str, Any] = {}
        exec(NORMALIZE_PY, norm_ns)
        normalize_html = norm_ns["normalize_html"]
        results: dict[int, bool] = {}
        err = None
        ids = [c["id"] for c in cases]
        start, attempts = 0, 0
        while start < len(cases) and attempts < 40:
            attempts += 1
            cmd = ("mkdir -p /tmp/g && cat > /tmp/g/cases.json <<'__EOF_CASES__'\n" + payload + "\n__EOF_CASES__\n"
                   "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                   f"cd /tmp/g && python3 run.py /tmp/g/cases.json {start}")
            res = jail.exec(cmd, timeout_s=max(60.0, 2.5 * (len(cases) - start)), max_output_chars=2_000_000,
                            readonly_workspace=readonly)
            for line in res.stdout.splitlines():
                if line.startswith("IMPORT_ERROR"):
                    err = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("O "):
                    _, cid, rest = line.split(" ", 2)
                    try:
                        got = json.loads(rest)
                    except json.JSONDecodeError:
                        got = None
                    want = by_id[int(cid)]["html"]
                    results[int(cid)] = isinstance(got, str) and normalize_html(got) == normalize_html(want)
            if err:
                break
            done = [i for i, cid in enumerate(ids) if cid in results]
            nxt = (max(done) + 1) if done else start
            if nxt <= start:
                results[ids[start]] = False
                nxt = start + 1
            start = nxt
        for cid in ids:
            results.setdefault(cid, False)
        return results, err

    def _run_split(self, jail: GitJail, cases: list[dict], readonly: bool) -> tuple[dict[int, bool], str | None]:
        results: dict[int, bool] = {}
        for i in range(0, len(cases), 110):
            r, e = self._run_chunk(jail, cases[i:i + 110], readonly)
            results.update(r)
            if e:
                for c in cases[i + 110:]:
                    results[c["id"]] = False
                return results, e
        return results, None

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_res, err = self._run_split(jail, self.public, readonly=False)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden and not err:
            hid_res, err2 = self._run_split(jail, self.hidden, readonly=True)
            err = err or err2
        elif include_hidden:
            hid_res = {c["id"]: False for c in self.hidden}
        else:
            hid_res = pub_res
        hid = 100.0 * sum(hid_res.values()) / len(hid_res)
        by: dict[str, list[int]] = {}
        for c in self.hidden:
            s = by.setdefault(c["section"], [0, 0])
            s[0] += int(hid_res.get(c["id"], False))
            s[1] += 1
        return EvalResult(
            task_name=self.name, public_score=pub, hidden_score=hid, valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} passed={sum(hid_res.values())}/{len(hid_res)}"
            + (f" import_error={str(err)[:80]}" if err else ""),
            details={"hidden": {str(k): v for k, v in hid_res.items()}, "public_passed": sum(pub_res.values()),
                     "sections": {k: f"{a}/{b}" for k, (a, b) in by.items()}, "error": err},
            duration_s=time.monotonic() - t0,
        )
