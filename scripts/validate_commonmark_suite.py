"""Validate commonmark_port examples + normaliser against a compliant reference renderer (markdown-it-py).

Run with a Python that has markdown-it-py installed (NOT the jail/venv; e.g. a scratch venv):
  /path/to/venv/bin/python scripts/validate_commonmark_suite.py
Writes src/ttc_autoresearch/evals/data/commonmark/reference_pass.json (examples the reference passes) and checks
that the normaliser does not equate perturbed (wrong) outputs with the expected HTML.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "ttc_autoresearch" / "evals" / "data" / "commonmark"
src = (ROOT / "src" / "ttc_autoresearch" / "evals" / "commonmark_port.py").read_text()
ns: dict = {}
exec(src.split("NORMALIZE_PY = r'''", 1)[1].split("'''", 1)[0], ns)
normalize_html = ns["normalize_html"]

import markdown_it  # noqa: E402

md = markdown_it.MarkdownIt("commonmark")
ex = json.loads((DATA / "spec-0.31.2.json").read_text())
kept = [e["example"] for e in ex if normalize_html(md.render(e["markdown"])) == normalize_html(e["html"])]
fp = 0
for e in ex:
    wrong = e["html"].replace("<em>", "<strong>").replace("</em>", "</strong>") if "<em>" in e["html"] else e["html"] + "<p>x</p>"
    fp += normalize_html(wrong) == normalize_html(e["html"])
if fp:
    sys.exit(f"normaliser false positives: {fp}")
(DATA / "reference_pass.json").write_text(json.dumps({"reference": f"markdown-it-py {markdown_it.__version__}", "kept": kept}))
print(f"markdown-it-py {markdown_it.__version__}: kept {len(kept)}/{len(ex)}; normaliser false positives: 0")
