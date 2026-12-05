"""Download and vendor a stratified, truncated sample of SQLite's sqllogictest suite for the sql_engine task.

Source: https://github.com/gregrahn/sqllogictest (mirror of https://www.sqlite.org/sqllogictest, public domain).
Per category, files are assigned alternately to the public and hidden halves (different files from the same
generators). Each file is truncated after its first MAX_QUERIES queries (all statements before them are kept).
Writes src/ttc_autoresearch/evals/data/slt/*.test.gz and manifest.json.
Usage: uv run python scripts/prepare_slt_suite.py
"""

from __future__ import annotations

import gzip
import json
import random
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "ttc_autoresearch" / "evals" / "data" / "slt"
RAW = "https://raw.githubusercontent.com/gregrahn/sqllogictest/master/"
TREE = "https://api.github.com/repos/gregrahn/sqllogictest/git/trees/master?recursive=1"
MAX_QUERIES = 150

CATEGORIES = {  # category -> (directory prefix, number of files)
    "evidence": ("test/evidence/", 12),
    "select": ("test/select", 5),
    "random_expr": ("test/random/expr/", 6),
    "random_aggregates": ("test/random/aggregates/", 6),
    "random_select": ("test/random/select/", 6),
    "random_groupby": ("test/random/groupby/", 6),
    "index_between": ("test/index/between/10/", 2),
    "index_commute": ("test/index/commute/10/", 2),
    "index_delete": ("test/index/delete/10/", 2),
    "index_in": ("test/index/in/10/", 2),
    "index_orderby": ("test/index/orderby/10/", 2),
    "index_orderby_nosort": ("test/index/orderby_nosort/10/", 2),
    "index_random": ("test/index/random/10/", 2),
    "index_view": ("test/index/view/10/", 2),
}


def _is_query(block: str) -> bool:
    lines = [ln for ln in block.strip().split("\n") if ln and not ln.startswith(("#", "skipif", "onlyif"))]
    return bool(lines) and lines[0].startswith("query")


def truncate(text: str, max_queries: int) -> tuple[str, int]:
    text = text.replace("\r\n", "\n")
    out, nq = [], 0
    blocks = text.split("\n\n")
    for b in blocks:
        if _is_query(b):
            if nq >= max_queries:
                break
            nq += 1
        out.append(b)
    return "\n\n".join(out) + "\n", nq


def main() -> None:
    tree = json.loads(urllib.request.urlopen(TREE, timeout=60).read())["tree"]
    paths = [x["path"] for x in tree if x["path"].endswith(".test")]
    rng = random.Random(20261205)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cat, (prefix, k) in CATEGORIES.items():
        if cat == "select":
            cands = sorted(p for p in paths if p.startswith("test/select") and p.count("/") == 1)
        else:
            cands = sorted(p for p in paths if p.startswith(prefix))
        pick = sorted(rng.sample(cands, min(k, len(cands))))
        for i, p in enumerate(pick):
            text = urllib.request.urlopen(RAW + p, timeout=120).read().decode()
            t, nq = truncate(text, MAX_QUERIES)
            name = f"{cat}__{p.split('/')[-1].removesuffix('.test')}"
            (OUT / f"{name}.test.gz").write_bytes(gzip.compress(t.encode(), mtime=0))
            manifest.append({"name": name, "category": cat, "source": p, "queries": nq,
                             "split": "public" if i % 2 == 0 else "hidden"})
            print(f"{name:45s} {nq:4d} queries -> {manifest[-1]['split']}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (OUT / "SOURCE.md").write_text(
        "Sample of SQLite's sqllogictest (public domain): https://www.sqlite.org/sqllogictest via the GitHub mirror "
        "https://github.com/gregrahn/sqllogictest, fetched 2026-12-05 by scripts/prepare_slt_suite.py. Files are "
        f"truncated after {MAX_QUERIES} queries.\n")
    for s in ("public", "hidden"):
        print(s, sum(m["queries"] for m in manifest if m["split"] == s), "queries in",
              sum(1 for m in manifest if m["split"] == s), "files")


if __name__ == "__main__":
    main()
