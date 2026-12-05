"""Run the sql_engine sample through real SQLite (host Python sqlite3) with the task's own parse/format/match
pipeline; record which queries SQLite passes. Only those are graded. Writes data/slt/reference_pass.json."""

from __future__ import annotations

import json
import sqlite3

from ttc_autoresearch.evals.sql_engine import DATA, _fmt_ns, load_suite


def main() -> None:
    ns = _fmt_ns()
    fmt, match = ns["format_result"], ns["matches"]
    kept: dict[str, list[int]] = {}
    tot = ok_all = 0
    for f in load_suite(filter_reference=False):
        db = sqlite3.connect(":memory:")
        db.isolation_level = None
        keep = []
        for r in f["records"]:
            try:
                rows = db.execute(r["sql"]).fetchall()
                status = "ok"
            except sqlite3.Error:
                rows, status = None, "error"
            if r["kind"] == "query" and r["expected"] is not None:
                tot += 1
                if status == "ok" and match(fmt([list(x) for x in rows], r["types"], r["sortmode"]), r["expected"], r["hash_threshold"]):
                    keep.append(r["qid"])
                    ok_all += 1
        kept[f["name"]] = keep
        nq = sum(1 for r in f["records"] if r["kind"] == "query" and r["expected"] is not None)
        if len(keep) < nq:
            print(f"  {f['name']}: sqlite passes {len(keep)}/{nq}")
    (DATA / "reference_pass.json").write_text(json.dumps({"reference": f"sqlite {sqlite3.sqlite_version}", "kept": kept}))
    print(f"sqlite {sqlite3.sqlite_version}: passes {ok_all}/{tot} queries")


if __name__ == "__main__":
    main()
