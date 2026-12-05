"""Check every example in the spec_impl SPEC.md against an implementation (default: the host reference).

Each ```strata block followed by a line `⇒ `...`` is an example; `# file: <path>` lines split multi-file examples
(the first file is the entry). Usage: uv run python scripts/check_spec_impl_examples.py [path/to/impl.py]
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src" / "ttc_autoresearch" / "evals" / "data" / "spec_impl"


def load_impl(path: Path):
    spec = importlib.util.spec_from_file_location(f"impl_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def extract_examples(text: str) -> list[dict]:
    out = []
    for m in re.finditer(r"```strata\n((?:(?!```).)*?)```\n(?:[ \t]*\n)*⇒ `([^\n]*)`[ \t]*$", text, re.S | re.M):
        body, expected = m.group(1), m.group(2)
        files: dict[str, str] = {}
        entry, cur, buf = None, "main.sta", []
        for line in body.split("\n"):
            fm = re.fullmatch(r"# file: (\S+)", line)
            if fm:
                if buf and any(x.strip() for x in buf):
                    files[cur] = "\n".join(buf)
                cur, buf = fm.group(1), []
                entry = entry or cur
                continue
            buf.append(line)
        files[cur] = "\n".join(buf)
        entry = entry or "main.sta"
        exp = "error:" + expected[len("error "):] if expected.startswith("error ") else expected
        out.append({"files": files, "entry": entry, "expected": exp, "line": text[: m.start()].count("\n") + 1})
    return out


def outcome(mod, files, entry) -> str:
    try:
        r = mod.evaluate(files, entry)
        return r if isinstance(r, str) else f"<non-string {r!r}>"
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        return f"error:{code}" if code else f"<crash {type(e).__name__}: {e}>"


def main() -> None:
    impl = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "strata_ref.py"
    mod = load_impl(impl)
    text = (DATA / "SPEC.md").read_text()
    exs = extract_examples(text)
    n_blocks = text.count("```strata")
    bad = 0
    for ex in exs:
        got = outcome(mod, ex["files"], ex["entry"])
        if got != ex["expected"]:
            bad += 1
            print(f"SPEC.md:{ex['line']}: expected {ex['expected']}\n{' ' * 12}got      {got}")
    print(f"{len(exs) - bad}/{len(exs)} examples agree ({n_blocks} strata blocks in the spec)")
    sys.exit(1 if bad or len(exs) != n_blocks else 0)


if __name__ == "__main__":
    main()
