"""Generate the jq_full conformance suite by running the real jq 1.8.1 CLI on varied invocations.

Each case = argv (after `jq`), stdin text, env, and files in the working directory; expected = exact stdout and exit
code from jq 1.8.1 (run twice; nondeterministic cases dropped). Sources: every program/input from jq.test + man.test
(no exclusions), crossed with output-format and input-mode options, plus targeted CLI/module/streaming/error cases.
Writes src/ttc_autoresearch/evals/data/jq_full/cases.json.gz. Usage:
  uv run python scripts/prepare_jq_full.py /path/to/jq-1.8.1
"""

from __future__ import annotations

import gzip
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ttc_autoresearch.evals.jq_port import DATA as JQ_DATA, parse_jq_test_file  # noqa: E402

OUT = ROOT / "src" / "ttc_autoresearch" / "evals" / "data" / "jq_full"
BASE_ENV = {"TZ": "UTC", "LANG": "C.UTF-8", "HOME": "/home/user", "USER": "user", "JQ_COLORS": ""}

OUTPUT_OPTS = [[], ["-c"], ["--tab"], ["--indent", "0"], ["--indent", "1"], ["--indent", "4"], ["--indent", "7"],
               ["-S"], ["-r"], ["-j"], ["-a"], ["-a", "-r"], ["--seq"], ["-c", "-S"], ["-r", "-c"], ["--raw-output0"]]
MODULES = {
    "lib/util.jq": 'def double: . * 2;\ndef twice(f): f | f;\ndef keys_sorted: keys | sort;\n',
    "lib/math.jq": 'module {"name": "math", "version": 2};\ndef sq: . * .;\ndef cube: . * . * .;\n'
                   'def clamp($lo; $hi): if . < $lo then $lo elif . > $hi then $hi else . end;\n',
    "lib/data.json": '{"pi": 3.14159, "names": ["ada", "bob"], "nested": {"k": [1, 2, 3]}}\n',
    "lib/nested/deep.jq": 'import "util" as u;\ndef quad: u::double | u::double;\n',
    "inputs/a.json": '{"id": 1, "tags": ["x", "y"]}\n{"id": 2, "tags": []}\n',
    "inputs/b.json": '[1, 2, 3]\n"text"\nnull\n',
    "inputs/raw.txt": 'alpha\nbeta gamma\n\n  delta  \nlast line without newline',
    "inputs/bad.json": '{"ok": 1}\n{"broken": }\n{"after": 2}\n',
}


def run_jq(jq: str, case: dict, workdir: Path) -> tuple[str, int] | None:
    for rel, text in case.get("files", {}).items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    try:
        p = subprocess.run([jq, *case["argv"]], input=case["stdin"].encode(), capture_output=True, timeout=10,
                           cwd=workdir, env={**BASE_ENV, **case.get("env", {})})
    except subprocess.TimeoutExpired:
        return None
    try:
        out = p.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return out, p.returncode


def make_cases(rng: random.Random) -> list[dict]:
    cases: list[dict] = []
    suite = []
    for fname in ("jq.test", "man.test"):
        for c in parse_jq_test_file(JQ_DATA / fname):
            suite.append((fname, c))
    for fname, c in suite:
        sec = f"{fname}:{c['section']}"
        prog = c["program"]
        if c["kind"] == "fail":
            cases.append({"family": "compile_error", "section": sec, "argv": [prog], "stdin": "null\n"})
            continue
        # baseline: default pretty output
        cases.append({"family": "filter_default", "section": sec, "argv": [prog], "stdin": c["input"] + "\n"})
        # one random output-format variant
        opt = rng.choice(OUTPUT_OPTS[1:])
        cases.append({"family": "output_opts", "section": sec, "argv": [*opt, prog], "stdin": c["input"] + "\n"})
        # input-mode variants on a subset
        r = rng.random()
        if r < 0.15:
            docs = [c["input"], rng.choice(["1", "\"s\"", "[1,{\"a\":null}]", "{\"a\":[1,2]}", "null", "-0.5e3"])]
            cases.append({"family": "multi_input", "section": sec, "argv": ["-c", prog], "stdin": "\n  ".join(docs) + "\n"})
        elif r < 0.25:
            cases.append({"family": "slurp", "section": sec, "argv": ["-c", "-s", prog], "stdin": c["input"] + "\n" + c["input"] + "\n"})
        elif r < 0.32:
            cases.append({"family": "null_input", "section": sec, "argv": ["-n", "-c", f"{c['input']} | ({prog})"], "stdin": ""})
    # raw input / string handling
    raw_progs = [".", "length", "ascii_downcase", "split(\" \")", "test(\"a\")", "[., input]", "ltrimstr(\"  \")",
                 "explode | length", "@base64", "@uri", "@json", "@html", "@sh", "@csv", "@tsv", "fromjson?"]
    raw_texts = ["alpha\nbeta\ngamma\n", "a b c\n\nd\n", "  spaced  \n\ttabbed\n", "unicode \u00e9\u4e2d\U0001F600\n",
                 "{\"j\":1}\n[1,2]\nnot json\n", "no trailing newline", "\"quoted\"\n'single'\n"]
    for p in raw_progs:
        for t in rng.sample(raw_texts, 3):
            for mode in (["-R"], ["-R", "-r"], ["-Rs"], ["-R", "-c"]):
                if rng.random() < 0.6:
                    cases.append({"family": "raw_input", "section": "raw", "argv": [*mode, p], "stdin": t})
    # args / named arguments / files
    arg_cases = [
        (["-n", "-c", "--arg", "x", "hello", "--argjson", "y", "{\"a\":[1,2]}", "[$x, $y, $named]"], ""),
        (["-n", "-c", "$__prog_args", "--args", "a", "b", "c"], ""),
        (["-n", "-c", "$ARGS", "--args", "a", "b"], ""),
        (["-n", "-c", "$ARGS", "--jsonargs", "1", "{\"k\":true}", "null"], ""),
        (["-n", "-c", "--arg", "v", "1", "$ARGS.named"], ""),
        (["-n", "-c", "--rawfile", "t", "inputs/raw.txt", "$t | split(\"\\n\")"], ""),
        (["-n", "-c", "--slurpfile", "d", "inputs/a.json", "$d | map(.id)"], ""),
        (["-c", ".id", "inputs/a.json"], ""),
        (["-c", "input_filename", "inputs/a.json", "inputs/b.json"], ""),
        (["-c", "[., input_filename]", "inputs/b.json"], ""),
        (["-c", "-s", "length", "inputs/a.json", "inputs/b.json"], ""),
        (["-c", ".", "inputs/bad.json"], ""),
        (["-c", ".", "inputs/missing.json"], ""),
        (["-n", "-c", "[inputs]", "inputs/a.json", "inputs/b.json"], ""),
        (["-n", "-c", "input, input", "inputs/a.json"], ""),
        (["-n", "-c", "[limit(3; inputs)]"], "1 2 3 4 5\n"),
        (["-c", "input_line_number"], "1\n2\n\n3\n"),
        (["-n", "-c", "$ENV.HOME, env.USER, ($ENV|has(\"TZ\"))"], ""),
        (["-n", "-c", "$__loc__"], ""),
        (["-n", "-c", "\"x\" | halt_error"], ""),
        (["-n", "-c", "{\"a\":1} | halt_error(3)"], ""),
        (["-n", "-c", "1, halt, 2"], ""),
        (["-n", "-c", "error(\"boom\")"], ""),
        (["-c", "error"], "{\"msg\":\"obj\"}\n"),
        (["-n", "-c", "\"a\" | debug | ., stderr"], ""),
        (["-n", "-c", "[1, null, false] | .[] | select(.)"], ""),
        (["-e", "-n", "false"], ""), (["-e", "-n", "null"], ""), (["-e", "-n", "1"], ""), (["-e", "-n", "empty"], ""),
        (["-e", ".a"], "{\"a\":false}\n"), (["--exit-status", ".[]"], "[1, null]\n"),
        (["-c", "."], "{\"a\":1}{\"b\":2}[3]\n"), (["-c", "."], "1 2\n3\n"), (["."], "{\"a\": 1, }"),
        (["."], "[1, 2"), (["-c", "."], "\"unterminated\n"), (["-c", "."], "nan"), (["-c", "."], "[NaN, Infinity]"),
        (["-c", "."], "1e1000"), (["-c", "."], "100000000000000000000000000001"), (["-c", ".[0] + 1"], "[100000000000000000000000000001]"),
        (["-c", "."], "[1.000, 1e2, -0, 0.10, 1E-5]"), (["."], "{\"b\":1,\"a\":{\"d\":[],\"c\":{}}}"),
        (["-S", "."], "{\"b\":1,\"a\":{\"d\":[],\"c\":{}}}"), (["--tab", "."], "{\"a\":[1,{\"b\":2}]}"),
        (["--indent", "3", "."], "[[],{},[[]]]"), (["-a", "-c", "."], "\"caf\\u00e9 \\ud83d\\ude00\""),
        (["-j", ".[]"], "[\"a\",1,\"b\",null]"), (["--seq", "-c", ".[]"], "[1,[2]]"), (["--seq", "."], "\x1e{\"a\":1}\n\x1e[2]\n"),
        (["--stream", "-c", "."], "{\"a\":[1,{\"b\":2}],\"c\":[]}"), (["--stream", "-c", "."], "[]"),
        (["-c", "--stream", "-n", "fromstream(inputs)"], "{\"a\":[1,2]}"),
        (["-c", "tostream"], "{\"a\":[1,{\"b\":null}]}"), (["-c", "[.[] | tojson]"], "[1.0, 1.5, 1e1000, -0]"),
        (["-r", "@text \"v=\\(.)\""], "[1,\"x\"]"), (["-r", ".[] | @sh"], "[\"it's\", 3, [1, \"a b\"]]"),
        (["-c", "todate, (todate|fromdate)"], "1425599507"), (["-c", "strftime(\"%A, %B %d, %Y %H:%M:%S %Z\")"], "1425599507"),
        (["-c", "gmtime, (gmtime|mktime)"], "1425599507.25"), (["-c", "strptime(\"%Y-%m-%dT%H:%M:%SZ\") | mktime"], "\"2015-03-05T23:51:47Z\""),
        (["-c", "localtime | strftime(\"%H:%M %Z\")"], "1425599507"), (["-c", "dateadd(\"seconds\"; 3600)?"], "1425599507"),
        (["-c", "-n", "[splits(\"a+\"; \"g\")]"], ""), (["-c", "[match(\"(?<x>a)(b)?\"; \"g\") | .captures]"], "\"aab\""),
        (["-c", "[scan(\"[0-9]+\")], sub(\"(?<d>[0-9])\"; \"<\\(.d)>\"; \"g\")"], "\"a1b22c333\""),
        (["-c", "ascii, implode"], "[65, 66]"), (["-c", "getpath([\"a\",\"b\"]), paths, leaf_paths"], "{\"a\":{\"b\":[1]}}"),
        (["-c", "-n", "input"], ""), (["-c", "-n", "try input catch ."], ""), (["-c", "$__prog_args?"], "1"),
        (["-c", "--arg"], "1"), (["-c", "--indent", "9", "."], "1"), (["-c", "--badflag", "."], "1"), ([], "1"),
        (["-c", "--argjson", "x", "{bad", "$x"], ""), (["-c", ".", "--", "-n"], ""),
        (["-c", "-L", "lib", "import \"util\" as u; [1,2] | map(u::double)"], "null"),
        (["-c", "-L", "lib", "include \"util\"; 3 | twice(double)"], "null"),
        (["-c", "-L", "lib", "import \"math\" as m; [2 | m::sq, m::cube, m::clamp(0; 5)]"], "null"),
        (["-c", "-L", "lib", "import \"data\" as $d; $d, $d::d"], "null"),
        (["-c", "-L", "lib", "import \"nested/deep\" as n; 5 | n::quad"], "null"),
        (["-c", "-L", "lib", "import \"math\" as m; \"math\" | modulemeta"], "null"),
        (["-c", "-L", "lib", "get_search_list"], "null"),
        (["-c", "-L", "lib", "import \"missing\" as x; 1"], "null"),
        (["-c", "-L", "lib", "include \"util\"; keys_sorted"], "{\"b\":1,\"a\":2}"),
        (["-c", "$__loc__, input_filename, now|type"], "null"),
        (["-c", "ltrimstr(1), splits(1)?"], "\"x\""), (["-c", "getpath([1])?"], "{}"), (["-c", "limit(0; 1, 2)"], "null"),
        (["-c", "env | type"], "null"), (["-c", "$ENV.PATH"], "null"), (["-c", "input_line_number"], "1\n2"),
        (["-c", "abs, toarray, trim, ltrimstr(\"x\")?"], "-5"), (["-c", "have_decnum, have_literal_numbers"], "null"),
        (["-c", "pick(.a.b), pick(.[1])?"], "{\"a\":{\"b\":1,\"c\":2}}"), (["-c", "getpath([\"x\"]) |= 3"], "{}"),
        (["-c", "[.[] | tostring], [.[] | tojson]"], "[1, \"1\", [1], {\"a\":1.0}, null]"),
        (["-c", "@base32, @base32d?, @base64d?"], "\"hello\""), (["-c", "significand, gamma, frexp, ldexp(.; 2)?"], "8.5"),
        (["-c", "splits(\", *\"; null)"], "\"a, b,c\""), (["-c", "to_entries, with_entries(.value += 1)"], "{\"a\":1,\"b\":2}"),
        (["-c", "getpath([\"a\",0,\"b\"])"], "{\"a\":[{\"b\":5}]}"), (["-c", "[paths(type == \"number\")]"], "[1,[[2]],{\"a\":3}]"),
        (["-c", "input_line_number, $__loc__.line"], "{}\n{}\n"), (["-c", "@json \"x\\(.)\", @uri \"q=\\(.)\""], "\"a b&c\""),
    ]
    for argv, stdin in arg_cases:
        cases.append({"family": "cli", "section": "cli", "argv": argv, "stdin": stdin, "files": MODULES})
    # format edge cases across output options
    edge_inputs = ["[1.0, 1.10, 1e2, 1E-7, -0, 0.0, 123456789012345678901234567890, 1.7976931348623157e308, 5e-324]",
                   "{\"\\u0000\": \"\\u001f\\u007f\\u0080\", \"\u00e9\": \"\\ud83d\\ude00\", \"q\": \"\\\"\\\\/\\b\\f\\n\\r\\t\"}",
                   "[[], {}, [[]], {\"a\": {}}, \"\"]", "[true, false, null, \"null\", 0]"]
    for inp in edge_inputs:
        for opt in OUTPUT_OPTS:
            for prog in (".", ".[]?", "map_values(tostring)?", "[.. | numbers]", "tojson"):
                if rng.random() < 0.5:
                    cases.append({"family": "format_edge", "section": "format", "argv": [*opt, prog], "stdin": inp})
    return cases


def main() -> None:
    jq = sys.argv[1]
    rng = random.Random(20261205)
    cases = make_cases(rng)
    kept, seen = [], set()
    with tempfile.TemporaryDirectory() as td:
        for i, c in enumerate(cases):
            key = json.dumps([c["argv"], c["stdin"]], ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            outs = []
            for _ in range(2):
                w = Path(td) / f"w{i}_{len(outs)}"
                w.mkdir()
                outs.append(run_jq(jq, c, w))
            if outs[0] is None or outs[0] != outs[1]:
                continue  # timeout, undecodable output, or nondeterministic
            c["expected_stdout"], c["expected_exit"] = outs[0]
            kept.append(c)
    # split public/hidden stratified by (family, section)
    by: dict[tuple, list] = {}
    for c in kept:
        by.setdefault((c["family"], c["section"]), []).append(c)
    for key in sorted(by):
        g = by[key]
        rng.shuffle(g)
        half = len(g) // 2 + (1 if len(g) % 2 and rng.random() < 0.5 else 0)
        for j, c in enumerate(g):
            c["split"] = "public" if j < half else "hidden"
    for i, c in enumerate(kept):
        c["id"] = i
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cases.json.gz").write_bytes(gzip.compress(json.dumps(kept).encode(), mtime=0))
    ver = subprocess.run([jq, "--version"], capture_output=True, text=True).stdout.strip()
    (OUT / "SOURCE.md").write_text(
        f"Expected outputs generated by running {ver} (official release binary) via scripts/prepare_jq_full.py on "
        "2026-12-05. Programs/inputs from jq's tests (jq.test, man.test; MIT, see ../jq/COPYING) plus hand-written "
        "CLI/module/streaming/format cases.\n")
    import collections
    fam = collections.Counter((c["family"], c["split"]) for c in kept)
    print(f"{ver}: kept {len(kept)} of {len(cases)} generated cases")
    for (f, s), n in sorted(fam.items()):
        print(f"  {f:16s} {s:6s} {n}")
    print("exit codes:", collections.Counter(c["expected_exit"] for c in kept))


if __name__ == "__main__":
    main()
