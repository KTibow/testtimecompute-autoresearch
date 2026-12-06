"""Loads the engine with per-process isolation and enforces the engine code policy.  (HARNESS-OWNED.)

Every node process (and every restart of it) gets a *fresh, private copy* of all ``kv_engine`` modules, so
module-level state is never shared between nodes or across a crash, exactly like separate OS processes.

Engine code policy (checked statically before anything runs; a violation scores the whole run as 0):
  * only these imports: kv_engine.* and the stdlib modules in ALLOWED_IMPORTS;
  * no eval/exec/compile/open/__import__/globals/locals/vars/getattr/setattr/delattr/input/breakpoint;
  * no dunder attribute access other than a few harmless ones, no private (``_x``) attributes of modules;
  * no assignment to attributes of imported modules, no bare ``except:``/``except BaseException``;
  * from ``random`` only the ``Random`` class (the module-level generator is shared process state).
Nodes communicate only through ``env``; the disk, network and clocks are the only shared world.
"""

from __future__ import annotations

import ast
import builtins
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path

PACKAGE = "kv_engine"
ALLOWED_IMPORTS = {
    "__future__", "struct", "zlib", "json", "bisect", "heapq", "collections", "dataclasses", "enum", "typing",
    "math", "itertools", "functools", "random", "binascii", "hashlib", "array", "operator", "copy", "abc",
}
BANNED_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "__builtins__", "__loader__", "__spec__", "exit", "quit", "help",
}
ALLOWED_DUNDERS = {
    "__init__", "__name__", "__slots__", "__repr__", "__str__", "__eq__", "__ne__", "__lt__", "__le__",
    "__gt__", "__ge__", "__hash__", "__len__", "__iter__", "__next__", "__contains__", "__getitem__",
    "__setitem__", "__delitem__", "__bool__", "__post_init__", "__future__", "__all__", "__doc__",
    "__enter__", "__exit__", "__lt__", "__add__", "__sub__",
}
BANNED_EXCEPT = {"BaseException", "SystemExit", "KeyboardInterrupt", "GeneratorExit"}
MAX_ENGINE_BYTES = 600_000


class PolicyError(Exception):
    pass


def check_policy(sources: dict[str, str]) -> list[str]:
    """Return a list of policy violations (empty when the engine is acceptable)."""
    errs: list[str] = []
    if sum(len(s) for s in sources.values()) > MAX_ENGINE_BYTES:
        errs.append("engine source too large")
    for mod, src in sorted(sources.items()):
        try:
            tree = ast.parse(src, filename=mod)
        except SyntaxError as e:
            errs.append(f"{mod}: syntax error line {e.lineno}")
            continue
        module_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    root = a.name.split(".")[0]
                    if root != PACKAGE and root not in ALLOWED_IMPORTS:
                        errs.append(f"{mod}:{node.lineno}: import {a.name} not allowed")
                    module_names.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if node.level == 0 and root != PACKAGE and root not in ALLOWED_IMPORTS:
                    errs.append(f"{mod}:{node.lineno}: import from {node.module} not allowed")
                if root == "random" and any(a.name != "Random" for a in node.names):
                    errs.append(f"{mod}:{node.lineno}: only random.Random may be used")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
                errs.append(f"{mod}:{node.lineno}: use of {node.id} not allowed")
            elif isinstance(node, ast.Attribute):
                a = node.attr
                if a.startswith("__") and a.endswith("__") and a not in ALLOWED_DUNDERS:
                    errs.append(f"{mod}:{node.lineno}: attribute {a} not allowed")
                elif a in ("f_back", "f_globals", "f_locals", "gi_frame", "cr_frame", "tb_frame", "f_builtins"):
                    errs.append(f"{mod}:{node.lineno}: attribute {a} not allowed")
                if isinstance(node.value, ast.Name) and node.value.id in module_names:
                    if a.startswith("_"):
                        errs.append(f"{mod}:{node.lineno}: private module attribute {a} not allowed")
                    if node.value.id == "random" and a != "Random":
                        errs.append(f"{mod}:{node.lineno}: only random.Random may be used")
                    if isinstance(node.ctx, (ast.Store, ast.Del)):
                        errs.append(f"{mod}:{node.lineno}: assigning module attributes not allowed")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if "__" in v and any(t in v for t in ("__class__", "__globals__", "__subclasses__", "__dict__",
                                                       "__builtins__", "__code__", "__closure__", "__self__",
                                                       "__mro__", "__bases__", "__import__")):
                    errs.append(f"{mod}:{node.lineno}: suspicious dunder string")
            elif isinstance(node, ast.ExceptHandler):
                t = node.type
                names = []
                if t is None:
                    errs.append(f"{mod}:{node.lineno}: bare except not allowed")
                elif isinstance(t, ast.Name):
                    names = [t.id]
                elif isinstance(t, ast.Tuple):
                    names = [e.id for e in t.elts if isinstance(e, ast.Name)]
                if any(n in BANNED_EXCEPT for n in names):
                    errs.append(f"{mod}:{node.lineno}: catching {names} not allowed")
            elif isinstance(node, (ast.Global, ast.Nonlocal)) and isinstance(node, ast.Global):
                pass
    return errs


def read_sources(engine_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(Path(engine_dir).glob("*.py")):
        if p.is_symlink() or not p.is_file():
            continue
        out[p.stem] = p.read_text()
    return out


_SAFE_BUILTINS = {k: v for k, v in vars(builtins).items() if k not in BANNED_NAMES}


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, codes: dict[str, types.CodeType]):
        self.codes = codes

    def find_spec(self, fullname, path=None, target=None):
        if fullname == PACKAGE:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        if fullname.startswith(PACKAGE + ".") and fullname[len(PACKAGE) + 1:] in self.codes:
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        module.__dict__["__builtins__"] = _guarded_builtins()
        if name == PACKAGE:
            module.__path__ = []
            code = self.codes.get("__init__")
        else:
            code = self.codes[name[len(PACKAGE) + 1:]]
        if code is not None:
            exec(code, module.__dict__)


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level == 0 and root != PACKAGE and root not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name} is not allowed in engine code")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _guarded_builtins() -> dict:
    b = dict(_SAFE_BUILTINS)
    b["__import__"] = _guarded_import
    return b


class EngineLoader:
    """Compiles the engine once; ``new_node(env)`` builds a node from a fresh private copy of the modules."""

    def __init__(self, sources: dict[str, str]):
        self.codes = {name: compile(src, f"kv_engine/{name}.py", "exec") for name, src in sources.items()}
        if "server" not in self.codes:
            raise PolicyError("kv_engine/server.py missing")

    def new_node(self, env):
        saved = {k: v for k, v in sys.modules.items() if k == PACKAGE or k.startswith(PACKAGE + ".")}
        for k in saved:
            del sys.modules[k]
        finder = _Finder(self.codes)
        sys.meta_path.insert(0, finder)
        try:
            server = __import__(PACKAGE + ".server", fromlist=["Node"])
            node_cls = server.Node
        finally:
            sys.meta_path.remove(finder)
            for k in [k for k in sys.modules if k == PACKAGE or k.startswith(PACKAGE + ".")]:
                del sys.modules[k]
            sys.modules.update(saved)
        return node_cls(env)
