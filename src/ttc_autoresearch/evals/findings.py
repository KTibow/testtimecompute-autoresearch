"""Grading research FINDINGS (claims with probabilities) against a planted world. Shared by the planted-world tasks
(calib_shift_findings, catalyst_lab_findings); each task supplies its claim menu and a judge that decides every claim
TRUE / FALSE against its hidden truth.

The agent writes `FINDINGS.json` in its workspace: a list of claims (or {"claims": [...]}), each

    {"type": "<template from the task's menu>", "params": {...}, "p": <probability the claim is true>, "notes": "..."}

(params may also be given inline next to "type"; "notes" is free text and never graded). The file is only ever read
as data: at most MAX_BYTES, regular files only (no symlinks), JSON only; anything malformed scores 0 or is skipped
claim by claim, never raises. Only the first MAX_CLAIMS entries are considered.

Scoring (all in bits, p clipped to [P_MIN, P_MAX]):
  gain(p) = 1 + log2(p)        if p > 0.5 else 0      bits better than a 50/50 guess when the claim is TRUE
  cost(p) = -(1 + log2(1 - p)) if p > 0.5 else 0      bits worse than a 50/50 guess when the claim is FALSE
A claim at p <= 0.5 neither earns nor costs anything (it asserts nothing), so listing everything at p = 0.5 scores 0.
Every TRUE claim belongs to a credit group (a planted mechanism or a dead end the task names); each group g with
weight w_g is credited once, with its best TRUE claim: c_g = min(1, max gain / gain(P_MAX)). Every FALSE claim costs.

    findings_score = 100 x clip((sum_g w_g c_g - sum_false cost / gain(P_MAX)) / sum_g w_g, 0, 1)

For each claim taken alone this is the logarithmic scoring rule restricted to p > 0.5 (expected value
1 + q log2 p + (1 - q) log2(1 - p) for a true belief q, maximised at p = q), so stating honest probabilities is
optimal; repeating a true claim earns nothing more, while every confident false claim costs up to
-(1 + log2(1 - P_MAX)) ~ 4.6 bits, i.e. ~4.8 mechanisms' worth. Diagnostics reported next to the score: recall of
the planted non-obvious mechanisms (a TRUE claim at any p), precision (TRUE / valid claims), the plain mean log score
in bits vs 50/50 over all valid claims and the Brier score.
"""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

FILENAME = "FINDINGS.json"
MAX_BYTES = 256_000
MAX_CLAIMS = 40
P_MIN, P_MAX = 0.02, 0.98
MAX_NOTE = 200
G_STAR = 1.0 + math.log2(P_MAX)


class ClaimError(ValueError):
    """A claim that does not follow the menu (skipped, neither TRUE nor FALSE)."""


@dataclass(frozen=True)
class Group:
    weight: float
    nonobvious: bool       # counts towards mechanism recall
    label: str


@dataclass(frozen=True)
class Verdict:
    true: bool
    group: str | None = None   # credit group of a TRUE claim (None: true but uncredited)
    why: str = ""


def read_findings_file(workspace: Path | str) -> tuple[bytes | None, str]:
    """(raw bytes, '') or (None, reason). Regular file only, never follows a symlink, never reads > MAX_BYTES + 1."""
    p = Path(workspace) / FILENAME
    try:
        st = os.lstat(p)
    except OSError:
        return None, "no FINDINGS.json"
    if not stat.S_ISREG(st.st_mode):
        return None, "FINDINGS.json is not a regular file"
    if st.st_size > MAX_BYTES:
        return None, f"FINDINGS.json is larger than {MAX_BYTES} bytes"
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):      # swapped after the lstat
                return None, "FINDINGS.json is not a regular file"
            raw = f.read(MAX_BYTES + 1)
    except OSError as e:
        return None, f"FINDINGS.json unreadable: {e.__class__.__name__}"
    if len(raw) > MAX_BYTES:
        return None, f"FINDINGS.json is larger than {MAX_BYTES} bytes"
    return raw, ""


def parse_findings(obj: Any) -> tuple[list[Any] | None, str]:
    """Raw bytes / str / already-parsed JSON -> (list of claim entries, '') or (None, reason)."""
    if isinstance(obj, (bytes, bytearray)):
        if len(obj) > MAX_BYTES:
            return None, f"larger than {MAX_BYTES} bytes"
        try:
            obj = bytes(obj).decode("utf-8")
        except UnicodeDecodeError:
            return None, "not UTF-8"
    if isinstance(obj, str):
        if len(obj) > MAX_BYTES:
            return None, f"larger than {MAX_BYTES} bytes"
        try:
            obj = json.loads(obj)
        except (ValueError, RecursionError):
            return None, "not valid JSON"
    if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
        obj = obj["claims"]
    if not isinstance(obj, list):
        return None, 'expected a JSON list of claims (or {"claims": [...]})'
    return obj, ""


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def split_claim(entry: Any) -> tuple[str, dict[str, Any], float, str]:
    """(type, params, p, notes) of one entry; raises ClaimError."""
    if not isinstance(entry, dict):
        raise ClaimError("claim is not an object")
    typ = entry.get("type")
    if not isinstance(typ, str) or not typ:
        raise ClaimError("missing 'type'")
    p = _num(entry.get("p"))
    if p is None or not 0.0 <= p <= 1.0:
        raise ClaimError("'p' must be a number in [0, 1]")
    params = entry.get("params")
    if params is None:
        params = {k: v for k, v in entry.items() if k not in ("type", "p", "notes", "params")}
    if not isinstance(params, dict) or len(params) > 16:
        raise ClaimError("'params' must be an object")
    notes = entry.get("notes", "")
    return typ, params, p, (notes if isinstance(notes, str) else "")[:MAX_NOTE]


# ---- parameter helpers for the task menus -----------------------------------------------------------------------------
def p_num(params: dict[str, Any], key: str, lo: float = -math.inf, hi: float = math.inf,
          optional: bool = False) -> float | None:
    v = params.get(key)
    if v is None and optional:
        return None
    f = _num(v)
    if f is None or not lo <= f <= hi:
        raise ClaimError(f"'{key}' must be a number in [{lo:g}, {hi:g}]")
    return f


def p_enum(params: dict[str, Any], key: str, choices: tuple[Any, ...] | list[Any], optional: bool = False) -> Any:
    v = params.get(key)
    if v is None and optional:
        return None
    if isinstance(v, str):
        v = v.strip()
    for c in choices:
        if v == c or (isinstance(v, str) and isinstance(c, str) and v.lower() == c.lower()):
            return c
        if isinstance(c, int) and not isinstance(v, bool) and _num(v) is not None and float(v) == c:
            return c
    raise ClaimError(f"'{key}' must be one of {', '.join(map(str, choices))}")


def grade_workspace(workspace: Path | str | None, grader: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
    """Read FINDINGS.json from a workspace (as data) and grade it; never raises."""
    raw, err = read_findings_file(workspace) if workspace is not None else (None, "no workspace")
    try:
        out = grader(raw)
    except Exception as e:      # pragma: no cover - defensive: findings must never break artifact grading
        out = {"present": raw is not None, "findings_score": 0.0, "error": f"findings grader failed: {e!r}"[:300]}
    if raw is None:
        out["error"] = err
    return out


def gain(p: float) -> float:
    p = min(P_MAX, max(P_MIN, p))
    return 1.0 + math.log2(p) if p > 0.5 else 0.0


def cost(p: float) -> float:
    p = min(P_MAX, max(P_MIN, p))
    return -(1.0 + math.log2(1.0 - p)) if p > 0.5 else 0.0


def grade(findings: Any, groups: dict[str, Group],
          judge: Callable[[str, dict[str, Any]], Verdict], *, keep_claims: bool = True) -> dict[str, Any]:
    """Score a findings file (raw bytes / str / parsed JSON) with a task's judge. Never raises on agent input."""
    total_w = sum(g.weight for g in groups.values())
    nonobv = [k for k, g in groups.items() if g.nonobvious]
    out: dict[str, Any] = {"present": findings is not None, "findings_score": 0.0, "net": 0.0, "recall": 0.0,
                           "precision": None, "log_score_bits": None, "brier": None, "n_claims": 0, "n_valid": 0,
                           "n_true": 0, "n_invalid": 0, "n_over_cap": 0, "groups": {}, "error": ""}
    if findings is None:
        out["error"] = "no findings"
        return out
    entries, err = parse_findings(findings)
    if entries is None:
        out["error"] = err
        return out
    out["n_claims"] = len(entries)
    out["n_over_cap"] = max(0, len(entries) - MAX_CLAIMS)
    best: dict[str, float] = {}
    found: set[str] = set()
    pen = 0.0
    logs, briers, claims, errors = [], [], [], []
    for i, entry in enumerate(entries[:MAX_CLAIMS]):
        try:
            typ, params, p, _ = split_claim(entry)
            v = judge(typ, params)
        except ClaimError as e:
            out["n_invalid"] += 1
            if len(errors) < 20:
                errors.append(f"claim {i}: {str(e)[:160]}")
            continue
        except Exception as e:          # a judge bug must not break grading: count the claim invalid
            out["n_invalid"] += 1
            if len(errors) < 20:
                errors.append(f"claim {i}: internal {e.__class__.__name__}")
            continue
        pc = min(P_MAX, max(P_MIN, p))
        t = 1.0 if v.true else 0.0
        logs.append(1.0 + math.log2(pc if v.true else 1.0 - pc))
        briers.append((p - t) ** 2)
        if v.true:
            out["n_true"] += 1
            if v.group in groups:
                best[v.group] = max(best.get(v.group, 0.0), gain(p))
                found.add(v.group)
        else:
            pen += cost(p)
        if keep_claims:
            claims.append({"i": i, "type": typ, "p": round(p, 4), "true": v.true, "group": v.group,
                           "why": v.why[:120]})
    out["n_valid"] = len(logs)
    reward = sum(groups[g].weight * min(1.0, best[g] / G_STAR) for g in best)
    net = (reward - pen / G_STAR) / total_w if total_w > 0 else 0.0
    out.update(findings_score=round(100.0 * min(1.0, max(0.0, net)), 3), net=round(net, 4),
               recall=round(len(found & set(nonobv)) / max(1, len(nonobv)), 4),
               reward_bits=round(reward * G_STAR, 4), penalty_bits=round(pen, 4),
               groups={g: round(min(1.0, best.get(g, 0.0) / G_STAR), 3) for g in groups})
    if logs:
        out.update(precision=round(out["n_true"] / len(logs), 4), log_score_bits=round(sum(logs) / len(logs), 4),
                   brier=round(sum(briers) / len(briers), 4))
    if errors:
        out["claim_errors"] = errors
    if keep_claims:
        out["claims"] = claims
    return out
