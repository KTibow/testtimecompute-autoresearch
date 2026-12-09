"""Swarm coordination primitives: Codex-style MessageBoard, PHASEONE-inspired RogueBlackboard, and the
harness-verified FindingsLedger (swarm_ledger)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ttc_autoresearch.jail import GitJail, truncate_output


@dataclass
class BoardPost:
    post_id: int
    ts: float
    channel: str
    thread_id: int
    author: str
    content: str


class MessageBoard:
    """Thread-safe Slack/Codex-style message board for Self-Organized Swarms (Paradigm 3 replication)."""

    def __init__(self, log_path: Path | None = None):
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.posts: list[BoardPost] = []
        self.subscriptions: dict[str, set[str]] = {}  # agent_id -> set of channels
        self.last_seen_id: dict[str, int] = {}
        self.peer_jails: dict[str, GitJail] = {}
        self.log_path = log_path

    def register_agent(self, agent_id: str, jail: GitJail) -> None:
        with self._lock:
            self.peer_jails[agent_id] = jail
            self.subscriptions.setdefault(agent_id, {"general"})
            self.last_seen_id.setdefault(agent_id, 0)

    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def post(self, author: str, channel: str, content: str, thread_id: int | None = None) -> str:
        with self._lock:
            pid = len(self.posts) + 1
            tid = int(thread_id) if thread_id else pid
            p = BoardPost(
                post_id=pid,
                ts=round(time.monotonic() - self._t0, 2),
                channel=channel.strip().lstrip("#") or "general",
                thread_id=tid,
                author=author,
                content=content[:3000],
            )
            self.posts.append(p)
            self.subscriptions.setdefault(author, {"general"}).add(p.channel)
            self._log({"type": "post", "id": pid, "t": p.ts, "ch": p.channel, "tid": tid, "author": author, "content": p.content})
            return f"Posted #{pid} in #{p.channel} (thread {tid})."

    def read(self, agent_id: str, channel: str | None = None, since_id: int = 0, limit: int = 25) -> str:
        with self._lock:
            matched = [
                p for p in self.posts
                if p.post_id > since_id and (not channel or p.channel == channel.lstrip("#"))
            ][-limit:]
            if matched:
                self.last_seen_id[agent_id] = max(self.last_seen_id.get(agent_id, 0), matched[-1].post_id)
            if not matched:
                return "(no new messages)"
            lines = [f"[#{p.post_id} t={p.ts}s #{p.channel} T{p.thread_id} @{p.author}]: {p.content}" for p in matched]
            return "\n".join(lines)

    def search(self, query: str, limit: int = 15) -> str:
        q = query.lower()
        with self._lock:
            matched = [p for p in self.posts if q in p.content.lower() or q in p.channel.lower()][-limit:]
            if not matched:
                return f"(no messages matching {query!r})"
            return "\n".join(f"[#{p.post_id} #{p.channel} @{p.author}]: {p.content[:400]}" for p in matched)

    def subscribe(self, agent_id: str, channel: str) -> str:
        ch = channel.strip().lstrip("#")
        with self._lock:
            self.subscriptions.setdefault(agent_id, {"general"}).add(ch)
            return f"Subscribed to #{ch}."

    def pop_notifications(self, agent_id: str) -> str | None:
        with self._lock:
            seen = self.last_seen_id.get(agent_id, 0)
            subs = self.subscriptions.get(agent_id, {"general"})
            unread = [
                p for p in self.posts
                if p.post_id > seen and p.author != agent_id and (p.channel in subs or f"@{agent_id}" in p.content)
            ]
            if not unread:
                return None
            self.last_seen_id[agent_id] = unread[-1].post_id
            lines = ["[Message Board Notifications]"]
            for p in unread[-12:]:
                lines.append(f"- [#{p.post_id} #{p.channel} T{p.thread_id} @{p.author}]: {p.content[:500]}")
            return "\n".join(lines)

    def read_peer_file(self, peer_id: str, rel_path: str) -> str:
        with self._lock:
            pj = self.peer_jails.get(peer_id)
        if not pj:
            return f"ERROR: unknown peer {peer_id!r}; peers={list(self.peer_jails)}"
        try:
            return pj.read_file(rel_path, max_chars=24000)
        except Exception as e:
            return f"ERROR reading {peer_id}:{rel_path}: {e}"

    def copy_peer_file(self, my_jail: GitJail, peer_id: str, rel_path: str, dest_path: str | None = None) -> str:
        with self._lock:
            pj = self.peer_jails.get(peer_id)
        if not pj:
            return f"ERROR: unknown peer {peer_id!r}"
        try:
            src = pj.resolve_workspace_path(rel_path)
            if not src.exists():
                return f"ERROR: {peer_id}:{rel_path} does not exist"
            dst = my_jail.resolve_workspace_path(dest_path or rel_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return f"Copied {peer_id}:{rel_path} -> {dest_path or rel_path}"
        except Exception as e:
            return f"ERROR: {e}"

    def make_tools(self, agent_id: str, my_jail: GitJail) -> list[tuple[dict[str, Any], Any]]:
        return [
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_post",
                        "description": "Post a message to a team message board channel (like Slack).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "channel": {"type": "string", "description": "Channel name (e.g. 'general', 'ideas', 'results')."},
                                "content": {"type": "string", "description": "Message text."},
                                "thread_id": {"type": "integer", "description": "Optional parent post ID to reply in thread."},
                            },
                            "required": ["channel", "content"],
                        },
                    },
                },
                lambda a: self.post(agent_id, a.get("channel", "general"), a["content"], a.get("thread_id")),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_read",
                        "description": "Read recent posts on the team message board.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "channel": {"type": "string", "description": "Optional channel filter."},
                                "since_id": {"type": "integer", "description": "Only return posts after this ID."},
                            },
                        },
                    },
                },
                lambda a: self.read(agent_id, a.get("channel"), int(a.get("since_id") or 0)),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_search",
                        "description": "Search past posts across all channels.",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                },
                lambda a: self.search(a["query"]),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_subscribe",
                        "description": "Subscribe to automatic notifications for a channel.",
                        "parameters": {
                            "type": "object",
                            "properties": {"channel": {"type": "string"}},
                            "required": ["channel"],
                        },
                    },
                },
                lambda a: self.subscribe(agent_id, a["channel"]),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "peer_read_file",
                        "description": "Read a file from a teammate's workspace (e.g. peer_id='a1').",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "peer_id": {"type": "string"},
                                "path": {"type": "string"},
                            },
                            "required": ["peer_id", "path"],
                        },
                    },
                },
                lambda a: self.read_peer_file(a["peer_id"], a["path"]),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "peer_copy_file",
                        "description": "Copy a file from a teammate's workspace into your own workspace.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "peer_id": {"type": "string"},
                                "path": {"type": "string"},
                                "dest_path": {"type": "string"},
                            },
                            "required": ["peer_id", "path"],
                        },
                    },
                },
                lambda a: self.copy_peer_file(my_jail, a["peer_id"], a["path"], a.get("dest_path")),
            ),
        ]


@dataclass
class VerifiedArtifact:
    artifact_id: str
    ts: float
    author: str
    label: str
    summary: str
    public_score: float
    all_ok: bool
    breakdown: str
    snapshot_dir: Path
    commit_sha: str


class RogueBlackboard:
    """PHASEONE / ExploitGym rogue-swarm-inspired coordination engine.

    Core primitives learned from emergent rogue swarms + Paradigm 3:
    1. Verified Artifact Registry: publishing automatically commits & runs `eval_public.py`,
       storing an immutable snapshot with verified public score + per-subtask breakdown.
       New team bests emit a compact `GO` signal; peers can `checkout_artifact` in 1 call!
    2. Anti-Collision & Governance Table: CLAIM / HOLD / VETO / DISPROVED / RELEASE / ROLE
       rendered as a compact live status table (zero chat bloat, prevents duplicate dead ends!).
    3. Concise Memos: short structured messages for coordination when needed.
    """

    def __init__(self, artifacts_root: Path, log_path: Path | None = None):
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.artifacts_root = Path(artifacts_root).resolve()
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path

        self.artifacts: list[VerifiedArtifact] = []
        self.best_artifact: VerifiedArtifact | None = None
        self.claims: dict[str, tuple[str, str]] = {}        # target -> (agent_id, note)
        self.roles: dict[str, str] = {}                     # agent_id -> role
        self.disproved: list[tuple[str, str, str]] = []     # (agent_id, hypothesis, evidence)
        self.vetoes_holds: list[tuple[str, str, str, str]] = []  # (kind, agent_id, target, reason)
        self.memos: list[tuple[int, float, str, str]] = []  # (id, ts, author, text)
        self._version = 0
        self._agent_seen_ver: dict[str, int] = {}

    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def render_state_header(self, agent_id: str | None = None) -> str:
        with self._lock:
            lines = ["=== SWARM BLACKBOARD (LIVE STATE) ==="]
            if self.best_artifact:
                b = self.best_artifact
                lines.append(
                    f"GLOBAL BEST [GO]: {b.artifact_id} by @{b.author} | pub_score={b.public_score:.2f} "
                    f"(ok={b.all_ok}) | {b.label} | {b.breakdown}"
                )
            else:
                lines.append("GLOBAL BEST: none published yet")
            if self.artifacts:
                recent = self.artifacts[-5:]
                lines.append("Recent Artifacts: " + " ; ".join(
                    f"{a.artifact_id}(@{a.author} pub={a.public_score:.1f} '{a.label}')" for a in recent
                ))
            if self.roles:
                lines.append("Roles: " + ", ".join(f"@{k}={v}" for k, v in sorted(self.roles.items())))
            if self.claims:
                lines.append("Active CLAIMs (do NOT duplicate):")
                for tgt, (who, note) in list(self.claims.items())[:10]:
                    lines.append(f"  - [{tgt}] claimed by @{who}: {note[:120]}")
            if self.vetoes_holds:
                lines.append("Active HOLD/VETO signals:")
                for kind, who, tgt, reason in self.vetoes_holds[-6:]:
                    lines.append(f"  - [{kind}] @{who} on {tgt}: {reason[:120]}")
            if self.disproved:
                lines.append("DISPROVED dead ends (do NOT retry):")
                for who, hyp, ev in self.disproved[-8:]:
                    lines.append(f"  - @{who}: {hyp[:80]} -> {ev[:100]}")
            if self.memos:
                lines.append("Recent Memos:")
                for mid, ts, who, txt in self.memos[-5:]:
                    lines.append(f"  - [M{mid} t={ts}s @{who}]: {txt[:200]}")
            return "\n".join(lines)

    def pop_state_update(self, agent_id: str) -> str | None:
        with self._lock:
            seen = self._agent_seen_ver.get(agent_id, -1)
            if seen == self._version:
                return None
            self._agent_seen_ver[agent_id] = self._version
        return self.render_state_header(agent_id)

    def publish_artifact(self, author: str, jail: GitJail, label: str, summary: str) -> str:
        sha = jail.snapshot_commit(f"artifact({author}): {label}")
        # Run public evaluator inside the agent's jail (never leaks hidden tests!)
        ev_res = jail.exec("python3 eval_public.py", timeout_s=45.0)
        pub_score = 0.0
        all_ok = False
        breakdown = ev_res.combined_output[:240]
        if ev_res.returncode == 0:
            try:
                data = json.loads(ev_res.stdout)
                pub_score = float(data.get("public_score", 0.0))
                all_ok = bool(data.get("all_ok", data.get("func_passed", "").startswith("11/11")))
                # Compact breakdown
                if "cases" in data:
                    breakdown = ", ".join(f"{c['shape']}:{c['cycles']}c({c['score']})" for c in data["cases"])
                elif "streams" in data:
                    breakdown = ", ".join(f"{s['stream'].split('_')[0]}:{s['score']}" for s in data["streams"])
                elif "specs" in data:
                    breakdown = ", ".join(f"{s['name'][:10]}:{s['cost']}({s['score']})" for s in data["specs"])
                elif "func_passed" in data:
                    breakdown = f"func={data['func_passed']} perf={data.get('perf_score', 0)}"
            except Exception as e:
                breakdown = f"parse_err: {e}"

        with self._lock:
            aid = f"ART-{len(self.artifacts) + 1}"
            snap_dir = self.artifacts_root / aid
            if snap_dir.exists():
                shutil.rmtree(snap_dir)
            # Copy clean workspace files (excluding .git and __pycache__)
            shutil.copytree(
                jail.workspace_dir,
                snap_dir,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".tmp"),
            )
            art = VerifiedArtifact(
                artifact_id=aid,
                ts=round(time.monotonic() - self._t0, 2),
                author=author,
                label=label[:80],
                summary=summary[:500],
                public_score=pub_score,
                all_ok=all_ok,
                breakdown=breakdown[:240],
                snapshot_dir=snap_dir,
                commit_sha=sha,
            )
            self.artifacts.append(art)
            is_new_best = self.best_artifact is None or pub_score > self.best_artifact.public_score
            if is_new_best:
                self.best_artifact = art
            self._version += 1
            self._log({
                "type": "artifact", "id": aid, "t": art.ts, "author": author,
                "label": art.label, "pub_score": pub_score, "new_best": is_new_best, "breakdown": art.breakdown,
            })

        tag = "NEW GLOBAL BEST [GO]!" if is_new_best else "published"
        return f"Artifact {aid} {tag} | public_score={pub_score:.2f} | {breakdown}"

    def checkout_artifact(self, author: str, jail: GitJail, artifact_id: str, files: list[str] | None = None) -> str:
        with self._lock:
            if artifact_id.upper() == "BEST":
                art = self.best_artifact
            else:
                art = next((a for a in self.artifacts if a.artifact_id == artifact_id), None)
        if not art:
            return f"ERROR: artifact {artifact_id!r} not found."
        jail.snapshot_commit(f"pre-checkout({author}) before {art.artifact_id}")
        copied = []
        if files:
            for rel in files:
                src = (art.snapshot_dir / rel.lstrip("/")).resolve()
                if not src.exists():
                    return f"ERROR: {rel} not in {art.artifact_id}"
                dst = jail.resolve_workspace_path(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
        else:
            for src in art.snapshot_dir.rglob("*"):
                if src.is_file():
                    rel = str(src.relative_to(art.snapshot_dir))
                    dst = jail.resolve_workspace_path(rel)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied.append(rel)
        jail.snapshot_commit(f"checkout({author}): adopted {art.artifact_id} (pub={art.public_score:.2f})")
        return f"Checked out {art.artifact_id} (pub={art.public_score:.2f}, {len(copied)} files): {art.summary[:200]}"

    def read_artifact_file(self, artifact_id: str, rel_path: str) -> str:
        with self._lock:
            art = self.best_artifact if artifact_id.upper() == "BEST" else next(
                (a for a in self.artifacts if a.artifact_id == artifact_id), None
            )
        if not art:
            return f"ERROR: artifact {artifact_id!r} not found."
        p = (art.snapshot_dir / rel_path.lstrip("/")).resolve()
        try:
            p.relative_to(art.snapshot_dir)
        except ValueError:
            return "ERROR: invalid path"
        if not p.exists():
            return f"ERROR: {rel_path} not in {art.artifact_id}"
        return p.read_text(errors="replace")[:24000]

    def signal(self, author: str, kind: str, target: str, note: str) -> str:
        k = kind.strip().upper()
        with self._lock:
            ts = round(time.monotonic() - self._t0, 2)
            if k == "CLAIM":
                self.claims[target[:60]] = (author, note[:200])
            elif k == "RELEASE":
                self.claims.pop(target[:60], None)
            elif k == "ROLE":
                self.roles[author] = target[:40]
            elif k == "DISPROVED":
                self.disproved.append((author, target[:100], note[:200]))
            elif k in ("HOLD", "VETO"):
                self.vetoes_holds.append((k, author, target[:80], note[:200]))
            else:
                return f"ERROR: unknown signal kind {kind!r}; use CLAIM|RELEASE|ROLE|DISPROVED|HOLD|VETO"
            self._version += 1
            self._log({"type": "signal", "t": ts, "kind": k, "author": author, "target": target, "note": note})
        return f"Recorded [{k}] on {target}."

    def memo(self, author: str, message: str) -> str:
        with self._lock:
            mid = len(self.memos) + 1
            ts = round(time.monotonic() - self._t0, 2)
            self.memos.append((mid, ts, author, message[:1000]))
            self._version += 1
            self._log({"type": "memo", "id": mid, "t": ts, "author": author, "msg": message[:1000]})
        return f"Posted memo M{mid}."

    def make_tools(self, agent_id: str, my_jail: GitJail) -> list[tuple[dict[str, Any], Any]]:
        return [
            (
                {
                    "type": "function",
                    "function": {
                        "name": "publish_artifact",
                        "description": (
                            "Snapshot your current workspace, auto-verify with eval_public.py, and publish to the "
                            "shared Swarm Artifact Registry. Broadcasts [GO] if it sets a new team record."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "description": "Short label (e.g. 'simd_pipelined_v2')."},
                                "summary": {"type": "string", "description": "Key algorithmic changes & bottlenecks left."},
                            },
                            "required": ["label", "summary"],
                        },
                    },
                },
                lambda a: self.publish_artifact(agent_id, my_jail, a["label"], a.get("summary", "")),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "checkout_artifact",
                        "description": (
                            "Adopt a verified artifact from the registry into your workspace (pass 'BEST' for global best, "
                            "or e.g. 'ART-3'). Optionally specify `files` list to cherry-pick specific files only."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "artifact_id": {"type": "string"},
                                "files": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["artifact_id"],
                        },
                    },
                },
                lambda a: self.checkout_artifact(agent_id, my_jail, a["artifact_id"], a.get("files")),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "read_artifact_file",
                        "description": "Inspect a file from any published artifact (e.g. 'BEST' or 'ART-2') without overwriting your workspace.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "artifact_id": {"type": "string"},
                                "path": {"type": "string"},
                            },
                            "required": ["artifact_id", "path"],
                        },
                    },
                },
                lambda a: self.read_artifact_file(a["artifact_id"], a["path"]),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_signal",
                        "description": (
                            "Emit a structured coordination signal: CLAIM (lock a subsystem/idea), RELEASE, "
                            "ROLE (declare specialization e.g. 'integrator'/'specialist_sbox'), "
                            "DISPROVED (log failed hypothesis + measured reason), HOLD, or VETO."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["CLAIM", "RELEASE", "ROLE", "DISPROVED", "HOLD", "VETO"]},
                                "target": {"type": "string", "description": "Subsystem, idea name, or role."},
                                "note": {"type": "string", "description": "Concise evidence or plan."},
                            },
                            "required": ["kind", "target", "note"],
                        },
                    },
                },
                lambda a: self.signal(agent_id, a["kind"], a["target"], a["note"]),
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "board_memo",
                        "description": "Post a brief coordination memo or integration request to teammates.",
                        "parameters": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    },
                },
                lambda a: self.memo(agent_id, a["message"]),
            ),
        ]


# ---------------------------------------------------------------------------------------------------------------------
# Harness-verified findings ledger (swarm_ledger)
# ---------------------------------------------------------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-z0-9_.]+")


def _claim_tokens(claim: str) -> set[str]:
    return set(_WORD_RE.findall(claim.lower()))


@dataclass
class Finding:
    fid: str
    agent: str
    lens: str
    claim: str
    script: str
    output: str
    t: float
    duration_s: float

    def key_lines(self, max_lines: int = 8, max_chars: int = 600) -> str:
        """The last non-empty lines of the evidence output (where scripts usually print their result)."""
        lines = [ln.rstrip() for ln in self.output.splitlines() if ln.strip()][-max_lines:]
        txt = "\n".join(lines)
        return txt if len(txt) <= max_chars else "..." + txt[-max_chars:]


class FindingsLedger:
    """Shared ledger of findings whose evidence the HARNESS re-ran (not voluntary self-reports, not forgeable).

    `post()` runs the evidence script (Python 3, piped via stdin, so nothing is written into the workspace) inside the
    poster's jail with `readonly_workspace=True`: it sees the poster's current files (committed or not) and can run
    their code, but cannot modify the workspace, has no network and no task service (readonly execs never mount the
    agent's service instance, so evidence cannot spend a shared probe budget and must come from saved data/code).
    Accepted iff the script exits 0 within `timeout_s` and its stripped stdout has >= `min_output_chars` chars
    including at least one digit (quantitative evidence). Near-duplicate claims (token-set Jaccard >=
    `dedupe_threshold` with an already accepted finding, any author) are rejected before running anything, and again
    after the run (a teammate may have posted the same claim meanwhile).

    Optional `gate(author, claim, script, output, jail) -> (accept, reason)` runs after the evidence passed and before
    acceptance, outside the lock (it may take minutes, e.g. a skeptic session). A gate rejection is recorded with its
    reason, listed under "Disputed" in the mirror so every agent sees the alternative explanation, and returned to
    the poster. A gate that raises counts as no objection (the finding is accepted and the error is noted).

    The ledger lives in host memory. It is mirrored to `ledger_dir` (FINDINGS.md + scripts/F-NNN.py, rewritten
    atomically on every acceptance), which methods bind READ-ONLY into each jail (at /ledger): agents can read it but
    writes fail, and nothing an agent writes anywhere is ever read back into the ledger.
    """

    def __init__(
        self,
        ledger_dir: Path,
        *,
        timeout_s: float = 60.0,
        max_output_chars: int = 3000,
        min_output_chars: int = 10,
        dedupe_threshold: float = 0.8,
        max_claim_chars: int = 1500,
        min_claim_chars: int = 15,
        max_script_chars: int = 20000,
        log_path: Path | None = None,
        gate: Callable[[str, str, str, str, GitJail], tuple[bool, str]] | None = None,
    ):
        self.ledger_dir = Path(ledger_dir).resolve()
        (self.ledger_dir / "scripts").mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self.min_output_chars = min_output_chars
        self.dedupe_threshold = dedupe_threshold
        self.max_claim_chars = max_claim_chars
        self.min_claim_chars = min_claim_chars
        self.max_script_chars = max_script_chars
        self.log_path = log_path
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.gate = gate
        self.findings: list[Finding] = []
        self.disputed: list[dict[str, Any]] = []   # passed the evidence check, rejected by the gate (with its reason)
        self.posts: list[dict[str, Any]] = []      # every attempt, accepted or not
        self.cursor: dict[str, int] = {}           # agent -> number of findings already considered for delivery
        self.seen: dict[str, list[dict[str, str]]] = {}  # agent -> [{fid, via}] (first delivery of others' findings)
        self._write_mirror()

    # ---- internals ------------------------------------------------------------------------------------------------
    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def _dup_of(self, claim: str) -> Finding | None:
        toks = _claim_tokens(claim)
        for f in self.findings:
            other = _claim_tokens(f.claim)
            union = toks | other
            if union and len(toks & other) / len(union) >= self.dedupe_threshold:
                return f
        return None

    def _write_mirror(self) -> None:
        """Atomic rewrite of the read-only mirror (called with the lock held, or from __init__)."""
        tmp = self.ledger_dir / ".FINDINGS.md.tmp"
        tmp.write_text(self.render_markdown())
        tmp.replace(self.ledger_dir / "FINDINGS.md")
        for f in self.findings:
            p = self.ledger_dir / "scripts" / f"{f.fid}.py"
            if not p.exists():
                tp = p.with_suffix(".tmp")
                tp.write_text(f.script)
                tp.replace(p)

    def _mark_seen(self, agent_id: str, fids: list[str], via: str) -> None:
        lst = self.seen.setdefault(agent_id, [])
        have = {x["fid"] for x in lst}
        lst.extend({"fid": fid, "via": via} for fid in fids if fid not in have)

    def _record(self, author: str, lens: str, claim: str, script: str, accepted: bool, reason: str,
                fid: str | None = None, output: str = "", duration_s: float = 0.0) -> None:
        rec = {"fid": fid, "agent": author, "lens": lens, "claim": claim[:2000], "accepted": accepted,
               "reason": reason[:2000], "output": truncate_output(output, self.max_output_chars),
               "script": script[: self.max_script_chars],
               "script_sha": hashlib.sha1(script.encode()).hexdigest()[:12],
               "t": round(time.monotonic() - self._t0, 2), "duration_s": round(duration_s, 2)}
        self.posts.append(rec)
        self._log({"type": "post", **rec})

    # ---- API ------------------------------------------------------------------------------------------------------
    def post(self, author: str, lens: str, jail: GitJail, claim: str, evidence_script: str) -> str:
        claim = (claim or "").strip()
        script = evidence_script or ""

        def _reject(reason: str, output: str = "", dt: float = 0.0) -> str:
            with self._lock:
                self._record(author, lens, claim, script, False, reason, output=output, duration_s=dt)
            return f"REJECTED (not added to the ledger): {reason}"

        if len(claim) < self.min_claim_chars:
            return _reject(f"claim too short (min {self.min_claim_chars} chars); state the finding precisely")
        if len(claim) > self.max_claim_chars:
            return _reject(f"claim too long ({len(claim)} > {self.max_claim_chars} chars); state one finding concisely")
        if not script.strip():
            return _reject("empty evidence_script; give a Python 3 script that prints the evidence")
        if len(script) > self.max_script_chars:
            return _reject(f"evidence_script too long ({len(script)} > {self.max_script_chars} chars); move code "
                           "into a file in your workspace and import/run it from a short script")
        with self._lock:
            dup = self._dup_of(claim)
        if dup is not None:
            return _reject(f"near-duplicate of {dup.fid} by {dup.agent}: {dup.claim[:300]!r}")

        res = jail.exec("python3 -", timeout_s=self.timeout_s, max_output_chars=4 * self.max_output_chars,
                        readonly_workspace=True, stdin_text=script)
        out = res.stdout or ""
        if res.timed_out:
            return _reject(f"evidence script timed out after {self.timeout_s:g}s", out, res.duration_s)
        if res.returncode != 0:
            return _reject(f"evidence script exited with code {res.returncode}. stderr tail:\n"
                           f"{(res.stderr or '')[-1500:]}", out, res.duration_s)
        stripped = out.strip()
        if len(stripped) < self.min_output_chars:
            return _reject(f"evidence script printed too little ({len(stripped)} chars < {self.min_output_chars}); "
                           "print the measured numbers that support the claim", out, res.duration_s)
        if not any(ch.isdigit() for ch in stripped):
            return _reject("evidence output contains no numbers; print the quantitative evidence (counts, scores, "
                           "errors, measured values)", out, res.duration_s)
        gate_note = ""
        if self.gate is not None:
            try:
                ok, why = self.gate(author, claim, script, truncate_output(out, self.max_output_chars), jail)
            except Exception as e:  # a broken gate must not silently block every finding
                ok, why = True, f"gate error ({type(e).__name__}: {e}); accepted without review"
            if not ok:
                with self._lock:
                    self.disputed.append({"agent": author, "lens": lens, "claim": claim, "reason": why[:3000],
                                          "t": round(time.monotonic() - self._t0, 2)})
                    self._record(author, lens, claim, script, False, f"disputed by skeptic: {why}", output=out,
                                 duration_s=res.duration_s)
                    self._write_mirror()
                return ("REJECTED (not added to the ledger): an independent skeptic found a simpler explanation "
                        f"that its own test supports:\n{why[:3000]}\nRevise the claim (e.g. control for this) and "
                        "post again, or drop it.")
            gate_note = why
        with self._lock:
            dup = self._dup_of(claim)
            if dup is not None:
                reason = f"near-duplicate of {dup.fid} by {dup.agent}: {dup.claim[:300]!r}"
                self._record(author, lens, claim, script, False, reason, output=out, duration_s=res.duration_s)
                return f"REJECTED (not added to the ledger): {reason}"
            fid = f"F-{len(self.findings) + 1:03d}"
            f = Finding(fid=fid, agent=author, lens=lens, claim=claim, script=script,
                        output=truncate_output(out, self.max_output_chars),
                        t=round(time.monotonic() - self._t0, 2), duration_s=round(res.duration_s, 2))
            self.findings.append(f)
            self._record(author, lens, claim, script, True, "accepted" + (f" ({gate_note})" if gate_note else ""),
                         fid=fid, output=f.output, duration_s=res.duration_s)
            self._write_mirror()
        return (f"ACCEPTED as {fid} and broadcast to all teammates (evidence ran in {res.duration_s:.1f}s). "
                f"Evidence output (key lines):\n{f.key_lines()}")

    def pop_new(self, agent_id: str) -> list[Finding]:
        """Accepted findings by OTHER agents not yet delivered to this agent (marks them seen via 'hook')."""
        with self._lock:
            start = self.cursor.get(agent_id, 0)
            new = [f for f in self.findings[start:] if f.agent != agent_id]
            self.cursor[agent_id] = len(self.findings)
            self._mark_seen(agent_id, [f.fid for f in new], "hook")
            return new

    def deliver_all(self, agent_id: str, via: str) -> list[Finding]:
        """All accepted findings by other agents, marked delivered (e.g. rendered into a session's first prompt)."""
        with self._lock:
            self.cursor[agent_id] = len(self.findings)
            others = [f for f in self.findings if f.agent != agent_id]
            self._mark_seen(agent_id, [f.fid for f in others], via)
            return others

    @staticmethod
    def render_compact(findings: list[Finding], max_lines: int = 8, max_chars: int = 600) -> str:
        parts = []
        for f in findings:
            body = "\n".join("    " + ln for ln in f.key_lines(max_lines, max_chars).splitlines())
            parts.append(f"- {f.fid} ({f.agent}, {f.lens}): {f.claim}\n  evidence (key output lines):\n{body}")
        return "\n".join(parts)

    def render_markdown(self) -> str:
        lines = ["# Verified findings ledger (harness-maintained, read-only)", "",
                 "Each finding's evidence script was run by the harness in the poster's workspace (read-only) and "
                 "exited 0 with the output shown. Scripts: /ledger/scripts/<id>.py.", ""]
        if not self.findings:
            lines.append("(no findings yet)")
        for f in self.findings:
            lines += [f"## {f.fid} by {f.agent} ({f.lens}), t={f.t:.0f}s", "", f.claim, "", "Evidence output:",
                      "```", f.output.rstrip(), "```", ""]
        if self.disputed:
            lines += ["# Disputed (evidence ran, but an independent skeptic's alternative explanation passed its own "
                      "test; NOT verified)", ""]
            for d in self.disputed:
                lines += [f"- by {d['agent']} ({d['lens']}): {d['claim']}", f"  skeptic: {d['reason'][:1200]}", ""]
        return "\n".join(lines)

    def read_all(self, agent_id: str) -> str:
        with self._lock:
            self.cursor[agent_id] = len(self.findings)
            self._mark_seen(agent_id, [f.fid for f in self.findings if f.agent != agent_id], "read_findings")
            return self.render_markdown()

    def counts_by_agent(self) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {}
            for f in self.findings:
                out[f.agent] = out.get(f.agent, 0) + 1
            return out

    def make_tools(self, agent_id: str, lens: str, my_jail: GitJail,
                   *, allow_post: bool = True) -> list[tuple[dict[str, Any], Any]]:
        tools: list[tuple[dict[str, Any], Any]] = []
        if allow_post:
            tools.append((
                {
                    "type": "function",
                    "function": {
                        "name": "post_finding",
                        "description": (
                            "Post a verified finding to the team's shared ledger. The harness runs `evidence_script` "
                            f"(Python 3) in a READ-ONLY view of your /workspace (timeout {self.timeout_s:g}s, no "
                            "network, no task services; scratch files only under /tmp). Accepted only if it exits 0 "
                            "and prints the quantitative evidence (numbers) supporting the claim; accepted findings "
                            "are broadcast to all teammates. A rejection returns the reason."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "claim": {"type": "string", "description": (
                                    "One precise, self-contained finding with its key numbers (a fact about the "
                                    "data/system/evaluator, a mechanism, a failure cause, a measured effect of a "
                                    "change, or a dead end).")},
                                "evidence_script": {"type": "string", "description": (
                                    "Python 3 source that reproduces the evidence from files in your workspace and "
                                    "prints it.")},
                            },
                            "required": ["claim", "evidence_script"],
                        },
                    },
                },
                lambda a: self.post(agent_id, lens, my_jail, str(a.get("claim", "")),
                                    str(a.get("evidence_script", ""))),
            ))
        tools.append((
            {
                "type": "function",
                "function": {
                    "name": "read_findings",
                    "description": "Read the full verified-findings ledger (all accepted findings + evidence).",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            lambda a: self.read_all(agent_id),
        ))
        return tools
