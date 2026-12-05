"""Workspace tools exposed to jailed research agents."""

from __future__ import annotations

import json
from typing import Any, Callable

from ttc_autoresearch.jail import GitJail


BASE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command inside the isolated offline /workspace git repository "
                "(Python 3.12 with numpy/scipy, gcc/g++, git available; no network access)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to execute."},
                    "timeout_s": {
                        "type": "number",
                        "description": "Optional timeout in seconds (default 60, max 180).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside /workspace (with optional 1-indexed line range).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside /workspace."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (optional)."},
                    "end_line": {"type": "integer", "description": "1-indexed inclusive end line (optional)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside /workspace."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace the first exact occurrence of old_text with new_text in a file inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside /workspace."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all non-hidden workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Optional relative subdirectory (default '.')."},
                },
            },
        },
    },
]


class ToolDispatcher:
    """Executes base jail tools plus optional method-specific tools (Elo, subagents, swarm board)."""

    def __init__(self, jail: GitJail, *, allowed_base_tools: set[str] | None = None):
        self.jail = jail
        self.allowed_base_tools = allowed_base_tools
        self.extra_schemas: list[dict[str, Any]] = []
        self.extra_handlers: dict[str, Callable[[dict[str, Any]], str]] = {}

    def register(self, schema: dict[str, Any], handler: Callable[[dict[str, Any]], str]) -> None:
        name = schema["function"]["name"]
        self.extra_schemas.append(schema)
        self.extra_handlers[name] = handler

    @property
    def schemas(self) -> list[dict[str, Any]]:
        base = (
            [s for s in BASE_TOOL_SCHEMAS if s["function"]["name"] in self.allowed_base_tools]
            if self.allowed_base_tools is not None
            else BASE_TOOL_SCHEMAS
        )
        return base + self.extra_schemas

    def execute(self, name: str, raw_args: str | dict[str, Any]) -> tuple[str, bool]:
        """Execute a tool call. Returns (output_text, mutated_hint)."""
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as e:
                return f"ERROR: invalid JSON arguments: {e}", False
        else:
            args = raw_args or {}

        if name in self.extra_handlers:
            try:
                out = self.extra_handlers[name](args)
                return str(out), True
            except Exception as e:
                return f"ERROR in {name}: {type(e).__name__}: {e}", False

        if self.allowed_base_tools is not None and name not in self.allowed_base_tools:
            return f"ERROR: tool {name!r} is disabled in delegate-only mode (delegate code edits to subagents).", False

        try:
            if name == "bash":
                cmd = str(args.get("command", ""))
                timeout_s = min(180.0, max(5.0, float(args.get("timeout_s", 60.0))))
                res = self.jail.exec(cmd, timeout_s=timeout_s, max_output_chars=12000)
                header = f"[exit={res.returncode} dt={res.duration_s:.2f}s]"
                body = res.combined_output
                return f"{header}\n{body}" if body else header, True

            if name == "read_file":
                path = str(args["path"])
                text = self.jail.read_file(path, max_chars=40000)
                start_line = args.get("start_line")
                end_line = args.get("end_line")
                if start_line is not None or end_line is not None:
                    lines = text.splitlines()
                    s = max(1, int(start_line or 1))
                    e = min(len(lines), int(end_line or len(lines)))
                    numbered = [f"{i}: {lines[i-1]}" for i in range(s, e + 1)]
                    return "\n".join(numbered), False
                return text, False

            if name == "write_file":
                path = str(args["path"])
                content = str(args["content"])
                self.jail.write_file(path, content)
                return f"Wrote {len(content)} chars to {path}", True

            if name == "edit_file":
                path = str(args["path"])
                cnt = self.jail.edit_file(path, str(args["old_text"]), str(args["new_text"]))
                return f"Replaced 1 of {cnt} matching occurrence(s) in {path}", True

            if name == "list_files":
                sub = str(args.get("subdir", "."))
                files = self.jail.list_files(sub)
                return "\n".join(files) if files else "(empty)", False

            return f"ERROR: unknown tool {name!r}", False
        except Exception as e:
            return f"ERROR in {name}: {type(e).__name__}: {e}", False
