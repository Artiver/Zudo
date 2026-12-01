"""Tool definitions and execution against the remote host."""

from __future__ import annotations

import json
import base64
import asyncio
from typing import Any
from pathlib import Path

from loguru import logger

from ...ssh_tunnel import AsyncSSH
from .state import CollectionState

MAX_TOOL_OUTPUT = 20_000


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid tool arguments JSON: {raw!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"tool arguments must be an object: {raw!r}")
    return parsed


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "Run a read-only shell command on the remote host and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "as_root": {"type": "boolean", "description": "Run with root privileges via su.", "default": False},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the contents (with permissions) of a remote directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute remote directory path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a remote text file (root is used automatically when credentials are available).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute remote file path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": "Read a text file from the local collected output directory (the downloaded copies of remote files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Local file path: absolute, or relative to the local output directory.",
                    },
                    "start": {
                        "type": "integer",
                        "description": "First line to read, 1-based. Omit to read from the beginning.",
                    },
                    "end": {
                        "type": "integer",
                        "description": "Last line to read, 1-based and inclusive. Omit to read to the end.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_metadata",
            "description": "Read metadata of a remote file or directory: type (file/directory), owner (user:group), "
                           "size in bytes, permission mode (e.g. -rwxr-x--- or drwxr-x---), and filesystem "
                           "attributes (e.g. --------------e-----). Only prints if the path exists.",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string", "description": "Absolute remote file path." }},
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "namei",
            "description": "Run `namei -l` on a remote path: resolve symlinks and list the permissions, owner and group "
                           "of every path component from / down to the file, marking components that are missing or "
                           "not accessible.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute remote file path."}},
                "required": ["path"],
            },
        },
    },
]


def tools_by_name(names: set[str]) -> list[dict[str, Any]]:
    """Return the TOOLS subset matching the given function names."""
    return [tool for tool in TOOLS if tool["function"]["name"] in names]


class SudoCollectionTools:
    """Executes the tools exposed to the OpenAI agent."""

    def __init__(self, ssh: AsyncSSH, state: CollectionState, semaphore: asyncio.Semaphore):
        self.ssh = ssh
        self.state = state
        self.semaphore = semaphore

    async def _run(self, command: str, as_root: bool) -> str:
        if as_root:
            results = await self.ssh.execute_root_command((command,))
        else:
            results = await self.ssh.execute_user_command((command,))
        if not results:
            return ""
        stdout, _ = results[0]
        return _truncate(stdout)

    async def exec_command(self, command: str, as_root: bool = False) -> str:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        return await self._run(command, as_root)

    async def list_dir(self, path: str) -> str:
        return await self._run(f"ls -la -- '{path}'", as_root=True)

    async def read_file(self, path: str) -> str:
        return await self._run(f"cat -- '{path}'", as_root=True)

    async def read_local_file(self, path: str, start: int | None = None, end: int | None = None) -> str:
        """Read a downloaded text file from the local output directory.

        Lines are 1-based; ``start``/``end`` select an inclusive line range.
        Output is line-numbered so the model can request follow-up ranges.
        """
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string")
        for name, value in (("start", start), ("end", end)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be a positive integer (1-based line number), got: {value!r}")
        base = self.state.output_dir.resolve()
        candidate = Path(path).expanduser()
        candidate = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"path escapes the local output directory: {path}")
        if not candidate.is_file():
            raise ValueError(f"local file not found: {path}")
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        first = 1 if start is None else min(start, total + 1)
        last = total if end is None else min(end, total)
        if first > last:
            return f"file has {total} line(s); requested range {first}-{last} is empty"
        numbered = [f"{i:>6}\t{line}" for i, line in enumerate(lines[first - 1 : last], first)]
        text = "\n".join(numbered)
        if len(text) > MAX_TOOL_OUTPUT:
            kept = 0
            length = 0
            while kept < len(numbered) and length + len(numbered[kept]) + 1 <= MAX_TOOL_OUTPUT:
                length += len(numbered[kept]) + 1
                kept += 1
            shown_last = first + kept - 1
            text = (
                "\n".join(numbered[:kept])
                + f"\n...[truncated after line {shown_last} of {total}; "
                + f"re-call read_local_file with start={shown_last + 1} to continue]"
            )
        elif not (start is None and end is None):
            text = f"[lines {first}-{last} of {total}]\n" + text
        return text

    async def read_file_metadata(self, path: str) -> str:
        cmd = rf'''f='{path}'; {{ [ -f "$f" ] && t=file || {{ [ -d "$f" ] && t=directory; }}; }} && printf 'File: %s\nType: %s\nOwner: %s:%s\nSize: %s bytes\nMode: %s\nAttrs: %s\n' "$f" "$t" "$(stat -c %U "$f")" "$(stat -c %G "$f")" "$(stat -c %s "$f")" "$(stat -c %A "$f")" "$(lsattr -d "$f" 2>/dev/null | cut -d' ' -f1)" || true'''
        return await self._run(cmd, as_root=True)

    async def namei(self, path: str) -> str:
        return await self._run(f"namei -l '{path}'", as_root=True)

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        handlers = {
            "exec_command": self.exec_command,
            "list_dir": self.list_dir,
            "read_file": self.read_file,
            "read_local_file": self.read_local_file,
            "read_file_metadata": self.read_file_metadata,
            "namei": self.namei,
        }
        handler = handlers.get(name)
        if handler is None:
            return json.dumps({"ok": False, "error": f"unknown tool: {name}"})
        async with self.semaphore:
            try:
                return await handler(**arguments)
            except Exception as exc:  # noqa: BLE001 - surfaced to the model as tool output
                logger.error(f"[AGENT] tool {name} failed: {exc}")
                return json.dumps({"ok": False, "error": str(exc)})
