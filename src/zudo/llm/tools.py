"""Tool schemas exposed to the LLM and their execution against the remote host / the local output directory."""

from __future__ import annotations

import asyncio
import json
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from loguru import logger

from ..config import DEFAULT_MAX_DOWNLOAD_BYTES, DEFAULT_MAX_TOOL_OUTPUT
from ..mirror import local_mirror_path, normalize_remote_path
from ..ssh import AsyncSSH


def truncate(text: str, limit: int = DEFAULT_MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def metadata_field(info: str, name: str) -> str:
    """The value of ``name:`` in a read_file_metadata report, or ``""`` when absent."""
    for line in info.splitlines():
        if line.startswith(f"{name}:"):
            return line[len(name) + 1 :].strip()
    return ""


def metadata_command(path: str) -> str:
    """The shell snippet behind read_file_metadata; it runs as root or as the login user alike."""
    quoted = shlex.quote(path)
    return (
        f'f={quoted}; {{ [ -f "$f" ] && t=file || {{ [ -d "$f" ] && t=directory; }}; }} && '
        f"printf 'File: %s\\nType: %s\\nOwner: %s:%s\\nSize: %s bytes\\nMode: %s\\nAttrs: %s\\n' "
        f'"$f" "$t" "$(stat -c %U "$f")" "$(stat -c %G "$f")" "$(stat -c %s "$f")" '
        f'"$(stat -c %A "$f")" "$(lsattr -d "$f" 2>/dev/null | cut -d\' \' -f1)" || true'
    )


def format_lines(
    lines: list[str], start: int | None = None, end: int | None = None, *, limit: int = DEFAULT_MAX_TOOL_OUTPUT
) -> str:
    """Line-numbered text of ``lines`` for the 1-based inclusive range ``start``-``end``, capped at ``limit`` chars.

    A capped range ends with a hint naming the line to continue from, so the
    model can request the rest in a follow-up call.
    """
    total = len(lines)
    first = 1 if start is None else min(start, total + 1)
    last = total if end is None else min(end, total)
    if first > last:
        return f"file has {total} line(s); requested range {first}-{last} is empty"
    numbered = [f"{i:>6}\t{line}" for i, line in enumerate(lines[first - 1 : last], first)]
    text = "\n".join(numbered)
    if len(text) > limit:
        kept = 0
        length = 0
        while kept < len(numbered) and length + len(numbered[kept]) + 1 <= limit:
            length += len(numbered[kept]) + 1
            kept += 1
        shown_last = first + kept - 1
        return (
            "\n".join(numbered[:kept])
            + f"\n...[truncated after line {shown_last} of {total}; "
            + f"re-call read_local_file with start={shown_last + 1} to continue]"
        )
    if not (start is None and end is None):
        text = f"[lines {first}-{last} of {total}]\n" + text
    return text


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Parse the JSON arguments of a tool call; raises ``ValueError`` when they are not a JSON object."""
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
            "description": (
                "Read a text file from the local collected output directory (the downloaded copies of remote files)."
            ),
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
            "name": "download_file",
            "description": (
                "Download a remote file into the local output directory, mirroring its absolute path "
                "(/opt/a/b.sh -> zudo/opt/a/b.sh). Returns the file's remote metadata, its local path and its "
                "first lines; an already-downloaded file is served from the local copy without touching the host. "
                "Read further lines with read_local_file, which accepts relative_path as given here."
            ),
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
            "name": "read_file_metadata",
            "description": (
                "Read metadata of a remote file or directory: type (file/directory), owner (user:group), "
                "size in bytes, permission mode (e.g. -rwxr-x--- or drwxr-x---), and filesystem attributes "
                "(e.g. --------------e-----). Only prints if the path exists."
            ),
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
            "name": "namei",
            "description": (
                "Run `namei -l` on a remote path: resolve symlinks and list the permissions, owner and group of every "
                "path component from / down to the file, marking components that are missing or not accessible."
            ),
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute remote file path."}},
                "required": ["path"],
            },
        },
    },
]

TOOL_NAMES = frozenset(tool["function"]["name"] for tool in TOOLS)


def tools_by_name(names: Iterable[str]) -> list[dict[str, Any]]:
    """The ``TOOLS`` schemas whose function name is in ``names``, in schema order."""
    wanted = set(names)
    return [tool for tool in TOOLS if tool["function"]["name"] in wanted]


class AgentTools:
    """Executes the tools exposed to the LLM agents.

    ``ssh`` is ``None`` in local-only mode (audit without a connection): every
    remote tool then fails with a clear error, and ``read_local_file`` keeps
    working (as does ``download_file`` for files that are already downloaded).
    ``max_tool_output`` caps the characters one tool result returns to the
    model; ``max_download_bytes`` is the largest file ``download_file`` fetches.
    """

    def __init__(
        self,
        ssh: AsyncSSH | None,
        output_dir: Path,
        semaphore: asyncio.Semaphore,
        max_tool_output: int = DEFAULT_MAX_TOOL_OUTPUT,
        max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    ):
        self.ssh = ssh
        self.output_dir = output_dir
        self.semaphore = semaphore
        self.max_tool_output = max_tool_output
        self.max_download_bytes = max_download_bytes
        # What download_file fetched so far: remote path -> local copy, plus
        # the metadata and the failure (if any) remembered per path.
        self.downloaded: dict[str, Path] = {}
        self._metadata: dict[str, str] = {}
        self._download_errors: dict[str, str] = {}
        self._download_locks: dict[str, asyncio.Lock] = {}

    async def _run(self, command: str) -> str:
        if self.ssh is None:
            raise RuntimeError("remote tools are unavailable: no SSH connection in local-only mode")
        results = await self.ssh.execute_root_command((command,))
        return truncate(results[0][0], self.max_tool_output) if results else ""

    async def exec_command(self, command: str, as_root: bool = False) -> str:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        if as_root:
            return await self._run(command)
        if self.ssh is None:
            raise RuntimeError("remote tools are unavailable: no SSH connection in local-only mode")
        results = await self.ssh.execute_user_command((command,))
        return truncate(results[0][0], self.max_tool_output) if results else ""

    async def list_dir(self, path: str) -> str:
        return await self._run(f"ls -la -- {shlex.quote(path)}")

    async def read_file(self, path: str) -> str:
        return await self._run(f"cat -- {shlex.quote(path)}")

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
        candidate = self._local_path(path)
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        return format_lines(lines, start, end, limit=self.max_tool_output)

    async def download_file(self, path: str) -> str:
        """Download a remote file to its mirrored local path; returns its metadata and first lines as JSON.

        The remote path is mirrored under ``<output_dir>/zudo/`` — the layout
        of the phase-3 batch download — so every later call, from any agent,
        is served from the local copy instead of the host. The file is probed
        first: a missing path, a directory or an oversized file is refused
        with a clear error and never downloaded.
        """
        remote_path = normalize_remote_path(path)
        local_path = local_mirror_path(self.output_dir, remote_path)
        async with self._lock(remote_path):
            if error := self._download_errors.get(remote_path):
                raise RuntimeError(error)
            cached = local_path.is_file()
            if not cached:
                if self.ssh is None:
                    raise RuntimeError("remote tools are unavailable: no SSH connection in local-only mode")
                try:
                    self._metadata[remote_path] = await self._fetch(self.ssh, remote_path, local_path)
                except Exception as exc:
                    self._download_errors[remote_path] = str(exc)
                    raise
            self.downloaded.setdefault(remote_path, local_path)
            lines = local_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return json.dumps(
                {
                    "ok": True,
                    "remote_path": remote_path,
                    "relative_path": local_path.relative_to(self.output_dir).as_posix(),
                    "local_path": str(local_path),
                    "size": local_path.stat().st_size,
                    "cached": cached,
                    "metadata": self._metadata.get(remote_path, ""),
                    "content": format_lines(lines, limit=self.max_tool_output),
                },
                ensure_ascii=False,
            )

    async def _fetch(self, ssh: AsyncSSH, remote_path: str, local_path: Path) -> str:
        """Probe ``remote_path`` on the host, download it to ``local_path`` and return its metadata.

        Nothing is downloaded unless the probe reports an existing regular
        file within ``max_download_bytes``.
        """
        info = await self.read_file_metadata(remote_path)
        if "File:" not in info and not ssh.has_root:
            # Without root credentials the probe above ran nowhere: repeat it as the login user.
            results = await ssh.execute_user_command((metadata_command(remote_path),))
            info = truncate(results[0][0]) if results else ""
        if "File:" not in info:
            raise RuntimeError(f"{remote_path} does not exist on the remote host")
        if metadata_field(info, "Type") == "directory":
            raise RuntimeError(f"{remote_path} is a directory, not a file")
        size = metadata_field(info, "Size").partition(" ")[0]
        if not size.isdigit():
            # Fail closed: a probe too short to carry the size (e.g. truncated by a tiny max_tool_output) is no proof
            # that the file fits the limit.
            raise RuntimeError(f"could not determine the size of {remote_path} on the remote host")
        if int(size) > self.max_download_bytes:
            raise RuntimeError(
                f"{remote_path} is {size} bytes, above the {self.max_download_bytes}-byte limit of download_file"
            )
        await ssh.download_file(remote_path, local_path)
        return info

    def _lock(self, remote_path: str) -> asyncio.Lock:
        """The download lock of ``remote_path``: concurrent requests for one file wait for a single download."""
        return self._download_locks.setdefault(remote_path, asyncio.Lock())

    async def read_file_metadata(self, path: str) -> str:
        return await self._run(metadata_command(path))

    async def namei(self, path: str) -> str:
        return await self._run(f"namei -l {shlex.quote(path)} || true")

    def _local_path(self, path: str) -> Path:
        """Resolve ``path`` inside the output directory, refusing escapes outside it."""
        base = self.output_dir.resolve()
        candidate = Path(path).expanduser()
        candidate = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"path escapes the local output directory: {path}")
        if not candidate.is_file():
            raise ValueError(f"local file not found: {path}")
        return candidate

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run the named tool handler; errors are returned to the model as JSON instead of raised."""
        handler = getattr(self, name, None) if name in TOOL_NAMES else None
        if handler is None:
            return json.dumps({"ok": False, "error": f"unknown tool: {name}"})
        async with self.semaphore:
            try:
                return await handler(**arguments)
            except Exception as exc:  # noqa: BLE001 - surfaced to the model as tool output
                logger.error(f"[AGENT] tool {name} failed: {exc}")
                return json.dumps({"ok": False, "error": str(exc)})
