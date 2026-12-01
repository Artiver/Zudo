"""Phase 1: deterministic sudoers discovery — parse include directives, download every config.

No LLM agent is involved. ``/etc/sudoers`` (and the default drop-in dir
``/etc/sudoers.d``) are fetched first; every downloaded copy is then scanned for
``#include`` / ``#includedir`` / ``@include`` / ``@includedir`` directives and
newly referenced files/directories are fetched recursively until closure.

pysudoers (>= 3.0) silently skips include directives when parsing
("Ignore includes for now") and its stock parser even rejects ``@include``
lines, so include targets are extracted from the raw file text while
pysudoers provides a best-effort rules/defaults summary of each downloaded file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from loguru import logger
from pysudoers import Sudoers

from ...reporting import load_phase_result, phase_json_path, render_discovery
from ...ssh import AsyncSSH
from ..phase import Phase
from .download import batch_download

MAIN_SUDOERS = "/etc/sudoers"
DEFAULT_SUDOERS_D = "/etc/sudoers.d"

# Directive forms: #include / #includedir / @include / @includedir
# (lower-case only, matching sudoers grammar).
INCLUDE_DIRECTIVE_RE = re.compile(r"^\s*([#@]includedir|[#@]include)\s+(\S+)\s*$")


def extract_include_targets(text: str) -> list[tuple[str, str]]:
    """Extract ``(kind, target)`` pairs from a sudoers text.

    ``kind`` is ``"file"`` or ``"dir"`` (for includedir directives) and
    ``target`` the referenced path. A line only matches when it contains the
    directive and the target alone, exactly as the sudoers grammar requires.
    """
    targets: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = INCLUDE_DIRECTIVE_RE.match(line)
        if match:
            directive, target = match.groups()
            targets.append(("dir" if directive.endswith("dir") else "file", target))
    return targets


def includedir_keeps(name: str) -> bool:
    """Apply sudoers includedir semantics to an entry name: skip ``.``-containing and ``~``-suffixed names."""
    base = name.rsplit("/", 1)[-1]
    return bool(base) and "." not in base and not base.endswith("~")


def pysudoers_summary(local_path: Path) -> str | None:
    """Best-effort parse of a downloaded sudoers file with pysudoers.

    Returns a short summary, or ``None`` when the file cannot be parsed
    (non-ascii content, an ``@include`` line, duplicate/bad syntax — none of
    which should stop the deterministic discovery).
    """
    try:
        parsed = Sudoers(local_path)
    except Exception as exc:  # noqa: BLE001 - pysudoers is advisory only here
        logger.debug(f"[AGENT] pysudoers could not parse {local_path.name}: {exc}")
        return None
    aliases = sum(len(getattr(parsed, f"{alias}_aliases")) for alias in ("cmnd", "host", "runas", "user"))
    # pysudoers appends an empty rule for the include lines it ignores; do not count it.
    rules = sum(1 for rule in parsed.rules if rule)
    return f"{rules} rule(s), {aliases} alias(es), {len(parsed.defaults)} default(s)"


async def remote_path_is(ssh: AsyncSSH, test: str, path: str) -> bool:
    """True when ``[ <test> '<path>' ]`` succeeds on the remote host (as root); ``test`` is ``-f`` or ``-d``."""
    results = await ssh.execute_root_command((f"[ {test} '{path}' ] && echo zudo-ok",))
    return bool(results) and results[0][0].strip().endswith("zudo-ok")


async def list_includedir(ssh: AsyncSSH, dir_path: str) -> list[str]:
    """List the regular files of a remote includedir, honoring sudoers skip rules."""
    results = await ssh.execute_root_command((f"find '{dir_path}' -maxdepth 1 -type f 2>/dev/null",))
    if not results:
        return []
    files: list[str] = []
    for line in results[0][0].splitlines():
        path = line.strip()
        if path and includedir_keeps(path):
            files.append(path if path.startswith("/") else f"{dir_path}/{path.rsplit('/', 1)[-1]}")
    return files


class DiscoveryPhase(Phase):
    phase_id = 1
    title = "Discovery"

    async def execute(self) -> tuple[dict[str, Any], str]:
        ctx = self.ctx
        ssh = ctx.require_ssh()
        logger.info(f"{self.tag} discovering sudoers files via include parsing (no LLM)")

        has_main = await remote_path_is(ssh, "-f", MAIN_SUDOERS)
        if not has_main:
            ctx.state.add_error(f"{MAIN_SUDOERS} does not exist on the remote host")
        file_queue: list[str] = [MAIN_SUDOERS] if has_main else []
        dir_queue: list[str] = [DEFAULT_SUDOERS_D] if await remote_path_is(ssh, "-d", DEFAULT_SUDOERS_D) else []

        seen_files: set[str] = set()
        seen_dirs: set[str] = set()
        downloaded: dict[str, Path] = {}
        summaries: dict[str, str] = {}

        while file_queue or dir_queue:
            # Expand pending includedirs into their member files first.
            while dir_queue:
                dir_path = dir_queue.pop()
                if dir_path in seen_dirs:
                    continue
                seen_dirs.add(dir_path)
                members = await list_includedir(ssh, dir_path)
                logger.info(f"{self.tag} {dir_path} contains {len(members)} sudoers file(s)")
                file_queue.extend(members)

            # Download every pending file in one staged batch.
            batch: list[str] = []
            while file_queue:
                path = file_queue.pop()
                if path not in seen_files:
                    seen_files.add(path)  # never re-fetch the same file
                    batch.append(path)
            if not batch:
                continue
            got = await batch_download(ssh, batch, ctx.state)
            ctx.downloaded.update(got)
            downloaded.update(got)

            # Parse each newly downloaded copy for further include directives.
            for remote, local in sorted(got.items()):
                summaries[remote] = pysudoers_summary(local) or "unparsed by pysudoers"
                content = local.read_text(encoding="utf-8", errors="replace")
                for kind, target in extract_include_targets(content):
                    if not target.startswith("/"):
                        ctx.state.add_error(f"non-absolute include target {target!r} in {remote} skipped")
                        continue
                    (dir_queue if kind == "dir" else file_queue).append(target)

        errors_before = list(ctx.state.errors)
        if not downloaded:
            ctx.state.add_error("discovery phase found no downloadable sudoers files")
        else:
            logger.info(f"{self.tag} discovered and downloaded {len(downloaded)} sudoers file(s): {sorted(downloaded)}")
        ctx.sudoers_files = sorted(downloaded)
        return (
            {
                "sudoers_files": ctx.sudoers_files,
                "downloaded": {remote: str(local) for remote, local in downloaded.items()},
                "includedirs": sorted(seen_dirs),
                "pysudoers": summaries,
            },
            render_discovery(ctx.sudoers_files, errors_before, summaries),
        )

    def load_saved(self) -> None:
        """Restore the phase-1 result from agent1.json (used when resuming at a later phase)."""
        ctx = self.ctx
        result = load_phase_result(self.output_dir, 1)
        if not result or not result.get("sudoers_files"):
            raise RuntimeError(
                f"{phase_json_path(self.output_dir, 1).name} not found (or empty) in {self.output_dir}; "
                "run the pipeline with -s 1 first"
            )
        ctx.sudoers_files = list(result["sudoers_files"])
        # Re-attach the local copies downloaded during phase 1 when they still
        # exist, so later phases skip re-downloading them.
        for remote, local in (result.get("downloaded") or {}).items():
            local_path = Path(local)
            if remote in ctx.sudoers_files and local_path.is_file():
                ctx.downloaded.setdefault(remote, local_path)
        logger.info(
            f"{self.tag} skipping phase 1: loaded {len(ctx.sudoers_files)} sudoers file(s) "
            f"({len(ctx.downloaded)} local copy(ies) re-attached) from agent1.json"
        )
