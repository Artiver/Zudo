"""Phase 3: stage all targets in a remote temp dir, then download them with one scp call."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from ...ssh_tunnel import AsyncSSH
from ..core import CollectionState
from ..reporting import load_phase_result, render_download
from .base import Phase


async def batch_download(ssh: AsyncSSH, targets: list[str], state: CollectionState) -> dict[str, Path]:
    """Copy every target into a remote temp dir (as root), then download that dir in one scp call.

    Sudo scripts are usually root-owned, so they are first copied (as root) into a
    fresh temp dir like /tmp/zudo_1a2b3c4d5e6f, mirroring their absolute paths:
    /opt/a/b/c.sh -> /tmp/zudo_1a2b3c4d5e6f/opt/a/b/c.sh. Afterwards a single
    download of the temp dir backfills the local mirror layout under output_dir.

    Returns a mapping of remote path -> downloaded local path for every target
    that actually landed locally; each is registered in the collection state.
    """
    if not targets:
        return {}
    remote_tmp = f"/tmp/zudo"
    commands = [f"mkdir -m 755 -p '{remote_tmp}'"]

    for path in targets:
        dest = f"{remote_tmp}/{path.lstrip('/')}"
        commands.append(f"mkdir -m 755 -p '{Path(dest).parent.as_posix()}' && cp -a -- '{path}' '{dest}'")
    commands.append(f"chown {ssh.username}:$(id {ssh.username} -gn) -R '{remote_tmp}'")

    await ssh.execute_root_command(tuple(commands))

    # One scp call fetches the whole staged directory.
    await ssh.download_files((remote_tmp,), str(state.output_dir))

    await ssh.execute_root_command((f"rm -rf -- '{remote_tmp}'",))

    downloaded: dict[str, Path] = {}
    local_base = state.output_dir / Path(remote_tmp).name
    for path in targets:
        local_path = local_base / path.lstrip("/")
        if local_path.is_file():
            downloaded[path] = local_path
            state.add_file(path, local_path)
        else:
            state.add_error(f"download staging did not produce a local copy of {path}")
    return downloaded


def recover_downloaded(output_dir: Path) -> dict[str, Path]:
    """Recover the full remote path -> local path mapping of files downloaded in phase 3.

    Resolution order: agent3.json -> manifest.json file entries -> a recursive
    scan of the mirrored staging dir under output_dir (fallback for data
    collected before per-phase artifacts existed).
    """
    result = load_phase_result(output_dir, 3)
    if result and result.get("downloaded"):
        mapping = {
            remote: Path(local)
            for remote, local in result["downloaded"].items()
            if Path(local).is_file()
        }
        if mapping:
            return mapping

    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        mapping = {
            entry["remote_path"]: Path(entry["local_path"])
            for entry in manifest.get("files", [])
            if Path(entry.get("local_path", "")).is_file()
        }
        if mapping:
            logger.info(f"[AGENT] recovered {len(mapping)} downloaded file(s) from manifest.json")
            return mapping

    staging = output_dir / "zudo"
    mapping = {}
    if staging.is_dir():
        for local in staging.rglob("*"):
            if local.is_file():
                mapping["/" + local.relative_to(staging).as_posix()] = local
    if mapping:
        logger.info(f"[AGENT] recovered {len(mapping)} downloaded file(s) by scanning {staging}")
    return mapping


class DownloadPhase(Phase):
    phase_id = 3
    title = "Download"

    async def execute(self) -> tuple[dict[str, Any], str] | None:
        ctx = self.ctx
        logger.info(f"[AGENT] [{self.title}] phase 3/4: downloading {len(ctx.script_paths)} target(s) via remote staging dir")
        try:
            downloaded = await batch_download(ctx.ssh, ctx.script_paths, ctx.state)
        except Exception as exc:  # noqa: BLE001 - record pipeline failure without losing earlier phases
            ctx.state.add_error(f"batch download failed: {exc}")
            return None
        ctx.downloaded.update(downloaded)
        data = {"downloaded": {remote: str(local) for remote, local in ctx.downloaded.items()}}
        return data, render_download(downloaded)
