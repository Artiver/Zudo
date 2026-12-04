"""Phase 3: stage all targets in a remote temp dir, then download them with one scp call."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from ...mirror import MIRROR_DIR, STAGING_DIR, local_mirror_path
from ...reporting import load_phase_result, render_download
from ...ssh import AsyncSSH
from ..context import CollectionState
from ..phase import Phase


async def batch_download(ssh: AsyncSSH, targets: Sequence[str], state: CollectionState) -> dict[str, Path]:
    """Copy every target into a remote staging dir (as root), then download that dir in one scp call.

    Sudo scripts are usually root-owned, so they are first copied (as root) into
    ``/tmp/zudo``, mirroring their absolute paths: ``/opt/a/b/c.sh`` becomes
    ``/tmp/zudo/opt/a/b/c.sh``. A single download of the staging dir then
    backfills the same layout under the local output directory. The staging dir
    is removed again whether or not the download succeeds.

    Returns the mapping of remote path -> local path for every target that
    actually landed locally; each is registered in the collection state.
    """
    if not targets:
        return {}
    commands = [f"mkdir -m 755 -p '{STAGING_DIR}'"]
    for path in targets:
        dest = f"{STAGING_DIR}/{path.lstrip('/')}"
        commands.append(f"mkdir -m 755 -p '{Path(dest).parent.as_posix()}' && cp -a -- '{path}' '{dest}'")
    commands.append(f"chown {ssh.username}:$(id {ssh.username} -gn) -R '{STAGING_DIR}'")

    try:
        await ssh.execute_root_command(commands)
        await ssh.download_files((STAGING_DIR,), state.output_dir)
    finally:
        await ssh.remove_staging_dir(STAGING_DIR)

    downloaded: dict[str, Path] = {}
    for path in targets:
        local_path = local_mirror_path(state.output_dir, path)
        if local_path.is_file():
            downloaded[path] = local_path
            state.add_file(path, local_path)
        else:
            state.add_error(f"download staging did not produce a local copy of {path}")
    return downloaded


def recover_downloaded(output_dir: Path) -> dict[str, Path]:
    """Rebuild the remote path -> local copy mapping of an earlier run.

    Prefers the ``downloaded`` mapping saved in agent3.json, else scans the
    local mirror of the staging dir (``output_dir/zudo/<remote path>``).
    """
    saved = load_phase_result(output_dir, 3)
    if saved and saved.get("downloaded"):
        mapping = {remote: Path(local) for remote, local in saved["downloaded"].items() if Path(local).is_file()}
        if mapping:
            return mapping

    staging = output_dir / MIRROR_DIR
    if not staging.is_dir():
        return {}
    mapping = {f"/{local.relative_to(staging).as_posix()}": local for local in staging.rglob("*") if local.is_file()}
    if mapping:
        logger.info(f"[AGENT] recovered {len(mapping)} downloaded file(s) by scanning {staging}")
    return mapping


class DownloadPhase(Phase):
    phase_id = 3
    title = "Download"

    async def execute(self) -> tuple[dict[str, Any], str] | None:
        ctx = self.ctx
        targets = sorted(ctx.script_paths)
        logger.info(f"{self.tag} downloading {len(targets)} target(s) via remote staging dir {STAGING_DIR}")
        try:
            downloaded = await batch_download(ctx.require_ssh(), targets, ctx.state)
        except Exception as exc:  # noqa: BLE001 - record the failure without losing earlier phases
            ctx.state.add_error(f"batch download failed: {exc}")
            return None
        ctx.downloaded.update(downloaded)
        return {"downloaded": {remote: str(local) for remote, local in ctx.downloaded.items()}}, render_download(
            downloaded
        )
