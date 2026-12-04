"""The local mirror of remote paths: where a downloaded remote file lives, and how remote paths are validated."""

from __future__ import annotations

import posixpath
from pathlib import Path

# Name of the mirror directory under the local output directory; phase 3 also
# stages its batch of files on the host under the same name in /tmp.
MIRROR_DIR = "zudo"
STAGING_DIR = f"/tmp/{MIRROR_DIR}"
# Single-file downloads stage their copy in a private random dir with this prefix (see AsyncSSH.download_file).
STAGING_PREFIX = f"{STAGING_DIR}."
PART_SUFFIX = ".part"

# Characters that cannot appear in a mirrored file name on every supported
# local filesystem, or that the remote shell / scp would treat specially.
FORBIDDEN_CHARACTERS = frozenset('\\:*?"<>|')


def normalize_remote_path(path: str) -> str:
    """Validate a remote path handed over by a model and return it in canonical form.

    Surrounding whitespace, ``.`` / ``..`` segments and redundant slashes are
    resolved, so the result is a plain absolute path. Anything else is refused:
    a relative path, a path containing control characters or characters that
    cannot be mirrored locally, and the root directory itself.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    path = path.strip()
    forbidden = sorted(set(path) & FORBIDDEN_CHARACTERS | {char for char in path if ord(char) < 32 or char == "\x7f"})
    if forbidden:
        raise ValueError(f"path contains characters that cannot be mirrored locally {forbidden}: {path!r}")
    if not path.startswith("/"):
        raise ValueError(f"path must be an absolute remote path: {path!r}")
    canonical = posixpath.normpath(path)
    if canonical == "/":
        raise ValueError("path must name a file, not the root directory")
    return canonical


def local_mirror_path(output_dir: Path, remote_path: str) -> Path:
    """The local copy of ``remote_path``: ``<output_dir>/zudo/<remote path>``.

    ``/opt/a/b.sh`` lands in ``<output_dir>/zudo/opt/a/b.sh``, mirroring the
    layout of the remote filesystem. The remote path is canonicalized first,
    so the result never leaves the mirror directory.
    """
    relative = posixpath.normpath(f"/{remote_path.strip('/')}")
    return output_dir / MIRROR_DIR / relative.lstrip("/")
