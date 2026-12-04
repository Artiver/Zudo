from __future__ import annotations

from pathlib import Path

import pytest

from zudo.mirror import local_mirror_path, normalize_remote_path


def test_normalize_remote_path_canonicalizes() -> None:
    assert normalize_remote_path("/opt/script/profile.sh") == "/opt/script/profile.sh"
    assert normalize_remote_path("  /opt//script/./profile.sh ") == "/opt/script/profile.sh"
    assert normalize_remote_path("/opt/a/../b/c.sh") == "/opt/b/c.sh"
    assert normalize_remote_path("/opt/script/") == "/opt/script"


@pytest.mark.parametrize(
    "path",
    ["", "   ", "opt/a.sh", "C:\\a.sh", "/", "/opt/a*", "/opt/a?", '"/opt/a"', "/opt/a\nb", "/opt\\a"],
)
def test_normalize_remote_path_refuses_what_cannot_be_mirrored(path: str) -> None:
    with pytest.raises(ValueError):
        normalize_remote_path(path)


def test_local_mirror_path_mirrors_the_remote_layout(tmp_path: Path) -> None:
    assert local_mirror_path(tmp_path, "/opt/script/profile.sh") == tmp_path / "zudo" / "opt" / "script" / "profile.sh"
    assert local_mirror_path(tmp_path, "/etc/sudoers") == tmp_path / "zudo" / "etc" / "sudoers"


def test_local_mirror_path_never_leaves_the_mirror(tmp_path: Path) -> None:
    mirror = tmp_path / "zudo"
    for remote in ("/opt/../../etc/shadow", "/../../../../tmp/x", "//opt//a/", ""):
        assert local_mirror_path(tmp_path, remote).is_relative_to(mirror)
