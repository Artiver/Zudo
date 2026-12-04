from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from zudo.llm.tools import AgentTools


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """The local output directory with one downloaded script; a sibling file sits outside it."""
    out = tmp_path / "out"
    (out / "scripts").mkdir(parents=True)
    (out / "scripts" / "a.sh").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    return out


@pytest.fixture
def tools(output_dir: Path) -> AgentTools:
    return AgentTools(ssh=None, output_dir=output_dir, semaphore=asyncio.Semaphore(1))


def test_read_local_file_relative_and_absolute(tools: AgentTools, output_dir: Path) -> None:
    relative = asyncio.run(tools.read_local_file("scripts/a.sh"))
    absolute = asyncio.run(tools.read_local_file(str(output_dir / "scripts" / "a.sh")))
    assert relative == absolute
    assert relative.splitlines() == ["     1\tone", "     2\ttwo", "     3\tthree"]


def test_read_local_file_line_range_is_1_based_and_inclusive(tools: AgentTools) -> None:
    text = asyncio.run(tools.read_local_file("scripts/a.sh", start=2, end=3))
    assert text == "[lines 2-3 of 3]\n     2\ttwo\n     3\tthree"


def test_read_local_file_rejects_escapes_and_bad_arguments(tools: AgentTools, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(tools.read_local_file("../outside.txt"))
    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(tools.read_local_file(str(tmp_path / "outside.txt")))
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(tools.read_local_file("  "))
    with pytest.raises(ValueError, match="positive integer"):
        asyncio.run(tools.read_local_file("scripts/a.sh", start=0))
    with pytest.raises(ValueError, match="not found"):
        asyncio.run(tools.read_local_file("missing.txt"))


def test_execute_reports_errors_to_the_model_as_json(tools: AgentTools) -> None:
    assert json.loads(asyncio.run(tools.execute("nope", {}))) == {"ok": False, "error": "unknown tool: nope"}
    assert json.loads(asyncio.run(tools.execute("read_local_file", {"path": "../outside.txt"})))["ok"] is False
    remote = asyncio.run(tools.execute("read_file", {"path": "/etc/hosts"}))
    assert "no SSH connection" in json.loads(remote)["error"]
    # A name outside the schema never reaches arbitrary methods.
    assert json.loads(asyncio.run(tools.execute("execute", {})))["ok"] is False


METADATA = (
    "File: /opt/script/profile.sh\nType: file\nOwner: root:root\nSize: 9 bytes\n"
    "Mode: -rw-r-----\nAttrs: -------------e-----"
)


class FakeSSH:
    """Stands in for the SSH session: answers the metadata probe and writes a fixed file per download."""

    def __init__(
        self, metadata: str = METADATA, *, error: Exception | None = None, has_root: bool = True, delay: float = 0
    ):
        self.metadata = metadata
        self.error = error
        self.has_root = has_root
        self.delay = delay
        self.downloads: list[str] = []
        self.user_commands: list[str] = []

    async def execute_root_command(self, commands: Sequence[str]) -> list[tuple[str, str]]:
        return [(self.metadata, "")] if self.has_root else []

    async def execute_user_command(self, commands: Sequence[str]) -> list[tuple[str, str]]:
        self.user_commands.extend(commands)
        return [(self.metadata, "")]

    async def download_file(self, remote_path: str, local_path: Path) -> None:
        self.downloads.append(remote_path)
        await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"export PATH=/usr/bin\n")


def test_download_file_mirrors_the_remote_path_and_is_cached_afterwards(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ssh = FakeSSH()
    tools = AgentTools(ssh=ssh, output_dir=out, semaphore=asyncio.Semaphore(1))
    local = out / "zudo" / "opt" / "script" / "profile.sh"

    first = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/script/profile.sh"})))
    assert first == {
        "ok": True,
        "remote_path": "/opt/script/profile.sh",
        "relative_path": "zudo/opt/script/profile.sh",
        "local_path": str(local),
        "size": 21,
        "cached": False,
        "metadata": METADATA,
        "content": "     1\texport PATH=/usr/bin",
    }
    assert tools.downloaded == {"/opt/script/profile.sh": local}

    # A second request — from any agent — is served from the local copy, metadata included.
    second = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/script/profile.sh"})))
    assert second["cached"] is True and second["metadata"] == METADATA
    assert ssh.downloads == ["/opt/script/profile.sh"]


def test_download_file_probes_as_the_login_user_without_root_credentials(tmp_path: Path) -> None:
    ssh = FakeSSH(has_root=False)
    tools = AgentTools(ssh=ssh, output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(1))
    assert json.loads(asyncio.run(tools.download_file("/opt/script/profile.sh")))["ok"] is True
    assert len(ssh.user_commands) == 1 and ssh.user_commands[0].startswith("f=")


def test_download_file_serves_local_copies_without_ssh_but_cannot_fetch(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "zudo" / "opt").mkdir(parents=True)
    (out / "zudo" / "opt" / "a.sh").write_bytes(b"one\n")
    tools = AgentTools(ssh=None, output_dir=out, semaphore=asyncio.Semaphore(1))
    assert json.loads(asyncio.run(tools.download_file("/opt/a.sh")))["cached"] is True
    missing = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/missing.sh"})))
    assert missing["ok"] is False and "no SSH connection" in missing["error"]


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ("", "does not exist on the remote host"),
        (METADATA.replace("Type: file", "Type: directory"), "is a directory, not a file"),
        (METADATA.replace("Size: 9 bytes", "Size: 99999999999 bytes"), "above the"),
        (METADATA.replace("Size: 9 bytes", "Size:  bytes"), "could not determine the size"),
    ],
)
def test_download_file_refuses_without_downloading(tmp_path: Path, metadata: str, message: str) -> None:
    ssh = FakeSSH(metadata=metadata)
    tools = AgentTools(ssh=ssh, output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(1))
    result = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/x"})))
    assert result["ok"] is False and message in result["error"]
    assert ssh.downloads == []


def test_tool_output_limit_caps_read_local_file(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "scripts").mkdir(parents=True)
    (out / "scripts" / "a.sh").write_text("one\ntwo\nthree\n", encoding="utf-8")
    tools = AgentTools(ssh=None, output_dir=out, semaphore=asyncio.Semaphore(1), max_tool_output=20)
    text = asyncio.run(tools.read_local_file("scripts/a.sh"))
    # A numbered line is 10 characters; two of them need 21 with the separator, so only the first is kept and the
    # hint says where the model can continue.
    assert text.splitlines() == [
        "     1\tone",
        "...[truncated after line 1 of 3; re-call read_local_file with start=2 to continue]",
    ]


def test_download_limit_refuses_larger_files(tmp_path: Path) -> None:
    ssh = FakeSSH(metadata=METADATA.replace("Size: 9 bytes", "Size: 20 bytes"))
    tools = AgentTools(ssh=ssh, output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(1), max_download_bytes=10)
    result = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/x"})))
    assert result == {"ok": False, "error": "/opt/x is 20 bytes, above the 10-byte limit of download_file"}
    assert ssh.downloads == []


def test_download_file_rejects_paths_that_cannot_be_mirrored(tmp_path: Path) -> None:
    tools = AgentTools(ssh=FakeSSH(), output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(1))
    for path in ("relative/a.sh", "/opt/a\nb.sh", "/opt/a:sh"):
        result = json.loads(asyncio.run(tools.execute("download_file", {"path": path})))
        assert result["ok"] is False and "path" in result["error"]


def test_download_file_downloads_once_for_concurrent_requests(tmp_path: Path) -> None:
    ssh = FakeSSH(delay=0.01)
    tools = AgentTools(ssh=ssh, output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(3))

    async def request_three_times() -> list[bool]:
        replies = await asyncio.gather(*(tools.download_file("/opt/a.sh") for _ in range(3)))
        return [json.loads(reply)["cached"] for reply in replies]

    assert sorted(asyncio.run(request_three_times())) == [False, True, True]
    assert ssh.downloads == ["/opt/a.sh"]


def test_download_file_remembers_a_failed_download(tmp_path: Path) -> None:
    ssh = FakeSSH(error=RuntimeError("boom"))
    tools = AgentTools(ssh=ssh, output_dir=tmp_path / "out", semaphore=asyncio.Semaphore(1))
    for _ in range(2):
        result = json.loads(asyncio.run(tools.execute("download_file", {"path": "/opt/a.sh"})))
        assert result == {"ok": False, "error": "boom"}
    assert ssh.downloads == ["/opt/a.sh"]  # the host is asked only once
