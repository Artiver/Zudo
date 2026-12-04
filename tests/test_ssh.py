from __future__ import annotations

import asyncio
import base64
import shlex
from pathlib import Path

import asyncssh
import pytest

from zudo.mirror import STAGING_PREFIX
from zudo.ssh import AsyncSSH, encode_command

CONTENT = b"#!/bin/sh\necho hi\n"
STAGING_DIR = "/tmp/zudo.Ab12Cd34"
STAGING_COMMAND = (
    'd=$(mktemp -d /tmp/zudo.XXXXXXXX) && cd "$d" && mkdir -p -- opt/script && '
    'cp -a -- "$(readlink -f -- /opt/script/profile.sh)" opt/script/profile.sh && '
    "chown -R admin:$(id admin -gn) . && printf '%s\\n' \"$d\""
)


def _decode_user(command: str) -> str:
    prefix, suffix = 'sh -c "$(printf %s ', ' | base64 -d)"'
    assert command.startswith(prefix) and command.endswith(suffix)
    return base64.b64decode(command[len(prefix) : -len(suffix)]).decode("utf-8")


def test_encode_command_user_round_trips_arbitrary_shell() -> None:
    command = "cat '/etc/sudoers' && echo \"a;b|c\" $HOME `id`"
    assert _decode_user(encode_command(command)) == command


def test_encode_command_root_wraps_in_su_and_quotes_user() -> None:
    command = encode_command("id -u", root_user="root")
    assert command.startswith(f'su - {shlex.quote("root")} -c "')
    encoded = command.split("printf %s ", 1)[1].split(" | base64 -d)", 1)[0]
    assert base64.b64decode(encoded) == b"id -u"


def test_ssh_defaults() -> None:
    ssh = AsyncSSH(ip="10.0.0.1", port=2222, username="admin", password="secret")
    assert ssh.ssh is None
    assert ssh.sock is None
    assert ssh.root_name == "" and ssh.root_pass == ""
    ssh.close()  # closing a never-opened session is a no-op


class FakeHost:
    """Stands in for the remote host during a single-file download test.

    Records the root command batches and the scp sources it saw, answers the
    staging command with ``staged`` and writes ``CONTENT`` for every scp that
    is not set to fail.
    """

    def __init__(
        self,
        *,
        direct_error: Exception | None = None,
        staged_error: Exception | None = None,
        staged: str = f"{STAGING_DIR}\n",
        staging_stderr: str = "",
    ):
        self.direct_error = direct_error
        self.staged_error = staged_error
        self.staged = staged
        self.staging_stderr = staging_stderr
        self.root_commands: list[str] = []
        self.scp_sources: list[str] = []

    async def execute_root_command(self, commands: tuple[str, ...]) -> list[tuple[str, str]]:
        self.root_commands.extend(commands)
        if commands[0].startswith("d=$(mktemp"):
            return [(self.staged, self.staging_stderr)]
        return [("", "")]

    async def scp(self, srcpaths: tuple[object, str], dstpath: str | Path, **kwargs: object) -> None:
        source = srcpaths[1]
        self.scp_sources.append(source)
        if source.startswith(STAGING_PREFIX):
            if self.staged_error is not None:
                raise self.staged_error
        elif self.direct_error is not None:
            raise self.direct_error
        Path(dstpath).write_bytes(CONTENT)


def fake_ssh(monkeypatch: pytest.MonkeyPatch, host: FakeHost) -> AsyncSSH:
    """A logged-in session whose root commands and scp transfers all go to ``host``."""
    ssh = AsyncSSH(ip="10.0.0.1", port=22, username="admin", password="secret", root_name="root", root_pass="root")
    ssh.ssh = object()  # counts as an open connection: _connection() returns it as is
    monkeypatch.setattr(ssh, "execute_root_command", host.execute_root_command)
    monkeypatch.setattr(asyncssh, "scp", host.scp)
    return ssh


def test_download_file_reads_directly_without_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost()
    local = tmp_path / "out" / "zudo" / "opt" / "a.sh"
    asyncio.run(fake_ssh(monkeypatch, host).download_file("/opt/a.sh", local))
    assert local.read_bytes() == CONTENT
    assert host.scp_sources == ["/opt/a.sh"]
    assert host.root_commands == []  # readable by the login user: nothing is staged
    assert list(local.parent.iterdir()) == [local]  # and no .part file is left behind


def test_download_file_stages_a_copy_the_login_user_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FakeHost(direct_error=asyncssh.SFTPFailure("Permission denied"))
    local = tmp_path / "out" / "zudo" / "opt" / "script" / "profile.sh"
    asyncio.run(fake_ssh(monkeypatch, host).download_file("/opt/script/profile.sh", local))
    assert local.read_bytes() == CONTENT
    assert host.scp_sources == ["/opt/script/profile.sh", f"{STAGING_DIR}/opt/script/profile.sh"]
    staging, cleanup = host.root_commands
    assert staging == STAGING_COMMAND
    assert cleanup == f"rm -rf -- {STAGING_DIR}"


def test_download_file_reports_both_failures_and_still_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FakeHost(direct_error=asyncssh.SFTPFailure("Permission denied"), staged_error=RuntimeError("boom"))
    local = tmp_path / "out" / "zudo" / "opt" / "script" / "profile.sh"
    with pytest.raises(
        RuntimeError, match=r"not readable by admin .*Permission denied.*fetching the staged copy failed: boom"
    ):
        asyncio.run(fake_ssh(monkeypatch, host).download_file("/opt/script/profile.sh", local))
    assert host.root_commands[-1] == f"rm -rf -- {STAGING_DIR}"
    assert not local.exists()
    assert list(local.parent.iterdir()) == []  # the incomplete .part file is removed too


def test_download_file_without_root_credentials_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost(direct_error=asyncssh.SFTPFailure("Permission denied"))
    ssh = fake_ssh(monkeypatch, host)
    ssh.root_name = ssh.root_pass = ""
    with pytest.raises(RuntimeError, match="no root credentials are available to stage a copy"):
        asyncio.run(ssh.download_file("/opt/a.sh", tmp_path / "out" / "zudo" / "opt" / "a.sh"))
    assert host.root_commands == []  # nothing is staged, so nothing has to be cleaned up


def test_download_file_removes_only_a_staging_dir_the_host_actually_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FakeHost(direct_error=asyncssh.SFTPFailure("Permission denied"), staged="", staging_stderr="cp: cannot stat")
    with pytest.raises(RuntimeError, match="staging a copy as root failed: cp: cannot stat"):
        asyncio.run(fake_ssh(monkeypatch, host).download_file("/opt/a.sh", tmp_path / "out" / "zudo" / "opt" / "a.sh"))
    assert not any(command.startswith("rm ") for command in host.root_commands)
