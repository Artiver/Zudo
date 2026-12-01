from __future__ import annotations

import base64
import shlex

from zudo.ssh import AsyncSSH, encode_command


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
