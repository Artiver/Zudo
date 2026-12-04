"""Asynchronous SSH transport to the target host.

Password login (optionally through a SOCKS5 proxy), command execution as the
login user or as root via ``su``, scp downloads of whole directories or single
files (staged as root when the login user cannot read them), and automatic
reconnect with a single retry when the connection drops mid-operation.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import os
import posixpath
import re
import shlex
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Concatenate

import aiosocks
import asyncssh
from loguru import logger

from .mirror import PART_SUFFIX, STAGING_PREFIX

# Keepalive: periodically send a heartbeat on idle connections so middleboxes /
# sshd don't drop the long-lived pipeline connection during slow audit phases.
SSH_KEEPALIVE_INTERVAL = int(os.getenv("ZUDO_SSH_KEEPALIVE_INTERVAL", "30"))
SSH_KEEPALIVE_COUNT_MAX = int(os.getenv("ZUDO_SSH_KEEPALIVE_COUNT_MAX", "3"))
SSH_RECONNECT_ATTEMPTS = int(os.getenv("ZUDO_SSH_RECONNECT_ATTEMPTS", "3"))

# Connection-level errors that warrant tearing the connection down and reconnecting.
RECONNECT_EXCEPTIONS = (asyncssh.Error, ConnectionError, OSError, EOFError)

# Only a staging dir name the staging command printed (matching this pattern) is ever removed recursively.
STAGING_DIR_RE = re.compile(re.escape(STAGING_PREFIX) + r"[A-Za-z0-9]+")

CommandResult = tuple[str, str]  # (stdout, stderr)


class SSHLoginError(ConnectionError):
    """The initial SSH login failed."""


def encode_command(command: str, *, root_user: str | None = None) -> str:
    """Wrap ``command`` in base64 so it needs no shell quoting on the remote side.

    With ``root_user`` the command runs under ``su - <root_user>``. The root
    password is fed through stdin by the caller instead of the command line,
    where it would show up in ``ps`` output and audit logs on the remote host.
    """
    body = f"$(printf %s {base64.b64encode(command.encode('utf-8')).decode('ascii')} | base64 -d)"
    if root_user is None:
        return f'sh -c "{body}"'
    return f'su - {shlex.quote(root_user)} -c "{body}"'


class AsyncSocks5:
    """SOCKS5 proxy connector handed to asyncssh as its ``tunnel``."""

    def __init__(self, ip: str, port: int, username: str = "", password: str = ""):
        self.proxy_ip = ip
        self.proxy_port = port
        self.proxy_user = username
        self.proxy_pass = password

    async def create_connection(self, session_factory: Any, ssh_host: str, ssh_port: int) -> Any:
        # SocksConnectionError derives from OSError, not SocksError: catch both.
        addr = aiosocks.Socks5Addr(self.proxy_ip, self.proxy_port)
        auth = aiosocks.Socks5Auth(self.proxy_user, self.proxy_pass) if self.proxy_user and self.proxy_pass else None
        try:
            return await aiosocks.create_connection(
                session_factory, proxy=addr, proxy_auth=auth, dst=(ssh_host, ssh_port)
            )
        except (aiosocks.SocksError, aiosocks.SocksConnectionError) as exc:
            raise ConnectionError(
                f"SOCKS5 proxy {self.proxy_ip}:{self.proxy_port} failed: {type(exc).__name__}"
            ) from exc


def _retry_on_disconnect[**P, R](
    func: Callable[Concatenate[AsyncSSH, P], Awaitable[R]],
) -> Callable[Concatenate[AsyncSSH, P], Awaitable[R]]:
    """Reconnect and run the SSH operation once more when the connection drops mid-way."""

    @functools.wraps(func)
    async def wrapper(self: AsyncSSH, *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await func(self, *args, **kwargs)
        except RECONNECT_EXCEPTIONS as exc:
            logger.warning(f"[SSH] {func.__name__} hit a connection error, reconnecting to retry once: {exc}")
            await self._reconnect()
            return await func(self, *args, **kwargs)

    return wrapper


class AsyncSSH:
    """One SSH session to the target host, reconnecting transparently on connection loss."""

    def __init__(
        self,
        ip: str,
        port: int,
        username: str,
        password: str,
        root_name: str = "",
        root_pass: str = "",
    ):
        self.ssh_ip = ip
        self.ssh_port = port
        self.username = username
        self.password = password
        self.root_name = root_name
        self.root_pass = root_pass
        self.ssh: asyncssh.SSHClientConnection | None = None
        self.sock: AsyncSocks5 | None = None
        self._is_root_session = False
        self._reconnecting = False

    def set_proxy(self, ip: str, port: int, username: str = "", password: str = "") -> None:
        """Route the connection through a SOCKS5 proxy (call before :meth:`login`)."""
        self.sock = AsyncSocks5(ip, port, username, password)
        logger.debug(f"[SSH] via proxy {ip}:{port}")

    async def login(self) -> None:
        """Open the connection; raises :class:`SSHLoginError` when the login fails."""
        try:
            self.ssh = await self._connect()
            self._is_root_session = await self._refresh_root_session(self.ssh)
        except Exception as exc:
            self._close()
            logger.error(f"[SSH] [LOGIN] failed [{self.ssh_ip}]: {exc}")
            raise SSHLoginError(f"SSH login to {self.ssh_ip}:{self.ssh_port} as {self.username} failed: {exc}") from exc
        logger.debug(f"[SSH] [LOGIN] successfully [{self.ssh_ip}]")

    def close(self) -> None:
        """Close the connection if open."""
        if self.ssh:
            self._close()
            logger.debug(f"[SSH] [LOGOUT] [{self.ssh_ip}]")
        self.sock = None

    @property
    def has_root(self) -> bool:
        """Whether commands can run as root: ``su`` credentials were given, or the login user is root itself."""
        return bool(self.root_name and self.root_pass) or self._is_root_session

    # --- connection management ---------------------------------------------------------------

    async def _connect(self) -> asyncssh.SSHClientConnection:
        return await asyncssh.connect(
            host=self.ssh_ip,
            port=self.ssh_port,
            username=self.username,
            password=self.password,
            known_hosts=None,
            client_keys=None,
            tunnel=self.sock,
            keepalive_interval=SSH_KEEPALIVE_INTERVAL,
            keepalive_count_max=SSH_KEEPALIVE_COUNT_MAX,
        )

    async def _connection(self) -> asyncssh.SSHClientConnection:
        """The open connection, logging in first when there is none yet."""
        if self.ssh is None:
            await self.login()
        return self.ssh

    async def _reconnect(self) -> None:
        """Tear down the dead connection and log in again, with retries.

        Raises ``ConnectionError`` when every attempt fails; callers let that
        propagate so the tool layer reports a clean failure instead of
        hammering a broken connection.
        """
        if self._reconnecting:
            raise ConnectionError(f"SSH reconnect to {self.ssh_ip} already in progress")
        self._reconnecting = True
        try:
            logger.warning(f"[SSH] connection lost [{self.ssh_ip}], reconnecting...")
            self._close()
            last_error: Exception | None = None
            for attempt in range(1, SSH_RECONNECT_ATTEMPTS + 1):
                try:
                    self.ssh = await self._connect()
                    self._is_root_session = await self._refresh_root_session(self.ssh)
                    logger.info(
                        f"[SSH] [LOGIN] reconnected on attempt {attempt}/{SSH_RECONNECT_ATTEMPTS} [{self.ssh_ip}]"
                    )
                    return
                except Exception as exc:  # noqa: BLE001 - retried below
                    last_error = exc
                    logger.warning(f"[SSH] reconnect attempt {attempt}/{SSH_RECONNECT_ATTEMPTS} failed: {exc}")
                    self._close()
                    await asyncio.sleep(min(2**attempt, 10))
            raise ConnectionError(
                f"SSH reconnect to {self.ssh_ip} failed after {SSH_RECONNECT_ATTEMPTS} attempts: {last_error}"
            )
        finally:
            self._reconnecting = False

    def _close(self) -> None:
        if self.ssh:
            with contextlib.suppress(Exception):  # best-effort cleanup of a dead socket
                self.ssh.close()
            self.ssh = None

    @staticmethod
    async def _refresh_root_session(conn: asyncssh.SSHClientConnection) -> bool:
        """Whether the login user is root itself (uid 0), e.g. hosts that allow direct root login."""
        uid = (await conn.run(encode_command("id -u"))).stdout.strip()
        logger.debug(f"[SSH] [LOGIN] uid: {uid}")
        return uid == "0"

    # --- command execution -------------------------------------------------------------------

    @_retry_on_disconnect
    async def execute_user_command(self, commands: Sequence[str]) -> list[CommandResult]:
        """Run commands in order as the login user; returns ``(stdout, stderr)`` per command."""
        conn = await self._connection()
        return [await self._run(conn, command, encode_command(command)) for command in commands]

    @_retry_on_disconnect
    async def execute_root_command(self, commands: Sequence[str]) -> list[CommandResult]:
        """Run commands in order as root by switching from the login user via ``su``.

        Falls back to the login user when it is root itself, and returns an
        empty list when no root credentials were given.
        """
        conn = await self._connection()
        if not self.root_name or not self.root_pass:
            if self._is_root_session:
                return await self.execute_user_command(commands)
            logger.error("[SSH] root username or password missing")
            return []
        return [
            await self._run(
                conn, command, encode_command(command, root_user=self.root_name), stdin=self.root_pass + "\n"
            )
            for command in commands
        ]

    @staticmethod
    async def _run(
        conn: asyncssh.SSHClientConnection, plain: str, encoded: str, *, stdin: str | None = None
    ) -> CommandResult:
        result = await conn.run(encoded, input=stdin)
        if result.exit_status != 0:
            logger.error(f"[SSH] command failed (exit={result.exit_status}): {plain}\n{result.stderr.strip()}")
        return result.stdout, result.stderr

    # --- file transfer -----------------------------------------------------------------------

    @_retry_on_disconnect
    async def _download(self, source: str, dest: Path) -> None:
        conn = await self._connection()
        await asyncssh.scp((conn, source), dest, recurse=True)

    async def download_dir(self, source: str, dest_dir: str | Path) -> None:
        """Download the remote directory ``source`` recursively into ``dest_dir``.

        A failure is logged instead of raised: the caller reports every file
        that did not arrive, and the run goes on with the ones that did.
        """
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        try:
            await self._download(source, dest)
            logger.info(f"[SCP] got {source} [{self.ssh_ip}]")
        except Exception as exc:  # noqa: BLE001 - a failed download must not abort the run
            logger.error(f"[SCP] get {source} failed: {exc}")

    async def download_file(self, remote_path: str, local_path: Path) -> None:
        """Download one remote regular file to ``local_path``.

        The file is first fetched directly as the login user. When that fails
        — typically a root-owned file the login user cannot read — it is copied
        as root into a fresh private staging dir under ``/tmp`` (random name,
        mode 0700), that dir is handed over to the login user, the copy is
        fetched from there and the staging dir is removed again. Either way the
        data lands in ``<local_path>.part`` first and is renamed into place
        only once the copy is complete, so an interrupted download is never
        mistaken for a finished one.

        Raises ``RuntimeError`` naming the reason when neither way succeeds.
        """
        part = local_path.with_name(local_path.name + PART_SUFFIX)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            await self._fetch(remote_path, part)
            part.replace(local_path)
        except BaseException:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)
            raise
        logger.info(f"[SCP] got {remote_path} [{self.ssh_ip}]")

    async def _fetch(self, remote_path: str, dest: Path) -> None:
        """Fetch ``remote_path`` to ``dest``: directly, or through a staging dir when only root can read it."""
        try:
            await self._fetch_direct(remote_path, dest)
        except Exception as direct_exc:  # noqa: BLE001 - whatever went wrong, a staged copy may still work
            logger.debug(f"[SCP] direct get {remote_path} failed ({direct_exc}); staging a copy as root instead")
            await self._fetch_staged(remote_path, dest, direct_exc)

    async def _fetch_direct(self, remote_path: str, dest: Path) -> None:
        """Fetch ``remote_path`` as the login user.

        Deliberately not wrapped in :func:`_retry_on_disconnect`: a permission
        problem is an ``asyncssh.Error`` too, and would needlessly tear the
        connection down before the staged download runs.
        """
        conn = await self._connection()
        await asyncssh.scp((conn, remote_path), dest, preserve=False)

    async def _fetch_staged(self, remote_path: str, dest: Path, direct_exc: Exception) -> None:
        """Fetch ``remote_path`` through a private staging dir created as root; the dir is always removed again."""
        unreadable = f"{remote_path} is not readable by {self.username} ({direct_exc})"
        if not self.has_root:
            raise RuntimeError(f"{unreadable}, and no root credentials are available to stage a copy")
        stdout, stderr = (await self.execute_root_command((self._staging_command(remote_path),)))[0]
        staging_dir = stdout.strip()
        if not STAGING_DIR_RE.fullmatch(staging_dir):
            reason = stderr.strip() or stdout.strip() or "no output"
            raise RuntimeError(f"{unreadable}, and staging a copy as root failed: {reason}")
        logger.info(f"[SCP] staged {remote_path} in {staging_dir} [{self.ssh_ip}]")
        try:
            await self._download(f"{staging_dir}/{remote_path.lstrip('/')}", dest)
        except Exception as exc:
            raise RuntimeError(f"{unreadable}, and fetching the staged copy failed: {exc}") from exc
        finally:
            await self.remove_staging_dir(staging_dir)

    def _staging_command(self, remote_path: str) -> str:
        """The root command that copies ``remote_path`` into a new private staging dir and prints that dir.

        The dir is created by ``mktemp -d`` (random name, mode 0700) and handed
        to the login user with ``chown -R``, which is what makes the copy
        downloadable: only the login user can open an scp session. The copy
        dereferences symbolic links, since the login user could not follow a
        link into a root-only file. Working relative to the staging dir
        (``cd``) keeps the mirrored path out of a string the shell expands.
        """
        relative = remote_path.lstrip("/")
        user = self.username
        steps = [f"d=$(mktemp -d {shlex.quote(STAGING_PREFIX + 'XXXXXXXX')})", 'cd "$d"']
        if parent := posixpath.dirname(relative):
            steps.append(f"mkdir -p -- {shlex.quote(parent)}")
        steps.append(f'cp -a -- "$(readlink -f -- {shlex.quote(remote_path)})" {shlex.quote(relative)}')
        steps.append(f"chown -R {user}:$(id {user} -gn) .")
        steps.append("printf '%s\\n' \"$d\"")
        return " && ".join(steps)

    async def remove_staging_dir(self, staging_dir: str) -> None:
        """Delete ``staging_dir`` on the host.

        A failure is logged instead of raised, so the cleanup can never mask
        the outcome of the download it belongs to.
        """
        try:
            await self.execute_root_command((f"rm -rf -- {shlex.quote(staging_dir)}",))
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup
            logger.warning(f"[SSH] could not remove staging dir {staging_dir} [{self.ssh_ip}]: {exc}")
