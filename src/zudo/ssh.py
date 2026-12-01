"""Asynchronous SSH transport to the target host.

Password login (optionally through a SOCKS5 proxy), command execution as the
login user or as root via ``su``, scp downloads, and automatic reconnect with a
single retry when the connection drops mid-operation.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import os
import shlex
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Concatenate

import aiosocks
import asyncssh
from loguru import logger

# Keepalive: periodically send a heartbeat on idle connections so middleboxes /
# sshd don't drop the long-lived pipeline connection during slow audit phases.
SSH_KEEPALIVE_INTERVAL = int(os.getenv("ZUDO_SSH_KEEPALIVE_INTERVAL", "30"))
SSH_KEEPALIVE_COUNT_MAX = int(os.getenv("ZUDO_SSH_KEEPALIVE_COUNT_MAX", "3"))
SSH_RECONNECT_ATTEMPTS = int(os.getenv("ZUDO_SSH_RECONNECT_ATTEMPTS", "3"))

# Connection-level errors that warrant tearing the connection down and reconnecting.
RECONNECT_EXCEPTIONS = (asyncssh.Error, ConnectionError, OSError, EOFError)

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
        logger.info(f"[SCP] got {source} [{self.ssh_ip}]")

    async def download_files(self, sources: Sequence[str], dest_dir: str | Path) -> None:
        """Download remote files or directories into ``dest_dir``.

        One failing source is logged and does not abort the rest of the batch.
        """
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        for source in sources:
            try:
                await self._download(source, dest)
            except Exception as exc:  # noqa: BLE001 - one failure must not abort the batch
                logger.error(f"[SCP] get {source} failed: {exc}")
