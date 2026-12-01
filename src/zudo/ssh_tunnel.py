import sys
import os
import asyncio
import shlex
import base64
from pathlib import Path
from typing import Tuple, Optional, Any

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


class AsyncSocks5:

    def __init__(self, ip: str, port: int, username: str, password: str):
        self.proxy_ip = ip
        self.proxy_port = port
        self.proxy_user = username
        self.proxy_pass = password

    async def create_connection(self, session_factory, ssh_host: str, ssh_port: int):
        socks5_addr = aiosocks.Socks5Addr(self.proxy_ip, self.proxy_port)
        if self.proxy_user and self.proxy_pass:
            socks5_auth = aiosocks.Socks5Auth(self.proxy_user, self.proxy_pass)
        else:
            socks5_auth = None
        try:
            connection = await aiosocks.create_connection(
                session_factory, proxy=socks5_addr, proxy_auth=socks5_auth, dst=(ssh_host, ssh_port)
            )
        except aiosocks.SocksConnectionError:
            logger.error("[PROXY] SocksConnectionError")
            return None
        except aiosocks.LoginAuthenticationFailed:
            logger.error("[PROXY] LoginAuthenticationFailed")
            return None
        except aiosocks.NoAcceptableAuthMethods:
            logger.error("[PROXY] NoAcceptableAuthMethods")
            return None
        except (aiosocks.InvalidServerVersion, aiosocks.InvalidServerReply):
            logger.error("[PROXY] InvalidServerVersion or InvalidServerReply")
            return None
        except aiosocks.SocksError:
            logger.error("[PROXY] SocksError")
            return None
        return connection


class AsyncSSH:

    def __init__(
        self,
        ip: str,
        port: int,
        username: str,
        password: str,
        root_name: str = "",
        root_pass: str = "",
    ):
        self.ssh = None
        self.sock = None
        self._is_root_session: bool
        self._reconnecting = False

        self.timeout = 3
        self.mkdir = "mkdir -m 755 -p"

        self.ssh_ip = ip
        self.ssh_port = port
        self.username = username
        self.password = password
        self.root_name = root_name
        self.root_pass = root_pass

    async def set_proxy_info(self, proxy_ip: str, proxy_port: int, proxy_user: str, proxy_password: str):
        self.sock = AsyncSocks5(proxy_ip, proxy_port, proxy_user, proxy_password)
        logger.debug(f"[SSH] via proxy {proxy_ip}:{proxy_port}")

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

    async def login_ssh(self) -> asyncssh.SSHClientConnection:
        try:
            self.ssh = await self._connect()
        except Exception as e:
            logger.error(f"[SSH] [LOGIN] failed {e.__str__()}")
            sys.exit(-1)
        logger.debug(f"[SSH] [LOGIN] successfully [{self.ssh_ip}]")
        await self.is_root_session()
        return self.ssh

    async def _reconnect(self) -> asyncssh.SSHClientConnection:
        """Tear down the dead connection and re-login with retries.

        Raises ConnectionError when every attempt fails; callers let that
        propagate so the tool layer reports a clean failure instead of
        hammering a broken connection.
        """
        if self._reconnecting:
            raise ConnectionError(f"SSH reconnect to {self.ssh_ip} already in progress")
        self._reconnecting = True
        try:
            logger.warning(f"[SSH] connection lost [{self.ssh_ip}], reconnecting...")
            if self.ssh:
                try:
                    self.ssh.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup of a dead socket
                    pass
                self.ssh = None
            last_error: Optional[Exception] = None
            for attempt in range(1, SSH_RECONNECT_ATTEMPTS + 1):
                try:
                    self.ssh = await self._connect()
                    await self.is_root_session()
                    logger.info(f"[SSH] [LOGIN] reconnected on attempt {attempt}/{SSH_RECONNECT_ATTEMPTS} [{self.ssh_ip}]")
                    return self.ssh
                except Exception as e:  # noqa: BLE001 - retried below
                    last_error = e
                    logger.warning(f"[SSH] reconnect attempt {attempt}/{SSH_RECONNECT_ATTEMPTS} failed: {e}")
                    if self.ssh:
                        try:
                            self.ssh.close()
                        except Exception:  # noqa: BLE001
                            pass
                        self.ssh = None
                    await asyncio.sleep(min(2 ** attempt, 10))
            raise ConnectionError(f"SSH reconnect to {self.ssh_ip} failed after {SSH_RECONNECT_ATTEMPTS} attempts: {last_error}")
        finally:
            self._reconnecting = False

    async def exit(self):
        if self.ssh:
            self.ssh.close()
            logger.debug(f"[SSH] [LOGOUT] [{self.ssh_ip}]")
        self.sock = None

    async def is_root_session(self) -> bool:
        """True when the SSH login user itself is root (uid 0), e.g. hosts that
        allow direct root login via -u/-p. Cached after the first check."""
        self._is_root_session = False
        results = await self.execute_user_command(("id -u",))
        uid = results[0][0].strip()
        logger.debug(f"[SSH] [LOGIN] {self.username} uid: {uid}")
        if uid == "0":
            self._is_root_session = True
        return self._is_root_session

    async def execute_user_command(self, commands: Tuple[str]) -> list[Any]:
        try:
            return await self._execute_user_command(commands)
        except RECONNECT_EXCEPTIONS as exc:
            logger.warning(f"[SSH] execute_user_command hit connection error, will reconnect and retry once: {exc}")
            await self._reconnect()
            return await self._execute_user_command(commands)

    async def _execute_user_command(self, commands: Tuple[str]) -> list[Any]:
        if not self.ssh:
            await self.login_ssh()
        results = []
        for cmd in commands:
            encoded = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
            final_cmd = f"sh -c \"$(printf %s {encoded} | base64 -d)\""
            result = await self.ssh.run(final_cmd)
            if result.exit_status != 0:
                logger.error(f"[SSH] execute cmd: {cmd} exit_status != 0: {result.stderr.strip()}")
            results.append((result.stdout, result.stderr))
        return results

    async def execute_root_command(self, commands: Tuple[str]) -> Tuple[Tuple[str, str], ...]:
        """Run commands as root by switching from the normal user via su.

        The command body is base64-encoded so it needs no shell quoting, and the
        root password is fed through ssh stdin instead of the command line (where
        it would show up in ps output and audit logs on the remote host).
        """
        try:
            return await self._execute_root_command(commands)
        except RECONNECT_EXCEPTIONS as exc:
            logger.warning(f"[SSH] execute_root_command hit connection error, will reconnect and retry once: {exc}")
            await self._reconnect()
            return await self._execute_root_command(commands)

    async def _execute_root_command(self, commands: Tuple[str]) -> Tuple[Tuple[str, str], ...]:
        if not self.ssh:
            await self.login_ssh()
        if not self.root_name or not self.root_pass:
            if self._is_root_session:
                return tuple(await self.execute_user_command(commands))
            logger.error("[SSH] root username or password missing")
            return ()

        # Commands run strictly in order: their sequence is meaningful (e.g. mkdir before cp, staging before cleanup).
        results: list[Tuple[str, str]] = []
        for cmd in commands:
            encoded = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
            final_cmd = f"su - {shlex.quote(self.root_name)} -c \"$(printf %s {encoded} | base64 -d)\""
            result = await self.ssh.run(final_cmd, input=self.root_pass + "\n")
            if result.exit_status != 0:
                logger.error(f"[SSH] execute root cmd error (exit={result.exit_status}): {result.stderr}")
            results.append((result.stdout, result.stderr))
        return tuple(results)

    async def upload_files(self, source_files: Tuple[str], destiny_path: str):
        if not self.ssh:
            await self.login_ssh()
        try:
            await self.ssh.run(f"{self.mkdir} {destiny_path}")
        except RECONNECT_EXCEPTIONS as exc:
            logger.warning(f"[SSH] upload_files hit connection error, will reconnect and retry once: {exc}")
            await self._reconnect()
            await self.ssh.run(f"{self.mkdir} {destiny_path}")
        for file in source_files:
            try:
                await asyncssh.scp(file, (self.ssh, destiny_path), recurse=True)
                logger.info(f"[SCP] send file successfully [{self.ssh_ip}] {Path(file).name}")
            except RECONNECT_EXCEPTIONS as exc:
                logger.warning(f"[SCP] send file hit connection error, will reconnect and retry once: {exc}")
                try:
                    await self._reconnect()
                    await asyncssh.scp(file, (self.ssh, destiny_path), recurse=True)
                    logger.info(f"[SCP] send file successfully [{self.ssh_ip}] {Path(file).name}")
                except Exception as e:  # noqa: BLE001 - one file failing must not abort the batch
                    logger.error(e.__str__())
                continue
            except Exception as e:
                logger.error(e.__str__())
                continue

    async def download_files(self, source_files: Tuple[str], destiny_path: str, rename_files: Tuple[str] = None):
        dest_path = Path(destiny_path)
        dest_path.mkdir(parents=True) if not dest_path.exists() else None
        if not self.ssh:
            await self.login_ssh()
        for index, file in enumerate(source_files):
            try:
                if rename_files and len(rename_files) == len(source_files):
                    await asyncssh.scp((self.ssh, file), dest_path / rename_files[index], recurse=True)
                    logger.info(f"[SCP] get file successfully [{self.ssh_ip}] {Path(file).name} renamed {rename_files[index]}")
                else:
                    await asyncssh.scp((self.ssh, file), destiny_path, recurse=True)
                    logger.info(f"[SCP] get file successfully [{self.ssh_ip}] {Path(file).name}")
            except RECONNECT_EXCEPTIONS as exc:
                logger.warning(f"[SCP] get file hit connection error, will reconnect and retry once: {exc}")
                try:
                    await self._reconnect()
                    if rename_files and len(rename_files) == len(source_files):
                        await asyncssh.scp((self.ssh, file), dest_path / rename_files[index], recurse=True)
                        logger.info(f"[SCP] get file successfully [{self.ssh_ip}] {Path(file).name} renamed {rename_files[index]}")
                    else:
                        await asyncssh.scp((self.ssh, file), destiny_path, recurse=True)
                        logger.info(f"[SCP] get file successfully [{self.ssh_ip}] {Path(file).name}")
                except Exception as e:  # noqa: BLE001 - one file failing must not abort the batch
                    logger.error(e.__str__())
                continue
            except Exception as e:
                logger.error(e.__str__())
                continue
