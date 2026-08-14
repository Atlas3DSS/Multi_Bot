"""Fail-closed remote control for the private game server."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Awaitable, Callable


Runner = Callable[[tuple[str, ...], float], Awaitable[tuple[int, str]]]

GAME_SERVER_COMMANDS = frozenset({"!server", "!reboot", "!deny"})

_REBOOT_REQUEST = re.compile(
    r"(?:(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+)?"
    r"(?:please\s+)?)"
    r"(?:reboot|restart)(?:\s+(?:the|our))?\s+"
    r"(?:(?:palworld|game)\s+)?server"
    r"(?:\s+(?:please|now|for\s+me))?"
)
_STATUS_REQUESTS = (
    re.compile(
        r"(?:please\s+)?(?:check|show|get)(?:\s+me)?(?:\s+the)?\s+"
        r"(?:(?:palworld|game)\s+)?server(?:\s+status)?"
    ),
    re.compile(
        r"(?:is|how\s+is)(?:\s+the|\s+our)?\s+"
        r"(?:(?:palworld|game)\s+)?server"
        r"(?:\s+(?:up|online|ready|running|doing))?"
    ),
    re.compile(r"(?:(?:palworld|game)\s+)?server\s+status"),
)
_DENY_REQUEST = re.compile(
    r"(?:please\s+)?(?:cancel|stop|deny)(?:\s+the)?\s+"
    r"(?:(?:palworld|game|server)\s+)?(?:reboot|restart)"
)


@dataclass(frozen=True)
class GameServerResult:
    status: str
    detail: str | None = None


@dataclass(frozen=True)
class StabilityWatchStatus:
    status: str
    event_id: str
    event_state: str
    reason: str
    deadline: int
    updated_at: int
    last_good_at: int
    server_fps: float | None
    server_frame_time: float | None
    save_ok: bool | None


def parse_user_ids(raw: str) -> frozenset[int]:
    """Parse a comma-separated Discord user allowlist."""
    values: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            user_id = int(item)
        except ValueError:
            continue
        if user_id > 0:
            values.add(user_id)
    return frozenset(values)


def parse_game_server_command(
    raw: str | None,
    *,
    bot_user_id: int | None = None,
) -> str | None:
    """Map an exact command or a narrow natural request to one safe action."""
    content = str(raw or "")
    if bot_user_id is not None and bot_user_id > 0:
        content = re.sub(rf"<@!?{bot_user_id}>", " ", content)
    normalized = re.sub(r"\s+", " ", content).strip().lower()
    if normalized in GAME_SERVER_COMMANDS:
        return normalized
    if not normalized or len(normalized) > 160:
        return None

    sentence = normalized.rstrip(" .?!")
    if _REBOOT_REQUEST.fullmatch(sentence):
        return "!reboot"
    if _DENY_REQUEST.fullmatch(sentence):
        return "!deny"
    if any(pattern.fullmatch(sentence) for pattern in _STATUS_REQUESTS):
        return "!server"
    return None


def parse_control_response(raw: str) -> GameServerResult:
    """Accept only the controller's small, non-sensitive response grammar."""
    value = raw.strip()
    if value in {
        "READY",
        "STARTED_READY",
        "STARTED_PENDING",
        "RESTARTED_READY",
        "RESTARTED_PENDING",
        "UPDATED_READY",
        "UPDATED_PENDING",
        "UPDATED_STOPPED",
        "STARTING",
        "DOWN_SAFE",
        "DENIED",
        "ARMED",
        "ALREADY_ARMED",
        "NO_PENDING",
        "TOO_LATE",
    }:
        return GameServerResult(value.lower())

    for prefix, status in (
        ("BLOCKED:", "blocked"),
        ("FAILED:", "failed"),
    ):
        if value.startswith(prefix):
            detail = value.removeprefix(prefix).strip().lower()
            if detail and all(
                character.isalnum() or character in {"-", "_"}
                for character in detail
            ):
                return GameServerResult(status, detail)

    return GameServerResult("unavailable")


def parse_stability_status(raw: str) -> StabilityWatchStatus | None:
    """Validate the watcher's small JSON status without accepting host text."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    expected = {
        "status",
        "event_id",
        "event_state",
        "reason",
        "deadline",
        "updated_at",
        "last_good_at",
        "serverfps",
        "serverframetime",
        "save_ok",
    }
    if not isinstance(value, dict) or set(value) != expected:
        return None
    if value["status"] not in {"idle", "pending", "executing"}:
        return None
    if value["event_state"] not in {
        "",
        "pending",
        "executing",
        "denied",
        "completed",
        "failed",
        "suppressed",
    }:
        return None
    if not isinstance(value["event_id"], str) or not re.fullmatch(
        r"(?:|[0-9]{10}-[0-9a-f]{8})",
        value["event_id"],
    ):
        return None
    if not isinstance(value["reason"], str) or not re.fullmatch(
        r"(?:|[a-z][a-z0-9-]{0,63})",
        value["reason"],
    ):
        return None
    for key in ("deadline", "updated_at", "last_good_at"):
        if not isinstance(value[key], int) or value[key] < 0:
            return None
    for key in ("serverfps", "serverframetime"):
        if value[key] is not None and (
            isinstance(value[key], bool)
            or not isinstance(value[key], (int, float))
            or not math.isfinite(value[key])
        ):
            return None
    if value["save_ok"] is not None and not isinstance(value["save_ok"], bool):
        return None
    return StabilityWatchStatus(
        status=value["status"],
        event_id=value["event_id"],
        event_state=value["event_state"],
        reason=value["reason"],
        deadline=value["deadline"],
        updated_at=value["updated_at"],
        last_good_at=value["last_good_at"],
        server_fps=(
            float(value["serverfps"]) if value["serverfps"] is not None else None
        ),
        server_frame_time=(
            float(value["serverframetime"])
            if value["serverframetime"] is not None
            else None
        ),
        save_ok=value["save_ok"],
    )


async def _run_ssh(
    command: tuple[str, ...],
    timeout_seconds: float,
) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        return 124, ""
    return process.returncode, stdout.decode("utf-8", errors="replace")


class GameServerController:
    """Serialize safe start requests through a loopback-only SSH tunnel."""

    def __init__(
        self,
        *,
        allowed_user_ids: frozenset[int],
        host: str,
        port: int,
        user: str,
        identity_file: Path,
        known_hosts_file: Path,
        alert_user_id: int | None,
        logger: logging.Logger,
        runner: Runner = _run_ssh,
    ):
        self.allowed_user_ids = allowed_user_ids
        self.host = host
        self.port = port
        self.user = user
        self.identity_file = identity_file
        self.known_hosts_file = known_hosts_file
        self.alert_user_id = alert_user_id
        self.logger = logger
        self.runner = runner
        self._lock = asyncio.Lock()

    @classmethod
    def from_environment(
        cls,
        logger: logging.Logger,
    ) -> "GameServerController":
        host = os.environ.get("GAME_SERVER_SSH_HOST", "127.0.0.1").strip()
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            host = ""
        else:
            if not address.is_loopback:
                host = ""

        try:
            port = int(os.environ.get("GAME_SERVER_SSH_PORT", "22222"))
        except ValueError:
            port = 0

        allowed_user_ids = parse_user_ids(
            os.environ.get("GAME_SERVER_CONTROL_USER_IDS", "")
        )
        alert_user_ids = parse_user_ids(
            os.environ.get("GAME_SERVER_ALERT_USER_ID", "")
        )
        return cls(
            allowed_user_ids=allowed_user_ids,
            host=host,
            port=port,
            user=os.environ.get("GAME_SERVER_SSH_USER", "").strip(),
            identity_file=Path(
                os.environ.get(
                    "GAME_SERVER_SSH_KEY",
                    "/var/lib/multibot/.ssh/game_server_control",
                )
            ),
            known_hosts_file=Path(
                os.environ.get(
                    "GAME_SERVER_SSH_KNOWN_HOSTS",
                    "/var/lib/multibot/.ssh/known_hosts.game_server",
                )
            ),
            alert_user_id=(
                next(iter(alert_user_ids)) if len(alert_user_ids) == 1 else None
            ),
            logger=logger,
        )

    def is_authorized(self, user_id: int) -> bool:
        return user_id in self.allowed_user_ids

    def is_configured(self) -> bool:
        return bool(
            self.allowed_user_ids
            and self.host
            and 1 <= self.port <= 65535
            and self.user
            and self.identity_file.is_file()
            and self.known_hosts_file.is_file()
        )

    def alert_mention(self) -> str | None:
        if self.alert_user_id:
            return f"<@{self.alert_user_id}>"
        return None

    def _ssh_command(self, action: str) -> tuple[str, ...]:
        if action not in {
            "start",
            "reboot",
            "steam_update",
            "watchdog status",
            "watchdog arm",
            "watchdog deny",
        }:
            raise ValueError("unsupported game-server action")
        return (
            "/usr/bin/ssh",
            "-F",
            "/dev/null",
            "-T",
            "-i",
            str(self.identity_file),
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"UserKnownHostsFile={self.known_hosts_file}",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-p",
            str(self.port),
            f"{self.user}@{self.host}",
            action,
        )

    async def _run_action(self, action: str) -> GameServerResult:
        if not self.is_configured():
            self.logger.warning("Game-server control is not configured.")
            return GameServerResult("unavailable")

        async with self._lock:
            if action == "steam_update":
                timeout_seconds = 1200.0
            elif action in {"start", "reboot"}:
                timeout_seconds = 150.0
            else:
                timeout_seconds = 20.0
            return_code, output = await self.runner(
                self._ssh_command(action),
                timeout_seconds,
            )
            result = (
                parse_control_response(output)
                if return_code == 0
                else GameServerResult("unavailable")
            )
            self.logger.info(
                "Game-server control completed with status=%s return_code=%s.",
                result.status,
                return_code,
            )
            return result

    async def ensure_ready(self) -> GameServerResult:
        return await self._run_action("start")

    async def reboot(self) -> GameServerResult:
        return await self._run_action("reboot")

    async def steam_update(self) -> GameServerResult:
        return await self._run_action("steam_update")

    async def deny_stability_reboot(self) -> GameServerResult:
        return await self._run_action("watchdog deny")

    async def arm_stability_reboot(self) -> GameServerResult:
        return await self._run_action("watchdog arm")

    async def stability_status(self) -> StabilityWatchStatus | None:
        if not self.is_configured():
            return None
        async with self._lock:
            return_code, output = await self.runner(
                self._ssh_command("watchdog status"),
                20.0,
            )
        status = parse_stability_status(output) if return_code == 0 else None
        self.logger.debug(
            "Game-server stability poll completed configured=%s return_code=%s.",
            status is not None,
            return_code,
        )
        return status


def discord_response(
    result: GameServerResult,
    mention: str,
    alert_mention: str | None = None,
) -> str:
    """Render a calm public response without exposing host internals."""
    response_mention = mention
    if (
        result.status in {"blocked", "failed", "unavailable"}
        and alert_mention
        and alert_mention != mention
    ):
        response_mention = f"{mention} {alert_mention}"

    if result.status == "ready":
        return f"{mention} games are ready to play — the server is already up."
    if result.status == "started_ready":
        return (
            f"{mention} the server was down, the project-safety checks passed, "
            "and games are ready to play."
        )
    if result.status in {"started_pending", "starting"}:
        return (
            f"{mention} the server is starting safely. Give it another minute, "
            "then send `!server` again for readiness."
        )
    if result.status == "restarted_ready":
        return (
            f"{mention} Palworld was backed up, restarted cleanly, and is "
            "ready to play."
        )
    if result.status == "restarted_pending":
        return (
            f"{mention} Palworld was backed up and restarted cleanly. It is "
            "still opening UDP 8211; check again in a minute with `!server`."
        )
    if result.status == "denied":
        return (
            f"{mention} cancelled the pending automatic stability reboot. "
            "Palworld will remain online."
        )
    if result.status == "no_pending":
        return f"{mention} there is no pending automatic stability reboot to cancel."
    if result.status == "too_late":
        return (
            f"{mention} the two-minute cancellation window has closed and the "
            "save/backup sequence has already started."
        )
    if result.status == "blocked":
        return (
            f"{response_mention} I left the server unchanged because the host reports an "
            "active project or resource pressure. I will not interrupt it."
        )
    if result.status == "failed":
        return (
            f"{response_mention} the safe server operation did not complete, so I left the host "
            "unchanged. An Atlas admin will need to inspect it."
        )
    return (
        f"{response_mention} I could not safely verify the game host, so I left the "
        "server unchanged."
    )
