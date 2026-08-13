"""Restricted Discord-to-Devbox control for guarded research runs."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
from typing import Awaitable, Callable

from game_server_control import parse_user_ids


Runner = Callable[[tuple[str, ...], float], Awaitable[tuple[int, str]]]

ALLOWED_STATUSES = {
    "running",
    "triaging",
    "recovery_queued",
    "complete",
    "failed",
    "deferred",
    "blocked",
    "unavailable",
}
TOKEN_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ResearchRunResult:
    status: str
    stage: str | None = None
    completed: int | None = None
    expected: int | None = None
    detail: str | None = None


def _safe_token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace(" ", "_")
    return normalized if TOKEN_PATTERN.fullmatch(normalized) else None


def parse_control_response(raw: str) -> ResearchRunResult:
    """Accept only a small JSON response grammar from the Devbox controller."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ResearchRunResult("unavailable")
    if not isinstance(payload, dict):
        return ResearchRunResult("unavailable")

    status = _safe_token(payload.get("status"))
    if status not in ALLOWED_STATUSES:
        return ResearchRunResult("unavailable")
    stage = _safe_token(payload.get("stage"))
    detail = _safe_token(payload.get("detail"))

    completed = payload.get("completed")
    expected = payload.get("expected")
    if not isinstance(completed, int) or completed < 0:
        completed = None
    if not isinstance(expected, int) or expected < 1:
        expected = None
    if completed is not None and expected is not None and completed > expected:
        completed = expected

    return ResearchRunResult(
        status=status,
        stage=stage,
        completed=completed,
        expected=expected,
        detail=detail,
    )


async def _run_ssh(
    command: tuple[str, ...], timeout_seconds: float
) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(), timeout=timeout_seconds
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        return 124, ""
    return process.returncode, stdout.decode("utf-8", errors="replace")


class ResearchRunController:
    """Relay allowlisted status/recovery requests over the pinned SSH tunnel."""

    def __init__(
        self,
        *,
        allowed_user_ids: frozenset[int],
        host: str,
        port: int,
        user: str,
        identity_file: Path,
        known_hosts_file: Path,
        logger: logging.Logger,
        runner: Runner = _run_ssh,
    ):
        self.allowed_user_ids = allowed_user_ids
        self.host = host
        self.port = port
        self.user = user
        self.identity_file = identity_file
        self.known_hosts_file = known_hosts_file
        self.logger = logger
        self.runner = runner
        self._lock = asyncio.Lock()

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "ResearchRunController":
        host = os.environ.get("RESEARCH_CONTROL_SSH_HOST", "127.0.0.1").strip()
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            host = ""
        else:
            if not address.is_loopback:
                host = ""

        try:
            port = int(os.environ.get("RESEARCH_CONTROL_SSH_PORT", "22222"))
        except ValueError:
            port = 0

        return cls(
            allowed_user_ids=parse_user_ids(
                os.environ.get("RESEARCH_CONTROL_USER_IDS", "")
            ),
            host=host,
            port=port,
            user=os.environ.get("RESEARCH_CONTROL_SSH_USER", "").strip(),
            identity_file=Path(
                os.environ.get(
                    "RESEARCH_CONTROL_SSH_KEY",
                    "/var/lib/multibot/.ssh/game_server_control",
                )
            ),
            known_hosts_file=Path(
                os.environ.get(
                    "RESEARCH_CONTROL_SSH_KNOWN_HOSTS",
                    "/var/lib/multibot/.ssh/known_hosts.game_server",
                )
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

    def _ssh_command(self, action: str) -> tuple[str, ...]:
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
            "-p",
            str(self.port),
            f"{self.user}@{self.host}",
            f"research {action}",
        )

    async def execute(self, action: str) -> ResearchRunResult:
        if action not in {"status", "restart"} or not self.is_configured():
            self.logger.warning("Research-run control is not configured.")
            return ResearchRunResult("unavailable")
        async with self._lock:
            return_code, output = await self.runner(self._ssh_command(action), 30.0)
        result = (
            parse_control_response(output)
            if return_code == 0
            else ResearchRunResult("unavailable")
        )
        self.logger.info(
            "Research-run control action=%s status=%s return_code=%s.",
            action,
            result.status,
            return_code,
        )
        return result


def discord_response(result: ResearchRunResult, mention: str) -> str:
    """Render a bounded response without exposing paths, logs, or host internals."""
    progress = ""
    if result.completed is not None and result.expected is not None:
        progress = f" ({result.completed:,}/{result.expected:,})"
    stage = (result.stage or "current stage").replace("_", " ")

    if result.status == "running":
        return f"{mention} the replication is healthy in {stage}{progress}."
    if result.status in {"triaging", "recovery_queued"}:
        return (
            f"{mention} the incident review is queued. Codex will inspect the "
            "evidence, recover only if the preserved data and host are safe, and "
            "Bob will DM you the result."
        )
    if result.status == "complete":
        return f"{mention} the registered replication is complete and validated."
    if result.status == "deferred":
        return (
            f"{mention} recovery is deferred because {stage} is currently in use "
            "or a resource gate is closed. The automatic watcher will retry safely."
        )
    if result.status in {"failed", "blocked"}:
        return (
            f"{mention} the run is stopped and the safety review did not authorize "
            "an automatic restart. Bob will report the evidence for manual review."
        )
    return (
        f"{mention} I could not safely verify the research controller, so I made "
        "no changes."
    )
