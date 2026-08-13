"""Arc-only MMF acceptance route that bypasses Bob's normal message flow.

The route stores only control state and Discord message identifiers. It never
stores message content, attachments, prompt history, or model responses.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

import discord

from mmf_user_groups import ARC_DISCORD_ID, parse_mmf_command


STATE_SCHEMA_VERSION = 1
CONTROL_COMMANDS = frozenset(
    {
        "!mmf test",
        "!mmf test on",
        "!mmf test off",
        "!mmf test status",
        "!mmf go",
    }
)
APPROVAL_PHRASES = frozenset({"go", "!mmf go"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "enabled": False,
        "started_at": None,
        "started_message_id": None,
        "last_message_id": None,
        "approval_message_id": None,
        "approved_at": None,
    }


def _normalize(content: object, *, bot_user_id: int) -> str:
    value = str(content or "")
    for mention in (f"<@{bot_user_id}>", f"<@!{bot_user_id}>"):
        value = value.replace(mention, " ")
    return re.sub(r"\s+", " ", value).strip().lower()


class MMFAcceptanceSession:
    """Consume Arc's private test conversation before Bob's normal routes."""

    def __init__(self, *, state_path: Path, logger: logging.Logger) -> None:
        self.state_path = state_path
        self.logger = logger
        self._lock = asyncio.Lock()
        self._last_read_valid = True
        self.state_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.state_path.parent, 0o700)
        if not self.state_path.exists():
            self._write_state(_empty_state())
        else:
            os.chmod(self.state_path, 0o600)

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "MMFAcceptanceSession":
        return cls(
            state_path=Path(
                os.environ.get(
                    "MMF_ACCEPTANCE_STATE",
                    "/var/lib/multibot/mmf-acceptance/session.json",
                )
            ),
            logger=logger,
        )

    def snapshot(self) -> dict[str, Any]:
        """Return validated metadata without any conversation content."""
        return dict(self._read_state())

    def open_session(self, *, started_message_id: str | int | None = None) -> None:
        state = _empty_state()
        state.update(
            {
                "enabled": True,
                "started_at": _utc_now(),
                "started_message_id": (
                    str(started_message_id) if started_message_id is not None else None
                ),
            }
        )
        self._write_state(state)

    def close_session(self, *, last_message_id: str | int | None = None) -> None:
        state = self._read_state()
        state["enabled"] = False
        if last_message_id is not None:
            state["last_message_id"] = str(last_message_id)
        self._write_state(state)

    async def handle_message(self, message: Any, *, bot_user_id: int) -> bool:
        """Handle controls, MMF pass-through commands, and private test notes."""
        normalized = _normalize(message.content, bot_user_id=bot_user_id)
        is_control = normalized in CONTROL_COMMANDS
        is_dm = getattr(message, "guild", None) is None
        author_id = int(getattr(getattr(message, "author", None), "id", 0))
        is_arc = author_id == ARC_DISCORD_ID

        if is_control and not is_arc:
            await self._send(
                message,
                "MMF acceptance controls are restricted to Arc.",
            )
            return True
        if is_control and is_arc and not is_dm:
            await self._send(
                message,
                "Arc, use MMF acceptance controls in Bob's DM.",
            )
            return True
        if not is_arc or not is_dm:
            return False

        async with self._lock:
            state = self._read_state()

            if normalized in {"!mmf test", "!mmf test on"}:
                self.open_session(started_message_id=message.id)
                await self._send(
                    message,
                    "MMF acceptance mode is **ON**. This DM now bypasses Bob's "
                    "normal prompts, history, attachments, campaign, tax, and "
                    "general-chat routes. MMF commands still use the deterministic "
                    "child-only path. Send exactly `GO` only when you approve merging "
                    "PR #1.",
                )
                return True

            if normalized == "!mmf test off":
                self.close_session(last_message_id=message.id)
                await self._send(
                    message,
                    "MMF acceptance mode is **OFF**. Bob's normal DM flow is restored.",
                )
                return True

            if not self._last_read_valid:
                await self._send(
                    message,
                    "MMF acceptance state is unavailable. This DM did not enter "
                    "Bob's normal flow. Run `!mmf test on` to reset the private "
                    "session.",
                )
                return True

            if normalized == "!mmf test status":
                status = "ON" if state["enabled"] else "OFF"
                approval = (
                    " Exact `GO` approval is recorded."
                    if state["approval_message_id"]
                    else " Merge approval is not recorded."
                )
                await self._send(
                    message,
                    f"MMF acceptance mode is **{status}**.{approval}",
                )
                return True

            if not state["enabled"]:
                if normalized == "!mmf go":
                    await self._send(
                        message,
                        "MMF acceptance mode is off. Run `!mmf test on` first.",
                    )
                    return True
                return False

            state["last_message_id"] = str(message.id)

            if normalized in APPROVAL_PHRASES:
                if not state["approval_message_id"]:
                    state["approval_message_id"] = str(message.id)
                    state["approved_at"] = _utc_now()
                self._write_state(state)
                await self._send(
                    message,
                    "Approval recorded from Arc's exact Discord ID. Codex will "
                    "validate and merge PR #1. Bob did not route this message through "
                    "normal history.",
                )
                self.logger.info(
                    "Arc approved MMF PR #1 in acceptance message %s.", message.id
                )
                return True

            if getattr(message, "attachments", None):
                self._write_state(state)
                await self._send(
                    message,
                    "This acceptance path is text-only. Bob did not inspect or store "
                    "the attachment. Send the safe error text or command output instead.",
                )
                return True

            if parse_mmf_command(message.content, bot_user_id=bot_user_id) is not None:
                self._write_state(state)
                return False

            self._write_state(state)
            await self._send(
                message,
                "Test note received outside Bob's normal flow. Codex will reply in "
                "this DM.",
            )
            self.logger.info(
                "Arc sent MMF acceptance note in message %s; content was not stored.",
                message.id,
            )
            return True

    @staticmethod
    async def _send(message: Any, content: str) -> None:
        await message.channel.send(
            content,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    def _read_state(self) -> dict[str, Any]:
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self._last_read_valid = False
            self.logger.warning("MMF acceptance state is unreadable; mode is disabled.")
            return _empty_state()
        if not self._valid_state(value):
            self._last_read_valid = False
            self.logger.warning("MMF acceptance state is invalid; mode is disabled.")
            return _empty_state()
        self._last_read_valid = True
        return value

    @staticmethod
    def _valid_state(value: object) -> bool:
        if not isinstance(value, dict):
            return False
        expected = set(_empty_state())
        if set(value) != expected:
            return False
        if value.get("schema_version") != STATE_SCHEMA_VERSION:
            return False
        if not isinstance(value.get("enabled"), bool):
            return False
        for field in (
            "started_at",
            "started_message_id",
            "last_message_id",
            "approval_message_id",
            "approved_at",
        ):
            if value.get(field) is not None and not isinstance(value[field], str):
                return False
        return True

    def _write_state(self, state: dict[str, Any]) -> None:
        if not self._valid_state(state):
            raise ValueError("MMF acceptance state is invalid")
        temporary = self.state_path.with_name(
            f".{self.state_path.name}.{uuid4().hex}.tmp"
        )
        payload = (
            json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        try:
            descriptor = os.open(
                temporary,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
            os.chmod(self.state_path, 0o600)
            self._last_read_valid = True
        finally:
            temporary.unlink(missing_ok=True)
