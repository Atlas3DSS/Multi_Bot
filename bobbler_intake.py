"""Narrow Discord-to-Devbox priority intake for Atlas staff.

The bridge recognizes only ``!bobbler``. It sends immutable Discord routing
IDs, bounded text, and attachment filenames to the authoritative Devbox inbox.
It never downloads an attachment, follows a user URL, reads Box, or executes a
command supplied by Discord.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable, Collection
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


COMMAND = "!bobbler"
DEFAULT_ENDPOINT = "https://workers.atlas3dss.com/api/internal/bobbler/events"
PUBLIC_ENDPOINT = "https://workers.atlas3dss.com/api/internal/bobbler/events"
TUNNEL_ENDPOINT = "http://127.0.0.1:18092/api/internal/bobbler/events"
MAX_TEXT_CHARACTERS = 2_000
MAX_ATTACHMENTS = 10
MAX_ATTACHMENT_NAME_CHARACTERS = 256
MAX_RESPONSE_BYTES = 16 * 1024
DISCORD_ID_PATTERN = re.compile(r"^[0-9]{15,24}$")

HELP_TEXT = (
    "Bobbler sends a priority work handoff to the Atlas Devbox. Use one of:\n"
    "• `!bobbler done <file or folder>`\n"
    "• `!bobbler need help <file or folder> — <what is wrong>`\n"
    "You may attach a filename for reference, but Bob sends only its name; "
    "the actual LYS stays in Box."
)
UNAVAILABLE_TEXT = (
    "Bobbler could not durably queue that message on the Atlas Devbox, so it "
    "has not been marked received. Please retry the same message later or DM "
    "Orwell directly if it is urgent."
)


class BobblerError(RuntimeError):
    """Stable transport/configuration failure without worker-authored content."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ParsedCommand:
    kind: str
    detail: str


def parse_command(content: str | None, *, bot_user_id: int | None = None) -> ParsedCommand | None:
    """Parse an exact command name while tolerating a leading Bob mention."""
    text = content or ""
    if bot_user_id is not None:
        text = text.replace(f"<@{bot_user_id}>", " ").replace(
            f"<@!{bot_user_id}>", " "
        )
    text = re.sub(r"\s+", " ", text).strip()
    match = re.match(r"^!bobbler(?:\s+|$)(.*)$", text, flags=re.IGNORECASE)
    if match is None:
        return None
    body = match.group(1).strip()
    lowered = body.casefold()
    if not body or lowered == "help":
        return ParsedCommand("help", "")
    for prefix in ("need help", "need_help", "need-help"):
        if lowered == prefix:
            return ParsedCommand("need_help", "")
        if lowered.startswith(prefix + " "):
            return ParsedCommand("need_help", body[len(prefix) :].strip())
    if lowered == "done":
        return ParsedCommand("done", "")
    if lowered.startswith("done "):
        return ParsedCommand("done", body[5:].strip())
    if lowered == "note":
        return ParsedCommand("note", "")
    if lowered.startswith("note "):
        return ParsedCommand("note", body[5:].strip())
    return ParsedCommand("note", body)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise BobblerError("invalid_required_flag")


def _load_token(path: Path) -> str:
    try:
        metadata = path.stat()
    except OSError as exc:
        raise BobblerError("token_file_unavailable") from exc
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise BobblerError("token_file_permissions")
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BobblerError("token_file_unavailable") from exc
    if not 32 <= len(token) <= 512 or any(character.isspace() for character in token):
        raise BobblerError("token_invalid")
    return token


def _validate_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    canonical = parsed.geturl()
    if canonical not in {PUBLIC_ENDPOINT, TUNNEL_ENDPOINT}:
        raise BobblerError("endpoint_invalid")
    return endpoint


def _safe_attachment_names(attachments: Collection[Any]) -> list[str]:
    names: list[str] = []
    for attachment in list(attachments)[:MAX_ATTACHMENTS]:
        raw_name = str(getattr(attachment, "filename", "")).strip()
        name = Path(raw_name.replace("\\", "/")).name
        if (
            not name
            or len(name) > MAX_ATTACHMENT_NAME_CHARACTERS
            or any(ord(character) < 32 or ord(character) == 127 for character in name)
        ):
            continue
        names.append(name)
    return names


class BobblerIntake:
    """Validate and deliver retry-safe Bobbler envelopes."""

    def __init__(
        self,
        *,
        endpoint: str | None,
        token: str | None,
        logger: logging.Logger,
        request_open: Callable[..., Any] = urlopen,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.endpoint = endpoint
        self.token = token
        self.logger = logger
        self.request_open = request_open
        self.timeout_seconds = timeout_seconds

    @property
    def enabled(self) -> bool:
        return self.endpoint is not None and self.token is not None

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "BobblerIntake":
        endpoint = os.environ.get("BOBBLER_API_URL")
        token_file = os.environ.get("BOBBLER_API_TOKEN_FILE")
        required = _env_bool("BOBBLER_REQUIRED")
        if endpoint is None and token_file is None:
            if required:
                raise BobblerError("required_configuration_missing")
            return cls(endpoint=None, token=None, logger=logger)
        if endpoint is None or token_file is None:
            raise BobblerError("partial_configuration")
        return cls(
            endpoint=_validate_endpoint(endpoint.strip()),
            token=_load_token(Path(token_file)),
            logger=logger,
        )

    def _submit_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise BobblerError("disabled")
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = Request(
            self.endpoint,
            data=encoded,
            method="POST",
            headers={
                "authorization": f"Bearer {self.token}",
                "content-type": "application/json",
                "accept": "application/json",
                "user-agent": "AtlasBobBobbler/1.0",
            },
        )
        try:
            with self.request_open(request, timeout=self.timeout_seconds) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
                status_code = int(getattr(response, "status", 200))
        except HTTPError as exc:
            if 500 <= exc.code <= 599:
                raise BobblerError("server_unavailable") from exc
            raise BobblerError(f"request_rejected_{exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise BobblerError("transport_unavailable") from exc
        if not 200 <= status_code <= 299:
            raise BobblerError(f"unexpected_status_{status_code}")
        if len(body) > MAX_RESPONSE_BYTES:
            raise BobblerError("response_too_large")
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BobblerError("response_invalid") from exc
        if (
            not isinstance(decoded, dict)
            or decoded.get("acknowledged") is not True
            or decoded.get("event_id") != payload["event_id"]
            or not isinstance(decoded.get("duplicate"), bool)
            or decoded.get("status") not in {"pending", "claimed", "complete"}
        ):
            raise BobblerError("response_invalid")
        return decoded

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Retry one transient failure; Devbox idempotency makes that safe."""
        last_error: BobblerError | None = None
        for attempt in range(2):
            try:
                return self._submit_once(payload)
            except BobblerError as exc:
                last_error = exc
                if exc.code not in {"server_unavailable", "transport_unavailable"}:
                    raise
                if attempt == 0:
                    continue
        raise last_error or BobblerError("transport_unavailable")

    async def handle_message(
        self,
        message: Any,
        *,
        bot_user_id: int | None,
        allowed_user_ids: Collection[int],
    ) -> bool:
        parsed = parse_command(getattr(message, "content", None), bot_user_id=bot_user_id)
        if parsed is None:
            return False
        if getattr(message.author, "bot", False):
            return True
        if int(message.author.id) not in allowed_user_ids:
            await message.channel.send(
                "Bobbler is limited to Atlas staff.",
                allowed_mentions=None,
            )
            return True
        attachments = _safe_attachment_names(getattr(message, "attachments", []))
        if parsed.kind == "help" or (not parsed.detail and not attachments):
            await message.channel.send(HELP_TEXT, allowed_mentions=None)
            return True
        if not self.enabled:
            await message.channel.send(UNAVAILABLE_TEXT, allowed_mentions=None)
            return True
        detail = parsed.detail or ", ".join(attachments)
        if len(detail) > MAX_TEXT_CHARACTERS:
            await message.channel.send(
                f"Bobbler notes must be {MAX_TEXT_CHARACTERS:,} characters or fewer.",
                allowed_mentions=None,
            )
            return True
        message_id = str(message.id)
        channel_id = str(message.channel.id)
        worker_discord_id = str(message.author.id)
        if not all(
            DISCORD_ID_PATTERN.fullmatch(value)
            for value in (message_id, channel_id, worker_discord_id)
        ):
            await message.channel.send(UNAVAILABLE_TEXT, allowed_mentions=None)
            return True
        guild = getattr(message, "guild", None)
        guild_id = str(guild.id) if guild is not None else None
        if guild_id is not None and DISCORD_ID_PATTERN.fullmatch(guild_id) is None:
            await message.channel.send(UNAVAILABLE_TEXT, allowed_mentions=None)
            return True
        payload = {
            "event_id": message_id,
            "discord_message_id": message_id,
            "worker_discord_id": worker_discord_id,
            "kind": parsed.kind,
            "message_text": detail,
            "discord_guild_id": guild_id,
            "discord_channel_id": channel_id,
            "attachment_names": attachments,
        }
        try:
            receipt = await asyncio.to_thread(self.submit, payload)
        except BobblerError as exc:
            self.logger.error(
                "Bobbler delivery failed code=%s message_id=%s worker_id=%s",
                exc.code,
                message_id,
                worker_discord_id,
            )
            await message.channel.send(UNAVAILABLE_TEXT, allowed_mentions=None)
            return True
        duplicate_note = " I already had this exact message." if receipt["duplicate"] else ""
        await message.channel.send(
            f"Bobbler priority event `{message_id}` is safely queued on the Atlas Devbox."
            f"{duplicate_note}",
            allowed_mentions=None,
        )
        self.logger.info(
            "Bobbler queued message_id=%s worker_id=%s kind=%s duplicate=%s",
            message_id,
            worker_discord_id,
            parsed.kind,
            receipt["duplicate"],
        )
        return True
