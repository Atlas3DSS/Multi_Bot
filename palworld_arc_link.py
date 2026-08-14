"""Arc-only Palworld DM route for Bob.

This module is deliberately independent from Bob's normal intake and history.
It exposes a tiny command grammar to a private game-host service and keeps the
conversational path scoped to Palworld.  The model cannot invoke transfer,
sync, delivery, or host tools.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
from urllib.parse import urlsplit

import aiohttp
import discord
from openai import AsyncOpenAI

from game_server_control import GameServerController, GameServerResult


ARC_DISCORD_ID = 373957009617453057
COMMANDS = {
    "!palworld",
    "!palworld help",
    "!transfer",
    "!sync",
    "!packages",
    "!steam_update",
}
MAX_HISTORY_MESSAGES = 16
MAX_DISCORD_MESSAGE = 1900
POLL_SECONDS = 30

SYSTEM_PROMPT = """You are Arc's private Palworld support assistant inside Bob.
This conversation is exclusively about Palworld: gameplay, server operations,
mods, save migration, patches, troubleshooting, and packages Arc may need.
Politely redirect unrelated requests to normal Bob after Arc runs !palworld to
turn this mode off. Never claim you transferred, synchronized, restarted,
uploaded, installed, or delivered anything; those are deterministic commands
outside this model. Never ask for passwords, API keys, Discord tokens, SSH
keys, or filesystem credentials. Keep answers concise and practical for a
Discord DM. When current facts matter, use web search and distinguish verified
facts from suggestions."""

FAQ = """Arc — your private Palworld link through Bob is ready.

`!palworld` turns private Palworld mode on or off. Use it in this DM. While it is ON, every DM here bypasses Bob's normal campaign, tax, history, attachment, and general-chat routes and stays in a separate Palworld conversation.

`!transfer` makes a clean snapshot of the current multiplayer world, converts your dedicated-player identity into the local-host identity, and sends you a private download. It briefly saves/stops the server for consistency, then starts it again. In the download: first create an empty Palworld local world, fully close Palworld, then run `Install-Arc-Palworld.ps1`. The installer backs up the destination before replacing it. Steam Cloud can restore an older save, so leave it disabled until you confirm the copied world opens correctly.

When you want your local progress back on multiplayer, fully close Palworld and run `Export-Arc-Palworld.ps1`. Do not rename or edit the resulting ZIP. Attach that one ZIP here with `!sync`. Bob validates its transfer marker and contents before the multiplayer server is touched. Sync makes a cold server backup, installs the converted candidate, restarts Palworld, and rolls back automatically if startup verification fails.

`!packages` checks packages queued specifically for you. Future Palworld packages can also arrive automatically in this DM. Download links are unguessable and sent only here, but anyone you give a link to can download it, so do not repost them.

`!steam_update` safely handles a new Palworld dedicated-server patch. Bob serializes the maintenance request, makes a cold save backup, stops Palworld if it is running, downloads and validates the Steam dedicated-server app, restores the server's prior running state, waits for readiness, and reports only verified success. If SteamCMD fails, the updater deliberately leaves a potentially partial install stopped instead of launching it.

Only your Discord account is authorized—even the server owner cannot use these commands. `!steam_update` works whether private Palworld mode is on or off. Existing `!server`, `!reboot`, and `!deny` remain separate operator commands. Bob routes these commands before private Palworld and MMF modes, so you do not need to change modes first. You can also ask Bob to restart, check, or cancel a restart for the Palworld server in plain language. Run `!palworld help` to show this guide again. If PowerShell, Steam Cloud, or a save check fails, stop and tell me the exact safe error message before retrying."""


def _chunks(text: str, limit: int = MAX_DISCORD_MESSAGE) -> list[str]:
    value = text.strip()
    if not value:
        return []
    chunks: list[str] = []
    while len(value) > limit:
        split_at = value.rfind("\n", 0, limit)
        if split_at < limit // 2:
            split_at = value.rfind(" ", 0, limit)
        if split_at < limit // 2:
            split_at = limit
        chunks.append(value[:split_at].rstrip())
        value = value[split_at:].lstrip()
    if value:
        chunks.append(value)
    return chunks


def _safe_download_url(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 2048:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if (
        parsed.scheme != "https"
        or parsed.hostname != "discorddownloads.atlas3dss.com"
        or parsed.port not in {None, 443}
        or parsed.username
        or parsed.password
        or parsed.fragment
        or not parsed.path.startswith("/palworld-files/")
    ):
        return None
    return value


def _safe_discord_attachment(attachment: Any) -> dict[str, Any] | None:
    filename = str(getattr(attachment, "filename", ""))
    url = str(getattr(attachment, "url", ""))
    size = getattr(attachment, "size", None)
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,127}\.zip", filename, re.I)
        or not isinstance(size, int)
        or not 1 <= size <= 256 * 1024 * 1024
    ):
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if (
        parsed.scheme != "https"
        or parsed.hostname not in {"cdn.discordapp.com", "media.discordapp.net"}
        or parsed.port not in {None, 443}
        or parsed.username
        or parsed.password
        or parsed.fragment
    ):
        return None
    return {"filename": filename, "url": url, "size": size}


@dataclass(frozen=True)
class LinkResult:
    status: str
    message: str


class PalworldArcLink:
    """Fail-closed Arc-only Discord route and private service client."""

    def __init__(
        self,
        *,
        state_dir: Path,
        service_url: str,
        service_token: str,
        model: str,
        logger: logging.Logger,
        game_server_controller: GameServerController | None = None,
    ):
        self.state_dir = state_dir
        self.database_path = state_dir / "arc-link.sqlite3"
        self.service_url = service_url.rstrip("/")
        self.service_token = service_token
        self.model = model
        self.logger = logger
        self.game_server_controller = game_server_controller
        self.client = AsyncOpenAI()
        self._database_lock = asyncio.Lock()
        self._command_lock = asyncio.Lock()
        self.delivery_task: asyncio.Task | None = None
        self.bot: Any | None = None
        self._started = False
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._initialize_database()

    @classmethod
    def from_environment(
        cls,
        logger: logging.Logger,
        *,
        game_server_controller: GameServerController | None = None,
    ) -> "PalworldArcLink":
        token_path = Path(
            os.environ.get(
                "PALWORLD_ARC_SERVICE_TOKEN_FILE",
                "/etc/multibot/palworld-arc-link.token",
            )
        )
        try:
            token = token_path.read_text(encoding="ascii").strip()
        except OSError:
            token = ""
        return cls(
            state_dir=Path(
                os.environ.get(
                    "PALWORLD_ARC_STATE_DIR",
                    "/var/lib/multibot/palworld-arc-link",
                )
            ),
            service_url=os.environ.get(
                "PALWORLD_ARC_SERVICE_URL", "http://127.0.0.1:18093"
            ),
            service_token=token,
            model=os.environ.get(
                "PALWORLD_ARC_MODEL",
                os.environ.get("BOB_RESPONSE_MODEL", "gpt-5.5"),
            ),
            logger=logger,
            game_server_controller=game_server_controller,
        )

    @property
    def configured(self) -> bool:
        return bool(
            re.fullmatch(r"[A-Za-z0-9_-]{32,256}", self.service_token)
            and self.service_url == "http://127.0.0.1:18093"
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize_database(self) -> None:
        with self._connect() as database:
            database.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    async def _setting(self, key: str, default: str = "") -> str:
        def read() -> str:
            with self._connect() as database:
                row = database.execute(
                    "SELECT value FROM settings WHERE key = ?", (key,)
                ).fetchone()
                return str(row[0]) if row else default

        async with self._database_lock:
            return await asyncio.to_thread(read)

    async def _set_setting(self, key: str, value: str) -> None:
        def write() -> None:
            with self._connect() as database:
                database.execute(
                    "INSERT INTO settings(key,value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, value),
                )

        async with self._database_lock:
            await asyncio.to_thread(write)

    async def mode_enabled(self) -> bool:
        return await self._setting("mode", "off") == "on"

    async def toggle_mode(self) -> bool:
        enabled = not await self.mode_enabled()
        await self._set_setting("mode", "on" if enabled else "off")
        return enabled

    async def _history(self) -> list[dict[str, str]]:
        def read() -> list[dict[str, str]]:
            with self._connect() as database:
                rows = database.execute(
                    "SELECT role,content FROM conversation ORDER BY id DESC LIMIT ?",
                    (MAX_HISTORY_MESSAGES,),
                ).fetchall()
            return [
                {"role": str(role), "content": str(content)}
                for role, content in reversed(rows)
            ]

        async with self._database_lock:
            return await asyncio.to_thread(read)

    async def _append_history(self, role: str, content: str) -> None:
        value = content.strip()[:12000]
        if not value:
            return

        def write() -> None:
            with self._connect() as database:
                database.execute(
                    "INSERT INTO conversation(role,content) VALUES(?,?)",
                    (role, value),
                )
                database.execute(
                    "DELETE FROM conversation WHERE id NOT IN "
                    "(SELECT id FROM conversation ORDER BY id DESC LIMIT 64)"
                )

        async with self._database_lock:
            await asyncio.to_thread(write)

    async def _post(self, path: str, payload: dict[str, Any], timeout: int) -> dict:
        if not self.configured:
            raise RuntimeError("service_not_configured")
        headers = {
            "Authorization": f"Bearer {self.service_token}",
            "Content-Type": "application/json",
        }
        client_timeout = aiohttp.ClientTimeout(total=timeout, connect=10)
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(
                f"{self.service_url}{path}", headers=headers, json=payload
            ) as response:
                body = await response.read()
                if response.status not in {200, 201} or len(body) > 64 * 1024:
                    raise RuntimeError(f"service_status_{response.status}")
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("service_response_invalid") from exc
        if not isinstance(value, dict):
            raise RuntimeError("service_response_invalid")
        return value

    async def _run_transfer(self) -> LinkResult:
        value = await self._post(
            "/api/transfer", {"requested_by": str(ARC_DISCORD_ID)}, 1200
        )
        url = _safe_download_url(value.get("url"))
        filename = value.get("filename")
        if (
            value.get("status") != "ready"
            or url is None
            or not isinstance(filename, str)
            or not filename.endswith(".zip")
        ):
            raise RuntimeError("transfer_response_invalid")
        return LinkResult(
            "ready",
            f"Your clean multiplayer → local package is ready: `{filename}`\n{url}\n"
            "Download it, extract it, and follow `README-FIRST.txt`. The server is back online.",
        )

    async def _run_sync(self, message: Any) -> LinkResult:
        attachments = list(getattr(message, "attachments", []))
        if len(attachments) != 1:
            return LinkResult(
                "rejected",
                "Attach exactly one ZIP made by `Export-Arc-Palworld.ps1` to the same `!sync` message.",
            )
        attachment = _safe_discord_attachment(attachments[0])
        if attachment is None:
            return LinkResult(
                "rejected",
                "That attachment is not an accepted Arc export ZIP (or it exceeds 256 MiB).",
            )
        value = await self._post(
            "/api/sync",
            {
                "requested_by": str(ARC_DISCORD_ID),
                "message_id": str(message.id),
                "attachment": attachment,
            },
            1200,
        )
        if value.get("status") != "synced":
            reason = value.get("reason")
            safe_reason = reason if isinstance(reason, str) and re.fullmatch(r"[a-z0-9_-]{1,64}", reason) else "validation_failed"
            return LinkResult(
                "rejected",
                f"Sync was not applied (`{safe_reason}`). The multiplayer world was left unchanged.",
            )
        backup = value.get("backup_id")
        if not isinstance(backup, str) or not re.fullmatch(r"[0-9TZ-]{10,32}", backup):
            backup = "created"
        return LinkResult(
            "synced",
            f"Your local world is now live on multiplayer. Cold backup: `{backup}`. Palworld passed its startup check.",
        )

    async def _run_steam_update(self) -> LinkResult:
        controller = self.game_server_controller
        if controller is None or not controller.is_configured():
            raise RuntimeError("game_server_control_unavailable")
        result: GameServerResult = await controller.steam_update()
        if result.status == "updated_ready":
            return LinkResult(
                "updated_ready",
                "Palworld's dedicated server was backed up, updated and fully validated through Steam, restarted, and passed its readiness check.",
            )
        if result.status == "updated_pending":
            return LinkResult(
                "updated_pending",
                "The Steam update and validation completed, and Palworld is starting. Give it another minute, then use `!server` after turning private mode off.",
            )
        if result.status == "updated_stopped":
            return LinkResult(
                "updated_stopped",
                "The Steam update and validation completed. Palworld was already stopped, so it remained stopped; turn private mode off and use `!server` when you want it online.",
            )
        if result.status == "blocked":
            return LinkResult(
                "blocked",
                "I left Palworld unchanged because another server-maintenance request is already active. Try `!steam_update` again later.",
            )
        if result.status == "failed":
            return LinkResult(
                "failed",
                "The Steam update did not complete, so I did not claim success. The updater fails closed and may leave Palworld stopped rather than launch a partial install; an operator needs to inspect it.",
            )
        return LinkResult(
            "unavailable",
            "I could not safely verify the update path, so no Steam update was started. Please try later or ask for an operator check.",
        )

    async def _pending(self) -> list[dict[str, str]]:
        value = await self._post(
            "/api/deliveries/pending", {"recipient": str(ARC_DISCORD_ID)}, 30
        )
        raw_items = value.get("deliveries")
        if not isinstance(raw_items, list) or len(raw_items) > 20:
            raise RuntimeError("deliveries_response_invalid")
        result: list[dict[str, str]] = []
        for item in raw_items:
            if not isinstance(item, dict) or set(item) != {"id", "filename", "note", "url"}:
                raise RuntimeError("deliveries_response_invalid")
            delivery_id = item["id"]
            filename = item["filename"]
            note = item["note"]
            url = _safe_download_url(item["url"])
            if (
                not isinstance(delivery_id, str)
                or not re.fullmatch(r"[a-f0-9]{32}", delivery_id)
                or not isinstance(filename, str)
                or len(filename) > 255
                or not isinstance(note, str)
                or len(note) > 1000
                or url is None
            ):
                raise RuntimeError("deliveries_response_invalid")
            result.append({"id": delivery_id, "filename": filename, "note": note, "url": url})
        return result

    async def _ack(self, delivery_id: str) -> None:
        value = await self._post(
            "/api/deliveries/ack",
            {"recipient": str(ARC_DISCORD_ID), "id": delivery_id},
            30,
        )
        if value.get("status") != "acked":
            raise RuntimeError("delivery_ack_invalid")

    async def _deliver_pending(self, bot: Any) -> int:
        deliveries = await self._pending()
        if not deliveries:
            return 0
        user = bot.get_user(ARC_DISCORD_ID) or await bot.fetch_user(ARC_DISCORD_ID)
        delivered = 0
        for item in deliveries:
            note = item["note"].strip()
            text = f"Palworld package for you: `{item['filename']}`\n"
            if note:
                text += f"{note}\n"
            text += item["url"]
            await user.send(text, allowed_mentions=discord.AllowedMentions.none())
            await self._ack(item["id"])
            delivered += 1
        return delivered

    async def _delivery_loop(self, bot: Any) -> None:
        while not bot.is_closed():
            try:
                await self._deliver_pending(bot)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.logger.warning("Arc Palworld package polling recovered from an error.")
            await asyncio.sleep(POLL_SECONDS)

    async def start(self, bot: Any) -> None:
        self.bot = bot
        if not self._started:
            self._started = True
            if await self._setting("faq_sent", "no") != "yes":
                try:
                    user = bot.get_user(ARC_DISCORD_ID) or await bot.fetch_user(ARC_DISCORD_ID)
                    for chunk in _chunks(FAQ):
                        await user.send(chunk, allowed_mentions=discord.AllowedMentions.none())
                    await self._set_setting("faq_sent", "yes")
                    self.logger.info("Bob delivered Arc's Palworld onboarding FAQ.")
                except discord.HTTPException:
                    self.logger.warning("Bob could not deliver Arc's Palworld onboarding FAQ.")
        if self.delivery_task is None or self.delivery_task.done():
            self.delivery_task = asyncio.create_task(
                self._delivery_loop(bot), name="bob-palworld-arc-deliveries"
            )

    async def _chat(self, content: str) -> str:
        content = content.strip()
        if not content:
            return "Palworld mode is on. Send a Palworld question, or use `!palworld help`."
        await self._append_history("user", content)
        history = await self._history()
        response = await self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=history,
            tools=[{"type": "web_search"}],
            reasoning={"effort": "low"},
            text={"verbosity": "low"},
        )
        answer = str(getattr(response, "output_text", "") or "").strip()
        if not answer:
            answer = "I couldn't produce a Palworld answer just now. Please try once more."
        await self._append_history("assistant", answer)
        return answer

    async def handle_message(self, message: Any, *, bot_user_id: int) -> bool:
        """Return True only when this message belongs to the private boundary."""
        content = re.sub(
            rf"<@!?{bot_user_id}>", " ", str(getattr(message, "content", ""))
        )
        normalized = re.sub(r"\s+", " ", content).strip().lower()
        exact_command = normalized in COMMANDS
        is_dm = getattr(message, "guild", None) is None
        is_arc = int(getattr(getattr(message, "author", None), "id", 0)) == ARC_DISCORD_ID

        if exact_command and not is_arc:
            await message.channel.send(
                "That private Palworld link is authorized only for Arc.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return True
        if exact_command and is_arc and not is_dm:
            await message.channel.send(
                "Arc, use that command in Bob's DM so no Palworld save details enter a server channel.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return True
        if not is_arc or not is_dm:
            return False

        enabled = await self.mode_enabled()
        if not exact_command and not enabled:
            return False

        if normalized == "!palworld":
            enabled = await self.toggle_mode()
            await message.channel.send(
                "Private Palworld mode is **ON**. This DM now bypasses Bob's normal flow."
                if enabled
                else "Private Palworld mode is **OFF**. Bob's normal DM flow is restored.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return True
        if normalized == "!palworld help":
            for chunk in _chunks(FAQ):
                await message.channel.send(chunk, allowed_mentions=discord.AllowedMentions.none())
            return True

        if normalized in {"!transfer", "!sync", "!packages", "!steam_update"}:
            async with self._command_lock:
                try:
                    if normalized == "!transfer":
                        status = await message.channel.send(
                            "Building and verifying your multiplayer → local package…",
                            allowed_mentions=discord.AllowedMentions.none(),
                        )
                        result = await self._run_transfer()
                        await status.edit(content=result.message)
                    elif normalized == "!sync":
                        status = await message.channel.send(
                            "Validating your local export before touching multiplayer…",
                            allowed_mentions=discord.AllowedMentions.none(),
                        )
                        result = await self._run_sync(message)
                        await status.edit(content=result.message)
                    elif normalized == "!steam_update":
                        status = await message.channel.send(
                            "Serializing maintenance, backing up Palworld, and applying the Steam update…",
                            allowed_mentions=discord.AllowedMentions.none(),
                        )
                        result = await self._run_steam_update()
                        await status.edit(content=result.message)
                    else:
                        if self.bot is None:
                            raise RuntimeError("discord_client_unavailable")
                        count = await self._deliver_pending(self.bot)
                        await message.channel.send(
                            "No queued Palworld packages." if count == 0 else f"Delivered {count} queued Palworld package(s).",
                            allowed_mentions=discord.AllowedMentions.none(),
                        )
                except Exception:
                    self.logger.exception("Arc Palworld deterministic command failed safely.")
                    await message.channel.send(
                        (
                            "The Steam update could not be verified and Bob did not claim success. Please ask for an operator check."
                            if normalized == "!steam_update"
                            else "That Palworld operation failed safely. No unverified save was applied; please try later or ask for an operator check."
                        ),
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
            return True

        try:
            async with message.channel.typing():
                answer = await self._chat(content)
            for chunk in _chunks(answer):
                await message.channel.send(
                    chunk, allowed_mentions=discord.AllowedMentions.none()
                )
        except Exception:
            self.logger.exception("Arc's private Palworld chat failed safely.")
            await message.channel.send(
                "The private Palworld assistant is temporarily unavailable. Your message did not enter Bob's normal flow.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
        return True
