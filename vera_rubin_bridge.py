"""Exact-channel, idempotent transport between Tommy and Rubin Local."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import aiohttp
import discord


TOM_BOT_ID = 1082162256235737138
SCIENCE_CHANNEL_ID = 1017247228684931122
APPROVER_USER_ID = 450847938156167168
APPROVAL_EMOJI = "🫡"
DENIAL_EMOJI = "❌"
APPROVAL_PROMPT = "emjoi here monkey if you agree"
MAX_ARTIFACT_BYTES = 24 * 1024 * 1024
FEEDBACK_EMOJIS = {
    "🔭": "interesting",
    "💤": "routine",
    "🛠️": "artifact",
    "🛠": "artifact",
    "❓": "uncertain",
    "👽": "category:probably_not_aliens",
    "❤️": "beautiful",
    "❤": "beautiful",
    "⏭️": "skip",
    "⏭": "skip",
}


class VeraRubinBridge:
    def __init__(self, logger: Any) -> None:
        self.logger = logger
        self.base_url = os.environ.get(
            "VERA_RUBIN_BRIDGE_URL", "http://127.0.0.1:18094"
        ).rstrip("/")
        self.token_file = Path(
            os.environ.get(
                "VERA_RUBIN_BRIDGE_TOKEN_FILE",
                "/var/lib/multibot/rubin/bridge-token",
            )
        )
        self.state_path = Path(
            os.environ.get(
                "VERA_RUBIN_BRIDGE_STATE",
                "/var/lib/multibot/rubin/bridge.sqlite3",
            )
        )
        self.approval_dir = self.state_path.parent / "approvals"
        self.public_share_origin = os.environ.get(
            "VERA_RUBIN_PUBLIC_SHARE_ORIGIN",
            "https://discorddownloads.atlas3dss.com",
        ).rstrip("/")
        self.approver_user_id = int(
            os.environ.get("VERA_RUBIN_APPROVER_USER_ID", str(APPROVER_USER_ID))
        )
        self.enabled = os.environ.get("VERA_RUBIN_BRIDGE_ENABLED", "0") == "1"
        self._session: aiohttp.ClientSession | None = None
        self._outbox_task: asyncio.Task | None = None
        self._token: str | None = None
        self._validate_configuration()
        if self.enabled:
            self._initialize_state()

    def _validate_configuration(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("Vera Rubin bridge must use a loopback HTTP tunnel")
        public = urlparse(self.public_share_origin)
        if (
            public.scheme != "https"
            or not public.hostname
            or public.username
            or public.password
            or public.query
            or public.fragment
            or public.path not in {"", "/"}
        ):
            raise ValueError("Vera Rubin public-share origin must be a bare HTTPS origin")
        if not self.enabled:
            return
        if not self.token_file.is_file():
            raise ValueError("Vera Rubin bridge token file is missing")
        if self.token_file.stat().st_mode & 0o077:
            raise ValueError("Vera Rubin bridge token file must have mode 0600")
        self._token = self.token_file.read_text(encoding="utf-8").strip()
        if len(self._token) < 32:
            raise ValueError("Vera Rubin bridge token is unexpectedly short")

    def _initialize_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.state_path.parent, 0o700)
        self.approval_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.approval_dir, 0o700)
        with sqlite3.connect(self.state_path) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS deliveries (
                       digest_id TEXT PRIMARY KEY,
                       candidate_id TEXT NOT NULL,
                       message_id TEXT NOT NULL,
                       delivered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                       acknowledged INTEGER NOT NULL DEFAULT 0
                   )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS approvals (
                       approval_id TEXT PRIMARY KEY,
                       dedupe_key TEXT NOT NULL UNIQUE,
                       kind TEXT NOT NULL,
                       digest_id TEXT,
                       candidate_id TEXT,
                       monster_share_id TEXT,
                       public_content TEXT NOT NULL,
                       delivery_marker TEXT NOT NULL,
                       artifact_path TEXT,
                       artifact_sha256 TEXT,
                       filename TEXT,
                       allowed_user_id TEXT,
                       status TEXT NOT NULL,
                       preview_message_id TEXT,
                       prompt_message_id TEXT UNIQUE,
                       public_message_id TEXT,
                       created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                       presented_at TEXT,
                       approved_at TEXT,
                       denied_at TEXT,
                       delivered_at TEXT
                   )"""
            )
            connection.execute(
                """CREATE INDEX IF NOT EXISTS idx_approvals_status_created
                   ON approvals(status, created_at, approval_id)"""
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(approvals)")
            }
            if "monster_share_id" not in columns:
                connection.execute(
                    "ALTER TABLE approvals ADD COLUMN monster_share_id TEXT"
                )
            if "denied_at" not in columns:
                connection.execute("ALTER TABLE approvals ADD COLUMN denied_at TEXT")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS mail_deliveries (
                       alert_id TEXT PRIMARY KEY,
                       message_id TEXT NOT NULL,
                       delivered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                   )"""
            )
            connection.execute(
                """UPDATE approvals SET status='queued'
                   WHERE status='presenting'"""
            )
            connection.commit()
        os.chmod(self.state_path, 0o600)

    async def start(self, bot: discord.Client) -> None:
        if not self.enabled:
            return
        if bot.user is None or bot.user.id != TOM_BOT_ID:
            raise RuntimeError("Vera Rubin bridge refused a non-Tom Discord identity")
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=300, connect=5)
            self._session = aiohttp.ClientSession(timeout=timeout)
        if self._outbox_task is None or self._outbox_task.done():
            self._outbox_task = asyncio.create_task(
                self._outbox_loop(bot), name="tom-vera-rubin-outbox"
            )
        self.logger.info(
            "Tom Vera Rubin bridge active for pinned channel %s.", SCIENCE_CHANNEL_ID
        )

    async def stop(self) -> None:
        if self._outbox_task and not self._outbox_task.done():
            self._outbox_task.cancel()
            try:
                await self._outbox_task
            except asyncio.CancelledError:
                pass
        self._outbox_task = None
        if self._session and not self._session.closed:
            await self._session.close()
        self._session = None

    def _headers(self) -> dict[str, str]:
        if not self._token:
            raise RuntimeError("Vera Rubin bridge is disabled")
        return {
            "Authorization": f"Bearer {self._token}",
            "X-Discord-Bot-ID": str(TOM_BOT_ID),
            "X-Discord-Channel-ID": str(SCIENCE_CHANNEL_ID),
        }

    async def handle_message(self, bot: Any, message: discord.Message) -> bool:
        if not self.enabled or message.channel.id != SCIENCE_CHANNEL_ID:
            return False
        if message.author == bot.user or message.author.id in bot.ai_users:
            return True
        if bot.user is None or bot.user.id != TOM_BOT_ID:
            return True
        is_mentioned = bot.user.mentioned_in(message)
        is_reply = False
        reply_context = None
        if message.reference and message.reference.message_id:
            try:
                referenced = message.reference.resolved
                if referenced is None:
                    referenced = await message.channel.fetch_message(
                        message.reference.message_id
                    )
                is_reply = getattr(getattr(referenced, "author", None), "id", None) == TOM_BOT_ID
                if is_reply:
                    reply_context = str(getattr(referenced, "content", ""))[:1000]
            except discord.HTTPException:
                is_reply = False
        if not (is_mentioned or is_reply):
            return False
        content = message.content or ""
        content = content.replace(f"<@{TOM_BOT_ID}>", "").replace(
            f"<@!{TOM_BOT_ID}>", ""
        )
        content = re.sub(r"\s+", " ", content).strip()[:2000]
        if not content:
            await self._queue_and_present(
                bot,
                dedupe_key=f"science-message:{message.id}",
                kind="science_chat",
                public_content=(
                    f"{message.author.mention} Ask me something about the current Rubin crawl."
                ),
                allowed_user_id=str(message.author.id),
            )
            return True
        try:
            response = await self._request_json(
                "POST",
                "/internal/tom/chat",
                json_body={
                    "message": content,
                    "user_id": str(message.author.id),
                    "reply_context": reply_context,
                },
            )
            answer = str(response.get("response") or "").strip()[:1800]
            if not answer:
                raise RuntimeError("empty science response")
            await self._queue_and_present(
                bot,
                dedupe_key=f"science-message:{message.id}",
                kind="science_chat",
                public_content=f"{message.author.mention} {answer}",
                allowed_user_id=str(message.author.id),
            )
        except Exception:
            self.logger.warning(
                "Tom Vera Rubin science turn unavailable for message %s.", message.id
            )
            await self._queue_and_present(
                bot,
                dedupe_key=f"science-message:{message.id}",
                kind="science_chat",
                public_content=(
                    f"{message.author.mention} My local 27B science brain is outside its "
                    "guarded compute window right now. I kept this out of Grok; try me "
                    "during the next observatory window."
                ),
                allowed_user_id=str(message.author.id),
            )
        return True

    async def handle_reaction(self, bot: Any, payload: discord.RawReactionActionEvent) -> bool:
        if not self.enabled:
            return False
        approval = self._approval_for_prompt(str(payload.message_id))
        if approval is not None:
            if (
                payload.user_id == self.approver_user_id
                and str(payload.emoji) == DENIAL_EMOJI
                and self._mark_denied(approval["approval_id"])
            ):
                self.logger.info(
                    "Tom Rubin post %s denied by the pinned DM approver.",
                    approval["approval_id"],
                )
                try:
                    await self._present_next(bot)
                except discord.Forbidden:
                    self.logger.warning(
                        "Tom cannot present the next Rubin approval by DM."
                    )
                except Exception as exc:
                    self.logger.warning(
                        "Tom could not present the next Rubin approval (%s).",
                        type(exc).__name__,
                    )
                return True
            if (
                payload.user_id == self.approver_user_id
                and str(payload.emoji) == APPROVAL_EMOJI
                and self._mark_approved(approval["approval_id"])
            ):
                self.logger.info(
                    "Tom Rubin post %s approved by the pinned DM approver.",
                    approval["approval_id"],
                )
                try:
                    delivered = await self._deliver_approved(bot)
                    if delivered:
                        await self._present_next(bot)
                except discord.Forbidden:
                    self.logger.warning(
                        "Approved Tom Rubin post is waiting for access to channel %s.",
                        SCIENCE_CHANNEL_ID,
                    )
                except Exception as exc:
                    self.logger.warning(
                        "Approved Tom Rubin post delivery failed (%s); it remains queued.",
                        type(exc).__name__,
                    )
            return True
        if (
            payload.channel_id != SCIENCE_CHANNEL_ID
            or payload.user_id == TOM_BOT_ID
        ):
            return False
        label = FEEDBACK_EMOJIS.get(str(payload.emoji))
        if not label:
            return False
        candidate_id = self._candidate_for_message(str(payload.message_id))
        if not candidate_id:
            return False
        try:
            await self._request_json(
                "POST",
                "/internal/tom/feedback",
                json_body={
                    "candidate_id": candidate_id,
                    "user_id": str(payload.user_id),
                    "label": label,
                    "note": f"Discord reaction {payload.emoji}",
                },
            )
            self.logger.info(
                "Recorded Rubin feedback label %s for candidate %s.", label, candidate_id
            )
        except Exception:
            self.logger.warning(
                "Could not record Rubin reaction feedback for message %s.", payload.message_id
            )
        return True

    async def _outbox_loop(self, bot: discord.Client) -> None:
        await bot.wait_until_ready()
        try:
            await self._ensure_active_denial_control(bot)
        except Exception as exc:
            self.logger.warning(
                "Tom could not restore the active Rubin denial control (%s).",
                type(exc).__name__,
            )
        forbidden_failures = 0
        while not bot.is_closed():
            delay = 45
            try:
                delivered = await self._deliver_approved(bot)
                if delivered:
                    await self._present_next(bot)
                await self._ingest_next_mail_alert(bot)
                await self._ingest_next_monster()
                await self._ingest_next_digest()
                await self._present_next(bot)
                forbidden_failures = 0
            except asyncio.CancelledError:
                raise
            except discord.Forbidden:
                forbidden_failures += 1
                delay = 120
                if forbidden_failures == 1 or forbidden_failures % 30 == 0:
                    self.logger.warning(
                        "Tom cannot access pinned science channel %s; delivery remains queued.",
                        SCIENCE_CHANNEL_ID,
                    )
            except Exception as exc:
                self.logger.warning(
                    "Tom Vera Rubin outbox poll failed (%s).", type(exc).__name__
                )
            await asyncio.sleep(delay)

    async def _ensure_active_denial_control(self, bot: discord.Client) -> bool:
        approval = self._oldest_approval("awaiting_approval")
        if approval is None or not approval["prompt_message_id"]:
            return False
        user = bot.get_user(self.approver_user_id)
        if user is None:
            user = await bot.fetch_user(self.approver_user_id)
        if user.id != self.approver_user_id:
            raise RuntimeError("Discord returned the wrong DM approver identity")
        dm = user.dm_channel or await user.create_dm()
        prompt = await dm.fetch_message(int(approval["prompt_message_id"]))
        if prompt.author.id != TOM_BOT_ID or prompt.content != APPROVAL_PROMPT:
            raise RuntimeError("active Rubin approval prompt identity changed")
        await prompt.add_reaction(DENIAL_EMOJI)
        self.logger.info("Tom restored the active Rubin denial control.")
        return True

    async def _ingest_next_mail_alert(self, bot: discord.Client) -> None:
        status, payload = await self._request("GET", "/internal/tom/mail/next")
        if status == 204:
            return
        if status != 200:
            raise RuntimeError(f"mail alert endpoint returned HTTP {status}")
        value = json.loads(payload.decode("utf-8"))
        if int(value.get("required_bot_id", 0)) != TOM_BOT_ID:
            raise RuntimeError("mail alert bot identity mismatch")
        if int(value.get("required_user_id", 0)) != self.approver_user_id:
            raise RuntimeError("mail alert recipient identity mismatch")
        if value.get("privacy") != "headers_only_no_body_no_attachments":
            raise RuntimeError("mail alert crossed its metadata-only privacy boundary")
        alert = value["alert"]
        alert_id = str(alert["id"])
        if not re.fullmatch(r"[0-9a-fA-F]{64}", alert_id):
            raise RuntimeError("mail alert identifier is invalid")
        prior_message_id = self._mail_delivery(alert_id)
        if prior_message_id:
            await self._ack_mail(alert_id, prior_message_id)
            return

        user = bot.get_user(self.approver_user_id)
        if user is None:
            user = await bot.fetch_user(self.approver_user_id)
        if user.id != self.approver_user_id:
            raise RuntimeError("Discord returned the wrong Gmail-alert recipient")
        dm = user.dm_channel or await user.create_dm()
        marker = f"rubin-mail-alert:{alert_id}"
        async for prior in dm.history(limit=50):
            if getattr(getattr(prior, "author", None), "id", None) == TOM_BOT_ID and marker in (
                prior.content or ""
            ):
                self._record_mail_delivery(alert_id, str(prior.id))
                await self._ack_mail(alert_id, str(prior.id))
                return

        sender = re.sub(r"\s+", " ", str(alert.get("sender") or "unknown sender"))[:320]
        subject = re.sub(r"\s+", " ", str(alert.get("subject") or "(no subject)"))[:500]
        message_date = re.sub(r"\s+", " ", str(alert.get("message_date") or ""))[:160]
        content = (
            "📬 **Rubin access watch:** I found a likely approval/activation email.\n"
            f"**From:** {sender}\n**Subject:** {subject}\n"
            f"**Message date:** {message_date or 'not supplied'}\n"
            "I inspected headers only—never the body or attachments. Please open Gmail directly.\n"
            f"||{marker}||"
        )[:1900]
        sent = await dm.send(content, allowed_mentions=discord.AllowedMentions.none())
        self._record_mail_delivery(alert_id, str(sent.id))
        await self._ack_mail(alert_id, str(sent.id))
        self.logger.info("Tom delivered one metadata-only Rubin Gmail alert by DM.")

    async def _ingest_next_digest(self) -> None:
        status, item = await self._request("GET", "/internal/tom/outbox/next")
        if status == 204:
            return
        if status != 200:
            raise RuntimeError(f"outbox returned HTTP {status}")
        value = json.loads(item.decode("utf-8"))
        if int(value.get("required_bot_id", 0)) != TOM_BOT_ID:
            raise RuntimeError("outbox bot identity mismatch")
        if int(value.get("required_channel_id", 0)) != SCIENCE_CHANNEL_ID:
            raise RuntimeError("outbox channel identity mismatch")
        digest = value["digest"]
        artifact = value["artifact"]
        digest_id = str(digest["id"])
        candidate_id = str(artifact["candidate_id"])
        existing = self._delivery(digest_id)
        if existing:
            await self._ack(digest_id, existing[1])
            self._mark_acknowledged(digest_id)
            return
        existing_approval = self._approval_for_dedupe(f"digest:{digest_id}")
        if existing_approval is not None:
            if (
                existing_approval["status"] == "delivered"
                and existing_approval["public_message_id"]
            ):
                await self._ack(digest_id, existing_approval["public_message_id"])
            return
        marker = str(value["delivery_marker"])
        artifact_status, payload = await self._request("GET", str(artifact["url"]))
        if artifact_status != 200 or not payload or len(payload) > MAX_ARTIFACT_BYTES:
            raise RuntimeError("outbox artifact failed bounded download")
        if hashlib.sha256(payload).hexdigest() != artifact["sha256"]:
            raise RuntimeError("outbox artifact hash mismatch")
        content_type = str(artifact.get("content_type") or "")
        filename = str(artifact.get("filename") or "")
        if content_type not in {"image/png", "image/gif"}:
            raise RuntimeError("outbox artifact content type is not allowed")
        expected_extension = ".gif" if content_type == "image/gif" else ".png"
        if (
            not filename.endswith(expected_extension)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,180}", filename)
        ):
            raise RuntimeError("outbox artifact filename is invalid")
        origin = str(artifact["origin"])
        origin_label = (
            "SIMULATION — not Rubin sky data"
            if origin == "simulation"
            else "Rubin DP2 render — candidate, not discovery"
        )
        content = (
            f"**{str(digest['title'])[:180]}**\n{str(digest['body'])[:1300]}\n\n"
            f"`{origin_label}` · **{str(artifact['target_name'])[:100]}**\n"
            f"||{marker}||"
        )[:1900]
        self._queue_public_post(
            dedupe_key=f"digest:{digest_id}",
            kind="digest",
            public_content=content,
            delivery_marker=marker,
            digest_id=digest_id,
            candidate_id=candidate_id,
            artifact_payload=payload,
            artifact_sha256=str(artifact["sha256"]),
            filename=filename,
        )

    async def _ingest_next_monster(self) -> None:
        status, item = await self._request("GET", "/internal/tom/monster/next")
        if status == 204:
            return
        if status != 200:
            raise RuntimeError(f"monthly share outbox returned HTTP {status}")
        value = json.loads(item.decode("utf-8"))
        if value.get("schema_version") != "rubin-local.tom-monster-outbox.v1":
            raise RuntimeError("monthly share schema mismatch")
        if int(value.get("required_bot_id", 0)) != TOM_BOT_ID:
            raise RuntimeError("monthly share bot identity mismatch")
        if int(value.get("required_channel_id", 0)) != SCIENCE_CHANNEL_ID:
            raise RuntimeError("monthly share channel identity mismatch")
        if value.get("claim_boundary") != "procedural_simulation_not_sky_data":
            raise RuntimeError("monthly share crossed its simulation claim boundary")
        share = value.get("share")
        if not isinstance(share, dict):
            raise RuntimeError("monthly share payload is invalid")
        share_id = str(share.get("id") or "")
        product_id = str(share.get("product_id") or "")
        if not re.fullmatch(r"[0-9a-fA-F]{32}", share_id):
            raise RuntimeError("monthly share identifier is invalid")
        if not re.fullmatch(r"[A-Za-z0-9-]{1,80}", product_id):
            raise RuntimeError("monthly product identifier is invalid")
        if share.get("origin") != "simulation" or share.get("status") != "active":
            raise RuntimeError("monthly share origin or state is invalid")
        if share.get("publication_status") != "pending":
            raise RuntimeError("monthly share is not pending publication")
        width = int(share.get("width", 0))
        height = int(share.get("height", 0))
        logical_pixels = int(share.get("logical_pixels", 0))
        tile_size = int(share.get("tile_size", 0))
        tile_count = int(value.get("expected_tile_count", 0))
        if (
            width < 1024
            or height < 768
            or width * height != logical_pixels
            or logical_pixels > 2_000_000_000
            or tile_size not in {256, 512, 1024}
            or tile_count < 1
            or tile_count > 100_000
        ):
            raise RuntimeError("monthly share dimensions or tile count are invalid")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(share.get("manifest_sha256") or "")):
            raise RuntimeError("monthly share manifest hash is invalid")
        public_url = self._validate_monster_url(str(value.get("public_url") or ""), share_id)
        if str(value.get("poster_url") or "") != f"{public_url}/poster":
            raise RuntimeError("monthly share poster URL is invalid")
        marker = str(value.get("delivery_marker") or "")
        if marker != f"rubin-monster:{share_id}":
            raise RuntimeError("monthly share delivery marker is invalid")
        existing = self._approval_for_dedupe(f"monster:{share_id}")
        if existing is not None:
            if existing["status"] == "delivered" and existing["public_message_id"]:
                await self._ack_monster(share_id, existing["public_message_id"])
            return
        target_name = re.sub(r"\s+", " ", str(share.get("target_name") or "Local Group"))[:100]
        billions = logical_pixels / 1_000_000_000
        content = (
            f"🌌 **Monthly Mondo Deep Field · {target_name}**\n"
            f"[{width:,} × {height:,} interactive image]({public_url}) · "
            f"{billions:.3f} billion pixels · {tile_count:,} hash-verified tiles\n\n"
            "Pan and zoom in the browser; Tom uploads no giant file to Discord.\n"
            "`SIMULATION — not Rubin sky data — not a discovery`\n"
            f"||{marker}||"
        )[:1900]
        self._queue_public_post(
            dedupe_key=f"monster:{share_id}",
            kind="monster",
            public_content=content,
            delivery_marker=marker,
            monster_share_id=share_id,
        )

    def _validate_monster_url(self, value: str, share_id: str) -> str:
        parsed = urlparse(value)
        expected = urlparse(self.public_share_origin)
        if (
            parsed.scheme != "https"
            or parsed.hostname != expected.hostname
            or parsed.port != expected.port
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path != f"/rubin-share/{share_id}"
        ):
            raise RuntimeError("monthly share URL escaped its pinned HTTPS origin")
        return value

    async def _deliver_approved(self, bot: discord.Client) -> bool:
        approval = self._oldest_approval("approved")
        if approval is None:
            return False
        channel = bot.get_channel(SCIENCE_CHANNEL_ID)
        if channel is None:
            channel = await bot.fetch_channel(SCIENCE_CHANNEL_ID)
        marker = approval["delivery_marker"]
        async for prior in channel.history(limit=75):
            if prior.author.id == TOM_BOT_ID and marker in (prior.content or ""):
                await self._finish_delivery(approval, str(prior.id))
                return True

        file = None
        artifact_path = approval["artifact_path"]
        if artifact_path:
            path = Path(artifact_path)
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != approval["artifact_sha256"]:
                raise RuntimeError("cached approval artifact hash mismatch")
            file = discord.File(io.BytesIO(payload), filename=approval["filename"])
        allowed_mentions = discord.AllowedMentions.none()
        if approval["allowed_user_id"]:
            allowed_mentions = discord.AllowedMentions(
                users=[discord.Object(id=int(approval["allowed_user_id"]))]
            )
        sent = await channel.send(
            approval["public_content"],
            file=file,
            allowed_mentions=allowed_mentions,
        )
        await self._finish_delivery(approval, str(sent.id))
        self.logger.info(
            "Tom delivered approved Rubin post %s to pinned science channel.",
            approval["approval_id"],
        )
        return True

    async def _queue_and_present(
        self,
        bot: discord.Client,
        *,
        dedupe_key: str,
        kind: str,
        public_content: str,
        allowed_user_id: str | None = None,
    ) -> None:
        self._queue_public_post(
            dedupe_key=dedupe_key,
            kind=kind,
            public_content=public_content,
            allowed_user_id=allowed_user_id,
        )
        await self._present_next(bot)

    def _queue_public_post(
        self,
        *,
        dedupe_key: str,
        kind: str,
        public_content: str,
        delivery_marker: str | None = None,
        digest_id: str | None = None,
        candidate_id: str | None = None,
        monster_share_id: str | None = None,
        artifact_payload: bytes | None = None,
        artifact_sha256: str | None = None,
        filename: str | None = None,
        allowed_user_id: str | None = None,
    ) -> dict[str, Any]:
        existing = self._approval_for_dedupe(dedupe_key)
        if existing is not None:
            return existing
        approval_id = str(uuid4())
        marker = delivery_marker or f"tom-approval:{approval_id}"
        marker_line = f"||{marker}||"
        content = public_content.strip()
        if marker not in content:
            content = f"{content[: 1898 - len(marker_line)]}\n{marker_line}"
        content = content[:1900]
        if not content:
            raise ValueError("Tom approval content cannot be empty")

        artifact_path: Path | None = None
        if artifact_payload is not None:
            if not artifact_sha256 or hashlib.sha256(artifact_payload).hexdigest() != artifact_sha256:
                raise ValueError("Tom approval artifact hash mismatch")
            artifact_path = self.approval_dir / f"{approval_id}.bin"
            self._atomic_write(artifact_path, artifact_payload)

        try:
            with sqlite3.connect(self.state_path) as connection:
                connection.execute(
                    """INSERT INTO approvals
                       (approval_id,dedupe_key,kind,digest_id,candidate_id,monster_share_id,public_content,
                        delivery_marker,artifact_path,artifact_sha256,filename,
                        allowed_user_id,status)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'queued')""",
                    (
                        approval_id,
                        dedupe_key,
                        kind,
                        digest_id,
                        candidate_id,
                        monster_share_id,
                        content,
                        marker,
                        str(artifact_path) if artifact_path else None,
                        artifact_sha256,
                        filename,
                        allowed_user_id,
                    ),
                )
                connection.commit()
        except sqlite3.IntegrityError:
            if artifact_path is not None:
                artifact_path.unlink(missing_ok=True)
            existing = self._approval_for_dedupe(dedupe_key)
            if existing is None:
                raise
            return existing
        queued = self._approval_for_dedupe(dedupe_key)
        if queued is None:
            raise RuntimeError("queued Tom approval could not be reloaded")
        return queued

    async def _present_next(self, bot: discord.Client) -> bool:
        approval = self._claim_next_for_presentation()
        if approval is None:
            return False
        try:
            user = bot.get_user(self.approver_user_id)
            if user is None:
                user = await bot.fetch_user(self.approver_user_id)
            if user.id != self.approver_user_id:
                raise RuntimeError("Discord returned the wrong DM approver identity")
            dm = user.dm_channel or await user.create_dm()
            await dm.send(
                "PRIVATE PREVIEW — Tom will not post this to #science-chat until you "
                "approve it. React with ❌ on the final prompt to deny this item and "
                "show the next item.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            kwargs: dict[str, Any] = {
                "allowed_mentions": discord.AllowedMentions.none(),
            }
            if approval["artifact_path"]:
                path = Path(approval["artifact_path"])
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != approval["artifact_sha256"]:
                    raise RuntimeError("cached approval preview hash mismatch")
                kwargs["file"] = discord.File(
                    io.BytesIO(payload), filename=approval["filename"]
                )
            preview = await dm.send(approval["public_content"], **kwargs)
            prompt = await dm.send(
                APPROVAL_PROMPT,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            self._mark_presented(
                approval["approval_id"], str(preview.id), str(prompt.id)
            )
            try:
                await prompt.add_reaction(DENIAL_EMOJI)
            except discord.HTTPException as exc:
                self.logger.warning(
                    "Tom could not add the Rubin denial control (%s).",
                    type(exc).__name__,
                )
            self.logger.info(
                "Tom sent private approval preview %s to the pinned approver.",
                approval["approval_id"],
            )
            return True
        except Exception:
            self._reset_presentation(approval["approval_id"])
            raise

    async def _finish_delivery(
        self, approval: dict[str, Any], message_id: str
    ) -> None:
        if approval["digest_id"] and approval["candidate_id"]:
            self._record_delivery(
                approval["digest_id"], approval["candidate_id"], message_id
            )
            await self._ack(approval["digest_id"], message_id)
            self._mark_acknowledged(approval["digest_id"])
        if approval["monster_share_id"]:
            await self._ack_monster(approval["monster_share_id"], message_id)
        self._mark_delivered(approval["approval_id"], message_id)
        if approval["artifact_path"]:
            Path(approval["artifact_path"]).unlink(missing_ok=True)

    async def _ack(self, digest_id: str, message_id: str) -> None:
        status, _ = await self._request(
            "POST",
            f"/internal/tom/outbox/{digest_id}/ack",
            json_body={"message_id": message_id},
        )
        if status not in {204, 404}:
            raise RuntimeError(f"digest acknowledgment returned HTTP {status}")

    async def _ack_mail(self, alert_id: str, message_id: str) -> None:
        status, _ = await self._request(
            "POST",
            f"/internal/tom/mail/{alert_id}/ack",
            json_body={"message_id": message_id},
        )
        if status not in {204, 404}:
            raise RuntimeError(f"mail acknowledgment returned HTTP {status}")

    async def _ack_monster(self, share_id: str, message_id: str) -> None:
        status, _ = await self._request(
            "POST",
            f"/internal/tom/monster/{share_id}/ack",
            json_body={"message_id": message_id},
        )
        if status not in {204, 404}:
            raise RuntimeError(f"monthly share acknowledgment returned HTTP {status}")

    async def _request_json(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        status, payload = await self._request(method, path, json_body=json_body)
        if status != 200:
            raise RuntimeError(f"bridge returned HTTP {status}")
        value = json.loads(payload.decode("utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError("bridge response was not an object")
        return value

    async def _request(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> tuple[int, bytes]:
        if self._session is None or self._session.closed:
            raise RuntimeError("bridge HTTP session is unavailable")
        async with self._session.request(
            method,
            f"{self.base_url}{path}",
            headers=self._headers(),
            json=json_body,
        ) as response:
            payload = await response.read()
            if len(payload) > MAX_ARTIFACT_BYTES:
                raise RuntimeError("bridge response exceeded size limit")
            return response.status, payload

    def _approval_for_dedupe(self, dedupe_key: str) -> dict[str, Any] | None:
        return self._approval_row(
            "SELECT * FROM approvals WHERE dedupe_key=?", (dedupe_key,)
        )

    def _approval_for_prompt(self, message_id: str) -> dict[str, Any] | None:
        return self._approval_row(
            "SELECT * FROM approvals WHERE prompt_message_id=?", (message_id,)
        )

    def _oldest_approval(self, status: str) -> dict[str, Any] | None:
        return self._approval_row(
            """SELECT * FROM approvals WHERE status=?
               ORDER BY created_at, rowid LIMIT 1""",
            (status,),
        )

    def _approval_row(
        self, query: str, params: tuple[Any, ...]
    ) -> dict[str, Any] | None:
        with sqlite3.connect(self.state_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(query, params).fetchone()
        return dict(row) if row is not None else None

    def _claim_next_for_presentation(self) -> dict[str, Any] | None:
        with sqlite3.connect(self.state_path) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute(
                """SELECT 1 FROM approvals
                   WHERE status IN ('presenting','awaiting_approval','approved') LIMIT 1"""
            ).fetchone()
            if active is not None:
                connection.commit()
                return None
            row = connection.execute(
                """SELECT * FROM approvals WHERE status='queued'
                   ORDER BY created_at, rowid LIMIT 1"""
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                "UPDATE approvals SET status='presenting' WHERE approval_id=?",
                (row["approval_id"],),
            )
            connection.commit()
            value = dict(row)
            value["status"] = "presenting"
            return value

    def _mark_presented(
        self, approval_id: str, preview_message_id: str, prompt_message_id: str
    ) -> None:
        with sqlite3.connect(self.state_path) as connection:
            cursor = connection.execute(
                """UPDATE approvals
                   SET status='awaiting_approval', preview_message_id=?,
                       prompt_message_id=?, presented_at=CURRENT_TIMESTAMP
                   WHERE approval_id=? AND status='presenting'""",
                (preview_message_id, prompt_message_id, approval_id),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise RuntimeError("Tom approval presentation state changed unexpectedly")

    def _reset_presentation(self, approval_id: str) -> None:
        with sqlite3.connect(self.state_path) as connection:
            connection.execute(
                """UPDATE approvals SET status='queued'
                   WHERE approval_id=? AND status='presenting'""",
                (approval_id,),
            )
            connection.commit()

    def _mark_approved(self, approval_id: str) -> bool:
        with sqlite3.connect(self.state_path) as connection:
            cursor = connection.execute(
                """UPDATE approvals SET status='approved', approved_at=CURRENT_TIMESTAMP
                   WHERE approval_id=? AND status='awaiting_approval'""",
                (approval_id,),
            )
            connection.commit()
        return cursor.rowcount == 1

    def _mark_denied(self, approval_id: str) -> bool:
        with sqlite3.connect(self.state_path) as connection:
            cursor = connection.execute(
                """UPDATE approvals SET status='denied', denied_at=CURRENT_TIMESTAMP
                   WHERE approval_id=? AND status='awaiting_approval'""",
                (approval_id,),
            )
            connection.commit()
        return cursor.rowcount == 1

    def _mark_delivered(self, approval_id: str, message_id: str) -> None:
        with sqlite3.connect(self.state_path) as connection:
            cursor = connection.execute(
                """UPDATE approvals
                   SET status='delivered', public_message_id=?, delivered_at=CURRENT_TIMESTAMP
                   WHERE approval_id=? AND status='approved'""",
                (message_id, approval_id),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise RuntimeError("Tom approval delivery state changed unexpectedly")

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                os.chmod(temporary, 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _delivery(self, digest_id: str) -> tuple[str, str, int] | None:
        with sqlite3.connect(self.state_path) as connection:
            return connection.execute(
                "SELECT candidate_id, message_id, acknowledged FROM deliveries WHERE digest_id=?",
                (digest_id,),
            ).fetchone()

    def _candidate_for_message(self, message_id: str) -> str | None:
        with sqlite3.connect(self.state_path) as connection:
            row = connection.execute(
                "SELECT candidate_id FROM deliveries WHERE message_id=?", (message_id,)
            ).fetchone()
        return str(row[0]) if row else None

    def _record_delivery(self, digest_id: str, candidate_id: str, message_id: str) -> None:
        with sqlite3.connect(self.state_path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO deliveries (digest_id,candidate_id,message_id,acknowledged) VALUES (?,?,?,0)",
                (digest_id, candidate_id, message_id),
            )
            connection.commit()

    def _mark_acknowledged(self, digest_id: str) -> None:
        with sqlite3.connect(self.state_path) as connection:
            connection.execute(
                "UPDATE deliveries SET acknowledged=1 WHERE digest_id=?", (digest_id,)
            )
            connection.commit()

    def _mail_delivery(self, alert_id: str) -> str | None:
        with sqlite3.connect(self.state_path) as connection:
            row = connection.execute(
                "SELECT message_id FROM mail_deliveries WHERE alert_id=?", (alert_id,)
            ).fetchone()
        return str(row[0]) if row else None

    def _record_mail_delivery(self, alert_id: str, message_id: str) -> None:
        with sqlite3.connect(self.state_path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO mail_deliveries (alert_id,message_id) VALUES (?,?)",
                (alert_id, message_id),
            )
            connection.commit()
