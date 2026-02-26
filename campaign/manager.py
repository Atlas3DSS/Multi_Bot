"""
Campaign manager for Bob's announcement tracking.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Awaitable

import discord

from campaign.database import CampaignDatabase
from campaign.extraction import ContactExtractor

logger = logging.getLogger(__name__)


class CampaignManager:
    """
    Manages announcement campaigns for Bob.

    Tracks reactions on announcement messages, sends DMs to participants,
    and collects contact information.
    """

    def __init__(
        self,
        campaign_dir: Path,
        allowed_users: dict[int, str],
        get_response: Callable[..., Awaitable[Any]],
        bot_user_id: int | None = None,
    ):
        """
        Initialize the campaign manager.

        Args:
            campaign_dir: Directory to store campaign data
            allowed_users: Dictionary of allowed user IDs to names
            get_response: Bob's response function for generating DM text
            bot_user_id: The bot's Discord user ID (set after bot is ready)
        """
        self.campaign_dir = campaign_dir
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = campaign_dir / "campaigns.json"

        self.allowed_users = allowed_users
        self.get_response = get_response
        self.bot_user_id = bot_user_id

        # Campaign state
        self.campaigns: dict[int, dict[str, Any]] = {}
        self.user_cache: dict[int, set[int]] = {}  # message_id -> set of user_ids
        self.user_to_campaign: dict[int, int] = {}  # user_id -> message_id
        self.locks: dict[int, asyncio.Lock] = {}
        self.registry_lock = asyncio.Lock()
        self.contact_prompted: set[int] = set()

        # Contact extractor
        self._extractor: ContactExtractor | None = None

    def set_bot_user_id(self, user_id: int) -> None:
        """Set the bot's user ID after Discord connection."""
        self.bot_user_id = user_id

    @property
    def extractor(self) -> ContactExtractor:
        """Lazy-initialize the contact extractor."""
        if self._extractor is None:
            async def llm_call(user_input: str, history_text: str, system_prompt: str):
                return await self.get_response(
                    user_input=user_input,
                    history_text=history_text,
                    bob_system_prompt=system_prompt,
                    discord_channel=None
                )
            self._extractor = ContactExtractor(llm_call=llm_call)
        return self._extractor

    def get_lock(self, message_id: int) -> asyncio.Lock:
        """Get or create a lock for a campaign."""
        if message_id not in self.locks:
            self.locks[message_id] = asyncio.Lock()
        return self.locks[message_id]

    async def initialize(self) -> None:
        """Load persisted campaign state from disk."""
        registry_entries = []
        if self.registry_path.exists():
            try:
                registry_text = await asyncio.to_thread(self.registry_path.read_text)
                registry_entries = json.loads(registry_text) or []
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Could not load campaign registry: %s", exc)
                registry_entries = []

        for entry in registry_entries:
            try:
                message_id = int(entry.get("message_id"))
                channel_id = int(entry.get("channel_id"))
                author_id = int(entry.get("author_id", 0))
                db_path = Path(entry.get("db_path", ""))
            except (TypeError, ValueError):
                logger.warning("Skipping malformed campaign registry entry: %s", entry)
                continue

            if not db_path.exists():
                logger.warning(
                    "Skipping campaign %s because DB file %s is missing",
                    message_id,
                    db_path
                )
                continue

            db = CampaignDatabase(db_path)
            await db.ensure_schema()

            participants = await db.load_participants()
            user_set = {participant["user_id"] for participant in participants}

            for participant in participants:
                user_id = participant["user_id"]
                if user_id in self.allowed_users:
                    self.user_to_campaign.pop(user_id, None)
                    continue
                if not participant.get("email") and not participant.get("mmf_username"):
                    self.user_to_campaign[user_id] = message_id

            self.user_cache[message_id] = user_set
            self.campaigns[message_id] = {
                "message_id": message_id,
                "channel_id": channel_id,
                "author_id": author_id,
                "created_at": entry.get("created_at"),
                "db_path": str(db_path),
                "model_name": entry.get("model_name"),
                "content": entry.get("content", "")
            }

        if self.campaigns:
            logger.info("Loaded %d announcement campaign(s).", len(self.campaigns))

    async def persist_registry(self) -> None:
        """Persist campaign metadata to disk."""
        async with self.registry_lock:
            payload = []
            for campaign in self.campaigns.values():
                payload.append({
                    "message_id": int(campaign["message_id"]),
                    "channel_id": int(campaign["channel_id"]),
                    "author_id": int(campaign.get("author_id", 0)),
                    "created_at": campaign.get("created_at"),
                    "db_path": campaign.get("db_path"),
                    "model_name": campaign.get("model_name"),
                    "content": campaign.get("content", "")
                })

            payload.sort(key=lambda item: item.get("created_at") or "")
            serialized = json.dumps(payload, indent=2)
            await asyncio.to_thread(self.registry_path.write_text, serialized)

    def sanitize_content(self, message: discord.Message) -> str:
        """Remove bot mentions and trim whitespace for easier parsing."""
        content = message.content or ""
        if self.bot_user_id:
            mention_variants = {
                f"<@{self.bot_user_id}>",
                f"<@!{self.bot_user_id}>"
            }
            for variant in mention_variants:
                content = content.replace(variant, "")
        return content.strip()

    def _normalize_model_name(self, candidate: str | None) -> str | None:
        """Normalize and validate a model name candidate."""
        if not candidate:
            return None
        cleaned = re.sub(r"[*_`~]", "", candidate).strip(" .,!?:;\"'")
        if not cleaned:
            return None
        seasonal_phrases = {
            "happy halloween",
            "merry christmas",
            "happy holidays",
            "happy new year",
            "happy thanksgiving",
            "happy easter",
            "happy spring",
            "happy summer",
            "happy fall",
            "happy autumn",
            "happy winter"
        }
        if cleaned.lower() in seasonal_phrases:
            return None
        return cleaned

    def extract_model_name(self, content: str) -> str | None:
        """Attempt to identify the model name from the announcement text."""
        if not content:
            return None

        patterns = [
            r'["""](.+?)["""]',
            r"\*\*(.+?)\*\*",
            r"\bmodel(?:\s+name)?\s*[:\-]\s*(.+)",
            r"\bfree\s+model\s*(?:drop|release)?\s*[:\-]\s*(.+)",
            r"\bthe\s+([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,4})\s+model\b",
        ]

        for pattern in patterns:
            match = re.search(pattern, content, flags=re.IGNORECASE)
            if match:
                candidate = match.group(1).strip()
                candidate = re.split(r"[\r\n]", candidate)[0].strip()
                candidate = re.split(r"https?://", candidate)[0].strip()
                normalized = self._normalize_model_name(candidate)
                if normalized:
                    return normalized

        title_candidates = re.findall(
            r"\b([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,4})\b",
            content
        )
        for candidate in title_candidates:
            normalized = self._normalize_model_name(candidate)
            if normalized:
                return normalized

        return None

    async def generate_dm_text(
        self,
        campaign: dict[str, Any],
        reaction_user: discord.abc.User | None = None
    ) -> str:
        """Ask Bob's model to craft a contextual DM for campaign participants."""
        announcement_text = campaign.get("content", "").strip()
        model_name = campaign.get("model_name")
        created_at = campaign.get("created_at")
        username_hint = ""
        if reaction_user:
            display_name = getattr(reaction_user, "global_name", None) or getattr(reaction_user, "name", None)
            if display_name:
                username_hint = f"The reactor goes by '{display_name}'.\n"

        system_prompt = (
            "You are Bob_the_builder, the friendly community manager for Atlas' model drops. "
            "Write a short, natural reply (1-3 sentences) that thanks the reactor, references the announcement details, "
            "and politely asks them to respond with their email address or MyMiniFactory username so they can be added to the MMF group. "
            "Avoid bullet points, salutations like 'Hi there', or signatures. Keep it warm, upbeat, and conversational."
        )

        model_context = f"The featured model is called '{model_name}'." if model_name else ""
        announcement_block = announcement_text or "No additional announcement text was provided."
        user_prompt = (
            f"{username_hint}"
            "Atlas posted the following announcement:\n"
            "-----\n"
            f"{announcement_block}\n"
            "-----\n"
        )
        if created_at:
            user_prompt += f"This announcement was published on {created_at}.\n"
        if model_context:
            user_prompt += f"{model_context}\n"
        user_prompt += "Provide only the DM body."

        try:
            response = await self.get_response(
                user_input=user_prompt,
                history_text="",
                bob_system_prompt=system_prompt,
                discord_channel=None
            )
            if isinstance(response, tuple):
                dm_text = response[1] if len(response) > 1 else ""
            elif isinstance(response, dict):
                dm_text = response.get("content") or ""
            else:
                dm_text = str(response)
        except Exception as exc:
            logger.error("Falling back to default campaign DM: %s", exc, exc_info=True)
            dm_text = ""

        fallback = (
            f"Thanks for jumping on the announcement"
            f"{f' about {model_name}' if model_name else ''}! "
            "If you send over your email or MyMiniFactory username I can make sure you get added to the MMF group."
        )
        dm_text = (dm_text or "").strip()
        if not dm_text:
            return fallback

        dm_text = dm_text.replace("Bob_the_builder", "Bob")
        return dm_text

    def compose_contact_acknowledgement(
        self,
        campaign: dict[str, Any],
        email: str | None = None,
        mmf_username: str | None = None
    ) -> str:
        """Compose an acknowledgement message for contact info."""
        model_name = campaign.get("model_name") or "the drop"
        if email and mmf_username:
            contact_line = f"your email ({email}) and MyMiniFactory username ({mmf_username})"
        elif email:
            contact_line = f"{email}"
        else:
            contact_line = f"your MyMiniFactory username ({mmf_username})"
        return (
            f"Perfect, I've logged {contact_line} for {model_name}. "
            "We'll get your MMF access sorted and follow up once it's live."
        )

    async def register_campaign(self, message: discord.Message) -> None:
        """Create a new campaign tied to the announcement."""
        sanitized = self.sanitize_content(message)
        model_name = self.extract_model_name(sanitized)
        event_timestamp = message.created_at or datetime.now(timezone.utc)
        created_at = event_timestamp.isoformat()
        db_filename = f"{event_timestamp.strftime('%Y-%m-%d')}_{message.id}_DB.sqlite3"
        db_path = self.campaign_dir / db_filename

        db = CampaignDatabase(db_path)
        await db.ensure_schema()
        await db.write_metadata({
            "model_name": model_name or "",
            "source_message_id": str(message.id),
            "source_channel_id": str(message.channel.id),
            "created_at": created_at,
            "content": sanitized
        })

        campaign = {
            "message_id": message.id,
            "channel_id": message.channel.id,
            "author_id": message.author.id,
            "created_at": created_at,
            "db_path": str(db_path),
            "model_name": model_name,
            "content": sanitized
        }

        self.campaigns[message.id] = campaign
        participants = await db.load_participants()
        user_ids = {participant["user_id"] for participant in participants}
        self.user_cache[message.id] = user_ids
        for participant in participants:
            user_id = participant["user_id"]
            if user_id in self.allowed_users:
                self.user_to_campaign.pop(user_id, None)
                continue
            if not participant.get("email") and not participant.get("mmf_username"):
                self.user_to_campaign[participant["user_id"]] = message.id

        await self.persist_registry()

        logger.info(
            "Registered new announcement campaign for message %s (model: %s).",
            message.id,
            model_name or "unspecified"
        )

    async def handle_reaction(
        self,
        payload: discord.RawReactionActionEvent,
        fetch_user: Callable[[int], Awaitable[discord.User | None]]
    ) -> None:
        """Handle new reactions to announcement messages being tracked."""
        campaign = self.campaigns.get(payload.message_id)
        if not campaign:
            return

        is_allowed_user = payload.user_id in self.allowed_users

        if self.bot_user_id and payload.user_id == self.bot_user_id:
            return

        if campaign.get("channel_id") and payload.channel_id != campaign["channel_id"]:
            return

        campaign_users = self.user_cache.setdefault(payload.message_id, set())
        if payload.user_id in campaign_users:
            return

        user = None
        username = None
        global_name = None
        discriminator = None
        try:
            user = await fetch_user(payload.user_id)
        except discord.HTTPException as exc:
            logger.warning("Unable to fetch user %s for campaign DM: %s", payload.user_id, exc)

        if not user and payload.member:
            user = payload.member

        if user:
            username = getattr(user, "name", None)
            global_name = getattr(user, "global_name", None)
            discriminator = getattr(user, "discriminator", None)

        dm_status = "sent"
        dm_message = await self.generate_dm_text(campaign, user)

        try:
            if user:
                await user.send(dm_message)
            else:
                dm_status = "unknown_user"
        except discord.Forbidden:
            dm_status = "forbidden"
            logger.info("Cannot DM user %s (DMs closed).", payload.user_id)
        except discord.HTTPException as exc:
            dm_status = "failed"
            logger.error("Failed to DM user %s: %s", payload.user_id, exc)

        db = CampaignDatabase(Path(campaign["db_path"]))
        await db.record_dm_status(
            payload.user_id,
            username,
            global_name,
            discriminator,
            str(payload.emoji),
            dm_status
        )

        campaign_users.add(payload.user_id)
        if is_allowed_user:
            self.user_to_campaign.pop(payload.user_id, None)
        else:
            self.user_to_campaign[payload.user_id] = payload.message_id

        if dm_status == "sent":
            logger.info(
                "DM'd user %s regarding campaign %s with emoji %s.",
                payload.user_id,
                payload.message_id,
                payload.emoji
            )
        else:
            logger.info(
                "Recorded DM status '%s' for user %s on campaign %s.",
                dm_status,
                payload.user_id,
                payload.message_id
            )

    async def handle_contact_response(
        self,
        message: discord.Message,
        send_message: Callable[[str], Awaitable[None]]
    ) -> bool:
        """
        Process DM replies containing contact info from campaign participants.

        Returns True if the message was handled as a campaign response.
        """
        user_id = message.author.id
        campaign_id = self.user_to_campaign.get(user_id)
        if not campaign_id:
            return False

        if message.content and message.content.strip().startswith("!"):
            return False

        campaign = self.campaigns.get(campaign_id)
        if not campaign:
            logger.warning("No campaign data found for message %s while recording contact info.", campaign_id)
            self.user_to_campaign.pop(user_id, None)
            return True

        is_allowed_user = user_id in self.allowed_users
        content = message.content or ""
        email, mmf_username = await self.extractor.extract_contact_details(content)

        if not email and not mmf_username:
            if is_allowed_user:
                return False
            if user_id not in self.contact_prompted:
                try:
                    await send_message(
                        "I didn't spot an email address or MyMiniFactory username in that message. "
                        "Please reply with either one so I can add you to the MMF group."
                    )
                except discord.HTTPException:
                    pass
                self.contact_prompted.add(user_id)
            return True

        db = CampaignDatabase(Path(campaign["db_path"]))
        await db.update_contact(user_id, email=email, mmf_username=mmf_username)
        self.contact_prompted.discard(user_id)
        self.user_to_campaign.pop(user_id, None)

        acknowledgement = self.compose_contact_acknowledgement(
            campaign,
            email=email,
            mmf_username=mmf_username
        )
        try:
            await send_message(acknowledgement)
        except discord.HTTPException:
            pass

        return True

    def get_most_recent_campaign(self) -> dict[str, Any] | None:
        """Return the most recently registered campaign."""
        if not self.campaigns:
            return None
        return max(
            self.campaigns.values(),
            key=lambda campaign: campaign.get("created_at") or "",
            default=None
        )

    async def export_csv(self, campaign: dict[str, Any]) -> tuple[Path, int] | None:
        """Export campaign participants to CSV."""
        if not campaign:
            return None
        db = CampaignDatabase(Path(campaign["db_path"]))
        return await db.export_to_csv(campaign["message_id"])

    async def send_csv_to_user(
        self,
        message: discord.Message,
        campaign: dict[str, Any]
    ) -> None:
        """Send the campaign CSV to the requesting user."""
        export_result = await self.export_csv(campaign)
        if not export_result:
            await message.channel.send("I couldn't export that list just now. Try again in a minute?")
            return

        csv_path, row_count = export_result
        campaign_label = Path(campaign["db_path"]).stem
        created_at = campaign.get("created_at") or "unknown date"
        response_text = (
            f"Here's the most recent campaign export ({campaign_label}, created {created_at}). "
            f"It currently tracks {row_count} reaction{'s' if row_count != 1 else ''}."
        )

        try:
            await message.channel.send(
                response_text,
                file=discord.File(str(csv_path), filename=f"{campaign_label}.csv")
            )
        except discord.HTTPException as exc:
            logger.error("Failed to send campaign CSV: %s", exc, exc_info=True)
            await message.channel.send("I couldn't send the file—can you double-check that your DMs allow attachments?")
        finally:
            try:
                csv_path.unlink()
            except OSError:
                pass
