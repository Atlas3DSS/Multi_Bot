"""
Multi_Bot - Discord bot orchestration system managing multiple AI-powered personas.
"""
from __future__ import annotations

# Load environment before other imports
from dotenv import load_dotenv
load_dotenv()

# Standard library imports
import asyncio
import base64
import csv
import io
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

# Third-party imports
import aiofiles
import discord
import google.generativeai as genai
from openai import OpenAI

# Local imports
from tommy_utils import get_response as tommy_get_response
from bob_utils import get_response as bob_get_response
from claude_utils import get_anthropic_response, analyze_codebase, create_summary_report
from george_utils import get_response as george_get_response, GeorgeServerBusyError
from sybil_utils import get_response as sybil_get_response
from prompts import (
    tommy_system_prompt,
    bob_system_prompt,
    claude_system_prompt,
    george_system_prompt,
    sybil_system_prompt,
)
from allowed import allowed_channels, allowed_users
from utils.http import SharedHTTPClient, fetch_messages as utils_fetch_messages, download_file
from utils.common import split_message, prevent_discord_embeds, format_history, build_user_map

# Configure logging
todays_date = datetime.now().strftime("%Y-%m-%d")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('bot.log')
    ]
)

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # Reduce httpx noise

BASE_DIR = Path(__file__).resolve().parent

BOB_ANNOUNCEMENT_CHANNEL_ID = 772954142075387914
BOB_ANNOUNCER_USER_ID = 373957009617453057

DOWNLOAD_STORAGE_DIR = (BASE_DIR / "downloads").resolve()
DOWNLOAD_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_BASE_URL = "http://discorddownloads.atlas3dss.com"
DOWNLOAD_TTL_SECONDS = 1800

# Required API keys and tokens (OpenAI client uses OPENAI_API_KEY env var automatically)
ANTHROPIC_API_KEY = os.environ['ANTHROPIC_API_KEY']
CLAUDE_BOT_TOKEN = os.environ['CLAUDE_BOT_TOKEN']
TOMMY_BOT_TOKEN = os.environ['TOMMY_BOT_TOKEN']
BOB_BOT_TOKEN = os.environ['BOB_BOT_TOKEN']
GEORGE_BOT_TOKEN = os.environ['GEORGE_BOT_TOKEN']
SYBIL_BOT_TOKEN = os.environ['SYBIL_BOT_TOKEN']
IDEAOGRAM_API_KEY = os.environ.get('IDEAOGRAM_API_KEY', '')

# Configure Gemini
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

def start_server():
    """
    Start a unified server instance for all bots.

    Returns:
        threading.Thread: The server thread instance
    """
    port = int(os.environ.get('PORT', 80))
    os.environ['PORT'] = str(port)

    from server import run_server

    def run_flask_server():
        logger.info("Starting web server on port %s", port)
        run_server()

    server_thread = threading.Thread(target=run_flask_server, daemon=True, name="FlaskServerThread")
    server_thread.start()
    logger.info("Web server thread started (name=%s)", server_thread.name)
    return server_thread

async def fetch_messages(
    channel_id: int,
    bot_token: str,
    total_limit: int = 15,
    exclude_last: bool = False
) -> list[dict[str, Any]]:
    """
    Fetch recent messages from a given channel or thread.
    Delegates to the optimized utility function with shared HTTP session.
    """
    return await utils_fetch_messages(channel_id, bot_token, total_limit, exclude_last)

def upload_to_gemini(path, mime_type=None):
    """
    Upload a file to Gemini API.

    Args:
        path (str): Path to the file
        mime_type (str, optional): MIME type of the file

    Returns:
        genai.File: Uploaded file object
    """
    file = genai.upload_file(path, mime_type=mime_type)
    logger.info(f"Uploaded file '{file.display_name}' as: {file.uri}")
    return file

async def wait_for_files_active(files: list) -> None:
    """
    Wait for Gemini files to become ACTIVE (async version).

    Args:
        files: List of Gemini file objects to monitor

    Raises:
        RuntimeError: If any file fails to process
    """
    logger.info("Waiting for file processing...")
    for f in files:
        file_name = f.name
        file_info = await asyncio.to_thread(genai.get_file, file_name)
        while file_info.state.name == "PROCESSING":
            logger.debug("File %s still processing...", file_name)
            await asyncio.sleep(10)  # Non-blocking sleep
            file_info = await asyncio.to_thread(genai.get_file, file_name)
        if file_info.state.name != "ACTIVE":
            raise RuntimeError(f"File {file_name} failed to process")
    logger.info("All files ready")

class MultiBot(discord.Client):
    """Enhanced base class for all bots, providing comprehensive functionality."""

    def __init__(self, name, system_prompt, get_response_func, token, *args, **kwargs):
        intents = kwargs.get('intents', discord.Intents.default())
        intents.message_content = True
        intents.dm_messages = True
        intents.reactions = True
        # Image DM feature configuration
        image_dm_config = kwargs.get('image_dm_config', {})
        self.image_dm_enabled = image_dm_config.get('enabled', False)
        self.image_dm_channel = image_dm_config.get('channel_id', 1019641944181329941)
        self.image_dm_emoji = image_dm_config.get('emoji', '🖼️')
        self.processed_reactions = set()

        super().__init__(intents=intents)

        self.name = name
        self.system_prompt = system_prompt
        self.get_response = get_response_func
        self.token = token
        self.memory = {}
        self.generated_videos = {}
        self.allowed_users = allowed_users
        self.allowed_channels = allowed_channels
        self.ai_users = {
            1170147847719616542: "Tommy",
            1128960694172258344: "Bob",
            1215201664974331904: "Claude",
            1317683969847988295: "George",
            1321179670649114714: "Sybil"
        }
        # Image processing attributes
        self.supported_image_types = ['.png', '.jpg', '.jpeg']
        self.client = kwargs.get('openai_client')  # Optional OpenAI client for image processing
        # Message queue for async processing
        self.message_queue = asyncio.Queue() if kwargs.get('use_queue') else None
        # User mention handling
        self.user_map = {}

        # Task tracking for non-blocking LLM responses (keyed by message_id)
        self.active_response_tasks = {}
        self.processed_messages = set()  # Track processed message IDs to prevent duplicates

        # Per-bot concurrency semaphore — allows parallel LLM calls up to this limit
        self.llm_semaphore = asyncio.Semaphore(5)

        if self.name == "Bob":
            self.announcement_channel_id = BOB_ANNOUNCEMENT_CHANNEL_ID
            self.announcement_author_id = BOB_ANNOUNCER_USER_ID
            self.campaign_dir = Path("campaign_data")
            self.campaign_dir.mkdir(parents=True, exist_ok=True)
            self.campaign_registry_path = self.campaign_dir / "campaigns.json"
            self.campaigns = {}
            self.campaign_user_cache = {}
            self.user_to_campaign = {}
            self.campaign_locks = {}
            self.campaign_registry_lock = asyncio.Lock()
            self.contact_prompted = set()

    async def setup_hook(self):
        """Setup hook for Discord.py."""
        logger.info(f"Setting up {self.name} bot")
        if self.name == "Bob":
            await self.initialize_campaign_tracking()

    def _get_campaign_lock(self, message_id: int) -> asyncio.Lock:
        if message_id not in self.campaign_locks:
            self.campaign_locks[message_id] = asyncio.Lock()
        return self.campaign_locks[message_id]

    async def initialize_campaign_tracking(self):
        """Load persisted campaign state for Bob so reactions remain trackable after restarts."""
        if self.name != "Bob":
            return

        registry_entries = []
        if self.campaign_registry_path.exists():
            try:
                registry_text = await asyncio.to_thread(self.campaign_registry_path.read_text)
                registry_entries = json.loads(registry_text) or []
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Bob could not load campaign registry: %s", exc)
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

            await self.ensure_campaign_db(db_path)

            participants = await self.load_campaign_participants(db_path)
            user_set = {participant["user_id"] for participant in participants}

            for participant in participants:
                user_id = participant["user_id"]
                if user_id in self.allowed_users:
                    self.user_to_campaign.pop(user_id, None)
                    continue
                if not participant.get("email") and not participant.get("mmf_username"):
                    self.user_to_campaign[user_id] = message_id

            self.campaign_user_cache[message_id] = user_set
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
            logger.info("Bob loaded %d announcement campaign(s).", len(self.campaigns))

    async def persist_campaign_registry(self):
        """Persist campaign metadata to disk."""
        if self.name != "Bob":
            return

        async with self.campaign_registry_lock:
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
            await asyncio.to_thread(self.campaign_registry_path.write_text, serialized)

    def sanitize_announcement_content(self, message: discord.Message) -> str:
        """Remove Bob mentions and trim whitespace for easier parsing."""
        content = message.content or ""
        mention_variants = {
            f"<@{self.user.id}>",
            f"<@!{self.user.id}>"
        }
        for variant in mention_variants:
            content = content.replace(variant, "")
        return content.strip()

    def _normalize_model_name(self, candidate: str | None) -> str | None:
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
            r'["“”](.+?)["“”]',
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

    async def generate_campaign_dm_text(
        self,
        campaign: dict,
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
        campaign: dict,
        email: str | None = None,
        mmf_username: str | None = None
    ) -> str:
        model_name = campaign.get("model_name") or "the drop"
        if email and mmf_username:
            contact_line = f"your email ({email}) and MyMiniFactory username ({mmf_username})"
        elif email:
            contact_line = f"{email}"
        else:
            contact_line = f"your MyMiniFactory username ({mmf_username})"
        return (
            f"Perfect, I’ve logged {contact_line} for {model_name}. "
            "We’ll get your MMF access sorted and follow up once it’s live."
        )

    async def ensure_campaign_db(self, db_path: Path):
        """Create the campaign database and schema if needed."""
        def _ensure():
            with sqlite3.connect(db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS participants (
                        user_id TEXT PRIMARY KEY,
                        username TEXT,
                        global_name TEXT,
                        discriminator TEXT,
                        reacted_emoji TEXT,
                        dm_status TEXT,
                        dm_sent_at TEXT,
                        email TEXT,
                        email_captured_at TEXT,
                        mmf_username TEXT,
                        mmf_username_captured_at TEXT
                    )
                    """
                )
                for column_definition in (
                    ("mmf_username", "TEXT"),
                    ("mmf_username_captured_at", "TEXT")
                ):
                    column_name, column_type = column_definition
                    try:
                        cursor.execute(
                            f"ALTER TABLE participants ADD COLUMN {column_name} {column_type}"
                        )
                    except sqlite3.OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                    """
                )
                connection.commit()

        await asyncio.to_thread(_ensure)

    async def write_campaign_metadata(self, db_path: Path, metadata: dict):
        """Store campaign metadata within the SQLite file for quick reference."""
        def _write():
            with sqlite3.connect(db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                    """
                )
                cursor.executemany(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                    [(key, value) for key, value in metadata.items()]
                )
                connection.commit()

        await asyncio.to_thread(_write)

    async def load_campaign_participants(self, db_path: Path):
        """Fetch existing participants from a campaign database."""
        def _load():
            with sqlite3.connect(db_path) as connection:
                connection.row_factory = sqlite3.Row
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS participants (
                        user_id TEXT PRIMARY KEY,
                        username TEXT,
                        global_name TEXT,
                        discriminator TEXT,
                        reacted_emoji TEXT,
                        dm_status TEXT,
                        dm_sent_at TEXT,
                        email TEXT,
                        email_captured_at TEXT,
                        mmf_username TEXT,
                        mmf_username_captured_at TEXT
                    )
                    """
                )
                rows = cursor.execute(
                    "SELECT user_id, email, mmf_username FROM participants"
                ).fetchall()
                return [
                    {
                        "user_id": int(row["user_id"]),
                        "email": row["email"],
                        "mmf_username": row["mmf_username"]
                    }
                    for row in rows
                ]

        return await asyncio.to_thread(_load)

    async def register_announcement_campaign(self, message: discord.Message):
        """Create a new campaign tied to the announcement Bob was tagged in."""
        if self.name != "Bob":
            return

        sanitized = self.sanitize_announcement_content(message)
        model_name = self.extract_model_name(sanitized)
        event_timestamp = message.created_at or datetime.now(timezone.utc)
        created_at = event_timestamp.isoformat()
        db_filename = f"{event_timestamp.strftime('%Y-%m-%d')}_{message.id}_DB.sqlite3"
        db_path = self.campaign_dir / db_filename

        await self.ensure_campaign_db(db_path)
        await self.write_campaign_metadata(
            db_path,
            {
                "model_name": model_name or "",
                "source_message_id": str(message.id),
                "source_channel_id": str(message.channel.id),
                "created_at": created_at,
                "content": sanitized
            }
        )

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
        participants = await self.load_campaign_participants(db_path)
        user_ids = {participant["user_id"] for participant in participants}
        self.campaign_user_cache[message.id] = user_ids
        for participant in participants:
            user_id = participant["user_id"]
            if user_id in self.allowed_users:
                self.user_to_campaign.pop(user_id, None)
                continue
            if not participant.get("email") and not participant.get("mmf_username"):
                self.user_to_campaign[participant["user_id"]] = message.id

        await self.persist_campaign_registry()

        logger.info(
            "Registered new Bob announcement campaign for message %s (model: %s).",
            message.id,
            model_name or "unspecified"
        )

    async def record_campaign_dm_status(
        self,
        campaign: dict,
        user_id: int,
        username: str | None,
        global_name: str | None,
        discriminator: str | None,
        reacted_emoji: str,
        dm_status: str
    ):
        """Insert or update a participant entry for the campaign."""
        db_path = Path(campaign["db_path"])
        timestamp = datetime.now(timezone.utc).isoformat()

        def _record():
            with sqlite3.connect(db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO participants (
                        user_id,
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        dm_sent_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(user_id),
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        timestamp
                    )
                )
                cursor.execute(
                    """
                    UPDATE participants
                    SET
                        username = ?,
                        global_name = ?,
                        discriminator = ?,
                        reacted_emoji = ?,
                        dm_status = ?,
                        dm_sent_at = ?
                    WHERE user_id = ?
                    """,
                    (
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        timestamp,
                        str(user_id)
                    )
                )
                connection.commit()

        await asyncio.to_thread(_record)

    async def update_campaign_contact(
        self,
        campaign: dict,
        user_id: int,
        email: str | None = None,
        mmf_username: str | None = None
    ):
        """Persist the contact details provided by the participant."""
        if not email and not mmf_username:
            return

        db_path = Path(campaign["db_path"])
        timestamp = datetime.now(timezone.utc).isoformat()

        def _update():
            with sqlite3.connect(db_path) as connection:
                cursor = connection.cursor()
                updates = []
                params = []
                if email:
                    updates.append("email = ?")
                    updates.append("email_captured_at = ?")
                    params.extend([email, timestamp])
                if mmf_username:
                    updates.append("mmf_username = ?")
                    updates.append("mmf_username_captured_at = ?")
                    params.extend([mmf_username, timestamp])
                if not updates:
                    return
                update_clause = ", ".join(updates)
                params.append(str(user_id))
                cursor.execute(
                    f"""
                    UPDATE participants
                    SET {update_clause}
                    WHERE user_id = ?
                    """,
                    params
                )
                connection.commit()

        await asyncio.to_thread(_update)

    def get_most_recent_campaign(self) -> dict | None:
        """Return the most recently registered campaign."""
        if not self.campaigns:
            return None
        return max(
            self.campaigns.values(),
            key=lambda campaign: campaign.get("created_at") or "",
            default=None
        )

    def extract_email_from_text(self, text: str) -> str | None:
        """Return the first email address found in the text, if any."""
        if not text:
            return None
        match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        return match.group(0) if match else None

    def extract_mmf_username(self, text: str) -> str | None:
        """Extract a plausible MyMiniFactory username from the supplied text."""
        if not text:
            return None

        patterns = [
            r"(?:myminifactory|mmf)\s*(?:username|handle)?\s*(?:is|=)?\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,31})",
            r"(?:username|handle)\s*(?:is|=)\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,31})"
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1)

        stripped = text.strip()
        if stripped and not re.search(r"\s", stripped):
            token_candidate = re.sub(r"[^\w\-]", "", stripped)
            token_lower = token_candidate.lower()
            disallowed_tokens = {
                "thanks",
                "thankyou",
                "thank",
                "cheers",
                "email",
                "gmail",
                "hotmail",
                "outlook",
                "address",
                "mmf",
                "username",
                "handle"
            }
            if (
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,31}", token_candidate)
                and token_lower not in disallowed_tokens
            ):
                return token_candidate

        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,31}", stripped)
        disallowed_tokens = {
            "thanks",
            "thankyou",
            "thank",
            "cheers",
            "email",
            "gmail",
            "hotmail",
            "outlook",
            "address",
            "mmf",
            "username",
            "handle"
        }
        for candidate in tokens:
            candidate_lower = candidate.lower()
            if candidate_lower not in disallowed_tokens:
                return candidate

        return None

    async def llm_extract_contact_details(self, text: str) -> tuple[str | None, str | None]:
        """Use the LLM to extract email and MyMiniFactory username from free-form text."""
        if not text or self.name != "Bob":
            return None, None

        extraction_system_prompt = (
            "You extract contact details from a single Discord DM message.\n"
            "Respond with a JSON object using exactly this shape:\n"
            '{"email": "<email or empty string>", "mmf_username": "<username or empty string>"}\n'
            "If a field is missing, return an empty string for it. Do not include any other text."
        )

        try:
            response = await self.get_response(
                user_input=text,
                history_text="",
                bob_system_prompt=extraction_system_prompt,
                discord_channel=None
            )

            if isinstance(response, tuple):
                raw_text = response[1] if len(response) > 1 else ""
            elif isinstance(response, dict):
                raw_text = response.get("content") or ""
            else:
                raw_text = str(response)

            raw_text = raw_text.strip().strip("`")
            if not raw_text:
                raise ValueError("Empty extraction response")

            data = json.loads(raw_text)
            email = (data.get("email") or "").strip() or None
            mmf_username = (data.get("mmf_username") or "").strip() or None
            return email, mmf_username
        except (Exception, json.JSONDecodeError, ValueError) as exc:
            logger.warning("LLM contact extraction failed: %s", exc)
            fallback_email = self.extract_email_from_text(text)
            fallback_mmf = self.extract_mmf_username(text)
            if fallback_email and fallback_mmf:
                email_local = fallback_email.split("@")[0]
                sanitized_email = re.sub(r"[^A-Za-z0-9_\-]", "", fallback_email)
                sanitized_local = re.sub(r"[^A-Za-z0-9_\-]", "", email_local)
                lowered_mmf = fallback_mmf.lower()
                if lowered_mmf in {sanitized_email.lower(), sanitized_local.lower()}:
                    fallback_mmf = None
            return fallback_email, fallback_mmf

    async def export_campaign_participants_to_csv(self, campaign: dict) -> tuple[Path, int] | None:
        """Dump campaign participants to a temporary CSV file."""
        if not campaign:
            return None

        db_path = Path(campaign["db_path"])

        def _export():
            with sqlite3.connect(db_path) as connection:
                connection.row_factory = sqlite3.Row
                cursor = connection.cursor()
                rows = cursor.execute(
                    """
                    SELECT
                        user_id,
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        dm_sent_at,
                        email,
                        email_captured_at,
                        mmf_username,
                        mmf_username_captured_at
                    FROM participants
                    ORDER BY
                        COALESCE(dm_sent_at, '') ASC
                    """
                ).fetchall()
                row_count = len(rows)

            fd, temp_path = tempfile.mkstemp(
                suffix=".csv",
                prefix=f"campaign_{campaign['message_id']}_"
            )
            os.close(fd)

            with open(temp_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    "user_id",
                    "username",
                    "global_name",
                    "discriminator",
                    "reacted_emoji",
                    "dm_status",
                    "dm_sent_at",
                    "email",
                    "email_captured_at",
                    "mmf_username",
                    "mmf_username_captured_at"
                ])
                for row in rows:
                    writer.writerow([
                        row["user_id"],
                        row["username"] or "",
                        row["global_name"] or "",
                        row["discriminator"] or "",
                        row["reacted_emoji"] or "",
                        row["dm_status"] or "",
                        row["dm_sent_at"] or "",
                        row["email"] or "",
                        row["email_captured_at"] or "",
                        row["mmf_username"] or "",
                        row["mmf_username_captured_at"] or ""
                    ])

            return temp_path, row_count

        try:
            export_path = await asyncio.to_thread(_export)
        except Exception as exc:
            logger.error("Error exporting campaign CSV: %s", exc, exc_info=True)
            return None

        path_str, row_count = export_path
        return Path(path_str), row_count

    async def send_campaign_csv_to_user(self, message: discord.Message, campaign: dict):
        """Send the campaign CSV to the requesting user."""
        export_result = await self.export_campaign_participants_to_csv(campaign)
        if not export_result:
            await message.channel.send("I couldn't export that list just now. Try again in a minute?")
            return

        csv_path, row_count = export_result
        campaign_label = Path(campaign["db_path"]).stem
        created_at = campaign.get("created_at") or "unknown date"
        response_text = (
            f"Here’s the most recent campaign export ({campaign_label}, created {created_at}). "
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

    async def handle_campaign_contact_response(self, message: discord.Message) -> bool:
        """Process DM replies containing contact info from campaign participants."""
        if self.name != "Bob":
            return False
        if message.author.id == self.user.id:
            return False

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
        email, mmf_username = await self.llm_extract_contact_details(content)

        if not email and not mmf_username:
            if is_allowed_user:
                return False
            if user_id not in self.contact_prompted:
                try:
                    await message.channel.send(
                        "I didn't spot an email address or MyMiniFactory username in that message. "
                        "Please reply with either one so I can add you to the MMF group."
                    )
                except discord.HTTPException:
                    pass
                self.contact_prompted.add(user_id)
            return True

        await self.update_campaign_contact(
            campaign,
            user_id,
            email=email,
            mmf_username=mmf_username
        )
        self.contact_prompted.discard(user_id)
        self.user_to_campaign.pop(user_id, None)

        acknowledgement = self.compose_contact_acknowledgement(
            campaign,
            email=email,
            mmf_username=mmf_username
        )
        try:
            await message.channel.send(acknowledgement)
        except discord.HTTPException:
            pass

        return True

    async def handle_campaign_reaction(self, payload: discord.RawReactionActionEvent):
        """Handle new reactions to announcement messages Bob is tracking."""
        if self.name != "Bob":
            return

        campaign = self.campaigns.get(payload.message_id)
        if not campaign:
            return

        is_allowed_user = payload.user_id in self.allowed_users

        if payload.user_id == self.user.id:
            return

        if campaign.get("channel_id") and payload.channel_id != campaign["channel_id"]:
            return

        campaign_users = self.campaign_user_cache.setdefault(payload.message_id, set())
        if payload.user_id in campaign_users:
            return

        user = None
        username = None
        global_name = None
        discriminator = None
        try:
            user = await self.fetch_user(payload.user_id)
        except discord.HTTPException as exc:
            logger.warning("Unable to fetch user %s for campaign DM: %s", payload.user_id, exc)

        if not user and payload.member:
            user = payload.member

        if user:
            username = getattr(user, "name", None)
            global_name = getattr(user, "global_name", None)
            discriminator = getattr(user, "discriminator", None)

        dm_status = "sent"
        dm_message = await self.generate_campaign_dm_text(campaign, user)

        try:
            if user:
                await user.send(dm_message)
            else:
                dm_status = "unknown_user"
        except discord.Forbidden:
            dm_status = "forbidden"
            logger.info("Bob cannot DM user %s (DMs closed).", payload.user_id)
        except discord.HTTPException as exc:
            dm_status = "failed"
            logger.error("Failed to DM user %s: %s", payload.user_id, exc)

        await self.record_campaign_dm_status(
            campaign,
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
                "Bob DM'd user %s regarding campaign %s with emoji %s.",
                payload.user_id,
                payload.message_id,
                payload.emoji
            )
        else:
            logger.info(
                "Bob recorded DM status '%s' for user %s on campaign %s.",
                dm_status,
                payload.user_id,
                payload.message_id
            )

    async def on_ready(self):
        """Called when the bot is ready."""
        logger.info(f"{self.name} bot is ready and connected to Discord!")

    async def process_llm_response_task(self, message, response_args):
        """Process LLM response in a non-blocking task."""
        try:
            logger.info(f"Starting LLM response task for {self.name} in channel {message.channel.id}")

            # Gate concurrent LLM calls per bot to stay within API rate limits
            async with self.llm_semaphore:
                response = await self._call_llm_with_retry(message, response_args)

            if response is None:
                logger.info("Response handling aborted for %s after retries", self.name)
                return
            
            # Process response based on type
            if isinstance(response, tuple):  # Thinking bot response
                thinking_text, response_text = response
                thinking_file = None
                if thinking_text:
                    thinking_file = await self.save_thinking_process(thinking_text, message.id)
                if response_text:
                    mention_prefix = f"{message.author.mention} "
                    response_text = mention_prefix + self.replace_user_mentions(response_text, message)
                    await self.send_chunked_response(message.channel, response_text, thinking_file)
            elif isinstance(response, dict):  # Bot response with potential image
                if response.get("content"):
                    mention_prefix = f"{message.author.mention} "
                    content_str = self.replace_user_mentions(response["content"], message)
                    content_str = mention_prefix + content_str
                    await self.send_chunked_message(message.channel, content_str)

                # Handle arbitrary file payloads (e.g., George image generations)
                if response.get("files"):
                    for file_index, file_info in enumerate(response["files"], start=1):
                        try:
                            file_data = file_info.get("data")
                            if isinstance(file_data, str):
                                try:
                                    file_data = base64.b64decode(file_data)
                                except Exception:
                                    file_data = file_data.encode("utf-8")
                            if not isinstance(file_data, (bytes, bytearray)):
                                logger.warning("Invalid file data for response attachment %s", file_index)
                                continue

                            filename = file_info.get("filename") or f"attachment_{file_index}"
                            file_obj = io.BytesIO(file_data)
                            file_obj.seek(0)
                            discord_file = discord.File(fp=file_obj, filename=filename)
                            description = file_info.get("description")
                            if description:
                                await message.channel.send(description)
                            await message.channel.send(file=discord_file)
                        except Exception as file_error:
                            logger.error("Failed to send response file %s: %s", file_index, file_error)
                
                # Handle image from URL
                if response.get("image_url"):
                    await message.channel.send(response["image_url"])
                
                # Handle image from local file path (new Bob method)
                if response.get("image_path"):
                    try:
                        with open(response["image_path"], 'rb') as img_file:
                            image_file = discord.File(img_file)
                            await message.channel.send(file=image_file)
                            logger.info(f"Sent image from file: {response['image_path']}")
                        
                        # Clean up the image file after sending
                        try:
                            os.remove(response["image_path"])
                            logger.info(f"Deleted temporary image file: {response['image_path']}")
                        except Exception as cleanup_error:
                            logger.warning(f"Failed to clean up image file: {cleanup_error}")
                    except Exception as e:
                        logger.error(f"Error sending image file: {e}")
                        await message.channel.send("Sorry, I couldn't send the generated image.")
                
                # Handle video from local file path
                if response.get("video_path"):
                    try:
                        with open(response["video_path"], 'rb') as video_file_handle:
                            video_file = discord.File(video_file_handle)
                            await message.channel.send(file=video_file)
                            logger.info(f"Sent video from file: {response['video_path']}")

                        try:
                            os.remove(response["video_path"])
                            logger.info(f"Deleted temporary video file: {response['video_path']}")
                        except Exception as cleanup_error:
                            logger.warning(f"Failed to clean up video file: {cleanup_error}")
                    except Exception as e:
                        logger.error(f"Error sending video file: {e}")
                        await message.channel.send("Sorry, I couldn't send the generated video.")
            elif response:  # Standard text response
                # Convert string literal newlines to actual newlines
                if isinstance(response, list):
                    response_text = response[0]
                else:
                    response_text = str(response)

                # explicitly convert string literal newlines to actual newlines
                response_text = response_text.replace('\\n', '\n')

                mention_prefix = f"{message.author.mention} "
                response_text = mention_prefix + self.replace_user_mentions(response_text, message)

                # split into chunks on actual newlines
                await self.send_chunked_message(message.channel, response_text)
            
            logger.info(f"Completed LLM response task for {self.name} in channel {message.channel.id}")
            
        except Exception as e:
            logger.error(f"Error in LLM response task for {self.name}: {e}", exc_info=True)
            try:
                await message.channel.send(f"Sorry, I encountered an error: {str(e)}")
            except:
                logger.error("Failed to send error message to channel")
        finally:
            # Clean up task tracking for this message
            message_id = message.id
            if message_id in self.active_response_tasks:
                del self.active_response_tasks[message_id]

    async def _call_llm_with_retry(self, message, response_args):
        """Call get_response with retry/backoff for George server overloads."""
        if self.name != "George":
            return await self.get_response(**response_args)

        max_attempts = 3
        attempt = 0
        delay_seconds = 2
        warned_user = False

        while attempt < max_attempts:
            try:
                return await self.get_response(**response_args)
            except GeorgeServerBusyError as busy_error:
                attempt += 1
                logger.warning(
                    "George hit server overload (attempt %s/%s): %s",
                    attempt,
                    max_attempts,
                    busy_error,
                )
                if not warned_user:
                    warned_user = True
                    try:
                        await message.channel.send(
                            f"{message.author.mention} Gemini servers are hammered. Retrying..."
                        )
                    except Exception as warn_error:
                        logger.error("Failed to send overload warning: %s", warn_error)

                if attempt >= max_attempts:
                    try:
                        await message.channel.send(
                            f"{message.author.mention} Gemini is still overloaded. Please try again later."
                        )
                    except Exception as final_warn_error:
                        logger.error("Failed to send overload failure notice: %s", final_warn_error)
                    return None

                await asyncio.sleep(delay_seconds)
                delay_seconds = min(delay_seconds * 2, 8)
                continue
    async def handle_image_dm_reaction(self, payload):
        """Handle emoji reactions for DMing images with UUID rename"""
        # Only process if it's the configured emoji in the configured channel
        if payload.channel_id != self.image_dm_channel:
            return
        
        if str(payload.emoji) != self.image_dm_emoji:
            return
        
        # Don't process bot's own reactions
        if payload.user_id == self.user.id:
            return
        
        # Avoid processing the same reaction twice
        reaction_key = f"{payload.message_id}-{payload.user_id}-{payload.emoji}"
        if reaction_key in self.processed_reactions:
            return
        self.processed_reactions.add(reaction_key)
        
        try:
            # Get the channel and message
            channel = self.get_channel(payload.channel_id)
            if not channel:
                return
            
            message = await channel.fetch_message(payload.message_id)
            if not message.attachments:
                return
            
            # Get the user who reacted
            user = await self.fetch_user(payload.user_id)
            if not user:
                return
            
            # Process each image attachment
            images_sent = 0
            for attachment in message.attachments:
                # Check if it's an image
                if not any(attachment.filename.lower().endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.gif', '.webp']):
                    continue
                
                try:
                    # Download the image
                    async with aiohttp.ClientSession() as session:
                        async with session.get(attachment.url) as response:
                            if response.status != 200:
                                continue
                            
                            image_data = await response.read()
                    
                    # Generate UUID and new filename
                    short_uuid = str(uuid.uuid4())[:6]
                    file_extension = Path(attachment.filename).suffix
                    new_filename = f"{Path(attachment.filename).stem}_{short_uuid}{file_extension}"
                    
                    # Create temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
                        temp_file.write(image_data)
                        temp_path = temp_file.name
                    
                    try:
                        # Send to user's DM
                        with open(temp_path, 'rb') as f:
                            await user.send(
                                f"Here's the image you requested from {channel.name}:",
                                file=discord.File(f, filename=new_filename)
                            )
                        images_sent += 1
                        
                        logger.info(f"Sent image {new_filename} to {user.name} via DM")
                        
                    finally:
                        # Clean up temporary file
                        try:
                            os.unlink(temp_path)
                        except:
                            pass
                            
                except discord.Forbidden:
                    logger.error(f"Cannot send DM to user {user.name} - DMs may be disabled")
                    # Optionally, react to the message to indicate DM failed
                    try:
                        await message.add_reaction('❌')
                    except:
                        pass
                    break
                except Exception as e:
                    logger.error(f"Error processing image {attachment.filename}: {e}")
                    continue
            
            # Add a checkmark if images were sent successfully
            if images_sent > 0:
                try:
                    await message.add_reaction('✅')
                except:
                    pass
                    
        except Exception as e:
            logger.error(f"Error in handle_image_dm_reaction: {e}", exc_info=True)

    async def on_message(self, message):
        """Handle incoming messages."""
        user_id = message.author.id
        is_allowed_user = user_id in self.allowed_users
        # Ignore messages from the bot itself.
        if message.author == self.user:
            return
        if self.name == "Bob":
            if (
                message.guild
                and message.channel.id == self.announcement_channel_id
                and message.author.id == self.announcement_author_id
                and self.user.mentioned_in(message)
            ):
                if message.id not in self.campaigns:
                    await self.register_announcement_campaign(message)
                else:
                    logger.debug(
                        "Bob already tracking campaign for message %s; skipping re-registration.",
                        message.id
                    )
                return

        # General DM command handling
        if isinstance(message.channel, discord.DMChannel):
            if self.name == "Bob":
                handled = await self.handle_campaign_contact_response(message)
                if handled:
                    return
                normalized_content = (message.content or "").strip()
                normalized_lower = normalized_content.lower()
                export_triggers = (
                    normalized_lower.startswith("!campaign csv")
                    or normalized_lower.startswith("!campaign_csv")
                    or normalized_lower.startswith("!campaign export")
                    or normalized_lower.startswith("!mmf csv")
                    or normalized_lower == "!campaign"
                )
                if export_triggers:
                    if user_id not in self.allowed_users:
                        await message.channel.send("Sorry, that export command is only available to the Atlas team.")
                        return
                    campaign = self.get_most_recent_campaign()
                    if not campaign:
                        await message.channel.send("I don't have any tracked announcements yet.")
                        return
                    await self.send_campaign_csv_to_user(message, campaign)
                    return
            if message.content.startswith('!delete'):
                try:
                    _, count = message.content.split()
                    count = int(count)
                    if count > 0:
                        deleted = 0
                        async for msg in message.channel.history(limit=100):
                            if deleted >= count:
                                break
                            if msg.author == self.user:
                                await msg.delete()
                                deleted += 1
                                await asyncio.sleep(0.5)  # Delay to avoid rate limit
                        await message.add_reaction('✅')
                        return
                except (ValueError, IndexError):
                    await message.channel.send("Please use the format: !delete [number]")
                    return      

        # Claude access control - allow allowed users in DMs or bot-arena channel
            if self.name == "Claude":
                # Allow access if: user is in allowed list, OR in DM channel, OR in bot-arena channel
                is_dm = isinstance(message.channel, discord.DMChannel)
                is_bot_arena = message.channel.id == 1099070370671243384
                
                if not (is_allowed_user or is_dm or is_bot_arena):
                    await message.channel.send(f"{message.author.mention} I can't help you here, go to <#1195115210181185626>")
                    return
        # Check if the message is from another bot - if so, ignore it
        if message.author.id in self.ai_users:
            logger.info(f"{self.name} ignoring message from bot {self.ai_users[message.author.id]} (ID: {message.author.id})")
            return
        
        # Check if the bot is mentioned in a public or allowed context.
        is_mentioned = self.user.mentioned_in(message)
        is_in_thread = isinstance(message.channel, discord.Thread)

        is_dm = isinstance(message.channel, discord.DMChannel)
        if is_dm and not is_allowed_user:
            return

        parent_channel_id = None
        if is_in_thread and hasattr(message.channel, "parent") and message.channel.parent:
            parent_channel_id = message.channel.parent.id

        channel_is_allowed = message.channel.id in self.allowed_channels
        thread_parent_allowed = parent_channel_id in self.allowed_channels if parent_channel_id else False

        should_handle = False
        if is_dm:
            should_handle = True  # Allowed DM users already filtered above
        elif is_mentioned:
            if is_allowed_user:
                should_handle = True
            elif channel_is_allowed:
                should_handle = True
            elif is_in_thread and thread_parent_allowed:
                should_handle = True

        if should_handle:
            try:
                await self.handle_message(message)
            except Exception as e:
                logger.error(f"Error handling message in {self.name} bot: {e}", exc_info=True)
                await message.channel.send(f"Sorry, I encountered an error: {str(e)}")

    async def on_raw_reaction_add(self, payload):
        """React to emoji events for image DMs and Bob's campaign tracking."""
        if self.image_dm_enabled:
            try:
                await self.handle_image_dm_reaction(payload)
            except Exception as exc:
                logger.error("Error in handle_image_dm_reaction: %s", exc, exc_info=True)

        if self.name == "Bob":
            await self.handle_campaign_reaction(payload)

    async def handle_download_command(
        self,
        message,
        requested_count: int,
        target_username: str | None = None,
        target_user_id: int | None = None
    ):
        """Handle George's !download command to DM recent images."""
        if requested_count <= 0:
            await message.channel.send(f"{message.author.mention} use `!download <positive number>`.")
            return

        async with message.channel.typing():
            attachments = await self._collect_recent_images(
                message,
                requested_count,
                target_username=target_username,
                target_user_id=target_user_id
            )
            if not attachments:
                await message.channel.send(
                    f"{message.author.mention} I couldn't find any matching images before this command."
                )
                return
            attachments = attachments[:requested_count]
            temp_dir = None
            saved_paths = []
            try:
                temp_dir, saved_paths = await self._save_attachments_to_temp_dir(attachments)
                if not saved_paths:
                    await message.channel.send(
                        f"{message.author.mention} I couldn't cache those images. Try again in a moment."
                    )
                    return

                zip_filename = f"george_images_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
                zip_path = Path(temp_dir) / zip_filename
                await asyncio.to_thread(self._zip_files, saved_paths, zip_path)

                link_info = await self._publish_download_bundle(zip_path, zip_filename, DOWNLOAD_TTL_SECONDS)
                if link_info:
                    dm_sent = await self._send_download_link(
                        message,
                        link_info["url"],
                        len(saved_paths),
                        DOWNLOAD_TTL_SECONDS
                    )
                    if dm_sent:
                        ack = (
                            f"{message.author.mention} sent {len(saved_paths)} image(s) via DM link. "
                            f"The link expires in {self._format_ttl(DOWNLOAD_TTL_SECONDS)}."
                        )
                        if len(saved_paths) < requested_count:
                            ack += " That's everything I could find."
                        await message.channel.send(ack)
                    else:
                        await self._delete_shared_file(link_info["path"])
                    return

                send_status = await self._send_zip_via_dm(
                    message,
                    zip_path,
                    zip_filename,
                    len(saved_paths)
                )

                dm_sent = False
                if send_status == "too_large":
                    await message.channel.send(
                        f"{message.author.mention} archive was too large, sending images individually."
                    )
                    fallback_sent = await self._send_images_individually(message, saved_paths)
                    if not fallback_sent:
                        return
                    dm_sent = True
                elif send_status == "sent":
                    dm_sent = True
                else:
                    return

                if dm_sent:
                    ack = f"{message.author.mention} sent {len(saved_paths)} image(s) to your DMs."
                    if len(saved_paths) < requested_count:
                        ack += " That's everything I could find."
                    await message.channel.send(ack)
            except Exception as exc:
                logger.error("Error handling download command: %s", exc, exc_info=True)
                if message.channel:
                    await message.channel.send(
                        f"{message.author.mention} I hit a snag while packaging those images."
                    )
            finally:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)

    async def _collect_recent_images(
        self,
        message,
        target_count: int,
        batch_size: int = 5,
        target_username: str | None = None,
        target_user_id: int | None = None
    ):
        """Return attachments for the most recent images in this channel/thread."""
        collected = []
        if target_count <= 0:
            return collected
        batch_size = max(1, min(batch_size, 5))

        last_message = message
        normalized_target = (target_username or "").lower().strip() or None
        normalized_target = normalized_target.lstrip("@") if normalized_target else None
        normalized_target_simple = (
            re.sub(r"[|]+", " ", normalized_target).strip() if normalized_target else None
        )

        if target_user_id or normalized_target:
            return await self._collect_user_images(
                message,
                target_count,
                batch_size,
                target_user_id=target_user_id,
                target_username=normalized_target,
                target_username_simple=normalized_target_simple,
            )

        fetch_limit = 100
        cursor = message
        while len(collected) < target_count:
            batch = [
                msg async for msg in message.channel.history(limit=fetch_limit, before=cursor)
            ]
            if not batch:
                break
            cursor = batch[-1]
            for past_message in batch:
                if past_message.author.id != self.user.id:
                    continue
                if not past_message.attachments:
                    continue
                for attachment in past_message.attachments:
                    if not self._attachment_is_image(attachment):
                        continue
                    collected.append(attachment)
                    if len(collected) >= target_count:
                        return collected

        return collected

    async def _collect_user_images(
        self,
        message,
        target_count: int,
        batch_size: int,
        target_user_id: int | None,
        target_username: str | None,
        target_username_simple: str | None,
    ):
        collected = []
        cursor = message

        def author_matches(past_message):
            if target_user_id:
                return past_message.author.id == target_user_id
            if not target_username:
                return False
            author_name = (past_message.author.name or "").lower()
            nick = getattr(past_message.author, "nick", None)
            global_name = getattr(past_message.author, "global_name", None)
            discriminator = getattr(past_message.author, "discriminator", None)
            candidate_names = [
                author_name,
                (nick or "").lower(),
                (global_name or "").lower(),
                f"{past_message.author.name}#{discriminator}".lower() if discriminator else "",
            ]
            compact_target = re.sub(r"[^\w]+", "", target_username)
            for candidate in candidate_names:
                candidate = candidate.strip()
                if not candidate:
                    continue
                if target_username == candidate:
                    return True
                if target_username_simple and target_username_simple == candidate:
                    return True
                if target_username in candidate or (
                    target_username_simple and target_username_simple in candidate
                ):
                    return True
                compact_candidate = re.sub(r"[^\w]+", "", candidate)
                if compact_candidate and compact_candidate == compact_target:
                    return True
            return False

        fetch_limit = 100
        while len(collected) < target_count:
            batch = [
                msg async for msg in message.channel.history(limit=fetch_limit, before=cursor)
            ]
            if not batch:
                break
            cursor = batch[-1]
            for past_message in batch:
                if not author_matches(past_message):
                    continue
                if not past_message.attachments:
                    continue
                for attachment in past_message.attachments:
                    if not self._attachment_is_image(attachment):
                        continue
                    collected.append(attachment)
                    if len(collected) >= target_count:
                        return collected

        return collected

    def _attachment_is_image(self, attachment) -> bool:
        """Check if attachment appears to be an image."""
        content_type = (attachment.content_type or "").lower()
        if content_type.startswith("image/"):
            return True
        filename = (attachment.filename or "").lower()
        image_exts = ('.png', '.jpg', '.jpeg', '.gif', '.webp')
        return any(filename.endswith(ext) for ext in image_exts)

    async def _save_attachments_to_temp_dir(self, attachments, throttle_seconds: float = 0.015):
        """Persist attachments to a temp folder with UUID filenames."""
        temp_dir = tempfile.mkdtemp(
            prefix=f"{self.name.lower()}_dl_",
            dir=str(DOWNLOAD_STORAGE_DIR)
        )
        saved_paths = []
        try:
            for attachment in attachments:
                if throttle_seconds:
                    await asyncio.sleep(throttle_seconds)
                data = await attachment.read()
                if not data:
                    continue
                suffix = Path(attachment.filename or "").suffix or ".png"
                file_path = Path(temp_dir) / f"{uuid.uuid4().hex}{suffix}"
                await asyncio.to_thread(file_path.write_bytes, data)
                saved_paths.append(file_path)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        return temp_dir, saved_paths

    async def _publish_download_bundle(self, zip_path: Path, original_filename: str, ttl_seconds: int):
        """Move the zip into the shared download directory and return public link metadata."""
        if not DOWNLOAD_BASE_URL:
            return None

        storage_dir = DOWNLOAD_STORAGE_DIR
        storage_dir.mkdir(parents=True, exist_ok=True)

        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(original_filename).name or "george_download.zip")
        token = uuid.uuid4().hex
        dest_name = f"{token}_{safe_name}"
        dest_path = storage_dir / dest_name

        await asyncio.to_thread(shutil.move, zip_path, dest_path)
        self._schedule_download_cleanup(dest_path, ttl_seconds)

        public_url = f"{DOWNLOAD_BASE_URL.rstrip('/')}/downloads/{dest_name}"
        logger.info(
            "George published download bundle %s (%s bytes) to %s",
            dest_name,
            dest_path.stat().st_size if dest_path.exists() else "unknown",
            public_url,
        )
        return {
            "url": public_url,
            "path": dest_path,
        }

    def _schedule_download_cleanup(self, file_path: Path, delay_seconds: int):
        """Schedule deletion of a shared download file."""
        async def _cleanup():
            try:
                await asyncio.sleep(max(1, delay_seconds))
                await self._delete_shared_file(file_path)
            except Exception as exc:
                logger.warning("Cleanup task failed for %s: %s", file_path, exc)

        asyncio.create_task(_cleanup())

    async def _delete_shared_file(self, file_path: Path):
        """Delete a shared download file if it exists."""
        try:
            await asyncio.to_thread(file_path.unlink)
            logger.info("Deleted expired download file %s", file_path)
        except FileNotFoundError:
            return
        except Exception as exc:
            logger.warning("Failed to delete download file %s: %s", file_path, exc)

    async def _send_download_link(self, message, download_url: str, image_count: int, ttl_seconds: int) -> bool:
        """DM the download link to the requester."""
        ttl_text = self._format_ttl(ttl_seconds)
        try:
            dm_channel = await message.author.create_dm()
            location_hint = self._format_channel_reference(message.channel)
            intro = (
                f"I bundled {image_count} image(s) {location_hint}."
                if location_hint
                else f"I bundled {image_count} image(s)."
            )
            body = (
                f"{intro}\nDownload them here within {ttl_text}:\n{download_url}\n"
                f"This link expires after {ttl_text}; the file is deleted afterwards."
            )
            await dm_channel.send(body)
            return True
        except discord.Forbidden:
            await message.channel.send(
                f"{message.author.mention} I can't DM you. Please enable DMs and try again."
            )
        except Exception as exc:
            logger.error("Failed to DM download link: %s", exc, exc_info=True)
            await message.channel.send(
                f"{message.author.mention} I couldn't deliver the download link."
            )
        return False

    def _zip_files(self, file_paths, zip_path: Path):
        """Zip the saved files."""
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file_path in file_paths:
                archive.write(file_path, arcname=file_path.name)

    async def _send_zip_via_dm(self, message, zip_path: Path, zip_filename: str, image_count: int) -> str:
        """Send the prepared zip file to the requesting user via DM.

        Returns:
            "sent" on success
            "too_large" if Discord rejects due to size
            "dm_blocked" if recipient blocks DMs
            "failed" for other errors
        """
        try:
            dm_channel = await message.author.create_dm()
            location_hint = self._format_channel_reference(message.channel)
            intro = (
                f"Here are the last {image_count} image(s) I posted {location_hint}."
                if location_hint
                else f"Here are the last {image_count} image(s) I posted."
            )
            await dm_channel.send(intro)
            with open(zip_path, "rb") as zip_file:
                await dm_channel.send(file=discord.File(zip_file, filename=zip_filename))
            return "sent"
        except discord.Forbidden:
            await message.channel.send(
                f"{message.author.mention} I can't DM you. Please enable DMs and try again."
            )
            return "dm_blocked"
        except discord.HTTPException as exc:
            if exc.status == 413 or getattr(exc, "code", None) == 40005:
                logger.info("Zip archive too large for Discord DM (size=%s bytes)", zip_path.stat().st_size)
                return "too_large"
            logger.error("HTTP error sending zip via DM: %s", exc, exc_info=True)
            await message.channel.send(
                f"{message.author.mention} I couldn't deliver the download archive."
            )
            return "failed"
        except Exception as exc:
            logger.error("Failed to DM download archive: %s", exc, exc_info=True)
            await message.channel.send(
                f"{message.author.mention} I couldn't deliver the download archive."
            )
            return "failed"

    async def _send_images_individually(self, message, saved_paths: list[Path]) -> bool:
        """Fallback: send each image file individually via DM."""
        if not saved_paths:
            return False
        try:
            dm_channel = await message.author.create_dm()
            location_hint = self._format_channel_reference(message.channel)
            intro = (
                f"Sending {len(saved_paths)} image(s) {location_hint} individually since the archive was too large."
                if location_hint
                else f"Sending {len(saved_paths)} image(s) individually since the archive was too large."
            )
            await dm_channel.send(intro)

            for file_path in saved_paths:
                try:
                    with open(file_path, "rb") as image_file:
                        await dm_channel.send(file=discord.File(image_file, filename=file_path.name))
                except discord.HTTPException as exc:
                    if exc.status == 413 or getattr(exc, "code", None) == 40005:
                        logger.warning("Skipping file %s because Discord rejected it (too large).", file_path.name)
                        await dm_channel.send(
                            f"Skipping `{file_path.name}` because Discord rejected the upload (too large)."
                        )
                        continue
                    raise
            return True
        except discord.Forbidden:
            await message.channel.send(
                f"{message.author.mention} I can't DM you. Please enable DMs and try again."
            )
        except Exception as exc:
            logger.error("Failed to DM images individually: %s", exc, exc_info=True)
            await message.channel.send(
                f"{message.author.mention} I couldn't deliver the images individually either."
            )
        return False

    def _format_ttl(self, seconds: int) -> str:
        """Return a human-readable TTL string."""
        if seconds < 60:
            return f"{seconds} second{'s' if seconds != 1 else ''}"
        minutes = seconds // 60
        if minutes < 60:
            return f"{minutes} minute{'s' if minutes != 1 else ''}"
        hours = minutes // 60
        return f"{hours} hour{'s' if hours != 1 else ''}"

    def _format_channel_reference(self, channel) -> str:
        """Return a short description of the channel/thread for DM copy."""
        if isinstance(channel, discord.DMChannel):
            return "in this DM"
        if isinstance(channel, discord.Thread):
            parent = getattr(channel, "parent", None)
            if parent and getattr(parent, "name", None):
                return f"in #{parent.name} › {channel.name}"
            if getattr(channel, "name", None):
                return f"in thread {channel.name}"
            return "in this thread"
        channel_name = getattr(channel, "name", None)
        if channel_name:
            return f"in #{channel_name}"
        return ""

    async def handle_message(self, message):
        """Enhanced message handling with non-blocking LLM response processing."""
        # Check if we've already processed this message
        message_id = message.id
        if message_id in self.processed_messages:
            return

        channel_id = message.channel.id

        # Mark message as processed (with size limit to prevent memory leaks)
        self.processed_messages.add(message_id)
        if len(self.processed_messages) > 100:  # Keep only last 100 processed messages
            oldest_messages = list(self.processed_messages)[:50]  # Remove oldest 50
            for old_msg_id in oldest_messages:
                self.processed_messages.discard(old_msg_id)
        
        user_id = message.author.id
        user_name = self.ai_users.get(user_id, self.allowed_users.get(user_id, str(user_id)))
        raw_content = message.content or ""
        user_message = raw_content.strip()

        # George-specific download command handling
        if self.name == "George":
            target_member = next((m for m in message.mentions if m.id != self.user.id), None)
            command_view = raw_content
            for pattern in (f"<@{self.user.id}>", f"<@!{self.user.id}>"):
                command_view = command_view.replace(pattern, " ")
            normalized_command = re.sub(r"\s+", " ", command_view).strip()
            if normalized_command.lower().startswith("!download"):
                remainder = normalized_command[len("!download"):].strip()
                if not remainder:
                    await message.channel.send(f"{message.author.mention} usage: `!download <count>` or `!download <user> <count>`.")
                    return

                number_match = re.search(r"(\d+)\s*$", remainder)
                if not number_match:
                    await message.channel.send(f"{message.author.mention} include how many images to fetch, e.g. `!download 10`.")
                    return

                count_str = number_match.group(1)
                try:
                    requested_count = int(count_str)
                except ValueError:
                    requested_count = 0

                handle_text = remainder[:number_match.start()].strip()
                handle_text = re.sub(r"[|]+", " ", handle_text).strip()
                handle_text = handle_text.strip("@")

                if handle_text:
                    await self.handle_download_command(
                        message,
                        requested_count,
                        target_username=handle_text or None,
                        target_user_id=getattr(target_member, "id", None)
                    )
                elif target_member:
                    await self.handle_download_command(
                        message,
                        requested_count,
                        target_user_id=target_member.id
                    )
                else:
                    await self.handle_download_command(message, requested_count)
                return

        # Skip specific channels
        if message.channel.id == 775589136752443403:
            return

        # Prepare variables for image handling
        image_urls = []
        user_input_for_llm = user_message # Default to user message text

        # Specific logic for Bob to handle images
        if self.name == "Bob" and message.attachments:
            logger.info("Bob is handling a message with attachments.")
            for attachment in message.attachments:
                if self.is_supported_image(attachment.filename):
                    image_urls.append(attachment.url)
                    logger.info(f"Added image URL for Bob: {attachment.url}")
            # User input text remains the message content
            user_input_for_llm = user_message
            logger.info(f"Bob will process {len(image_urls)} images with text: '{user_input_for_llm}'")
        else:
            # Fallback or other bots: use existing attachment processing
            # This might create a list payload if an image is attached for other bots
            user_input_for_llm = await self.process_attachments(message, user_message, user_name)

        # Get channel history - CUSTOM FOR GEORGE AND CLAUDE (approved users)
        if self.name == "George":
            channel_history_text = await fetch_messages(message.channel.id, self.token, total_limit=50)
        elif self.name == "Claude" and message.author.id in allowed_users:
            channel_history_text = await fetch_messages(message.channel.id, self.token, total_limit=50)
        else:
            # Get channel history
            channel_history_text = await fetch_messages(message.channel.id, self.token)
        history_text = self.format_history(channel_history_text)

        # Build user map for mention replacement
        self.build_user_map(channel_history_text)

        recent_channel_images = []
        recent_videos = []
        if self.name == "Bob":
            recent_channel_images = self.collect_recent_images(channel_history_text)
            recent_videos = self.get_recent_videos(message.channel.id)

        # Handle message queue if enabled
        if self.message_queue:
            await self.message_queue.put((user_message, message.channel, history_text))
            return

        # Prepare arguments for get_response
        response_args = {
            'user_input': user_input_for_llm,
            'history_text': history_text,
            ('bob_system_prompt' if self.name == "Bob" else 'system_prompt'): self.system_prompt, 
            'discord_channel': message.channel
        }

        # Add image_urls specifically for Bob
        if self.name == "Bob" and image_urls:
            response_args['image_urls'] = image_urls
        if self.name == "Bob" and recent_channel_images:
            response_args['recent_images'] = recent_channel_images
        if self.name == "Bob":
            response_args['recent_videos'] = recent_videos

        # Clean up args: remove system_prompt if bob_system_prompt exists, and vice versa
        if self.name == "Bob":
            response_args.pop('system_prompt', None)
        else:
            response_args.pop('bob_system_prompt', None)

        # Start typing indicator and create non-blocking task for LLM response
        async def start_typing_and_process():
            async with message.channel.typing():
                # Start the LLM response task in background
                task = asyncio.create_task(self.process_llm_response_task(message, response_args))
                # Track the task
                self.active_response_tasks[message_id] = task
                
                # Wait for the task to complete (but typing indicator keeps Discord responsive)
                await task
        
        # Create the typing+processing task but don't await it here
        # This allows the Discord event loop to continue processing other events
        asyncio.create_task(start_typing_and_process())

    async def send_chunked_message(self, channel, content):
        """Send a long response in multiple chunks with improved async handling."""
        if not content:
            return

        max_length = 1900  # Leave room for mention prefix and formatting
        chunks = []
        current_pos = 0

        while current_pos < len(content):
            if len(content) - current_pos <= max_length:
                chunks.append(content[current_pos:])
                break

            split_candidates = [
                content.rfind('. ', current_pos, current_pos + max_length),
                content.rfind('? ', current_pos, current_pos + max_length),
                content.rfind('! ', current_pos, current_pos + max_length),
                content.rfind('\n', current_pos, current_pos + max_length),
                content.rfind(' ', current_pos, current_pos + max_length)
            ]

            split_point = max(x for x in split_candidates if x != -1)

            if split_point <= current_pos:
                split_point = current_pos + max_length

            chunks.append(content[current_pos:split_point].strip(' \t'))
            current_pos = split_point + 1

        for i, chunk in enumerate(chunks):
            try:
                if len(chunks) > 1:
                    chunk = f"[{i+1}/{len(chunks)}] {chunk}"
                await channel.send(chunk)
                if i < len(chunks) - 1:
                    await asyncio.sleep(0.5)
            except discord.errors.HTTPException as e:
                logger.error(f"Error sending message chunk {i+1}/{len(chunks)}: {str(e)}")
                try:
                    await channel.send("Error: Message chunk failed to send. Please try again.")
                except:
                    pass
                break
            await asyncio.sleep(0)

    async def save_thinking_process(self, thinking_text, message_id):
        """Save thinking process - placeholder for non-thinking bots like Sybil."""
        # For non-thinking bots, just return None since there's no thinking to save
        return None

    async def send_chunked_response(self, channel, content, thinking_file=None):
        """Send a response with optional thinking file - delegates to send_chunked_message."""
        # thinking_file is ignored since Sybil doesn't generate thinking files
        await self.send_chunked_message(channel, content)

    def replace_user_mentions(self, response_text, message):
        """Replace @mentions with proper Discord mentions while preserving formatting."""
        if not hasattr(self, 'user_map'):
            return response_text

        lines = response_text.split('\n')
        final_lines = []

        for line in lines:
            words = line.split()
            final_words = []

            for w in words:
                if w.startswith('@'):
                    raw_name = w[1:].lower()
                    if raw_name not in self.user_map and message.guild is not None:
                        member = discord.utils.find(
                            lambda m: m.name.lower() == raw_name or (m.nick and m.nick.lower() == raw_name),
                            message.guild.members
                        )
                        if member:
                            self.user_map[raw_name] = member.id

                    if raw_name in self.user_map:
                        final_words.append(f"<@{self.user_map[raw_name]}>")
                    else:
                        final_words.append(w)
                else:
                    final_words.append(w)

            final_lines.append(" ".join(final_words).strip())

        return "\n".join(line for line in final_lines if line)

    async def process_message_queue(self):
        """Process messages in queue for bots that use message queues."""
        if not self.message_queue:
            return

        while True:
            try:
                user_input, channel, history_text = await self.message_queue.get()

                original_message = None
                if hasattr(channel, 'last_message') and channel.last_message:
                    original_message = channel.last_message
                elif hasattr(channel, 'history'):
                    async for message in channel.history(limit=1):
                        original_message = message
                        break

                response = await self.get_response(user_input, self.system_prompt, history_text)

                def get_mention_prefix():
                    if original_message and hasattr(original_message.author, 'mention'):
                        return f"{original_message.author.mention} "
                    return ""

                if hasattr(response, 'content') and isinstance(response.content, list):
                    thinking_text = ""
                    response_content = []

                    for block in response.content:
                        if hasattr(block, 'type'):
                            if block.type == 'thinking':
                                thinking_text = block.thinking
                            elif block.type == 'text':
                                text = block.text.strip()
                                if text:
                                    lines = text.split('\n')

                                    for line in lines:
                                        line = line.strip()
                                        if line:
                                            if line.startswith(('- ', '• ', '* ')):
                                                response_content.append(f"{line}")
                                            elif line.startswith('#'):
                                                response_content.append(f"\n{line}")
                                            elif line.startswith('```'):
                                                response_content.append(line)
                                            else:
                                                response_content.append(f"{line}")
                                        else:
                                            response_content.append('')

                    # Send thinking as a separate markdown block if available
                    if thinking_text:
                        thinking_message = f"**Thinking Process:**\n```\n{thinking_text}\n```"
                        await self.send_chunked_message(channel, thinking_message)

                    if response_content:
                        mention_prefix = get_mention_prefix()
                        response_text = '\n'.join(response_content)
                        response_text = mention_prefix + self.replace_user_mentions(response_text, original_message) if original_message else response_text
                        await self.send_chunked_message(channel, response_text)

                elif isinstance(response, tuple):
                    thinking_text, response_text = response
                    thinking_file = None
                    if thinking_text:
                        thinking_file = await self.save_thinking_process(thinking_text, original_message.id if original_message else None)
                    if response_text:
                        mention_prefix = get_mention_prefix()
                        response_text = mention_prefix + self.replace_user_mentions(response_text, original_message) if original_message else response_text
                        await self.send_chunked_response(channel, response_text, thinking_file)

                elif isinstance(response, dict):
                    video_metadata = response.get("video_metadata")
                    if response.get("content"):
                        mention_prefix = get_mention_prefix()
                        content_str = self.replace_user_mentions(response["content"], original_message) if original_message else response["content"]
                        content_str = mention_prefix + content_str
                        await self.send_chunked_message(channel, content_str)
                    
                    # Handle image from URL
                    if response.get("image_url"):
                        await channel.send(response["image_url"])
                    
                    # Handle image from local file path (new Bob method)
                    if response.get("image_path"):
                        try:
                            with open(response["image_path"], 'rb') as img_file:
                                image_file = discord.File(img_file)
                                await channel.send(file=image_file)
                                logger.info(f"Sent image from file: {response['image_path']}")
                            
                            # Clean up the image file after sending
                            try:
                                os.remove(response["image_path"])
                                logger.info(f"Deleted temporary image file: {response['image_path']}")
                            except Exception as cleanup_error:
                                logger.warning(f"Failed to clean up image file: {cleanup_error}")
                        except Exception as e:
                            logger.error(f"Error sending image file: {e}")
                            await channel.send("Sorry, I couldn't send the generated image.")

                    # Handle video from local file path
                    if response.get("video_path"):
                        try:
                            with open(response["video_path"], 'rb') as video_file_handle:
                                video_file = discord.File(video_file_handle)
                                await channel.send(file=video_file)
                                logger.info(f"Sent video from file: {response['video_path']}")

                            if self.name == "Bob" and video_metadata:
                                self.store_generated_video(message.channel.id, video_metadata)

                            try:
                                os.remove(response["video_path"])
                                logger.info(f"Deleted temporary video file: {response['video_path']}")
                            except Exception as cleanup_error:
                                logger.warning(f"Failed to clean up video file: {cleanup_error}")
                        except Exception as e:
                            logger.error(f"Error sending video file: {e}")
                            await channel.send("Sorry, I couldn't send the generated video.")
                    elif self.name == "Bob" and video_metadata:
                        self.store_generated_video(message.channel.id, video_metadata)

                elif response:
                    mention_prefix = get_mention_prefix()
                    response_text = mention_prefix + self.replace_user_mentions(response, original_message) if original_message else response
                    await self.send_chunked_message(channel, response_text)

                self.message_queue.task_done()

            except Exception as e:
                logger.error(f"Error processing message from queue: {e}", exc_info=True)
                try:
                    error_message = f"Sorry, I encountered an error while processing your message: {str(e)}"
                    await channel.send(error_message)
                except:
                    logger.error("Failed to send error message to channel")
                finally:
                    self.message_queue.task_done()
                    continue

    def is_supported_image(self, filename):
        """Check if the file is a supported image type."""
        return any(filename.lower().endswith(ext) for ext in self.supported_image_types)

    def encode_image(self, image_path):
        """Encode image to base64 string."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    async def process_image(self, image_path, prompt):
        """Process image using Gemini API."""
        if not self.client:
            return "Image processing is not configured for this bot."

        try:
            base64_image = self.encode_image(image_path)
            response = self.client.chat.completions.create(
                model="gemini-3.1-flash-image-preview",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }]
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            return f"Sorry, I encountered an error processing the image: {str(e)}"

    async def process_attachments(self, message, user_input, user_name):
        """Process message attachments."""
        if not message.attachments:
            return user_input

        text_content = user_input
        image_payloads = []

        for attachment in message.attachments:
            filename = (attachment.filename or "").lower()
            content_type = attachment.content_type or ""

            if filename.endswith('.txt'):
                try:
                    text_bytes = await attachment.read()
                    decoded = text_bytes.decode('utf-8', errors='ignore')
                    text_content = (
                        f"{text_content}\n\nAttached text ({attachment.filename}):\n{decoded}"
                        if text_content else decoded
                    )
                except Exception as text_error:
                    logger.warning("Failed to read text attachment %s: %s", attachment.filename, text_error)
                continue

            if content_type.startswith('image/'):
                try:
                    # Use async download instead of blocking httpx.get
                    image_bytes = await download_file(attachment.url)
                    if image_bytes:
                        image_data = base64.b64encode(image_bytes).decode("utf-8")
                        image_payloads.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": content_type,
                                    "data": image_data,
                                },
                            }
                        )
                    else:
                        logger.warning("Failed to download image attachment: %s", attachment.filename)
                except Exception as image_error:
                    logger.error("Failed to process attachment %s: %s", attachment.url, image_error)
                continue

        if image_payloads:
            image_payloads.append(
                {
                    "type": "text",
                    "text": text_content or f"This message is from {user_name} and included images.",
                }
            )
            return image_payloads

        return text_content

    def build_user_map(self, channel_history):
        """Build map of usernames to user IDs."""
        self.user_map = {
            msg['username'].lower(): msg['user_id']
            for msg in channel_history
        }

    def format_history(self, channel_history):
        """Format channel history into a text block."""
        history_text = '\n'.join(
            [f"{msg['timestamp']}: {msg['username']}: {msg['content']}" for msg in channel_history]
        )
        history_text += f"\nTotal messages fetched: {len(channel_history)}"
        return history_text

    def collect_recent_images(self, channel_history, limit=5):
        """Return metadata for the most recent image attachments in the channel."""
        recent_images = []
        seen_urls = set()

        for message in reversed(channel_history):
            for attachment in reversed(message.get('attachment_details', [])):
                url = attachment.get('url')
                if not url or url in seen_urls:
                    continue

                filename = attachment.get('filename')
                candidate_name = filename or url.split('/')[-1].split('?')[0]
                if not candidate_name or not self.is_supported_image(candidate_name):
                    continue

                seen_urls.add(url)
                recent_images.append({
                    'image_id': attachment.get('attachment_id') or f"{message.get('message_id')}",
                    'url': url,
                    'filename': filename or candidate_name,
                    'timestamp': message.get('timestamp'),
                    'uploaded_by': message.get('username'),
                    'message_content': message.get('content', ''),
                })

                if len(recent_images) >= limit:
                    return recent_images

        return recent_images

    def store_generated_video(self, channel_id, video_metadata, limit=10):
        """Persist metadata about generated or remixed videos for future remixing."""
        if not video_metadata or not video_metadata.get('video_id'):
            return

        metadata_copy = dict(video_metadata)
        metadata_copy.setdefault('created_at', datetime.now(timezone.utc).isoformat())
        video_id = metadata_copy.get('video_id')
        if video_id and not video_id.startswith("video_"):
            metadata_copy['video_id'] = f"video_{video_id}"
            metadata_copy.setdefault('video_id_short', video_id)
        elif video_id:
            metadata_copy.setdefault('video_id_short', video_id[6:] if video_id.startswith("video_") else video_id)

        videos = self.generated_videos.setdefault(channel_id, [])
        videos[:] = [video for video in videos if video.get('video_id') != metadata_copy['video_id']]
        videos.append(metadata_copy)
        if len(videos) > limit:
            del videos[:-limit]

    def get_recent_videos(self, channel_id, limit=5):
        """Return the most recent generated/remixed videos for the channel."""
        videos = self.generated_videos.get(channel_id, [])
        if not videos:
            return []
        return [dict(video) for video in reversed(videos[-limit:])]

    async def cleanup_tasks(self):
        """Clean up any active response tasks on shutdown."""
        if self.active_response_tasks:
            logger.info(f"Cleaning up {len(self.active_response_tasks)} active response tasks for {self.name}")
            for message_id, task in self.active_response_tasks.items():
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        logger.info(f"Cancelled task for message {message_id}")
            self.active_response_tasks.clear()

    async def start_bot(self):
        """Start the bot with message queue if enabled."""
        try:
            if self.message_queue:
                await asyncio.gather(
                    self.start(self.token),
                    self.process_message_queue()
                )
            else:
                await self.start(self.token)
        except Exception as e:
            logger.error(f"Error in start_bot for {self.name}: {e}")
            raise
        finally:
            await self.cleanup_tasks()

class ClaudeBot(MultiBot):
    """Enhanced Claude bot with advanced file handling and analysis capabilities"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.analysis_cache = {}  # Cache for file analyses
        self.conversation_memory = {}  # Enhanced memory per channel

    async def handle_message(self, message):
        """Enhanced message handling for Claude with file support (non-blocking)."""
        user_id = message.author.id

        # Check if the message is from another bot - if so, ignore it
        if user_id in self.ai_users:
            logger.info(f"{self.name} ignoring message from bot {self.ai_users[user_id]} (ID: {user_id})")
            return

        user_name = self.ai_users.get(user_id, self.allowed_users.get(user_id, str(user_id)))
        user_message = message.content.strip()

        # Skip if in specific channels
        if message.channel.id == 775589136752443403:
            return
        # Claude access control in handle_message method
        if self.name == "Claude":
            is_dm = isinstance(message.channel, discord.DMChannel)
            is_allowed_user = user_id in self.allowed_users
            is_bot_arena = message.channel.id == 1099070370671243384

            if not (is_allowed_user or is_dm or is_bot_arena):
                await message.channel.send("I can't help you here, go to #bot-arena")
                return

        # Initialize conversation memory for this channel
        channel_id = message.channel.id
        if channel_id not in self.conversation_memory:
            self.conversation_memory[channel_id] = {
                "file_history": [],
                "topics": [],
                "last_activity": datetime.now()
            }

        # Process any attachments
        attachments_to_process = []
        if message.attachments:
            logger.info(f"Claude processing {len(message.attachments)} attachments")
            attachments_to_process = list(message.attachments)

            # Store file info in conversation memory
            for att in message.attachments:
                self.conversation_memory[channel_id]["file_history"].append({
                    "filename": att.filename,
                    "type": os.path.splitext(att.filename)[1],
                    "timestamp": datetime.now().isoformat(),
                    "user": user_name
                })

        # Check for special commands (these are quick, handle inline)
        if user_message.startswith("!analyze"):
            await self.analyze_conversation_files(message)
            return
        elif user_message.startswith("!summary"):
            await self.provide_conversation_summary(message)
            return
        elif user_message.startswith("!export"):
            await self.export_analysis(message)
            return

        # Fire off the LLM work as a background task so the event loop stays free
        async def _claude_typing_and_respond():
            try:
                async with message.channel.typing():
                    # Get channel history
                    channel_history_text = await fetch_messages(message.channel.id, self.token)
                    history_text = self.format_history(channel_history_text)

                    # Build user map for mention replacement
                    self.build_user_map(channel_history_text)

                    # Gate concurrent LLM calls
                    async with self.llm_semaphore:
                        response = await get_anthropic_response(
                            claude_system_prompt=self.system_prompt,
                            history_text=history_text,
                            user_input=user_message,
                            attachments=attachments_to_process
                        )

                    # Process response
                    if response:
                        await self.send_claude_response(message, response)
                    else:
                        await message.channel.send("*sighs* something went wrong with my processing. maybe try again?")
            except Exception as e:
                logger.error(f"Error in Claude response task: {e}", exc_info=True)
                try:
                    await message.channel.send(f"Sorry, I encountered an error: {str(e)}")
                except Exception:
                    logger.error("Failed to send error message to channel")

        asyncio.create_task(_claude_typing_and_respond())

    async def send_claude_response(self, message, response):
        """Send Claude's response with proper formatting"""
        if hasattr(response, 'content') and isinstance(response.content, list):
            response_parts = []

            for block in response.content:
                if hasattr(block, 'type'):
                    if block.type == 'text':
                        response_parts.append(block.text)

            if response_parts:
                full_response = '\n'.join(response_parts)
                mention_prefix = f"{message.author.mention} "
                full_response = mention_prefix + self.replace_user_mentions(full_response, message)

                # Claude's responses often have rich formatting, preserve it
                await self.send_chunked_message(message.channel, full_response)

    async def analyze_conversation_files(self, message):
        """Analyze all files shared in the conversation"""
        channel_id = message.channel.id
        if channel_id not in self.conversation_memory:
            await message.channel.send("*shrugs* no files to analyze in this conversation yet")
            return

        file_history = self.conversation_memory[channel_id]["file_history"]
        if not file_history:
            await message.channel.send("*looks around* haven't seen any files here")
            return

        analysis_msg = "## file analysis summary\n\n"
        analysis_msg += f"found **{len(file_history)}** files in this conversation:\n\n"

        for file_info in file_history[-10:]:  # Last 10 files
            analysis_msg += f"- `{file_info['filename']}` ({file_info['type']}) by {file_info['user']}\n"

        await self.send_chunked_message(message.channel, analysis_msg)

    async def provide_conversation_summary(self, message):
        """Provide a summary of the conversation including files and topics"""
        channel_id = message.channel.id
        memory = self.conversation_memory.get(channel_id, {})

        summary = "## conversation summary\n\n"

        if memory.get("file_history"):
            summary += f"**files shared:** {len(memory['file_history'])}\n"
            file_types = {}
            for f in memory['file_history']:
                ext = f['type']
                file_types[ext] = file_types.get(ext, 0) + 1

            summary += "**file types:**\n"
            for ext, count in file_types.items():
                summary += f"- {ext}: {count}\n"

        summary += f"\n*confidence: ~85%*"

        await self.send_chunked_message(message.channel, summary)

    async def export_analysis(self, message):
        """Export analysis results as a markdown file"""
        channel_id = message.channel.id
        memory = self.conversation_memory.get(channel_id, {})

        export_content = f"# Discord Analysis Export\n"
        export_content += f"**Channel:** {message.channel.name}\n"
        export_content += f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        if memory.get("file_history"):
            export_content += "## Files Analyzed\n\n"
            for f in memory['file_history']:
                export_content += f"- {f['filename']} ({f['type']}) - {f['timestamp']}\n"

        # Save to file
        filename = f"analysis_export_{channel_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(filename, 'w') as f:
            f.write(export_content)

        # Send file
        with open(filename, 'rb') as f:
            await message.channel.send(
                "*exports analysis results*",
                file=discord.File(f, filename=filename)
            )

        # Cleanup
        os.remove(filename)

async def main():
    bots = []
    server = None
    try:
        # Start single unified server
        server = start_server()
        # Wait for server to start
        await asyncio.sleep(5)
        logger.info("Server started successfully")

        logger.info(f"Allowed channels: {allowed_channels}")
        logger.info(f"Allowed users: {allowed_users}")

        # Initialize OpenAI client for image processing bots
        openai_client = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )

        # Configure bots with their specific requirements
        bot_configs = [
            # Bob - MultiBot with user mention handling
            {
                'class': MultiBot,
                'name': 'Bob',
                'prompt': bob_system_prompt,
                'response_func': bob_get_response,
                'token': BOB_BOT_TOKEN,
                'kwargs': {'intents': discord.Intents.all()  # Need all intents for reaction handling
                          }
            },
            # Claude - MultiBot with message queue
            {
                'class': ClaudeBot,  # Use the enhanced ClaudeBot class
                'name': 'Claude',
                'prompt': claude_system_prompt,
                'response_func': get_anthropic_response,
                'token': CLAUDE_BOT_TOKEN,
                'kwargs': {
                    'use_queue': True,
                    'openai_client': openai_client  # Pass the client for potential cross-functionality
                }
            },
            # George - New Gemini-powered bot with eigenrobot personality
            {
                'class': MultiBot,
                'name': 'George',
                'prompt': george_system_prompt,
                'response_func': george_get_response,
                'token': GEORGE_BOT_TOKEN,
                'kwargs': {}
            },
            # Tommy - XAI Grok-powered bot 
            {
                'class': MultiBot,
                'name': 'Tommy',
                'prompt': tommy_system_prompt,
                'response_func': tommy_get_response,
                'token': TOMMY_BOT_TOKEN,
                'kwargs': {}
            },
            # Sybil - OpenRouter Moonshot AI powered bot
            {
                'class': MultiBot,
                'name': 'Sybil',
                'prompt': sybil_system_prompt,
                'response_func': sybil_get_response,
                'token': SYBIL_BOT_TOKEN,
                'kwargs': {}
            }
        ]
        # Initialize bots with error handling
        for config in bot_configs:
            try:
                bot = config['class'](
                    name=config['name'],
                    system_prompt=config['prompt'],
                    get_response_func=config['response_func'],
                    token=config['token'],
                    **config['kwargs']
                )
                bots.append(bot)
                logger.info(f"Successfully initialized {config['name']} bot")
            except Exception as e:
                logger.error(f"Failed to initialize {config['name']} bot: {e}", exc_info=True)
                raise

        # Start all bots
        await asyncio.gather(*(bot.start_bot() for bot in bots))

    except Exception as e:
        logger.error(f"An error occurred in main: {e}", exc_info=True)
        # Attempt graceful shutdown
        for bot in bots:
            try:
                await bot.close()
            except Exception as close_error:
                logger.error(f"Error closing bot {bot.name}: {close_error}")
        raise
    finally:
        # Cleanup any remaining resources
        if 'server' in locals() and server and server.is_alive():
            logger.info("Shutting down server...")
            server.join(timeout=1.0)
            logger.info("Server shutdown complete")

if __name__ == "__main__":
    try:
        # Validate tokens before starting
        required_tokens = {
            'BOB_BOT_TOKEN': BOB_BOT_TOKEN,
            'CLAUDE_BOT_TOKEN': CLAUDE_BOT_TOKEN,
            'GEORGE_BOT_TOKEN': GEORGE_BOT_TOKEN,
            'TOMMY_BOT_TOKEN': TOMMY_BOT_TOKEN,
            'OPENAI_API_KEY': os.environ.get('OPENAI_API_KEY', ''),
            'ANTHROPIC_API_KEY': ANTHROPIC_API_KEY
        }

        missing_tokens = [name for name, token in required_tokens.items() if not token]
        if missing_tokens:
            logger.critical(f"Missing required environment variables: {', '.join(missing_tokens)}")
            print(f"ERROR: Missing required tokens: {', '.join(missing_tokens)}")
            exit(1)

        logger.info("All required tokens found. Starting bot application.")
        asyncio.run(main())
    except Exception as e:
        logger.critical(f"Critical error in main application: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        print(f"Critical error: {str(e)}")
