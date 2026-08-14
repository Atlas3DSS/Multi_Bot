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
from contextlib import suppress
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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
from prompts import (
    tommy_system_prompt,
    bob_system_prompt,
    claude_system_prompt,
    george_system_prompt,
)
from atlas_project_bridge import build_velkhan_project_context
from allowed import allowed_channels, allowed_users
from campaign_control import (
    append_download_link,
    campaign_is_active,
    human_size,
    parse_campaign_command,
    parse_message_reference,
    parse_user_ids as parse_campaign_user_ids,
)
from campaign_downloads import CampaignDownloadPublisher
from game_server_control import (
    GameServerController,
    StabilityWatchStatus,
    discord_response,
    parse_game_server_command,
)
from research_run_control import (
    ResearchRunController,
    discord_response as research_discord_response,
)
from worker_tax_intake import TEMPORARILY_UNAVAILABLE, WorkerTaxIntakeBridge
from bobbler_intake import BobblerIntake
from vera_rubin_bridge import VeraRubinBridge
from palworld_arc_link import PalworldArcLink
from arc_bob_router import (
    ATLAS_PARENT_NAME,
    ArcBobRouter,
    ArcPlan,
    ArcToolResult,
)
from mmf_user_groups import (
    ARC_DISCORD_ID as MMF_ARC_DISCORD_ID,
    MMFCoordinatorClient,
    parse_group as parse_mmf_group,
    parse_mmf_command,
    parse_source_setup_argument as parse_mmf_source_setup_argument,
    parse_setup_argument as parse_mmf_setup_argument,
    normalize_group_name as normalize_mmf_group_name,
    normalize_object_ref as normalize_mmf_object_ref,
    normalize_source_ref as normalize_mmf_source_ref,
    normalize_email as normalize_mmf_email,
    normalize_username as normalize_mmf_username,
)
from one_shot_downloads import OneShotDownloadStore
from utils.http import SharedHTTPClient, fetch_messages as utils_fetch_messages, download_file
from utils.common import split_message, prevent_discord_embeds, format_history, build_user_map
from utils.message_db import get_message_db

# Configure logging
log_handlers = [logging.StreamHandler()]
file_log_path = os.environ.get("MULTIBOT_LOG_PATH")
if file_log_path:
    log_handlers.append(logging.FileHandler(file_log_path))

todays_date = datetime.now().strftime("%Y-%m-%d")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=log_handlers,
)

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # Reduce httpx noise

BASE_DIR = Path(__file__).resolve().parent
GAME_SERVER_CONTROLLER = GameServerController.from_environment(logger)
GAME_SERVER_COMMAND_LOCK = asyncio.Lock()
GAME_SERVER_COMMAND_MESSAGE_IDS: set[int] = set()
CAMPAIGN_OPERATOR_IDS = parse_campaign_user_ids(
    os.environ.get("CAMPAIGN_CONTROL_USER_IDS", "")
)
CAMPAIGN_DOWNLOAD_PUBLISHER = CampaignDownloadPublisher.from_environment(logger)
CAMPAIGN_COMMAND_LOCK = asyncio.Lock()
CAMPAIGN_COMMAND_MESSAGE_IDS: set[int] = set()
RESEARCH_RUN_CONTROLLER = ResearchRunController.from_environment(logger)
RESEARCH_RUN_COMMAND_LOCK = asyncio.Lock()
RESEARCH_RUN_COMMAND_MESSAGE_IDS: set[int] = set()
MMF_PARENT_GROUP_ID = 40725
MMF_COMMAND_LOCK = asyncio.Lock()
MMF_COMMAND_MESSAGE_IDS: set[int] = set()


class MessageContentProxy:
    """Expose one deterministic command while preserving Discord message metadata."""

    def __init__(self, message: Any, content: str):
        self._message = message
        self.content = content

    def __getattr__(self, name: str) -> Any:
        return getattr(self._message, name)

BOB_ANNOUNCEMENT_CHANNEL_ID = 772954142075387914
BOB_ANNOUNCER_USER_ID = 373957009617453057

DOWNLOAD_STORAGE_DIR = (BASE_DIR / "downloads").resolve()
DOWNLOAD_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_BASE_URL = os.environ.get(
    "DOWNLOAD_BASE_URL",
    "https://discorddownloads.atlas3dss.com",
).rstrip("/")
DOWNLOAD_TTL_SECONDS = 1800
CONTEXT_UP_EMOJIS = {"⬆️", "⬆", "🔼", "↑"}
CONTEXT_DOWN_EMOJIS = {"⬇️", "⬇", "🔽", "↓"}
BOB_IMAGE_FOLLOWUP_EMOJI = "👍"
TYPING_HEARTBEAT_SECONDS = 9.0
TYPING_RATE_LIMIT_BACKOFF_SECONDS = 30.0
TYPING_NEXT_ALLOWED_AT: dict[int, float] = {}
STABILITY_STATUS_POLL_SECONDS = 60
STABILITY_STATUS_FAILURE_LIMIT = 2


def preview_text(text: Any, limit: int = 200) -> str:
    """Return a compact one-line preview for safe log output."""
    if text is None:
        return ""
    compact = re.sub(r"\s+", " ", str(text)).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def bob_message_looks_like_image_followup(text: str | None) -> bool:
    """Heuristic for Bob DM follow-ups that likely intend to edit the last image."""
    if not text:
        return False

    normalized = re.sub(r"\s+", " ", text).strip().lower()
    if not normalized:
        return False

    fresh_image_phrases = (
        "generate an image",
        "create an image",
        "make an image",
        "make me an image",
        "draw an image",
        "render an image",
        "new image",
        "from scratch",
    )
    if any(phrase in normalized for phrase in fresh_image_phrases):
        return False

    strong_edit_cues = (
        "edit",
        "change",
        "replace",
        "remove",
        "swap",
        "instead",
        "keep the",
        "same but",
        "make it",
        "turn it",
        "turn the",
        "background",
        "foreground",
        "use the last",
        "use the same",
        "keep it",
    )
    if any(cue in normalized for cue in strong_edit_cues):
        return True

    modifier_cues = ("more ", "less ", "bigger", "smaller", "move ", "add ")
    visual_targets = (
        "background",
        "foreground",
        "color",
        "lighting",
        "pose",
        "face",
        "hair",
        "eyes",
        "expression",
        "outfit",
        "clothes",
        "earrings",
        "jewelry",
        "scene",
        "sky",
        "planet",
        "style",
        "camera",
        "angle",
    )
    return any(cue in normalized for cue in modifier_cues) and any(
        target in normalized for target in visual_targets
    )


def bob_recent_image_is_safe_implicit_followup(
    image_info: dict[str, Any] | None,
    *,
    max_age_minutes: int = 90,
) -> bool:
    """Only auto-reuse a DM image when it is recent enough to avoid hijacking normal chat."""
    if not image_info:
        return False

    timestamp = image_info.get("timestamp")
    if not timestamp:
        return False

    try:
        normalized_timestamp = str(timestamp).replace("Z", "+00:00")
        parsed_timestamp = datetime.fromisoformat(normalized_timestamp)
    except ValueError:
        logger.debug("Bob could not parse recent image timestamp %r for implicit follow-up.", timestamp)
        return False

    if parsed_timestamp.tzinfo is None:
        parsed_timestamp = parsed_timestamp.replace(tzinfo=timezone.utc)

    image_age = datetime.now(timezone.utc) - parsed_timestamp
    return image_age <= timedelta(minutes=max_age_minutes)

# Required API keys and tokens (OpenAI client uses OPENAI_API_KEY env var automatically)
ANTHROPIC_API_KEY = os.environ['ANTHROPIC_API_KEY']
CLAUDE_BOT_TOKEN = os.environ['CLAUDE_BOT_TOKEN']
TOMMY_BOT_TOKEN = os.environ['TOMMY_BOT_TOKEN']
BOB_BOT_TOKEN = os.environ['BOB_BOT_TOKEN']
GEORGE_BOT_TOKEN = os.environ['GEORGE_BOT_TOKEN']
IDEAOGRAM_API_KEY = os.environ.get('IDEAOGRAM_API_KEY', '')

# Configure Gemini
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

def start_server():
    """
    Start a unified server instance for all bots.

    Returns:
        threading.Thread: The server thread instance
    """
    port = int(os.environ.get('PORT', 8080))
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
    Also backfills the local message DB with every fetch.
    """
    results = await utils_fetch_messages(channel_id, bot_token, total_limit, exclude_last)
    if results:
        try:
            db = get_message_db()
            db.bulk_store_from_api(channel_id, results)
        except Exception as e:
            logger.warning("Failed to backfill message DB: %s", e)
    return results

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
        self.allowed_users = allowed_users
        self.allowed_channels = allowed_channels
        self.ai_users = {
            1082162256235737138: "Tommy",
            1128960694172258344: "Bob",
            1215201664974331904: "Claude",
            1317683969847988295: "Kevin the Klanker"
        }
        # Image processing attributes
        self.supported_image_types = ['.png', '.jpg', '.jpeg']
        self.client = kwargs.get('openai_client')  # Optional OpenAI client for image processing
        # User mention handling
        self.user_map = {}

        # Task tracking for non-blocking LLM responses (keyed by message_id)
        self.active_response_tasks = {}
        self.processed_messages = set()  # Track processed message IDs to prevent duplicates

        # Per-bot concurrency semaphore — allows parallel LLM calls up to this limit
        self.llm_semaphore = asyncio.Semaphore(5)

        # RUBIN_BRIDGE_INTEGRATION_V1: exact-channel transport; Grok remains elsewhere.
        if self.name == "Tommy":
            self.vera_rubin_bridge = VeraRubinBridge(logger)
            self.one_shot_download_store = OneShotDownloadStore.from_environment()
            self.one_shot_download_watch_task: asyncio.Task | None = None

        if self.name == "Bob":
            self.arc_bob_router = ArcBobRouter.from_environment(logger)
            self.palworld_arc_link = PalworldArcLink.from_environment(
                logger,
                game_server_controller=GAME_SERVER_CONTROLLER,
            )
            self.bobbler_intake = BobblerIntake.from_environment(logger)
            self.worker_tax_intake = WorkerTaxIntakeBridge.from_environment(logger)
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
            self.bob_followup_images = {}
            self.stability_watch_task: asyncio.Task | None = None
            self.stability_notified_states: set[tuple[str, str]] = set()
            self.stability_notice_delivered: set[str] = set()
            self.stability_poll_failures = 0
            self.stability_last_tunnel_alert_at = 0.0
            self.mmf_coordinator = MMFCoordinatorClient.from_environment(logger)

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
            download_links = []
            for raw_link in entry.get("download_links", []):
                if not isinstance(raw_link, dict):
                    continue
                url = raw_link.get("url")
                filename = raw_link.get("filename")
                size = raw_link.get("size")
                if (
                    isinstance(url, str)
                    and url.startswith(
                        "https://discorddownloads.atlas3dss.com/campaign-files/"
                    )
                    and isinstance(filename, str)
                    and filename
                    and isinstance(size, int)
                    and size >= 0
                ):
                    download_links.append(
                        {
                            "url": url,
                            "filename": filename,
                            "size": size,
                            "published_at": raw_link.get("published_at"),
                            "published_by": raw_link.get("published_by"),
                        }
                    )
            self.campaigns[message_id] = {
                "message_id": message_id,
                "channel_id": channel_id,
                "author_id": author_id,
                "created_at": entry.get("created_at"),
                "db_path": str(db_path),
                "model_name": entry.get("model_name"),
                "content": entry.get("content", ""),
                "status": (
                    entry.get("status")
                    if entry.get("status") in {"active", "ended"}
                    else "active"
                ),
                "started_by": entry.get("started_by"),
                "ended_at": entry.get("ended_at"),
                "ended_by": entry.get("ended_by"),
                "download_links": download_links,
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
                    "content": campaign.get("content", ""),
                    "status": campaign.get("status", "active"),
                    "started_by": campaign.get("started_by"),
                    "ended_at": campaign.get("ended_at"),
                    "ended_by": campaign.get("ended_by"),
                    "download_links": campaign.get("download_links", []),
                })

            payload.sort(key=lambda item: item.get("created_at") or "")
            serialized = json.dumps(payload, indent=2)

            def _write_atomically():
                fd, temp_name = tempfile.mkstemp(
                    prefix=".campaigns.",
                    suffix=".tmp",
                    dir=self.campaign_registry_path.parent,
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
                        temp_file.write(serialized)
                        temp_file.write("\n")
                        temp_file.flush()
                        os.fsync(temp_file.fileno())
                    os.replace(temp_name, self.campaign_registry_path)
                except Exception:
                    with suppress(OSError):
                        os.unlink(temp_name)
                    raise

            await asyncio.to_thread(_write_atomically)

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
            dm_text = fallback

        dm_text = dm_text.replace("Bob_the_builder", "Bob")
        download_links = campaign.get("download_links", [])
        if download_links:
            lines = ["", "Immediate downloads:"]
            for link in download_links:
                lines.append(
                    f"• {link['filename']} ({human_size(link['size'])})\n"
                    f"  {link['url']}"
                )
            dm_text = f"{dm_text}\n" + "\n".join(lines)
        return dm_text

    def compose_contact_acknowledgement(
        self,
        campaign: dict,
        email: str | None = None,
        mmf_username: str | None = None,
        automation_state: str = "logged",
    ) -> str:
        model_name = campaign.get("model_name") or "the drop"
        if automation_state == "queued":
            return (
                f"Perfect, I’ve securely logged your MMF details for {model_name} "
                "and queued your child-subgroup access plus redeem email. The email "
                "is the completion notice; nothing was added to the parent group."
            )
        if automation_state == "not_linked":
            return (
                f"Perfect, I’ve securely logged your MMF details for {model_name}. "
                "Arc still needs to link that campaign to its child subgroup before "
                "Bob can queue access; you do not need to resend your details."
            )
        return (
            f"Perfect, I’ve securely logged your MMF details for {model_name}. "
            "The automation path is temporarily unavailable, so no access change "
            "was attempted; Arc can safely retry it."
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

    async def register_announcement_campaign(
        self,
        message: discord.Message,
        *,
        started_by_user_id: int | None = None,
    ) -> dict | None:
        """Create or reactivate a campaign tied to an announcement message."""
        if self.name != "Bob":
            return None

        sanitized = self.sanitize_announcement_content(message)
        model_name = self.extract_model_name(sanitized)
        event_timestamp = message.created_at or datetime.now(timezone.utc)
        created_at = event_timestamp.isoformat()
        db_filename = f"{event_timestamp.strftime('%Y-%m-%d')}_{message.id}_DB.sqlite3"
        existing = self.campaigns.get(message.id, {})
        db_path = Path(existing.get("db_path") or self.campaign_dir / db_filename)
        started_by = started_by_user_id or message.author.id

        await self.ensure_campaign_db(db_path)
        await self.write_campaign_metadata(
            db_path,
            {
                "model_name": model_name or "",
                "source_message_id": str(message.id),
                "source_channel_id": str(message.channel.id),
                "created_at": created_at,
                "content": sanitized,
                "status": "active",
                "started_by": str(started_by),
                "ended_at": "",
                "ended_by": "",
            }
        )

        campaign = {
            "message_id": message.id,
            "channel_id": message.channel.id,
            "author_id": message.author.id,
            "created_at": created_at,
            "db_path": str(db_path),
            "model_name": model_name,
            "content": sanitized,
            "status": "active",
            "started_by": started_by,
            "ended_at": None,
            "ended_by": None,
            "download_links": list(existing.get("download_links", [])),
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
            "Activated Bob announcement campaign message=%s model=%s operator=%s.",
            message.id,
            model_name or "unspecified",
            started_by,
        )
        return campaign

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

    def get_most_recent_campaign(self, *, active_only: bool = False) -> dict | None:
        """Return the most recently registered campaign, optionally active only."""
        campaigns = [
            campaign
            for campaign in self.campaigns.values()
            if not active_only or campaign_is_active(campaign)
        ]
        if not campaigns:
            return None
        return max(
            campaigns,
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
        email = normalize_mmf_email(email)
        mmf_username = normalize_mmf_username(mmf_username)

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

        automation_state = "unavailable"
        result = await self.mmf_coordinator.submit_contact(
            campaign_id=campaign_id,
            parent_group_id=MMF_PARENT_GROUP_ID,
            email=email,
            mmf_username=mmf_username,
            discord_user_id=user_id,
            created_by=MMF_ARC_DISCORD_ID,
        )
        if result.status == "waiting_binding":
            automation_state = "not_linked"
        elif result.status in {"queued", "already_known"}:
            automation_state = "queued"

        acknowledgement = self.compose_contact_acknowledgement(
            campaign,
            email=email,
            mmf_username=mmf_username,
            automation_state=automation_state,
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
        if not campaign or not campaign_is_active(campaign):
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
        if self.name == "Tommy":
            await self.vera_rubin_bridge.start(self)
            if (
                self.one_shot_download_store is not None
                and (
                    self.one_shot_download_watch_task is None
                    or self.one_shot_download_watch_task.done()
                )
            ):
                self.one_shot_download_watch_task = asyncio.create_task(
                    self._one_shot_download_watch_loop(),
                    name="tommy-one-shot-download-watch",
                )
        if self.name == "Bob":
            await self.palworld_arc_link.start(self)
        if self.name == "Bob" and self.worker_tax_intake.enabled:
            try:
                await self.worker_tax_intake.send_approved_outbox(self)
            except Exception:
                # Do not include provider errors or candidate content in logs.
                logger.error("Bob worker-tax outbox blocked: unexpected_failure.")
        if (
            self.name == "Bob"
            and GAME_SERVER_CONTROLLER.is_configured()
            and (
                self.stability_watch_task is None
                or self.stability_watch_task.done()
            )
        ):
            self.stability_watch_task = asyncio.create_task(
                self._stability_watch_loop(),
                name="bob-palworld-stability-watch",
            )

    async def _one_shot_download_watch_loop(self) -> None:
        """Deliver one-shot link notices through Tommy without an LLM call."""
        store = self.one_shot_download_store
        if store is None:
            return
        while not self.is_closed():
            notice = None
            try:
                notice = await asyncio.to_thread(store.claim_notice)
                if notice is None:
                    await asyncio.sleep(5)
                    continue
                user = self.get_user(notice.recipient_id)
                if user is None:
                    user = await self.fetch_user(notice.recipient_id)
                await user.send(
                    notice.message,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                await asyncio.to_thread(store.finish_notice, notice, sent=True)
                logger.info(
                    "Tommy delivered a %s one-shot notice to user %s.",
                    notice.kind,
                    notice.recipient_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                if notice is not None:
                    await asyncio.to_thread(store.finish_notice, notice, sent=False)
                logger.warning("Tommy could not deliver a one-shot download notice.")
                await asyncio.sleep(5)

    async def _send_arc_stability_dm(self, content: str) -> bool:
        """Send one operational DM without routing it through an LLM or history."""
        user_id = GAME_SERVER_CONTROLLER.alert_user_id
        if not user_id:
            return False
        try:
            user = self.get_user(user_id)
            if user is None:
                user = await self.fetch_user(user_id)
            await user.send(content)
        except discord.HTTPException:
            logger.warning("Bob could not deliver a Palworld stability DM to Arc.")
            return False
        except Exception:
            logger.warning("Bob stability DM failed with an unexpected Discord error.")
            return False
        return True

    @staticmethod
    def _stability_reason_text(reason: str) -> str:
        return {
            "api-unresponsive": "the Palworld health interface stopped responding",
            "server-clock-stalled": "the server clock stopped advancing",
            "server-fps-critical": "server tick performance stayed critically low",
            "server-fps-degraded": "server tick performance stayed degraded",
            "restart-cooldown": "another sustained stability issue",
            "recovery-failed": "the automatic recovery sequence",
            "notification-unavailable": "the stability notification path",
        }.get(reason, "a sustained Palworld stability issue")

    def _stability_event_message(
        self,
        status: StabilityWatchStatus,
        now_epoch: int,
    ) -> str | None:
        reason = self._stability_reason_text(status.reason)
        if status.event_state == "pending":
            if status.deadline:
                remaining = max(0, status.deadline - now_epoch)
                return (
                    f"Palworld stability warning: {reason}. A clean automatic "
                    f"reboot is pending (about {remaining} seconds remain). DM me "
                    "exactly `!DENY` before the window closes to cancel it."
                )
            return (
                f"Palworld stability warning: {reason}. I have paused the automatic "
                "reboot until this DM reaches you. Your full two-minute veto window "
                "begins now; DM me exactly `!DENY` before it closes to cancel. If it "
                "runs, I will request a live save, take a filesystem backup, restart, "
                "and verify readiness."
            )
        if status.event_state == "executing":
            return (
                "The Palworld stability reboot is starting now. The `!DENY` window "
                "has closed; I am requesting a save, taking the backup, and verifying "
                "the restart."
            )
        if status.event_state == "completed":
            save_note = (
                "The live save request succeeded before the backup."
                if status.save_ok
                else "The live save interface did not answer, so the clean stop and "
                "filesystem backup provided the save point instead."
            )
            return f"Palworld recovered and is ready again. {save_note}"
        if status.event_state == "denied":
            return (
                "The pending Palworld stability reboot was cancelled with `!DENY`; "
                "the server remains online."
            )
        if status.event_state == "failed":
            return (
                f"Palworld needs attention: {reason} did not complete safely. "
                "No further automatic restart will be attempted until the watcher "
                "detects a fresh sustained issue."
            )
        if status.event_state == "suppressed":
            return (
                "Palworld showed another sustained stability issue, but I skipped "
                "the automatic reboot because one already ran within the six-hour "
                "safety cooldown."
            )
        return None

    async def _notify_stability_status(self, status: StabilityWatchStatus) -> None:
        if not status.event_id or not status.event_state:
            return
        now_epoch = int(datetime.now(timezone.utc).timestamp())
        if (
            status.event_state != "pending"
            and (
                status.updated_at <= 0
                or now_epoch - status.updated_at > 15 * 60
                or status.updated_at - now_epoch > 60
            )
        ):
            return

        key = (status.event_id, status.event_state)
        if key not in self.stability_notified_states:
            message = self._stability_event_message(status, now_epoch)
            if message is None or not await self._send_arc_stability_dm(message):
                return
            self.stability_notified_states.add(key)
            if status.event_state == "pending":
                self.stability_notice_delivered.add(status.event_id)
            if len(self.stability_notified_states) > 256:
                self.stability_notified_states = {key}

        if (
            status.event_state == "pending"
            and status.deadline == 0
            and status.event_id in self.stability_notice_delivered
        ):
            result = await GAME_SERVER_CONTROLLER.arm_stability_reboot()
            if result.status not in {"armed", "already_armed"}:
                logger.warning(
                    "Bob delivered Arc's stability notice but the two-minute window "
                    "is not armed yet; status=%s.",
                    result.status,
                )

    async def _stability_watch_loop(self) -> None:
        """Poll the private watcher and DM Arc only on new operational states."""
        while not self.is_closed():
            status: StabilityWatchStatus | None = None
            try:
                status = await GAME_SERVER_CONTROLLER.stability_status()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Bob's Palworld stability polling loop recovered from an error."
                )

            if status is None:
                self.stability_poll_failures += 1
                loop_now = asyncio.get_running_loop().time()
                if (
                    self.stability_poll_failures >= STABILITY_STATUS_FAILURE_LIMIT
                    and (
                        self.stability_last_tunnel_alert_at == 0
                        or loop_now - self.stability_last_tunnel_alert_at >= 60 * 60
                    )
                ):
                    delivered = await self._send_arc_stability_dm(
                        "Palworld watcher warning: Bob cannot currently reach the "
                        "private stability monitor. No new automatic reboot can be "
                        "armed without your Discord notice, but manual `!reboot` "
                        "remains available."
                    )
                    if delivered:
                        self.stability_last_tunnel_alert_at = loop_now
            else:
                self.stability_poll_failures = 0
                try:
                    await self._notify_stability_status(status)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Bob could not process a Palworld stability state update."
                    )
            await asyncio.sleep(STABILITY_STATUS_POLL_SECONDS)

    async def _send_typing_once(self, message) -> None:
        """Send one typing heartbeat without letting typing rate limits break responses."""
        channel = message.channel
        channel_id = getattr(channel, "id", None)
        if channel_id is None:
            return

        loop = asyncio.get_running_loop()
        now = loop.time()
        next_allowed_at = TYPING_NEXT_ALLOWED_AT.get(channel_id, 0.0)
        if now < next_allowed_at:
            return

        TYPING_NEXT_ALLOWED_AT[channel_id] = now + TYPING_HEARTBEAT_SECONDS
        try:
            await channel.typing()
        except discord.HTTPException as exc:
            if getattr(exc, "status", None) == 429:
                TYPING_NEXT_ALLOWED_AT[channel_id] = loop.time() + TYPING_RATE_LIMIT_BACKOFF_SECONDS
                logger.warning(
                    "%s skipped typing heartbeat in channel %s after Discord rate limited typing.",
                    self.name,
                    channel_id,
                )
                return
            raise
        except Exception as exc:
            logger.debug(
                "%s skipped typing heartbeat in channel %s: %s",
                self.name,
                channel_id,
                exc,
            )

    async def _typing_heartbeat(self, message, response_task: asyncio.Task) -> None:
        """Keep a visible typing indicator while a response task is still running."""
        while not response_task.done():
            await self._send_typing_once(message)
            try:
                await asyncio.wait_for(
                    asyncio.shield(response_task),
                    timeout=TYPING_HEARTBEAT_SECONDS,
                )
            except asyncio.TimeoutError:
                continue

    async def _run_response_task_with_typing(self, message, response_args, message_id: int) -> None:
        """Run the LLM response with a non-fatal, throttled typing heartbeat."""
        task = asyncio.create_task(self.process_llm_response_task(message, response_args))
        self.active_response_tasks[message_id] = task
        typing_task = asyncio.create_task(self._typing_heartbeat(message, task))

        try:
            await task
        finally:
            typing_task.cancel()
            with suppress(asyncio.CancelledError):
                await typing_task

    def _response_starts_with_author_mention(self, response_text: str, message) -> bool:
        """Return True when the response already starts by addressing the author."""
        if not response_text or not message:
            return False

        stripped = response_text.lstrip()
        if not stripped:
            return False

        mention_variants = {
            message.author.mention,
            f"<@{message.author.id}>",
            f"<@!{message.author.id}>",
        }
        if any(stripped.startswith(variant) for variant in mention_variants):
            return True

        raw_variants = {f"@{message.author.name.lower()}"}
        display_name = getattr(message.author, "display_name", None)
        if display_name:
            raw_variants.add(f"@{display_name.lower()}")
        global_name = getattr(message.author, "global_name", None)
        if global_name:
            raw_variants.add(f"@{global_name.lower()}")

        first_token = stripped.split(None, 1)[0].rstrip(":,")
        return first_token.lower() in raw_variants

    def format_outgoing_text(self, content, message=None, mention_author: bool = True) -> str | None:
        """Normalize bot output into a Discord-safe text payload."""
        if content is None:
            return None

        response_text = str(content).replace("\\n", "\n").strip()
        if not response_text:
            return None

        if message is not None:
            response_text = self.replace_user_mentions(response_text, message)
            if mention_author and not self._response_starts_with_author_mention(response_text, message):
                response_text = f"{message.author.mention} {response_text}"

        return response_text

    def _history_limit_for_message(self, message, *, has_attachments: bool = False) -> int:
        """Choose a history window based on channel type and request complexity."""
        content_lower = (message.content or "").lower()
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_authorized = message.author.id in self.allowed_users

        if any(
            phrase in content_lower
            for phrase in ("full context", "full history", "entire history", "entire thread")
        ):
            return 150

        if has_attachments:
            return 80 if is_dm else 50

        if self.name == "Claude":
            return 50 if (is_dm or is_authorized) else 25
        if self.name == "George":
            return 40 if is_dm else 25
        if self.name == "Bob":
            return 40 if (is_dm and is_authorized) else 25 if is_dm else 15

        return 25 if is_dm else 15

    async def build_history_context(self, message, *, has_attachments: bool = False):
        """Fetch history once using the shared policy and return raw + formatted forms."""
        limit = self._history_limit_for_message(message, has_attachments=has_attachments)
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_authorized = message.author.id in self.allowed_users
        logger.info(
            "History fetch policy: bot=%s limit=%s is_dm=%s is_authorized=%s attachments=%s user_id=%s",
            self.name,
            limit,
            is_dm,
            is_authorized,
            has_attachments,
            message.author.id,
        )
        channel_history = await fetch_messages(message.channel.id, self.token, total_limit=limit)
        db = get_message_db()
        context_marker = db.get_context_marker(self._context_storage_key(message.channel.id))
        if context_marker:
            mode = (context_marker.get("mode") or "cutoff").lower()
            cutoff_message_id = context_marker.get("cutoff_message_id")
            if mode == "constrained":
                if (
                    not context_marker.get("forced_start_message_id")
                    or not context_marker.get("forced_end_message_id")
                ):
                    context_marker = await self._backfill_constrained_markers_from_reactions(
                        message.channel,
                        marker=context_marker,
                    )

                appended_history = []
                for history_message in channel_history:
                    try:
                        if cutoff_message_id and int(history_message.get("message_id", 0)) > int(cutoff_message_id):
                            appended_history.append(history_message)
                    except (TypeError, ValueError):
                        appended_history.append(history_message)

                forced_history = []
                start_message_id = context_marker.get("forced_start_message_id")
                end_message_id = context_marker.get("forced_end_message_id")
                if start_message_id and end_message_id:
                    try:
                        forced_history = db.get_messages_between(
                            message.channel.id,
                            start_message_id,
                            end_message_id,
                        )
                    except Exception as exc:
                        logger.warning(
                            "%s failed to load constrained range for channel %s: %s",
                            self.name,
                            message.channel.id,
                            exc,
                        )

                merged_history = {
                    str(item.get("message_id")): item
                    for item in forced_history + appended_history
                }
                channel_history = sorted(
                    merged_history.values(),
                    key=lambda item: int(item.get("message_id", 0)),
                )
                logger.info(
                    "%s applied constrained context for channel %s cutoff=%s start=%s end=%s forced=%s appended=%s total=%s",
                    self.name,
                    message.channel.id,
                    cutoff_message_id,
                    start_message_id,
                    end_message_id,
                    len(forced_history),
                    len(appended_history),
                    len(channel_history),
                )
            else:
                filtered_history = []
                for history_message in channel_history:
                    try:
                        if int(history_message.get("message_id", 0)) > int(cutoff_message_id):
                            filtered_history.append(history_message)
                    except (TypeError, ValueError):
                        filtered_history.append(history_message)

                logger.info(
                    "%s applied context marker for channel %s cutoff_message_id=%s kept=%s/%s",
                    self.name,
                    message.channel.id,
                    cutoff_message_id,
                    len(filtered_history),
                    len(channel_history),
                )
                channel_history = filtered_history

        history_text = self.format_history(channel_history)
        self.build_user_map(channel_history)
        return channel_history, history_text

    def clear_runtime_context(self, channel_id: int) -> None:
        """Clear in-memory per-channel state without touching archived message history."""
        self.memory.pop(channel_id, None)
        if hasattr(self, "conversation_memory"):
            self.conversation_memory.pop(channel_id, None)

    def _context_scope_label(self, channel) -> str:
        """Human-readable scope label for a channel or DM."""
        if isinstance(channel, discord.DMChannel):
            return "this DM"
        if isinstance(channel, discord.Thread):
            return f"this thread ({channel.name})"
        channel_name = getattr(channel, "name", None)
        if channel_name:
            return f"#{channel_name}"
        return "this channel"

    def _context_storage_key(self, channel_id: int) -> str:
        """Persist context state per bot per channel/DM."""
        return f"{self.name}:{channel_id}"

    def _context_message_jump_url(self, channel, message_id: int | str | None) -> str | None:
        """Build a Discord jump URL for a message in a DM, channel, or thread."""
        if not message_id:
            return None
        guild = getattr(channel, "guild", None)
        guild_id = guild.id if guild else "@me"
        return f"https://discord.com/channels/{guild_id}/{channel.id}/{message_id}"

    def _format_context_marker_status(self, channel, *, label: str, emoji: str, message_id: int | str | None) -> str:
        """Render a readable status line for a constrained context marker."""
        if not message_id:
            return f"{emoji} {label}: `unset`"
        jump_url = self._context_message_jump_url(channel, message_id)
        return f"{emoji} {label}: message `{message_id}` <{jump_url}>"

    def _normalize_context_action(self, raw_action: str) -> str:
        """Map context command aliases and common typos to canonical actions."""
        action = raw_action.lower().strip()
        if action in {"status", "show"}:
            return "status"
        if action in {"reset", "clean", "clearhere"}:
            return "reset"
        if action in {"clear", "off", "disable"}:
            return "clear"
        if action in {"release", "relase"}:
            return "release"
        if action in {"constrain", "constraint", "constain", "constaint", "constrained"}:
            return "constrain"
        return action

    async def _backfill_constrained_markers_from_reactions(
        self,
        channel,
        marker=None,
        *,
        force_rescan: bool = False,
        updated_by_user_id: int | str | None = None,
        updated_by_username: str | None = None,
    ):
        """Recover or resync constrained range markers from arrow reactions in history."""
        context_key = self._context_storage_key(channel.id)
        db = get_message_db()
        marker = marker or db.get_context_marker(context_key)
        if not marker or (marker.get("mode") or "").lower() != "constrained":
            return marker

        missing_start = force_rescan or not marker.get("forced_start_message_id")
        missing_end = force_rescan or not marker.get("forced_end_message_id")
        if not missing_start and not missing_end:
            return marker

        target_user_id = str(updated_by_user_id or marker.get("updated_by_user_id") or "")
        cutoff_message_id = marker.get("cutoff_message_id")
        start_message = None
        end_message = None

        try:
            async for history_message in channel.history(limit=250, oldest_first=True):
                try:
                    if cutoff_message_id and int(history_message.id) >= int(cutoff_message_id):
                        continue
                except (TypeError, ValueError):
                    pass

                has_up_marker = False
                has_down_marker = False
                for reaction in history_message.reactions:
                    emoji = str(reaction.emoji)
                    if emoji not in CONTEXT_UP_EMOJIS and emoji not in CONTEXT_DOWN_EMOJIS:
                        continue
                    try:
                        async for reacting_user in reaction.users():
                            if reacting_user.bot:
                                continue
                            if target_user_id and str(reacting_user.id) != target_user_id:
                                continue
                            if reacting_user.id not in self.allowed_users:
                                continue
                            if emoji in CONTEXT_UP_EMOJIS:
                                has_up_marker = True
                            if emoji in CONTEXT_DOWN_EMOJIS:
                                has_down_marker = True
                            break
                    except Exception as exc:
                        logger.warning(
                            "%s failed reading users for reaction %s on message %s: %s",
                            self.name,
                            emoji,
                            history_message.id,
                            exc,
                        )

                # Prefer the most recent matching arrow by this user in case older markers remain.
                if missing_start and has_up_marker:
                    start_message = history_message
                if missing_end and has_down_marker:
                    end_message = history_message
        except Exception as exc:
            logger.warning(
                "%s failed to scan channel %s for constrained reaction markers: %s",
                self.name,
                channel.id,
                exc,
            )
            return marker

        if not start_message and not end_message and not force_rescan:
            logger.info(
                "%s found no existing arrow reactions to backfill constrained context for channel %s",
                self.name,
                channel.id,
            )
            return marker

        current_start = marker.get("forced_start_message_id")
        current_end = marker.get("forced_end_message_id")
        next_start = str(start_message.id) if start_message else None
        next_end = str(end_message.id) if end_message else None
        if current_start == next_start and current_end == next_end:
            return marker

        updated_marker = db.update_context_marker_range(
            context_key,
            start_message=start_message,
            end_message=end_message,
            clear_start=missing_start and start_message is None,
            clear_end=missing_end and end_message is None,
            updated_by_user_id=updated_by_user_id or marker.get("updated_by_user_id") or self.user.id,
            updated_by_username=updated_by_username or marker.get("updated_by_username") or self.name,
        )
        logger.info(
            "%s synchronized constrained markers for channel %s start=%s end=%s force_rescan=%s",
            self.name,
            channel.id,
            getattr(start_message, "id", None),
            getattr(end_message, "id", None),
            force_rescan,
        )
        self.clear_runtime_context(channel.id)
        return updated_marker or marker

    async def _resolve_campaign_source_message(
        self,
        command_message: discord.Message,
        argument: str,
    ) -> discord.Message | None:
        """Resolve an announcement from a reply, Discord link, or message ID."""
        reference = getattr(command_message, "reference", None)
        if not argument and reference and reference.message_id:
            resolved = getattr(reference, "resolved", None)
            if isinstance(resolved, discord.Message):
                return resolved
            channel = command_message.channel
            try:
                return await channel.fetch_message(reference.message_id)
            except (discord.Forbidden, discord.NotFound, discord.HTTPException):
                return None

        parsed = parse_message_reference(argument)
        if not parsed:
            return None
        channel_id, message_id = parsed
        channel_id = channel_id or self.announcement_channel_id
        channel = self.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(channel_id)
            except (discord.Forbidden, discord.NotFound, discord.HTTPException):
                return None
        if not hasattr(channel, "fetch_message"):
            return None
        try:
            return await channel.fetch_message(message_id)
        except (discord.Forbidden, discord.NotFound, discord.HTTPException):
            return None

    def _campaign_from_target(
        self,
        command_message: discord.Message,
        argument: str,
        *,
        active_only: bool,
    ) -> dict | None:
        """Resolve a tracked campaign without fetching arbitrary Discord content."""
        message_id = None
        reference = getattr(command_message, "reference", None)
        if not argument and reference and reference.message_id:
            message_id = reference.message_id
        elif argument:
            parsed = parse_message_reference(argument)
            if parsed:
                _, message_id = parsed

        if message_id:
            campaign = self.campaigns.get(message_id)
            if campaign and (not active_only or campaign_is_active(campaign)):
                return campaign
            return None
        return self.get_most_recent_campaign(active_only=active_only)

    @staticmethod
    def _campaign_label(campaign: dict) -> str:
        return str(campaign.get("model_name") or "unnamed campaign")

    async def _end_campaign(self, campaign: dict, operator_id: int) -> None:
        ended_at = datetime.now(timezone.utc).isoformat()
        campaign["status"] = "ended"
        campaign["ended_at"] = ended_at
        campaign["ended_by"] = operator_id
        await self.write_campaign_metadata(
            Path(campaign["db_path"]),
            {
                "status": "ended",
                "ended_at": ended_at,
                "ended_by": str(operator_id),
            },
        )

    @staticmethod
    async def _arc_update_status(status_message: Any, channel: Any, text: str) -> None:
        try:
            await status_message.edit(content=text)
        except discord.HTTPException:
            await channel.send(
                text,
                allowed_mentions=discord.AllowedMentions.none(),
            )

    async def _arc_wait_for_mmf_item(
        self,
        *,
        job_id: str,
        status_message: Any,
        channel: Any,
        group_name: str,
        item_ref: str,
    ) -> ArcToolResult:
        terminal = {"completed", "manual_required", "failed", "not_found"}
        result = None
        for _ in range(45):
            result = await self.mmf_coordinator.job_result(
                job_id=job_id,
                created_by=MMF_ARC_DISCORD_ID,
            )
            if result.status in terminal or result.status == "unavailable":
                break
            await asyncio.sleep(2)
        if result is not None and result.status == "completed":
            text = (
                f"Done. **{item_ref}** is shared through child group "
                f"**{group_name}**, and the child relationship was verified."
            )
            status = "completed"
        elif result is not None and result.status == "manual_required":
            explanations = {
                "auth_required": "MyMiniFactory needs its private browser sign-in refreshed.",
                "ambiguous": "More than one exact match exists.",
                "not_found": "I could not find one exact Box or MyMiniFactory match.",
                "source_ambiguous": "More than one exact Box match exists.",
                "source_not_found": "I could not find that exact Box item.",
                "endpoint_changed": "MyMiniFactory changed or rejected the derived route.",
            }
            detail = explanations.get(
                result.code,
                "The executor stopped because it could not verify the exact target.",
            )
            text = f"I did not change **{group_name}**. {detail}"
            status = "manual_required"
        elif result is not None and result.status == "failed":
            text = (
                f"I could not safely complete **{item_ref}** for **{group_name}**. "
                "The bounded retries ended without an unverified change."
            )
            status = "failed"
        else:
            text = (
                f"**{item_ref}** is safely queued for **{group_name}**. The private "
                "executor has not returned a verified final result yet."
            )
            status = "queued"
        await self._arc_update_status(status_message, channel, text)
        return ArcToolResult(status, remember_group=True)

    async def execute_arc_tool(self, message: Any, plan: ArcPlan) -> ArcToolResult:
        """Execute one already-validated Arc plan through existing private tools."""
        action = plan.action
        palworld_commands = {
            "palworld_restart": "!reboot",
            "palworld_status": "!server",
            "palworld_cancel_restart": "!deny",
            "palworld_transfer": "!transfer",
            "palworld_sync": "!sync",
            "palworld_packages": "!packages",
            "palworld_steam_update": "!steam_update",
            "palworld_toggle": "!palworld",
            "palworld_help": "!palworld help",
        }
        if action in palworld_commands:
            proxy = MessageContentProxy(message, palworld_commands[action])
            if action in {
                "palworld_restart",
                "palworld_status",
                "palworld_cancel_restart",
            }:
                handled = await self.handle_game_server_command(proxy)
            else:
                handled = await self.palworld_arc_link.handle_message(
                    proxy,
                    bot_user_id=self.user.id,
                )
            return ArcToolResult("handled" if handled else "unavailable")

        if action == "mmf_item":
            group_name = plan.group_name or ""
            item_ref = plan.item_ref or ""
            source_ref = item_ref
            object_ref = None
            if item_ref.startswith("https://"):
                parsed = urlsplit(item_ref)
                if parsed.hostname in {"myminifactory.com", "www.myminifactory.com"}:
                    object_ref = normalize_mmf_object_ref(item_ref)
                    source_ref = None
            if (source_ref is not None and normalize_mmf_source_ref(source_ref) is None) or (
                object_ref is None and source_ref is None
            ):
                await message.channel.send(
                    "I need one exact Box file/folder name, Box item link, or MyMiniFactory item link.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return ArcToolResult("rejected")
            campaign = self.get_most_recent_campaign(active_only=True)
            if campaign is None:
                campaign = self.get_most_recent_campaign()
            status_message = await message.channel.send(
                f"Adding **{item_ref}** to child group **{group_name}** and verifying the result…",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            result = await self.mmf_coordinator.submit_item(
                campaign_id=(campaign["message_id"] if campaign else message.id),
                parent_group_id=MMF_PARENT_GROUP_ID,
                group_id=None,
                group_name=group_name,
                source_ref=source_ref,
                object_ref=object_ref,
                created_by=message.author.id,
            )
            if result.status not in {"queued", "already_known"}:
                await self._arc_update_status(
                    status_message,
                    message.channel,
                    f"The private MMF coordinator is unavailable. **{group_name}** was not changed.",
                )
                return ArcToolResult("unavailable")
            return await self._arc_wait_for_mmf_item(
                job_id=result.job_id,
                status_message=status_message,
                channel=message.channel,
                group_name=group_name,
                item_ref=item_ref,
            )

        if action == "mmf_delete":
            group_name = plan.group_name or ""
            status_message = await message.channel.send(
                f"Backing up only **{group_name}** and its descendants, then verifying the exact child before deletion…",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            result = await self.mmf_coordinator.delete_group(
                operation_id=message.id,
                parent_group_id=MMF_PARENT_GROUP_ID,
                group_name=group_name,
                created_by=message.author.id,
            )
            if result.status == "completed":
                text = (
                    f"Done. **{group_name}** was backed up within its own subtree, "
                    f"deleted, and **{ATLAS_PARENT_NAME}** remains intact."
                )
                status = "completed"
            elif result.code.startswith("backup_created_"):
                text = (
                    f"The scoped backup of **{group_name}** is complete and verified. "
                    "MyMiniFactory rejected or failed the delete, so the child group remains. "
                    "No other group was changed."
                )
                status = "blocked_after_backup"
            elif result.status == "not_found":
                text = (
                    f"I could not find one child group named **{group_name}** beneath "
                    f"**{ATLAS_PARENT_NAME}**. Nothing was changed."
                )
                status = "not_found"
            elif result.status == "ambiguous":
                text = (
                    f"More than one child matched **{group_name}**. I stopped before "
                    "the backup or deletion."
                )
                status = "ambiguous"
            elif result.status == "auth_required":
                text = (
                    "MyMiniFactory needs its private browser sign-in refreshed. "
                    "No backup or deletion was claimed."
                )
                status = "auth_required"
            elif result.status == "busy":
                text = "Another MMF change is active. Nothing was deleted; try again shortly."
                status = "busy"
            else:
                text = (
                    f"I could not verify the private MMF deletion path. **{group_name}** "
                    "was not claimed as deleted."
                )
                status = "unavailable"
            await self._arc_update_status(status_message, message.channel, text)
            return ArcToolResult(
                status,
                remember_group=(status == "blocked_after_backup"),
            )

        if action in {"mmf_status", "mmf_retry"}:
            if action == "mmf_retry":
                result = await self.mmf_coordinator.retry(
                    created_by=message.author.id
                )
                if result.status != "ok":
                    text = "The private MMF coordinator is unavailable. Nothing was retried."
                    status = "unavailable"
                else:
                    text = (
                        f"Queued {result.count} MMF request"
                        f"{'s' if result.count != 1 else ''} for a safe retry."
                    )
                    status = "completed"
                await message.channel.send(
                    text,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return ArcToolResult(status)
            campaign = self.get_most_recent_campaign(active_only=True)
            if campaign is None:
                campaign = self.get_most_recent_campaign()
            campaign_id = campaign["message_id"] if campaign else message.id
            result = await self.mmf_coordinator.status(
                campaign_id=campaign_id,
                created_by=message.author.id,
            )
            if result.status != "ok":
                text = "The private MMF coordinator is unavailable."
                status = "unavailable"
            else:
                counts = result.counts or {}
                queue = (
                    ", ".join(
                        f"{name.replace('_', ' ')}: {count}"
                        for name, count in sorted(counts.items())
                    )
                    or "empty"
                )
                campaign_name = self._campaign_label(campaign) if campaign else "standalone work"
                binding = "linked to a child group" if result.group_id else "not linked yet"
                executor = "ready" if result.executor_configured else "not ready"
                text = (
                    f"MMF status for **{campaign_name}**: queue {queue}; {binding}; "
                    f"private executor {executor}."
                )
                status = "completed"
            await message.channel.send(
                text,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return ArcToolResult(status)

        if action == "campaign_status":
            proxy = MessageContentProxy(message, "!campaign status")
            handled = await self.handle_campaign_admin_command(proxy)
            return ArcToolResult("completed" if handled else "unavailable")

        if action == "campaign_start":
            source = await self._resolve_campaign_source_message(
                message,
                plan.message_ref or "",
            )
            if source is None or source.channel.id != self.announcement_channel_id:
                await message.channel.send(
                    "I could not verify that giveaway post in Arc's announcement channel. Paste its Discord message link.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return ArcToolResult("not_found")
            campaign = await self.register_announcement_campaign(
                source,
                started_by_user_id=message.author.id,
            )
            await message.channel.send(
                f"Campaign **{self._campaign_label(campaign)}** is active. New reactions will receive Bob's DM.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return ArcToolResult("completed")

        if action == "campaign_end":
            active = [
                campaign
                for campaign in self.campaigns.values()
                if campaign_is_active(campaign)
            ]
            if plan.all_campaigns or (plan.campaign_name or "").casefold() in {
                "all",
                "all campaigns",
            }:
                for campaign in active:
                    await self._end_campaign(campaign, message.author.id)
                if active:
                    await self.persist_campaign_registry()
                await message.channel.send(
                    f"Ended {len(active)} active campaign{'s' if len(active) != 1 else ''}.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return ArcToolResult("completed")
            target = (plan.campaign_name or "").casefold()
            exact = [
                campaign
                for campaign in active
                if self._campaign_label(campaign).casefold() == target
            ]
            matches = exact or [
                campaign
                for campaign in active
                if target in self._campaign_label(campaign).casefold()
            ]
            if len(matches) != 1:
                names = ", ".join(f"**{self._campaign_label(item)}**" for item in active)
                text = (
                    "I could not find one active campaign with that name."
                    + (f" Active campaigns: {names}." if names else " There are no active campaigns.")
                )
                await message.channel.send(
                    text,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return ArcToolResult("ambiguous" if matches else "not_found")
            await self._end_campaign(matches[0], message.author.id)
            await self.persist_campaign_registry()
            await message.channel.send(
                f"Campaign **{self._campaign_label(matches[0])}** is ended. New reactions will be ignored.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return ArcToolResult("completed")

        if action == "campaign_publish":
            proxy = MessageContentProxy(message, f"!campaign link {plan.item_ref}")
            handled = await self.handle_campaign_admin_command(proxy)
            return ArcToolResult("completed" if handled else "unavailable")

        await message.channel.send(
            "That Arc tool action is not available. Nothing was changed.",
            allowed_mentions=discord.AllowedMentions.none(),
        )
        return ArcToolResult("unavailable")

    async def handle_mmf_admin_command(self, message) -> bool:
        """Queue Arc-only MMF subgroup work before Bob's general Discord flow."""
        if self.name != "Bob":
            return False
        if getattr(message, "guild", None) is not None and not self.user.mentioned_in(
            message
        ):
            return False
        command = parse_mmf_command(message.content, bot_user_id=self.user.id)
        if command is None:
            return False
        if message.author.id != MMF_ARC_DISCORD_ID:
            await message.channel.send(
                "MMF User Group controls are restricted to Arc.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return True

        async with MMF_COMMAND_LOCK:
            if message.id in MMF_COMMAND_MESSAGE_IDS:
                return True
            if len(MMF_COMMAND_MESSAGE_IDS) >= 1024:
                MMF_COMMAND_MESSAGE_IDS.clear()
            MMF_COMMAND_MESSAGE_IDS.add(message.id)

        coordinator = self.mmf_coordinator

        campaign = self._campaign_from_target(message, "", active_only=True)
        if campaign is None:
            campaign = self._campaign_from_target(message, "", active_only=False)
        campaign_id = campaign["message_id"] if campaign else message.id
        campaign_label = (
            self._campaign_label(campaign) if campaign else "standalone work"
        )

        if command.action == "help":
            await message.channel.send(
                "Arc-only MMF controls:\n"
                "• `!mmf group \"Child Group Name\" | \"Box item\"` creates or "
                "reuses the named child and shares the exact matching item.\n"
                "• `!mmf setup \"Box folder/file name or item URL\"` uses the "
                "Box item's name for the child group and "
                "shares the exact matching MMF object. `new` is an alias.\n"
                "• `!mmf status` shows the queue and binding; `!mmf retry` retries "
                "manual/failed work after the underlying issue is fixed.\n"
                "Reply to a tracked announcement to target it; otherwise Bob uses "
                "the newest active campaign, then the newest tracked campaign. "
                f"**{ATLAS_PARENT_NAME}** can never receive items or users directly."
            )
            return True

        if command.action == "status":
            result = await coordinator.status(
                campaign_id=campaign_id,
                created_by=message.author.id,
            )
            if result.status != "ok":
                await message.channel.send(
                    "The Devbox MMF coordinator is unavailable; no MMF change was made."
                )
                return True
            summary = result.counts or {}
            queue_text = (
                ", ".join(f"{key}={value}" for key, value in sorted(summary.items()))
                if summary
                else "empty"
            )
            binding_text = "linked to a child group" if result.group_id else "not linked"
            executor_text = (
                "configured" if result.executor_configured else "not configured"
            )
            await message.channel.send(
                f"MMF status for {campaign_label}: queue {queue_text}; {binding_text}; "
                f"local executor {executor_text}."
            )
            return True

        if command.action == "retry":
            result = await coordinator.retry(created_by=message.author.id)
            if result.status != "ok":
                await message.channel.send(
                    "The Devbox MMF coordinator is unavailable; nothing was retried."
                )
                return True
            count = result.count
            await message.channel.send(
                f"Queued {count} MMF job{'s' if count != 1 else ''} for a safe retry."
            )
            return True

        if command.action in {"invalid", "bind"}:
            await message.channel.send(
                "I need an item proof before I can bind a subgroup. Use `!mmf help` "
                "for the exact safe forms."
            )
            return True

        group_id = None
        group_name = None
        source_ref = None
        object_ref = None
        if command.action == "group":
            if "|" not in command.argument:
                await message.channel.send(
                    "Give me the child group name, then `|`, then the exact Box item. "
                    "No MMF change was queued."
                )
                return True
            raw_group_name, raw_source_ref = command.argument.split("|", 1)
            group_name = normalize_mmf_group_name(raw_group_name)
            source_ref = normalize_mmf_source_ref(raw_source_ref)
            if group_name is None or source_ref is None:
                await message.channel.send(
                    "I need one valid child group name and one exact Box item. "
                    "No MMF change was queued."
                )
                return True
            if group_name.casefold() in {
                "atlas coin network",
                "giveaway atlas coin network",
                "main group",
                "group of groups",
            }:
                await message.channel.send(
                    f"Blocked: **{ATLAS_PARENT_NAME}** is the parent group of groups. "
                    "Give me a child group name."
                )
                return True
        elif command.action in {"new", "setup"}:
            source_ref = normalize_mmf_source_ref(command.argument)
            if source_ref is None:
                await message.channel.send(
                    "Include one exact Box folder/file name or Box item URL. No MMF "
                    "change was queued."
                )
                return True
        elif command.action == "existing":
            parsed = parse_mmf_source_setup_argument(command.argument)
            if parsed is None:
                await message.channel.send(
                    "Use `!mmf group \"Child Group Name\" | \"Box item\"`. "
                    "No MMF change was queued."
                )
                return True
            group, source_ref = parsed
            group_id = group.group_id
        elif command.action == "share":
            parsed = parse_mmf_setup_argument(command.argument)
            if parsed is None:
                await message.channel.send(
                    "Use the child group's human name with `!mmf group`, or tell "
                    "Bob the child name and item in plain language. No MMF change "
                    "was queued."
                )
                return True
            group, object_ref = parsed
            group_id = group.group_id
        else:
            await message.channel.send("Use `!mmf help`; no MMF change was queued.")
            return True

        if group_id == MMF_PARENT_GROUP_ID:
            await message.channel.send(
                f"Blocked: **{ATLAS_PARENT_NAME}** is the parent group of groups and "
                "can never be a direct item or user target. No MMF change was queued."
            )
            return True
        result = await coordinator.submit_item(
            campaign_id=campaign_id,
            parent_group_id=MMF_PARENT_GROUP_ID,
            group_id=group_id,
            group_name=group_name,
            object_ref=object_ref,
            source_ref=source_ref,
            created_by=message.author.id,
        )
        if result.status == "unavailable":
            await message.channel.send(
                "The Devbox MMF coordinator is unavailable; no MMF change was queued."
            )
            return True
        state = "queued" if result.status == "queued" else "already queued/completed"
        await message.channel.send(
            f"The MMF request is {state} for {campaign_label}. Bob will validate "
            f"the child link before any change and will never target "
            f"**{ATLAS_PARENT_NAME}** directly."
        )
        return True

    async def handle_campaign_admin_command(self, message) -> bool:
        """Manage campaign lifecycle and immediate file delivery through Bob."""
        if self.name != "Bob":
            return False

        command = parse_campaign_command(
            message.content,
            bot_user_id=self.user.id,
        )
        if command is None:
            return False

        if message.author.id not in CAMPAIGN_OPERATOR_IDS:
            await message.channel.send(
                f"{message.author.mention} campaign controls are limited to "
                "the two configured operators."
            )
            return True

        async with CAMPAIGN_COMMAND_LOCK:
            if message.id in CAMPAIGN_COMMAND_MESSAGE_IDS:
                return True
            if len(CAMPAIGN_COMMAND_MESSAGE_IDS) >= 1024:
                CAMPAIGN_COMMAND_MESSAGE_IDS.clear()
            CAMPAIGN_COMMAND_MESSAGE_IDS.add(message.id)

        if command.action == "help":
            await message.channel.send(
                "Campaign controls:\n"
                "• Reply to an announcement with `!campaign start`, or tag Bob "
                "in the original announcement to start automatically.\n"
                "• `!campaign status` lists active campaigns.\n"
                "• `!campaign link \"Box item URL or exact folder/file name\"` "
                "copies the source into the Atlas Real Time Link Shuttle and "
                "returns an immediate-download link. Folders become one ZIP; "
                "`file` and `publish` are aliases. If a campaign is active, "
                "Bob also attaches the link to it.\n"
                "• `!campaign files` lists that campaign's attached links.\n"
                "• `!campaign end` (alias: `stop`) ends the newest active "
                "campaign; reply to one or provide its message link to target "
                "it; `!campaign end all` ends every active campaign.\n"
                "• `!campaign csv` exports the newest campaign.\n"
                "Ending stops new reaction DMs but keeps already-shared links "
                "available and still accepts replies from people Bob already contacted."
            )
            return True

        if command.action == "status":
            active_campaigns = sorted(
                (
                    campaign
                    for campaign in self.campaigns.values()
                    if campaign_is_active(campaign)
                ),
                key=lambda campaign: campaign.get("created_at") or "",
                reverse=True,
            )
            if not active_campaigns:
                await message.channel.send(
                    f"{message.author.mention} there are no active campaigns."
                )
                return True
            lines = [
                f"{message.author.mention} active campaigns: {len(active_campaigns)}"
            ]
            for campaign in active_campaigns[:10]:
                links = len(campaign.get("download_links", []))
                lines.append(
                    f"• {self._campaign_label(campaign)} — {links} direct "
                    f"link{'s' if links != 1 else ''}"
                )
            if len(active_campaigns) > 10:
                lines.append(f"• …and {len(active_campaigns) - 10} more")
            await message.channel.send("\n".join(lines))
            return True

        if command.action == "start":
            source_message = await self._resolve_campaign_source_message(
                message,
                command.argument,
            )
            if (
                source_message is None
                or source_message.channel.id != self.announcement_channel_id
            ):
                await message.channel.send(
                    f"{message.author.mention} reply to an announcement with "
                    "`!campaign start`, or include that announcement's Discord "
                    "message link."
                )
                return True
            campaign = await self.register_announcement_campaign(
                source_message,
                started_by_user_id=message.author.id,
            )
            await message.channel.send(
                f"{message.author.mention} campaign started: "
                f"{self._campaign_label(campaign)}. New reactions will receive Bob's DM."
            )
            return True

        if command.action == "end":
            if command.argument.lower() == "all":
                active_campaigns = [
                    campaign
                    for campaign in self.campaigns.values()
                    if campaign_is_active(campaign)
                ]
                for campaign in active_campaigns:
                    await self._end_campaign(campaign, message.author.id)
                if active_campaigns:
                    await self.persist_campaign_registry()
                await message.channel.send(
                    f"{message.author.mention} ended {len(active_campaigns)} "
                    f"active campaign{'s' if len(active_campaigns) != 1 else ''}."
                )
                return True

            campaign = self._campaign_from_target(
                message,
                command.argument,
                active_only=True,
            )
            if campaign is None:
                await message.channel.send(
                    f"{message.author.mention} I couldn't find an active campaign "
                    "with that name or post. Use `!campaign status` to check names."
                )
                return True
            await self._end_campaign(campaign, message.author.id)
            await self.persist_campaign_registry()
            await message.channel.send(
                f"{message.author.mention} campaign ended: "
                f"{self._campaign_label(campaign)}. New reactions will be ignored."
            )
            return True

        if command.action == "file":
            if not command.argument:
                await message.channel.send(
                    f"{message.author.mention} include a Box item URL or an exact "
                    "folder/file name, for example `!campaign link \"Garden Drop\"`."
                )
                return True
            campaign = self.get_most_recent_campaign(active_only=True)

            status_message = await message.channel.send(
                f"{message.author.mention} copying that source into the secure "
                "shuttle and preparing its direct link…"
            )
            result = await CAMPAIGN_DOWNLOAD_PUBLISHER.publish(
                command.argument,
                campaign_id=(campaign["message_id"] if campaign else message.id),
                created_by=message.author.id,
            )
            if result.status != "published":
                issue_mentions = message.author.mention
                arc_mention = GAME_SERVER_CONTROLLER.alert_mention()
                if arc_mention and arc_mention != message.author.mention:
                    issue_mentions = f"{issue_mentions} {arc_mention}"
                rejection_messages = {
                    "box_link_needs_item_url": (
                        "that looks like a Box share link without an item ID. Open "
                        "the file/folder in Box and paste the browser URL ending in "
                        "`/file/<number>` or `/folder/<number>`."
                    ),
                    "source_ambiguous": (
                        "I found more than one exact match. Paste the Box item URL "
                        "so I can choose safely."
                    ),
                    "source_not_found": "I could not find that exact Box/drop item.",
                    "source_empty": "that folder is empty, so there is nothing to link.",
                    "source_too_large": "that package exceeds the safe shuttle limit.",
                }
                detail = rejection_messages.get(
                    result.reason,
                    "the copy-only origin rejected that source.",
                )
                response = (
                    f"{issue_mentions} {detail} I did not publish a link."
                    if result.status == "rejected"
                    else f"{issue_mentions} the private file origin is unavailable. "
                    "I did not publish a link."
                )
                try:
                    await status_message.edit(content=response)
                except discord.HTTPException:
                    await message.channel.send(response)
                return True

            link = {
                "filename": result.filename,
                "url": result.url,
                "size": result.size,
                "published_at": datetime.now(timezone.utc).isoformat(),
                "published_by": message.author.id,
            }
            if campaign is not None:
                append_download_link(campaign, link)
                await self.persist_campaign_registry()
            package_note = (
                "folder copied as a ZIP"
                if result.package_kind == "folder_zip"
                else "file copied"
            )
            campaign_note = (
                f" and attached it to {self._campaign_label(campaign)}"
                if campaign is not None
                else ""
            )
            response = (
                f"{message.author.mention} {package_note} into the shuttle as "
                f"{result.filename} ({human_size(result.size)}){campaign_note}. "
                "The source is unchanged.\n"
                f"{result.url}"
            )
            try:
                await status_message.edit(content=response)
            except discord.HTTPException:
                await message.channel.send(response)
            return True

        if command.action == "files":
            campaign = self.get_most_recent_campaign(active_only=True)
            if campaign is None:
                campaign = self.get_most_recent_campaign()
            if campaign is None:
                await message.channel.send("I don't have any tracked campaigns yet.")
                return True
            links = campaign.get("download_links", [])
            if not links:
                await message.channel.send(
                    f"{message.author.mention} {self._campaign_label(campaign)} "
                    "doesn't have any direct-download links yet."
                )
                return True
            lines = [
                f"{message.author.mention} files for {self._campaign_label(campaign)}:"
            ]
            for link in links:
                lines.append(
                    f"• {link['filename']} ({human_size(link['size'])})\n{link['url']}"
                )
            await message.channel.send("\n".join(lines))
            return True

        if command.action == "csv":
            campaign = self.get_most_recent_campaign()
            if not campaign:
                await message.channel.send("I don't have any tracked announcements yet.")
                return True
            await self.send_campaign_csv_to_user(message, campaign)
            return True

        return False

    async def handle_game_server_command(self, message) -> bool:
        """Let the configured operator safely check or start the game server."""
        normalized = parse_game_server_command(
            message.content,
            bot_user_id=self.user.id,
        )
        if normalized is None:
            return False
        if normalized in {"!reboot", "!deny"} and self.name != "Bob":
            return False

        if not GAME_SERVER_CONTROLLER.is_authorized(message.author.id):
            await message.channel.send(
                f"{message.author.mention} that command is limited to the "
                "game-server operator."
            )
            return True

        async with GAME_SERVER_COMMAND_LOCK:
            if message.id in GAME_SERVER_COMMAND_MESSAGE_IDS:
                return True
            if len(GAME_SERVER_COMMAND_MESSAGE_IDS) >= 1024:
                GAME_SERVER_COMMAND_MESSAGE_IDS.clear()
            GAME_SERVER_COMMAND_MESSAGE_IDS.add(message.id)

        if normalized == "!reboot":
            status_text = (
                f"{message.author.mention} saving and restarting Palworld cleanly…"
            )
        elif normalized == "!deny":
            status_text = (
                f"{message.author.mention} checking the active stability countdown…"
            )
        else:
            status_text = (
                f"{message.author.mention} checking the game server and "
                "project-safety gates…"
            )
        status_message = await message.channel.send(status_text)
        if normalized == "!reboot":
            result = await GAME_SERVER_CONTROLLER.reboot()
        elif normalized == "!deny":
            result = await GAME_SERVER_CONTROLLER.deny_stability_reboot()
        else:
            result = await GAME_SERVER_CONTROLLER.ensure_ready()
        response_text = discord_response(
            result,
            message.author.mention,
            GAME_SERVER_CONTROLLER.alert_mention(),
        )
        try:
            await status_message.edit(content=response_text)
        except discord.HTTPException:
            await message.channel.send(response_text)
        return True

    async def handle_research_run_command(self, message) -> bool:
        """Let the owner inspect or request safe recovery of the active run."""
        if self.name != "Bob":
            return False

        raw_content = (message.content or "").strip()
        for pattern in (f"<@{self.user.id}>", f"<@!{self.user.id}>"):
            raw_content = raw_content.replace(pattern, " ")
        normalized = re.sub(r"\s+", " ", raw_content).strip().lower()
        aliases = {
            "!research": "status",
            "!research status": "status",
            "!replication": "status",
            "!replication status": "status",
            "!research restart": "restart",
            "!replication restart": "restart",
        }
        if normalized in {"!research help", "!replication help"}:
            await message.channel.send(
                f"{message.author.mention} use `!research` for status or "
                "`!research restart` to request a fail-safe Codex incident review."
            )
            return True
        action = aliases.get(normalized)
        if action is None:
            return False

        if not RESEARCH_RUN_CONTROLLER.is_authorized(message.author.id):
            await message.channel.send(
                f"{message.author.mention} that command is limited to the "
                "research-run owner."
            )
            return True

        async with RESEARCH_RUN_COMMAND_LOCK:
            if message.id in RESEARCH_RUN_COMMAND_MESSAGE_IDS:
                return True
            if len(RESEARCH_RUN_COMMAND_MESSAGE_IDS) >= 1024:
                RESEARCH_RUN_COMMAND_MESSAGE_IDS.clear()
            RESEARCH_RUN_COMMAND_MESSAGE_IDS.add(message.id)

            verb = "checking the guarded replication" if action == "status" else (
                "queuing a fail-safe Codex incident review"
            )
            status_message = await message.channel.send(
                f"{message.author.mention} {verb}…"
            )
            result = await RESEARCH_RUN_CONTROLLER.execute(action)

        response_text = research_discord_response(result, message.author.mention)
        try:
            await status_message.edit(content=response_text)
        except discord.HTTPException:
            await message.channel.send(response_text)
        return True

    async def handle_context_command(self, message) -> bool:
        """Allow admin users to reset active prompt context without deleting stored history."""
        if message.author.id not in self.allowed_users:
            return False

        raw_content = (message.content or "").strip()
        for pattern in (f"<@{self.user.id}>", f"<@!{self.user.id}>"):
            raw_content = raw_content.replace(pattern, " ")
        normalized = re.sub(r"\s+", " ", raw_content).strip()
        lowered = normalized.lower()
        if not (
            lowered.startswith("!context")
            or lowered.startswith("!ctx")
            or lowered.startswith("!constext")
        ):
            return False

        parts = normalized.split()
        action = self._normalize_context_action(parts[1] if len(parts) > 1 else "status")
        channel_id = message.channel.id
        context_key = self._context_storage_key(channel_id)
        db = get_message_db()
        scope_label = self._context_scope_label(message.channel)

        if action == "reset":
            self.clear_runtime_context(channel_id)
            reset_notice = await message.channel.send(
                f"{message.author.mention} active context for {scope_label} has been reset. "
                "Future replies will ignore everything up to and including this confirmation. "
                "Archived DB history is preserved."
            )
            marker = db.set_context_marker(
                context_key,
                message,
                cutoff_message=reset_notice,
                updated_by_user_id=message.author.id,
                updated_by_username=message.author.name,
                scope_channel_id=channel_id,
                bot_name=self.name,
                mode="cutoff",
            )
            logger.info(
                "%s reset active context for channel %s at message %s by user %s",
                self.name,
                channel_id,
                marker["cutoff_message_id"],
                message.author.id,
            )
            return True

        if action == "constrain":
            self.clear_runtime_context(channel_id)
            constrain_notice = await message.channel.send(
                f"{message.author.mention} constrained context is armed for {scope_label}. "
                "React with ⬆️ on the oldest message to pin and ⬇️ on the newest message to pin. "
                "Messages between those markers become forced context, and new messages after this confirmation "
                "will be appended until `!context release`, `!context clear`, `!context reset`, or a new `!context constrain`."
            )
            marker = db.set_context_marker(
                context_key,
                message,
                cutoff_message=constrain_notice,
                updated_by_user_id=message.author.id,
                updated_by_username=message.author.name,
                scope_channel_id=channel_id,
                bot_name=self.name,
                mode="constrained",
                forced_start_message_id=None,
                forced_end_message_id=None,
            )
            logger.info(
                "%s armed constrained context for channel %s cutoff=%s by user %s",
                self.name,
                channel_id,
                marker["cutoff_message_id"],
                message.author.id,
            )
            await self._backfill_constrained_markers_from_reactions(
                message.channel,
                marker=marker,
            )
            return True

        if action in {"clear", "release"}:
            current_marker = db.get_context_marker(context_key)
            removed = db.clear_context_marker(context_key)
            self.clear_runtime_context(channel_id)
            if action == "release" and current_marker and (current_marker.get("mode") or "").lower() != "constrained":
                await message.channel.send(
                    f"{message.author.mention} no constrained context is active for {scope_label}."
                )
                return True

            if removed:
                await message.channel.send(
                    f"{message.author.mention} cleared the active context controls for {scope_label}. "
                    "Future replies can use recent history again. Archived DB history is unchanged."
                )
            else:
                await message.channel.send(
                    f"{message.author.mention} there were no active context controls set for {scope_label}."
                )
            logger.info(
                "%s cleared active context controls for channel %s removed=%s by user %s",
                self.name,
                channel_id,
                removed,
                message.author.id,
            )
            return True

        if action == "status":
            marker = db.get_context_marker(context_key)
            stored_count = db.count_messages(channel_id)
            if marker:
                mode = (marker.get("mode") or "cutoff").lower()
                if mode == "constrained":
                    append_after_line = self._format_context_marker_status(
                        message.channel,
                        label="append-after marker",
                        emoji="🧷",
                        message_id=marker["cutoff_message_id"],
                    )
                    start_line = self._format_context_marker_status(
                        message.channel,
                        label="start marker",
                        emoji="⬆️",
                        message_id=marker.get("forced_start_message_id"),
                    )
                    end_line = self._format_context_marker_status(
                        message.channel,
                        label="end marker",
                        emoji="⬇️",
                        message_id=marker.get("forced_end_message_id"),
                    )
                    await message.channel.send(
                        f"{message.author.mention} constrained context is active for {scope_label}. "
                        f"Archived messages stored locally: `{stored_count}`.\n"
                        f"{append_after_line}\n"
                        f"{start_line}\n"
                        f"{end_line}"
                    )
                else:
                    await message.channel.send(
                        f"{message.author.mention} active context for {scope_label} is currently gated after "
                        f"message `{marker['cutoff_message_id']}` set by `{marker['updated_by_username']}` at "
                        f"`{marker['updated_at']}`. Archived messages stored locally: `{stored_count}`."
                    )
            else:
                await message.channel.send(
                    f"{message.author.mention} no active-context marker is set for {scope_label}. "
                    f"Archived messages stored locally: `{stored_count}`."
                )
            return True

        await message.channel.send(
            f"{message.author.mention} usage: `!context reset`, `!context constrain`, `!context release`, `!context clear`, or `!context status`."
        )
        return True

    def _extract_rich_response_parts(self, response) -> tuple[str | None, str | None]:
        """Extract thinking/text blocks from structured model responses."""
        if not (hasattr(response, "content") and isinstance(response.content, list)):
            return None, None

        response_parts = []
        thinking_parts = []

        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type:
                logger.info("%s response block type: %s", self.name, block_type)
            if block_type == "thinking":
                thinking = getattr(block, "thinking", None)
                if thinking:
                    thinking_parts.append(thinking)
            elif block_type == "text":
                text = getattr(block, "text", None)
                if text:
                    response_parts.append(text)

        cleaned_parts = []
        for part in response_parts:
            inline_thinks = re.findall(r"<thinking>(.*?)</thinking>", part, re.DOTALL)
            thinking_parts.extend(item.strip() for item in inline_thinks if item.strip())
            cleaned = re.sub(r"<thinking>.*?</thinking>\s*", "", part, flags=re.DOTALL).strip()
            if cleaned:
                cleaned_parts.append(cleaned)

        thinking_text = "\n".join(part for part in thinking_parts if part).strip() or None
        response_text = "\n".join(cleaned_parts).strip() or None
        return thinking_text, response_text

    async def _send_thinking_text(self, message, thinking_text: str | None) -> None:
        """Send structured thinking text while preserving the existing Claude behavior."""
        if not thinking_text:
            return

        italicized = "\n".join(
            f"*{line}*" if line.strip() else ""
            for line in thinking_text.split("\n")
        )
        if italicized.strip():
            await self.send_chunked_message(message.channel, italicized)

    async def _send_response_file_payload(self, channel, file_info: dict[str, Any], file_index: int) -> None:
        """Send an in-memory file payload returned by a bot response."""
        file_data = file_info.get("data")
        if isinstance(file_data, str):
            try:
                file_data = base64.b64decode(file_data)
            except Exception:
                file_data = file_data.encode("utf-8")
        if not isinstance(file_data, (bytes, bytearray)):
            logger.warning("Invalid file data for response attachment %s", file_index)
            return

        filename = file_info.get("filename") or f"attachment_{file_index}"
        file_obj = io.BytesIO(file_data)
        file_obj.seek(0)
        discord_file = discord.File(fp=file_obj, filename=filename)
        description = file_info.get("description")
        if description:
            await channel.send(description)
        await channel.send(file=discord_file)

    async def _send_local_path_attachment(
        self,
        channel,
        file_path: str,
        *,
        failure_text: str,
        log_label: str,
    ) -> bool:
        """Send a local file path to Discord and clean it up after delivery."""
        try:
            with open(file_path, "rb") as file_handle:
                discord_file = discord.File(file_handle)
                await channel.send(file=discord_file)
                logger.info("Sent %s from file: %s", log_label, file_path)

            try:
                os.remove(file_path)
                logger.info("Deleted temporary %s file: %s", log_label, file_path)
            except Exception as cleanup_error:
                logger.warning("Failed to clean up %s file: %s", log_label, cleanup_error)
            return True
        except Exception as exc:
            logger.error("Error sending %s file: %s", log_label, exc)
            await channel.send(failure_text)
            return False

    async def _send_dict_response(self, message, response: dict[str, Any]) -> None:
        """Send a dict-style bot response including text and file attachments."""
        content_str = self.format_outgoing_text(response.get("content"), message)
        if content_str:
            await self.send_chunked_message(message.channel, content_str)

        if response.get("files"):
            for file_index, file_info in enumerate(response["files"], start=1):
                try:
                    await self._send_response_file_payload(message.channel, file_info, file_index)
                except Exception as file_error:
                    logger.error("Failed to send response file %s: %s", file_index, file_error)

        if response.get("image_url"):
            await message.channel.send(response["image_url"])

        if response.get("image_path"):
            await self._send_local_path_attachment(
                message.channel,
                response["image_path"],
                failure_text="Sorry, I couldn't send the generated image.",
                log_label="image",
            )

    async def send_response_payload(self, message, response) -> None:
        """Render any supported bot response shape through one code path."""
        thinking_text, response_text = self._extract_rich_response_parts(response)
        if thinking_text or response_text:
            await self._send_thinking_text(message, thinking_text)
            formatted_text = self.format_outgoing_text(response_text, message)
            if formatted_text:
                await self.send_chunked_message(message.channel, formatted_text)
            return

        if isinstance(response, tuple):
            thinking_text, response_text = response
            thinking_file = None
            if thinking_text:
                thinking_file = await self.save_thinking_process(thinking_text, message.id)
            formatted_text = self.format_outgoing_text(response_text, message)
            if formatted_text:
                await self.send_chunked_response(message.channel, formatted_text, thinking_file)
            return

        if isinstance(response, dict):
            await self._send_dict_response(message, response)
            return

        if response:
            if isinstance(response, list):
                response = response[0]
            formatted_text = self.format_outgoing_text(response, message)
            if formatted_text:
                await self.send_chunked_message(message.channel, formatted_text)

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

            await self.send_response_payload(message, response)
            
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

    async def handle_bob_image_followup_reaction(self, payload: discord.RawReactionActionEvent):
        """Track 👍 reactions on Bob image posts for one-shot follow-up edits."""
        if self.name != "Bob":
            return

        if str(payload.emoji) != BOB_IMAGE_FOLLOWUP_EMOJI:
            return

        if self.user and payload.user_id == self.user.id:
            return

        channel = self.get_channel(payload.channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(payload.channel_id)
            except Exception as exc:
                logger.warning(
                    "Bob could not fetch channel %s for follow-up image reaction: %s",
                    payload.channel_id,
                    exc,
                )
                return

        try:
            message = await channel.fetch_message(payload.message_id)
        except Exception as exc:
            logger.warning(
                "Bob could not fetch message %s for follow-up image reaction: %s",
                payload.message_id,
                exc,
            )
            return

        if not self.user or message.author.id != self.user.id:
            return

        image_attachment = next(
            (attachment for attachment in message.attachments if self._attachment_is_image(attachment)),
            None,
        )
        if image_attachment is None:
            return

        selection_key = (payload.channel_id, payload.user_id)
        self.bob_followup_images[selection_key] = {
            "channel_id": payload.channel_id,
            "user_id": payload.user_id,
            "message_id": payload.message_id,
            "emoji": str(payload.emoji),
            "url": image_attachment.url,
            "filename": image_attachment.filename,
            "selected_at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(
            "Bob queued image %s from message %s for user %s in channel %s via %s reaction",
            image_attachment.filename,
            payload.message_id,
            payload.user_id,
            payload.channel_id,
            payload.emoji,
        )

    def get_bob_followup_image(self, channel_id: int, user_id: int) -> dict[str, Any] | None:
        """Return the currently selected Bob follow-up image for a user/channel pair."""
        if self.name != "Bob":
            return None
        image_info = self.bob_followup_images.get((channel_id, user_id))
        return dict(image_info) if image_info else None

    def get_recent_bob_image_for_followup(self, recent_images: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Return the most recent Bob-authored image from the recent image catalog."""
        if self.name != "Bob":
            return None

        bot_names = {self.name.lower()}
        if self.user:
            if getattr(self.user, "name", None):
                bot_names.add(self.user.name.lower())
            if getattr(self.user, "display_name", None):
                bot_names.add(self.user.display_name.lower())
            if getattr(self.user, "global_name", None):
                bot_names.add(self.user.global_name.lower())

        for image in recent_images or []:
            uploader = str(image.get("uploaded_by") or "").strip().lower()
            if uploader in bot_names or uploader.startswith("bob"):
                return dict(image)
        return None

    async def get_referenced_bob_image_for_followup(
        self,
        message: discord.Message,
    ) -> dict[str, Any] | None:
        """Return an image from the Bob-authored message this message replies to, if any."""
        if self.name != "Bob" or not message.reference or not message.reference.message_id:
            return None

        referenced_message = message.reference.resolved
        if not isinstance(referenced_message, discord.Message):
            try:
                referenced_message = await message.channel.fetch_message(message.reference.message_id)
            except Exception as exc:
                logger.debug(
                    "Bob could not fetch referenced message %s in channel %s: %s",
                    message.reference.message_id,
                    message.channel.id,
                    exc,
                )
                return None

        bot_user_id = getattr(self.user, "id", None)
        if bot_user_id and referenced_message.author.id != bot_user_id:
            return None

        for attachment in referenced_message.attachments:
            candidate_name = attachment.filename or attachment.url.split("/")[-1].split("?")[0]
            if candidate_name and self.is_supported_image(candidate_name):
                return {
                    "image_id": attachment.id,
                    "url": attachment.url,
                    "filename": attachment.filename or candidate_name,
                    "message_id": referenced_message.id,
                    "uploaded_by": referenced_message.author.display_name,
                    "message_content": referenced_message.content or "",
                }

        for embed in referenced_message.embeds:
            image_url = getattr(getattr(embed, "image", None), "url", None)
            if not image_url:
                image_url = getattr(getattr(embed, "thumbnail", None), "url", None)
            if not image_url:
                continue

            candidate_name = image_url.split("/")[-1].split("?")[0]
            if candidate_name and self.is_supported_image(candidate_name):
                return {
                    "image_id": f"embed_{referenced_message.id}",
                    "url": image_url,
                    "filename": candidate_name,
                    "message_id": referenced_message.id,
                    "uploaded_by": referenced_message.author.display_name,
                    "message_content": referenced_message.content or "",
                }

        return None

    async def clear_bob_followup_image(
        self,
        image_info: dict[str, Any] | None,
        *,
        remove_reaction: bool = False,
    ) -> None:
        """Clear a queued Bob follow-up image and optionally remove the 👍 reaction."""
        if self.name != "Bob" or not image_info:
            return

        selection_key = (image_info.get("channel_id"), image_info.get("user_id"))
        current_image = self.bob_followup_images.get(selection_key)
        if current_image and current_image.get("message_id") == image_info.get("message_id"):
            self.bob_followup_images.pop(selection_key, None)

        if not remove_reaction:
            return

        channel_id = image_info.get("channel_id")
        message_id = image_info.get("message_id")
        user_id = image_info.get("user_id")
        emoji = image_info.get("emoji", BOB_IMAGE_FOLLOWUP_EMOJI)
        if not channel_id or not message_id or not user_id:
            return

        channel = self.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(channel_id)
            except Exception as exc:
                logger.warning(
                    "Bob could not refetch channel %s while clearing follow-up image: %s",
                    channel_id,
                    exc,
                )
                return

        if isinstance(channel, discord.DMChannel):
            logger.debug(
                "Bob consumed follow-up image in DM channel %s; skipping reaction removal.",
                channel_id,
            )
            return

        try:
            message = await channel.fetch_message(message_id)
            user = self.get_user(user_id) or await self.fetch_user(user_id)
            await message.remove_reaction(emoji, user)
            logger.info(
                "Bob removed consumed %s reaction from message %s for user %s",
                emoji,
                message_id,
                user_id,
            )
        except Exception as exc:
            logger.warning(
                "Bob could not remove consumed follow-up reaction from message %s: %s",
                message_id,
                exc,
            )

    def handle_bob_image_followup_reaction_remove(self, payload: discord.RawReactionActionEvent) -> None:
        """Clear queued Bob follow-up images when the user removes their 👍 reaction."""
        if self.name != "Bob":
            return

        if str(payload.emoji) != BOB_IMAGE_FOLLOWUP_EMOJI:
            return

        selection_key = (payload.channel_id, payload.user_id)
        image_info = self.bob_followup_images.get(selection_key)
        if image_info and image_info.get("message_id") == payload.message_id:
            self.bob_followup_images.pop(selection_key, None)
            logger.info(
                "Bob cleared queued follow-up image for user %s in channel %s after reaction removal",
                payload.user_id,
                payload.channel_id,
            )

    async def handle_context_reaction(self, payload, *, removed: bool = False):
        """Track up/down reactions that define constrained forced context."""
        if payload.user_id == self.user.id or payload.user_id not in self.allowed_users:
            return

        emoji = str(payload.emoji)
        if emoji not in CONTEXT_UP_EMOJIS and emoji not in CONTEXT_DOWN_EMOJIS:
            return

        context_key = self._context_storage_key(payload.channel_id)
        db = get_message_db()
        marker = db.get_context_marker(context_key)
        if not marker or (marker.get("mode") or "").lower() != "constrained":
            return

        channel = self.get_channel(payload.channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(payload.channel_id)
            except Exception as exc:
                logger.warning(
                    "%s failed to fetch channel %s for context reaction: %s",
                    self.name,
                    payload.channel_id,
                    exc,
                )
                return

        reaction_user_name = str(payload.user_id)
        try:
            reaction_user = await self.fetch_user(payload.user_id)
            reaction_user_name = getattr(reaction_user, "name", reaction_user_name)
        except Exception:
            pass

        updated_marker = await self._backfill_constrained_markers_from_reactions(
            channel,
            marker=marker,
            force_rescan=True,
            updated_by_user_id=payload.user_id,
            updated_by_username=reaction_user_name,
        )
        logger.info(
            "%s synchronized constrained context after %s reaction %s on channel %s message %s by user %s start=%s end=%s",
            self.name,
            "removing" if removed else "adding",
            emoji,
            payload.channel_id,
            payload.message_id,
            payload.user_id,
            updated_marker.get("forced_start_message_id") if updated_marker else None,
            updated_marker.get("forced_end_message_id") if updated_marker else None,
        )

    async def on_message(self, message):
        """Handle incoming messages."""
        user_id = message.author.id
        is_allowed_user = user_id in self.allowed_users
        # Ignore messages from the bot itself.
        if message.author == self.user:
            return
        # The exact science channel is handled before history storage or any Grok path.
        if self.name == "Tommy":
            if await self.vera_rubin_bridge.handle_message(self, message):
                return
        # Arc's authorized server requests must remain available while a private
        # task boundary is active. This parser recognizes only three constrained
        # actions and does not store or log the DM.
        bob_operator_context = (
            self.name == "Bob"
            and (
                isinstance(message.channel, discord.DMChannel)
                or self.user.mentioned_in(message)
            )
        )
        if (
            bob_operator_context
            and GAME_SERVER_CONTROLLER.is_authorized(user_id)
            and await self.handle_game_server_command(message)
        ):
            return
        # Arc's first-class tool route recognizes bounded operational requests
        # before any private mode or normal Bob history path. It stores only
        # structured pending fields and never stores the free-form DM.
        if self.name == "Bob":
            if await self.arc_bob_router.handle_message(
                self,
                message,
                bot_user_id=self.user.id,
            ):
                return
        # Exact Arc MMF and campaign commands use the same first-class boundary.
        # They must remain usable even when private Palworld chat mode is on.
        if self.name == "Bob":
            if await self.handle_mmf_admin_command(message):
                return
        if bob_operator_context and user_id in CAMPAIGN_OPERATOR_IDS:
            if await self.handle_campaign_admin_command(message):
                return
        # Palworld mode remains a hard private boundary for any Arc DM that the
        # first-class tool route did not already execute.
        if self.name == "Bob":
            if await self.palworld_arc_link.handle_message(
                message,
                bot_user_id=self.user.id,
            ):
                return
        # Bobbler is an exact, staff-only priority route. Keep it ahead of the
        # tax privacy quarantine, message DB, previews, downloads, and LLMs.
        if self.name == "Bob":
            if await self.bobbler_intake.handle_message(
                message,
                bot_user_id=self.user.id,
                allowed_user_ids=self.allowed_users,
            ):
                return
        # This privacy boundary must remain ahead of the general message DB,
        # preview logging, history retrieval, attachment handling, and LLM path.
        if (
            self.name == "Bob"
            and self.worker_tax_intake.enabled
            and isinstance(message.channel, discord.DMChannel)
        ):
            try:
                if await self.worker_tax_intake.handle_dm(message):
                    return
            except Exception:
                logger.error("Bob worker-tax intake blocked: unexpected_failure.")
                try:
                    await message.channel.send(
                        TEMPORARILY_UNAVAILABLE,
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
                except Exception:
                    logger.warning("Bob worker-tax safe response delivery failed.")
                return
        # Campaign contacts can contain private email addresses. Process them
        # before the general message database/history path.
        if (
            self.name == "Bob"
            and isinstance(message.channel, discord.DMChannel)
            and await self.handle_campaign_contact_response(message)
        ):
            return
        # Store every incoming message to local DB (deduped via OR IGNORE)
        try:
            get_message_db().store_message(message)
        except Exception:
            pass
        if self.name == "Bob":
            if (
                message.guild
                and message.channel.id == self.announcement_channel_id
                and message.author.id == self.announcement_author_id
                and self.user.mentioned_in(message)
                and parse_campaign_command(
                    message.content,
                    bot_user_id=self.user.id,
                ) is None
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
            logger.debug(
                "%s ignoring DM message_id=%s from non-allowed user %s(%s)",
                self.name,
                message.id,
                message.author,
                user_id,
            )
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

        log_method = logger.info if should_handle else logger.debug
        log_method(
            "%s received message_id=%s author=%s(%s) channel=%s guild=%s dm=%s mentioned=%s allowed_user=%s attachments=%s content='%s'",
            self.name,
            message.id,
            message.author,
            user_id,
            message.channel.id,
            getattr(message.guild, "id", None),
            is_dm,
            is_mentioned,
            is_allowed_user,
            len(message.attachments),
            preview_text(message.content, 160),
        )
        log_method(
            "%s routing decision for message_id=%s: should_handle=%s channel_allowed=%s thread_parent_allowed=%s",
            self.name,
            message.id,
            should_handle,
            channel_is_allowed,
            thread_parent_allowed,
        )

        admin_command_allowed = is_allowed_user and (is_dm or is_mentioned)
        if admin_command_allowed:
            handled = await self.handle_campaign_admin_command(message)
            if handled:
                return
            handled = await self.handle_research_run_command(message)
            if handled:
                return
            handled = await self.handle_game_server_command(message)
            if handled:
                return
            handled = await self.handle_context_command(message)
            if handled:
                return

        if should_handle:
            try:
                await self.handle_message(message)
            except Exception as e:
                logger.error(f"Error handling message in {self.name} bot: {e}", exc_info=True)
                await message.channel.send(f"Sorry, I encountered an error: {str(e)}")

    async def on_raw_reaction_add(self, payload):
        """React to emoji events for image DMs and Bob's campaign tracking."""
        if self.name == "Tommy":
            if await self.vera_rubin_bridge.handle_reaction(self, payload):
                return
        try:
            await self.handle_context_reaction(payload)
        except Exception as exc:
            logger.error("Error in handle_context_reaction: %s", exc, exc_info=True)

        if self.image_dm_enabled:
            try:
                await self.handle_image_dm_reaction(payload)
            except Exception as exc:
                logger.error("Error in handle_image_dm_reaction: %s", exc, exc_info=True)

        if self.name == "Bob":
            try:
                await self.handle_bob_image_followup_reaction(payload)
            except Exception as exc:
                logger.error("Error in handle_bob_image_followup_reaction: %s", exc, exc_info=True)
            await self.handle_campaign_reaction(payload)

    async def on_raw_reaction_remove(self, payload):
        """Keep constrained context markers in sync when arrow reactions are removed."""
        try:
            await self.handle_context_reaction(payload, removed=True)
        except Exception as exc:
            logger.error("Error in handle_context_reaction remove: %s", exc, exc_info=True)

        if self.name == "Bob":
            try:
                self.handle_bob_image_followup_reaction_remove(payload)
            except Exception as exc:
                logger.error("Error in handle_bob_image_followup_reaction_remove: %s", exc, exc_info=True)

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
        replied_bob_image = None
        selected_bob_image = None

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
            stale_followup_image = self.get_bob_followup_image(message.channel.id, message.author.id)
            if stale_followup_image:
                await self.clear_bob_followup_image(stale_followup_image, remove_reaction=False)
                logger.debug(
                    "Bob cleared stale queued follow-up image for user %s in channel %s because the user uploaded a new image.",
                    message.author.id,
                    message.channel.id,
                )
        else:
            # Fallback or other bots: use existing attachment processing
            # This might create a list payload if an image is attached for other bots
            user_input_for_llm = await self.process_attachments(message, user_message, user_name)

        if self.name == "Bob" and not image_urls:
            replied_bob_image = await self.get_referenced_bob_image_for_followup(message)
            if replied_bob_image:
                image_urls.append(replied_bob_image["url"])
                if isinstance(user_input_for_llm, str):
                    user_input_for_llm = (
                        f"{user_input_for_llm}\n\n"
                        "[Reference image automatically attached from the Bob image message you're replying to. "
                        "If you want a fresh image instead, say so explicitly.]"
                    )
                logger.info(
                    "Bob auto-attached reply-target image %s for user %s in channel %s",
                    replied_bob_image.get("filename"),
                    message.author.id,
                    message.channel.id,
                )
                stale_followup_image = self.get_bob_followup_image(message.channel.id, message.author.id)
                if stale_followup_image:
                    await self.clear_bob_followup_image(stale_followup_image, remove_reaction=False)
                    logger.debug(
                        "Bob cleared stale queued follow-up image for user %s in channel %s because the user replied to a specific image.",
                        message.author.id,
                        message.channel.id,
                    )

        if self.name == "Bob" and not image_urls:
            selected_bob_image = self.get_bob_followup_image(message.channel.id, message.author.id)
            if selected_bob_image:
                image_urls.append(selected_bob_image["url"])
                if isinstance(user_input_for_llm, str):
                    user_input_for_llm = (
                        f"{user_input_for_llm}\n\n"
                        "[Reference image automatically attached from your 👍 reaction on Bob's previous image. "
                        "If this is a follow-up art request, edit that image unless the user explicitly asks for a fresh one.]"
                    )
                logger.info(
                    "Bob auto-attached reaction-selected image %s for user %s in channel %s",
                    selected_bob_image.get("filename"),
                    message.author.id,
                    message.channel.id,
                )

        channel_history_text, history_text = await self.build_history_context(
            message,
            has_attachments=bool(message.attachments),
        )

        if (
            self.name == "Bob"
            and isinstance(message.channel, discord.DMChannel)
        ):
            atlas_project_context = build_velkhan_project_context(
                message.author.id,
                user_message,
            )
            if atlas_project_context:
                history_text = (
                    f"{history_text}\n\n{atlas_project_context}"
                    if history_text
                    else atlas_project_context
                )
                logger.info(
                    "Bob added %s characters of bounded Atlas LYS project context for user %s.",
                    len(atlas_project_context),
                    message.author.id,
                )

        recent_channel_images = []
        if self.name == "Bob":
            recent_channel_images = self.collect_recent_images(channel_history_text)
            if (
                not image_urls
                and not selected_bob_image
                and isinstance(message.channel, discord.DMChannel)
                and bob_message_looks_like_image_followup(user_message)
            ):
                implicit_bob_image = self.get_recent_bob_image_for_followup(recent_channel_images)
                if implicit_bob_image and bob_recent_image_is_safe_implicit_followup(implicit_bob_image):
                    image_urls.append(implicit_bob_image["url"])
                    if isinstance(user_input_for_llm, str):
                        user_input_for_llm = (
                            f"{user_input_for_llm}\n\n"
                            "[Reference image automatically attached from Bob's most recent image in this DM "
                            "because your message looks like a follow-up edit request. If you want a fresh image instead, say so explicitly.]"
                        )
                    logger.info(
                        "Bob auto-attached recent DM image %s for follow-up edit request from user %s in channel %s",
                        implicit_bob_image.get("filename"),
                        message.author.id,
                        message.channel.id,
                    )
                elif implicit_bob_image:
                    logger.debug(
                        "Bob skipped implicit DM image follow-up for user %s in channel %s because the most recent Bob image was too old.",
                        message.author.id,
                        message.channel.id,
                    )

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

        # George: 4K images for allowed users, 1K for everyone else
        if self.name == "George":
            response_args['default_image_size'] = "4K" if message.author.id in allowed_users else "1K"

        # Clean up args: remove system_prompt if bob_system_prompt exists, and vice versa
        if self.name == "Bob":
            response_args.pop('system_prompt', None)
        else:
            response_args.pop('bob_system_prompt', None)

        # Start the LLM response with a throttled typing heartbeat.
        # Discord can rate limit typing events independently of normal messages;
        # a typing 429 should never prevent the actual response from running.
        async def start_typing_and_process():
            try:
                await self._run_response_task_with_typing(message, response_args, message_id)
            finally:
                if selected_bob_image:
                    await self.clear_bob_followup_image(selected_bob_image, remove_reaction=True)
        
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

            valid_split_points = [x for x in split_candidates if x != -1]
            split_point = max(valid_split_points) if valid_split_points else current_pos + max_length

            if split_point <= current_pos:
                split_point = current_pos + max_length

            chunks.append(content[current_pos:split_point].strip(' \t'))
            current_pos = split_point + 1

        logger.info(
            "%s prepared %s outgoing chunk(s) for channel %s total_len=%s",
            self.name,
            len(chunks),
            getattr(channel, "id", "dm"),
            len(content),
        )

        for i, chunk in enumerate(chunks):
            try:
                chunk_to_send = chunk
                if len(chunks) > 1:
                    chunk_to_send = f"[{i+1}/{len(chunks)}] {chunk}"
                logger.info(
                    "%s sending chunk %s/%s to channel %s len=%s preview='%s'",
                    self.name,
                    i + 1,
                    len(chunks),
                    getattr(channel, "id", "dm"),
                    len(chunk_to_send),
                    preview_text(chunk_to_send),
                )
                await channel.send(chunk_to_send)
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
        """Save thinking process - placeholder for non-thinking bots."""
        # For non-thinking bots, just return None since there's no thinking to save
        return None

    async def send_chunked_response(self, channel, content, thinking_file=None):
        """Send a response with optional thinking file - delegates to send_chunked_message."""
        # thinking_file is ignored for bots that do not generate thinking files.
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
        return '\n'.join(
            f"{msg['timestamp']}: {msg['username']}: {msg['content']}"
            for msg in channel_history
        )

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

    async def cleanup_tasks(self):
        """Clean up any active response tasks on shutdown."""
        if self.name == "Tommy":
            await self.vera_rubin_bridge.stop()
            if self.one_shot_download_watch_task is not None:
                self.one_shot_download_watch_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.one_shot_download_watch_task
                self.one_shot_download_watch_task = None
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
        """Start the bot client and clean up active tasks on shutdown."""
        try:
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

        _, history_text = await self.build_history_context(
            message,
            has_attachments=bool(attachments_to_process),
        )

        response_args = {
            "claude_system_prompt": self.system_prompt,
            "history_text": history_text,
            "user_input": user_message,
            "attachments": attachments_to_process,
        }

        async def start_typing_and_process():
            await self._run_response_task_with_typing(message, response_args, message.id)

        asyncio.create_task(start_typing_and_process())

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
