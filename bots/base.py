"""
Base bot class providing common functionality for all bot personas.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Awaitable

import aiohttp
import discord

from config import Settings, get_settings
from utils.common import split_message
from utils.errors import retry_with_backoff, format_api_error

logger = logging.getLogger(__name__)


class BaseBot(discord.Client, ABC):
    """
    Abstract base class for all bot personas.

    Provides common functionality:
    - Message routing and access control
    - Response chunking for Discord limits
    - Attachment processing
    - User mention replacement
    - Non-blocking LLM response handling
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        token: str,
        settings: Settings | None = None,
        **kwargs
    ):
        # Discord intents
        intents = kwargs.pop("intents", discord.Intents.default())
        intents.message_content = True
        intents.dm_messages = True
        intents.reactions = True

        super().__init__(intents=intents, **kwargs)

        self.name = name
        self.system_prompt = system_prompt
        self.token = token
        self.settings = settings or get_settings()

        # Access control
        self._allowed_users: dict[int, str] = {}
        self._allowed_channels: list[int] = []

        # Bot state
        self.memory: dict[int, Any] = {}
        self.user_map: dict[str, int] = {}
        self.processed_messages: set[int] = set()
        self.active_response_tasks: dict[int, asyncio.Task] = {}

        # Supported image types
        self.supported_image_types = [".png", ".jpg", ".jpeg", ".gif", ".webp"]

    @property
    def allowed_users(self) -> dict[int, str]:
        """Get allowed users dictionary."""
        return self._allowed_users

    @allowed_users.setter
    def allowed_users(self, value: dict[int, str]) -> None:
        """Set allowed users dictionary."""
        self._allowed_users = value

    @property
    def allowed_channels(self) -> list[int]:
        """Get allowed channels list."""
        return self._allowed_channels

    @allowed_channels.setter
    def allowed_channels(self, value: list[int]) -> None:
        """Set allowed channels list."""
        self._allowed_channels = value

    @property
    def ai_users(self) -> dict[int, str]:
        """Get AI bot user IDs to filter."""
        return self.settings.discord.ai_users

    @abstractmethod
    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """
        Get a response from the LLM.

        Args:
            user_input: The user's message
            history_text: Formatted conversation history
            **kwargs: Additional arguments for the specific bot

        Returns:
            Response in bot-specific format (str, dict, tuple, etc.)
        """
        pass

    async def setup_hook(self) -> None:
        """Discord.py setup hook, called before on_ready."""
        logger.info("Setting up %s bot", self.name)

    async def on_ready(self) -> None:
        """Called when the bot is ready and connected."""
        logger.info("%s bot is ready and connected to Discord!", self.name)

    async def on_message(self, message: discord.Message) -> None:
        """Handle incoming messages with access control."""
        # Ignore own messages
        if message.author == self.user:
            return

        # Ignore other AI bots
        if message.author.id in self.ai_users:
            logger.debug(
                "%s ignoring message from bot %s (ID: %s)",
                self.name,
                self.ai_users[message.author.id],
                message.author.id
            )
            return

        user_id = message.author.id
        is_allowed_user = user_id in self.allowed_users

        # Check context
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_mentioned = self.user.mentioned_in(message)
        is_in_thread = isinstance(message.channel, discord.Thread)

        # DM access control
        if is_dm and not is_allowed_user:
            return

        # Channel access control
        channel_is_allowed = message.channel.id in self.allowed_channels
        parent_channel_id = None
        if is_in_thread and hasattr(message.channel, "parent") and message.channel.parent:
            parent_channel_id = message.channel.parent.id
        thread_parent_allowed = parent_channel_id in self.allowed_channels if parent_channel_id else False

        should_handle = False
        if is_dm:
            should_handle = True
        elif is_mentioned:
            if is_allowed_user or channel_is_allowed or (is_in_thread and thread_parent_allowed):
                should_handle = True

        if should_handle:
            try:
                await self.handle_message(message)
            except Exception as e:
                logger.error("Error handling message in %s bot: %s", self.name, e, exc_info=True)
                try:
                    await message.channel.send(f"Sorry, I encountered an error: {str(e)}")
                except discord.HTTPException:
                    pass

    async def handle_message(self, message: discord.Message) -> None:
        """
        Process a message that passed access control.

        Override in subclasses for custom handling.
        """
        # Prevent duplicate processing
        if message.id in self.processed_messages:
            return

        self.processed_messages.add(message.id)
        # Keep set size bounded
        if len(self.processed_messages) > 100:
            oldest = list(self.processed_messages)[:50]
            for msg_id in oldest:
                self.processed_messages.discard(msg_id)

        # Build response arguments
        response_args = await self.build_response_args(message)

        # Start non-blocking response task
        task = asyncio.create_task(
            self.process_llm_response(message, response_args)
        )
        self.active_response_tasks[message.id] = task

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """
        Build arguments for get_response().

        Override in subclasses to add bot-specific arguments.
        """
        user_message = self._clean_message_content(message)
        history_text = await self._get_history_text(message)

        return {
            "user_input": user_message,
            "history_text": history_text,
        }

    def _clean_message_content(self, message: discord.Message) -> str:
        """Remove bot mentions from message content."""
        content = message.content or ""
        if self.user:
            mention_variants = [
                f"<@{self.user.id}>",
                f"<@!{self.user.id}>"
            ]
            for variant in mention_variants:
                content = content.replace(variant, "")
        return content.strip()

    async def _get_history_text(self, message: discord.Message) -> str:
        """Get formatted conversation history. Override in subclasses."""
        return ""

    async def process_llm_response(
        self,
        message: discord.Message,
        response_args: dict[str, Any]
    ) -> None:
        """Process LLM response in a non-blocking task."""
        try:
            logger.info(
                "Starting LLM response task for %s in channel %s",
                self.name,
                message.channel.id
            )

            response = await self.get_response(**response_args)
            if response is None:
                return

            await self.send_response(message, response)

            logger.info(
                "Completed LLM response task for %s in channel %s",
                self.name,
                message.channel.id
            )

        except Exception as e:
            logger.error(
                "Error in LLM response task for %s: %s",
                self.name,
                e,
                exc_info=True
            )
            try:
                error_msg = format_api_error(e, self.name)
                await message.channel.send(f"Sorry, {error_msg}")
            except discord.HTTPException:
                pass

        finally:
            self.active_response_tasks.pop(message.id, None)

    async def send_response(
        self,
        message: discord.Message,
        response: Any
    ) -> None:
        """
        Send a response to the channel.

        Handles different response types:
        - str: Plain text response
        - dict: Response with optional image/video/files
        - tuple: (thinking_text, response_text) for thinking bots
        """
        mention_prefix = f"{message.author.mention} "

        if isinstance(response, tuple):
            # Thinking bot response
            thinking_text, response_text = response
            thinking_file = None
            if thinking_text:
                thinking_file = await self._save_thinking_process(thinking_text, message.id)
            if response_text:
                response_text = mention_prefix + self._replace_user_mentions(response_text, message)
                await self._send_chunked_response(message.channel, response_text, thinking_file)

        elif isinstance(response, dict):
            # Response with potential media
            if response.get("content"):
                content = mention_prefix + self._replace_user_mentions(response["content"], message)
                await self._send_chunked_message(message.channel, content)

            # Handle files
            if response.get("files"):
                await self._send_files(message.channel, response["files"])

            # Handle image URL
            if response.get("image_url"):
                await message.channel.send(response["image_url"])

            # Handle image path
            if response.get("image_path"):
                await self._send_file_path(message.channel, response["image_path"], "image")

            # Handle video path
            if response.get("video_path"):
                await self._send_file_path(message.channel, response["video_path"], "video")

        elif response:
            # Plain text response
            if isinstance(response, list):
                response_text = response[0]
            else:
                response_text = str(response)

            response_text = response_text.replace("\\n", "\n")
            response_text = mention_prefix + self._replace_user_mentions(response_text, message)
            await self._send_chunked_message(message.channel, response_text)

    async def _send_chunked_message(
        self,
        channel: discord.abc.Messageable,
        content: str
    ) -> None:
        """Send a message in chunks to respect Discord's character limit."""
        chunks = split_message(content)
        for chunk in chunks:
            if chunk.strip():
                await channel.send(chunk)

    async def _send_chunked_response(
        self,
        channel: discord.abc.Messageable,
        content: str,
        attachment_path: Path | None = None
    ) -> None:
        """Send a chunked response with optional attachment on first message."""
        chunks = split_message(content)
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            if i == 0 and attachment_path and attachment_path.exists():
                try:
                    await channel.send(chunk, file=discord.File(str(attachment_path)))
                finally:
                    try:
                        attachment_path.unlink()
                    except OSError:
                        pass
            else:
                await channel.send(chunk)

    async def _send_files(
        self,
        channel: discord.abc.Messageable,
        files: list[dict[str, Any]]
    ) -> None:
        """Send file attachments from response."""
        for i, file_info in enumerate(files, start=1):
            try:
                file_data = file_info.get("data")
                if isinstance(file_data, str):
                    try:
                        file_data = base64.b64decode(file_data)
                    except Exception:
                        file_data = file_data.encode("utf-8")

                if not isinstance(file_data, (bytes, bytearray)):
                    logger.warning("Invalid file data for response attachment %s", i)
                    continue

                filename = file_info.get("filename") or f"attachment_{i}"
                file_obj = io.BytesIO(file_data)
                file_obj.seek(0)
                discord_file = discord.File(fp=file_obj, filename=filename)

                description = file_info.get("description")
                if description:
                    await channel.send(description)
                await channel.send(file=discord_file)

            except Exception as e:
                logger.error("Failed to send response file %s: %s", i, e)

    async def _send_file_path(
        self,
        channel: discord.abc.Messageable,
        file_path: str,
        file_type: str
    ) -> None:
        """Send a file from a path and clean up."""
        try:
            with open(file_path, "rb") as f:
                await channel.send(file=discord.File(f))
                logger.info("Sent %s from file: %s", file_type, file_path)

            try:
                os.remove(file_path)
                logger.info("Deleted temporary %s file: %s", file_type, file_path)
            except Exception as cleanup_error:
                logger.warning("Failed to clean up %s file: %s", file_type, cleanup_error)

        except Exception as e:
            logger.error("Error sending %s file: %s", file_type, e)
            await channel.send(f"Sorry, I couldn't send the generated {file_type}.")

    async def _save_thinking_process(
        self,
        thinking_text: str,
        message_id: int
    ) -> Path | None:
        """Save thinking process to a temporary file."""
        try:
            fd, temp_path = tempfile.mkstemp(
                suffix=".txt",
                prefix=f"{self.name.lower()}_thinking_{message_id}_"
            )
            os.close(fd)

            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(thinking_text)

            return Path(temp_path)
        except Exception as e:
            logger.error("Failed to save thinking process: %s", e)
            return None

    def _replace_user_mentions(
        self,
        text: str,
        message: discord.Message
    ) -> str:
        """Replace @username with Discord mention format."""
        if not text or not self.user_map:
            return text

        def replace_mention(match):
            username = match.group(1)
            user_id = self.user_map.get(username.lower())
            if user_id:
                return f"<@{user_id}>"
            return match.group(0)

        return re.sub(r"@(\w+)", replace_mention, text)

    async def run_bot(self) -> None:
        """Start the bot with its token."""
        await self.start(self.token)

    def is_supported_image(self, filename: str) -> bool:
        """Check if a filename has a supported image extension."""
        return any(filename.lower().endswith(ext) for ext in self.supported_image_types)
