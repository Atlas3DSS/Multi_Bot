"""
Claude bot implementation with file processing capabilities.
"""
from __future__ import annotations

import logging
from typing import Any

import discord

from bots.base import BaseBot
from config import Settings, get_settings

logger = logging.getLogger(__name__)


class ClaudeBot(BaseBot):
    """
    Claude persona bot with advanced file processing.

    Features:
    - PDF, DOCX, CSV, JSON file processing
    - Image analysis with vision
    - Code review and analysis
    - Multimodal conversations
    """

    def __init__(
        self,
        system_prompt: str,
        token: str,
        get_response_func,
        settings: Settings | None = None,
        bot_arena_channel_id: int | None = None,
        **kwargs
    ):
        settings = settings or get_settings()
        super().__init__(
            name="Claude",
            system_prompt=system_prompt,
            token=token,
            settings=settings,
            **kwargs
        )

        self._get_response_func = get_response_func
        self.bot_arena_channel_id = bot_arena_channel_id or settings.discord.bot_arena_channel_id

        # Supported file types for processing
        self.supported_file_types = [
            ".pdf", ".docx", ".doc",
            ".csv", ".json", ".xml",
            ".py", ".js", ".ts", ".jsx", ".tsx",
            ".java", ".cpp", ".c", ".h",
            ".go", ".rs", ".rb", ".php",
            ".txt", ".md", ".html", ".css"
        ]

    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """Get response from Claude's LLM."""
        return await self._get_response_func(
            user_input=user_input,
            history_text=history_text,
            system_prompt=self.system_prompt,
            **kwargs
        )

    async def on_message(self, message: discord.Message) -> None:
        """Handle messages with Claude-specific access control."""
        if message.author == self.user:
            return

        user_id = message.author.id
        is_allowed_user = user_id in self.allowed_users
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_bot_arena = message.channel.id == self.bot_arena_channel_id

        # Claude has special access rules
        if not (is_allowed_user or is_dm or is_bot_arena):
            if self.user.mentioned_in(message):
                await message.channel.send(
                    f"{message.author.mention} I can't help you here, go to <#1195115210181185626>"
                )
            return

        await super().on_message(message)

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """Build arguments with file attachments for Claude."""
        args = await super().build_response_args(message)

        # Process attachments
        attachments_data = []
        for attachment in message.attachments:
            attachment_info = {
                "filename": attachment.filename,
                "url": attachment.url,
                "size": attachment.size,
                "content_type": attachment.content_type,
            }

            # Categorize attachment type
            filename_lower = attachment.filename.lower()
            if self.is_supported_image(attachment.filename):
                attachment_info["type"] = "image"
            elif any(filename_lower.endswith(ext) for ext in self.supported_file_types):
                attachment_info["type"] = "document"
            else:
                attachment_info["type"] = "unknown"

            attachments_data.append(attachment_info)

        if attachments_data:
            args["attachments"] = attachments_data

        return args

    def is_supported_document(self, filename: str) -> bool:
        """Check if a filename has a supported document extension."""
        return any(filename.lower().endswith(ext) for ext in self.supported_file_types)
