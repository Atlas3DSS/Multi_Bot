"""
Tommy bot implementation with XAI image generation.
"""
from __future__ import annotations

import logging
from typing import Any

import discord

from bots.base import BaseBot
from config import Settings, get_settings

logger = logging.getLogger(__name__)


class TommyBot(BaseBot):
    """
    Tommy persona bot with image generation capabilities.

    Features:
    - OpenAI GPT-4o for text generation
    - XAI Grok-2 for image generation
    - Web search capability
    - Friendly yet sarcastic personality
    """

    def __init__(
        self,
        system_prompt: str,
        token: str,
        get_response_func,
        settings: Settings | None = None,
        **kwargs
    ):
        settings = settings or get_settings()
        super().__init__(
            name="Tommy",
            system_prompt=system_prompt,
            token=token,
            settings=settings,
            **kwargs
        )

        self._get_response_func = get_response_func

    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """Get response from Tommy's LLM."""
        return await self._get_response_func(
            user_input=user_input,
            history_text=history_text,
            system_prompt=self.system_prompt,
            **kwargs
        )

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """Build arguments for Tommy's response."""
        args = await super().build_response_args(message)

        # Add image URLs if present
        image_urls = []
        for attachment in message.attachments:
            if self.is_supported_image(attachment.filename):
                image_urls.append(attachment.url)

        if image_urls:
            args["image_urls"] = image_urls

        return args
