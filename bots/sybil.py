"""
Sybil bot implementation with thinking workflow.
"""
from __future__ import annotations

import logging
from typing import Any

import discord

from bots.base import BaseBot
from config import Settings, get_settings

logger = logging.getLogger(__name__)


class SybilBot(BaseBot):
    """
    Sybil persona bot with thinking/reasoning workflow.

    Features:
    - OpenRouter for text generation with thinking steps
    - OpenAI for web search
    - Ideogram for image generation
    - Step-limited thinking process (up to 10 steps)
    """

    def __init__(
        self,
        system_prompt: str,
        token: str,
        get_response_func,
        settings: Settings | None = None,
        max_thinking_steps: int = 10,
        **kwargs
    ):
        settings = settings or get_settings()
        super().__init__(
            name="Sybil",
            system_prompt=system_prompt,
            token=token,
            settings=settings,
            **kwargs
        )

        self._get_response_func = get_response_func
        self.max_thinking_steps = max_thinking_steps

    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """Get response from Sybil's LLM with thinking workflow."""
        return await self._get_response_func(
            user_input=user_input,
            history_text=history_text,
            system_prompt=self.system_prompt,
            **kwargs
        )

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """Build arguments for Sybil's response."""
        args = await super().build_response_args(message)

        # Add image URLs if present
        image_urls = []
        for attachment in message.attachments:
            if self.is_supported_image(attachment.filename):
                image_urls.append(attachment.url)

        if image_urls:
            args["image_urls"] = image_urls

        return args

    async def send_response(self, message: discord.Message, response: Any) -> None:
        """
        Send Sybil's response, handling thinking process output.

        Sybil returns a tuple of (thinking_text, response_text).
        """
        if isinstance(response, tuple) and len(response) == 2:
            thinking_text, response_text = response

            # Save thinking process to file if present
            if thinking_text:
                thinking_file = await self._save_thinking_process(thinking_text, message.id)
                if thinking_file:
                    # Send thinking process as attachment with response
                    mention_prefix = f"{message.author.mention} "
                    formatted_response = mention_prefix + self._replace_user_mentions(
                        response_text or "I'm sorry, I couldn't generate a response.",
                        message
                    )
                    await self._send_chunked_response(
                        message.channel,
                        formatted_response,
                        thinking_file
                    )
                    return

            # No thinking file, just send the response
            if response_text:
                await super().send_response(message, response_text)
        else:
            # Standard response handling
            await super().send_response(message, response)
