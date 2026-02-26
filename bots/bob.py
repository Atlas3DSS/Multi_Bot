"""
Bob bot implementation with campaign tracking and media generation.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import discord

from bots.base import BaseBot
from campaign import CampaignManager
from config import Settings, get_settings

logger = logging.getLogger(__name__)


class BobBot(BaseBot):
    """
    Bob persona bot with campaign tracking and media generation.

    Features:
    - Announcement campaign tracking
    - Reaction-based DM sending
    - Contact information collection
    - Image and video generation via OpenAI
    """

    def __init__(
        self,
        system_prompt: str,
        token: str,
        get_response_func,
        settings: Settings | None = None,
        announcement_channel_id: int | None = None,
        announcer_user_id: int | None = None,
        **kwargs
    ):
        settings = settings or get_settings()
        super().__init__(
            name="Bob",
            system_prompt=system_prompt,
            token=token,
            settings=settings,
            **kwargs
        )

        self._get_response_func = get_response_func

        # Campaign configuration
        self.announcement_channel_id = announcement_channel_id or settings.discord.bob_announcement_channel_id
        self.announcer_user_id = announcer_user_id or settings.discord.bob_announcer_user_id

        # Campaign manager (initialized in setup_hook)
        self.campaign_manager: CampaignManager | None = None

        # Video tracking for remix functionality
        self.generated_videos: dict[int, dict[str, Any]] = {}

    async def setup_hook(self) -> None:
        """Initialize campaign tracking on bot setup."""
        await super().setup_hook()

        # Initialize campaign manager
        self.campaign_manager = CampaignManager(
            campaign_dir=self.settings.campaign_dir,
            allowed_users=self.allowed_users,
            get_response=self._get_response_func,
            bot_user_id=None,  # Set after ready
        )
        await self.campaign_manager.initialize()

    async def on_ready(self) -> None:
        """Set bot user ID in campaign manager."""
        await super().on_ready()
        if self.campaign_manager and self.user:
            self.campaign_manager.set_bot_user_id(self.user.id)

    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """Get response from Bob's LLM."""
        return await self._get_response_func(
            user_input=user_input,
            history_text=history_text,
            bob_system_prompt=self.system_prompt,
            **kwargs
        )

    async def on_message(self, message: discord.Message) -> None:
        """Handle messages with campaign registration."""
        # Check for announcement campaign registration
        if (
            message.guild
            and message.channel.id == self.announcement_channel_id
            and message.author.id == self.announcer_user_id
            and self.user.mentioned_in(message)
        ):
            if self.campaign_manager and message.id not in self.campaign_manager.campaigns:
                await self.campaign_manager.register_campaign(message)
            return

        # Handle DM campaign responses
        if isinstance(message.channel, discord.DMChannel):
            if message.author.id == self.user.id:
                return

            if self.campaign_manager:
                handled = await self.campaign_manager.handle_contact_response(
                    message,
                    send_message=message.channel.send
                )
                if handled:
                    return

            # Handle CSV export command
            content = (message.content or "").strip().lower()
            export_triggers = (
                content.startswith("!campaign csv")
                or content.startswith("!campaign_csv")
                or content.startswith("!campaign export")
                or content.startswith("!mmf csv")
                or content == "!campaign"
            )
            if export_triggers:
                if message.author.id not in self.allowed_users:
                    await message.channel.send(
                        "Sorry, that export command is only available to the Atlas team."
                    )
                    return

                if self.campaign_manager:
                    campaign = self.campaign_manager.get_most_recent_campaign()
                    if not campaign:
                        await message.channel.send("I don't have any tracked announcements yet.")
                        return
                    await self.campaign_manager.send_csv_to_user(message, campaign)
                return

        # Default message handling
        await super().on_message(message)

    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        """Handle reactions for campaign tracking."""
        if self.campaign_manager:
            await self.campaign_manager.handle_reaction(
                payload,
                fetch_user=self.fetch_user
            )

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """Build arguments including Discord channel for status messages."""
        args = await super().build_response_args(message)
        args["discord_channel"] = message.channel

        # Add image URLs if present
        image_urls = []
        for attachment in message.attachments:
            if self.is_supported_image(attachment.filename):
                image_urls.append(attachment.url)

        if image_urls:
            args["image_urls"] = image_urls

        # Add recent images and videos for reference
        # This would be populated by the actual implementation
        args["recent_images"] = []
        args["recent_videos"] = list(self.generated_videos.values())

        return args

    async def send_response(self, message: discord.Message, response: Any) -> None:
        """Send response and track generated videos."""
        await super().send_response(message, response)

        # Track video metadata for remix functionality
        if isinstance(response, dict) and response.get("video_metadata"):
            video_meta = response["video_metadata"]
            video_id = video_meta.get("video_id")
            if video_id:
                self.generated_videos[message.channel.id] = video_meta
