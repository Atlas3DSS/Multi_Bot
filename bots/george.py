"""
George bot implementation with Gemini integration.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import discord

from bots.base import BaseBot
from config import Settings, get_settings
from george_utils import GeorgeServerBusyError

logger = logging.getLogger(__name__)


class GeorgeBot(BaseBot):
    """
    George persona bot with Gemini integration.

    Features:
    - Google Gemini for text and image generation
    - Image download/bundling commands
    - Resolution flags for image generation
    - Retry logic for server overloads
    """

    def __init__(
        self,
        system_prompt: str,
        token: str,
        get_response_func,
        settings: Settings | None = None,
        download_base_url: str | None = None,
        download_ttl_seconds: int = 1800,
        **kwargs
    ):
        settings = settings or get_settings()
        super().__init__(
            name="George",
            system_prompt=system_prompt,
            token=token,
            settings=settings,
            **kwargs
        )

        self._get_response_func = get_response_func
        self.download_base_url = download_base_url or settings.server.download_base_url
        self.download_ttl_seconds = download_ttl_seconds
        self.download_storage_dir = settings.download_storage_dir

    async def get_response(
        self,
        user_input: str,
        history_text: str,
        **kwargs
    ) -> Any:
        """Get response from George's LLM with retry logic."""
        max_attempts = 3
        delay_seconds = 2

        for attempt in range(1, max_attempts + 1):
            try:
                return await self._get_response_func(
                    user_input=user_input,
                    history_text=history_text,
                    system_prompt=self.system_prompt,
                    **kwargs
                )
            except GeorgeServerBusyError as e:
                logger.warning(
                    "George hit server overload (attempt %d/%d): %s",
                    attempt,
                    max_attempts,
                    e
                )
                if attempt >= max_attempts:
                    raise
                await asyncio.sleep(delay_seconds)
                delay_seconds = min(delay_seconds * 2, 8)

    async def on_message(self, message: discord.Message) -> None:
        """Handle messages with download command support."""
        if message.author == self.user:
            return

        # Check for download command
        content = (message.content or "").strip()
        download_match = re.match(
            r"!download\s+(\d+)(?:\s+(?:from\s+)?(?:@)?(\S+))?",
            content,
            re.IGNORECASE
        )

        if download_match and self.user.mentioned_in(message):
            count = int(download_match.group(1))
            target_user = download_match.group(2)
            await self.handle_download_command(message, count, target_user)
            return

        await super().on_message(message)

    async def build_response_args(self, message: discord.Message) -> dict[str, Any]:
        """Build arguments for George's response."""
        args = await super().build_response_args(message)

        # Add image URLs if present
        image_urls = []
        for attachment in message.attachments:
            if self.is_supported_image(attachment.filename):
                image_urls.append(attachment.url)

        if image_urls:
            args["image_urls"] = image_urls

        return args

    async def handle_download_command(
        self,
        message: discord.Message,
        requested_count: int,
        target_username: str | None = None
    ) -> None:
        """Handle George's !download command to DM recent images."""
        if requested_count <= 0:
            await message.channel.send(
                f"{message.author.mention} use `!download <positive number>`."
            )
            return

        async with message.channel.typing():
            attachments = await self._collect_recent_images(
                message,
                requested_count,
                target_username=target_username
            )

            if not attachments:
                await message.channel.send(
                    f"{message.author.mention} I couldn't find any matching images."
                )
                return

            attachments = attachments[:requested_count]
            temp_dir = None
            saved_paths = []

            try:
                temp_dir, saved_paths = await self._save_attachments_to_temp(attachments)
                if not saved_paths:
                    await message.channel.send(
                        f"{message.author.mention} I couldn't cache those images."
                    )
                    return

                # Create zip bundle
                zip_filename = f"george_images_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
                zip_path = Path(temp_dir) / zip_filename
                await asyncio.to_thread(self._zip_files, saved_paths, zip_path)

                # Publish and send link
                link_info = await self._publish_download_bundle(zip_path, zip_filename)
                if link_info:
                    dm_sent = await self._send_download_link(
                        message,
                        link_info["url"],
                        len(saved_paths)
                    )
                    if dm_sent:
                        ack = (
                            f"{message.author.mention} sent {len(saved_paths)} image(s) via DM link. "
                            f"The link expires in {self._format_ttl()}."
                        )
                        await message.channel.send(ack)
                    return

                # Fallback to direct DM
                await self._send_zip_via_dm(message, zip_path, zip_filename, len(saved_paths))

            except Exception as e:
                logger.error("Error handling download command: %s", e, exc_info=True)
                await message.channel.send(
                    f"{message.author.mention} I hit a snag packaging those images."
                )

            finally:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)

    async def _collect_recent_images(
        self,
        message: discord.Message,
        target_count: int,
        target_username: str | None = None
    ) -> list:
        """Collect recent image attachments from the channel."""
        collected = []
        cursor = message
        fetch_limit = 100

        while len(collected) < target_count:
            batch = [
                msg async for msg in message.channel.history(limit=fetch_limit, before=cursor)
            ]
            if not batch:
                break

            cursor = batch[-1]

            for past_message in batch:
                # Filter by author if target specified
                if target_username:
                    author_name = (past_message.author.name or "").lower()
                    if target_username.lower() not in author_name:
                        continue
                elif past_message.author.id != self.user.id:
                    continue

                if not past_message.attachments:
                    continue

                for attachment in past_message.attachments:
                    if self._is_image_attachment(attachment):
                        collected.append(attachment)
                        if len(collected) >= target_count:
                            return collected

        return collected

    def _is_image_attachment(self, attachment) -> bool:
        """Check if attachment is an image."""
        content_type = (attachment.content_type or "").lower()
        if content_type.startswith("image/"):
            return True
        filename = (attachment.filename or "").lower()
        return self.is_supported_image(filename)

    async def _save_attachments_to_temp(self, attachments) -> tuple[str, list[Path]]:
        """Save attachments to temporary directory."""
        temp_dir = tempfile.mkdtemp(
            prefix="george_dl_",
            dir=str(self.download_storage_dir)
        )
        saved_paths = []

        for attachment in attachments:
            data = await attachment.read()
            if not data:
                continue

            suffix = Path(attachment.filename or "").suffix or ".png"
            file_path = Path(temp_dir) / f"{uuid.uuid4().hex}{suffix}"
            await asyncio.to_thread(file_path.write_bytes, data)
            saved_paths.append(file_path)

        return temp_dir, saved_paths

    def _zip_files(self, file_paths: list[Path], zip_path: Path) -> None:
        """Create a zip archive of files."""
        import zipfile
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in file_paths:
                zf.write(file_path, file_path.name)

    async def _publish_download_bundle(
        self,
        zip_path: Path,
        original_filename: str
    ) -> dict | None:
        """Publish zip to download directory and return URL."""
        if not self.download_base_url:
            return None

        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", original_filename)
        token = uuid.uuid4().hex
        dest_name = f"{token}_{safe_name}"
        dest_path = self.download_storage_dir / dest_name

        await asyncio.to_thread(shutil.move, zip_path, dest_path)
        self._schedule_cleanup(dest_path)

        public_url = f"{self.download_base_url.rstrip('/')}/downloads/{dest_name}"
        return {"url": public_url, "path": dest_path}

    def _schedule_cleanup(self, file_path: Path) -> None:
        """Schedule file deletion after TTL."""
        async def cleanup():
            await asyncio.sleep(self.download_ttl_seconds)
            try:
                await asyncio.to_thread(file_path.unlink)
                logger.info("Deleted expired download: %s", file_path)
            except Exception as e:
                logger.warning("Failed to delete %s: %s", file_path, e)

        asyncio.create_task(cleanup())

    async def _send_download_link(
        self,
        message: discord.Message,
        url: str,
        image_count: int
    ) -> bool:
        """Send download link via DM."""
        try:
            dm_channel = await message.author.create_dm()
            await dm_channel.send(
                f"Here's your download of {image_count} image(s):\n{url}\n\n"
                f"This link expires in {self._format_ttl()}."
            )
            return True
        except discord.Forbidden:
            await message.channel.send(
                f"{message.author.mention} I couldn't DM you. Please enable DMs from server members."
            )
            return False
        except Exception as e:
            logger.error("Failed to send download link: %s", e)
            return False

    async def _send_zip_via_dm(
        self,
        message: discord.Message,
        zip_path: Path,
        filename: str,
        image_count: int
    ) -> bool:
        """Send zip file directly via DM."""
        try:
            dm_channel = await message.author.create_dm()
            with open(zip_path, "rb") as f:
                await dm_channel.send(
                    f"Here's your download of {image_count} image(s):",
                    file=discord.File(f, filename=filename)
                )
            await message.channel.send(
                f"{message.author.mention} sent {image_count} image(s) to your DMs."
            )
            return True
        except discord.Forbidden:
            await message.channel.send(
                f"{message.author.mention} I couldn't DM you."
            )
            return False
        except Exception as e:
            logger.error("Failed to send zip via DM: %s", e)
            return False

    def _format_ttl(self) -> str:
        """Format TTL as human-readable string."""
        minutes = self.download_ttl_seconds // 60
        if minutes >= 60:
            hours = minutes // 60
            return f"{hours} hour{'s' if hours != 1 else ''}"
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
