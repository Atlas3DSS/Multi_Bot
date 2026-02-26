"""
Common utility functions shared across all bot modules.
"""
from __future__ import annotations

import re
import logging
from typing import Any

logger = logging.getLogger(__name__)


def split_message(message: str, limit: int = 2000) -> list[str]:
    """
    Split a message into chunks that fit Discord's character limit.

    Args:
        message: The message to split
        limit: Maximum characters per chunk (default: 2000)

    Returns:
        List of message chunks
    """
    if not message:
        return []
    return [message[i:i + limit] for i in range(0, len(message), limit)]


def prevent_discord_embeds(text: str) -> str:
    """
    Prevent Discord embeds by wrapping URLs in angle brackets.
    Converts [text](url) to [text](<url>) to prevent Discord embeds.

    Args:
        text: The text containing markdown links

    Returns:
        Text with URLs wrapped in angle brackets
    """
    if not text:
        return text

    # Pattern to match markdown links [text](url)
    pattern = r'\[([^\]]+)\]\((https?://[^\)]+)\)'

    def replace_link(match):
        text_part = match.group(1)
        url_part = match.group(2)
        return f'[{text_part}](<{url_part}>)'

    return re.sub(pattern, replace_link, text)


def format_history(channel_history: list[dict[str, Any]]) -> str:
    """
    Format channel history into a text block for LLM context.

    Args:
        channel_history: List of message dictionaries

    Returns:
        Formatted history string
    """
    if not channel_history:
        return "No message history available."

    history_text = '\n'.join(
        f"{msg['timestamp']}: {msg['username']}: {msg['content']}"
        for msg in channel_history
    )
    history_text += f"\nTotal messages fetched: {len(channel_history)}"
    return history_text


def build_user_map(channel_history: list[dict[str, Any]]) -> dict[str, str]:
    """
    Build a map of usernames to user IDs from channel history.

    Args:
        channel_history: List of message dictionaries

    Returns:
        Dictionary mapping lowercase usernames to user IDs
    """
    return {
        msg['username'].lower(): msg['user_id']
        for msg in channel_history
        if msg.get('username') and msg.get('user_id')
    }


def is_supported_image(filename: str, extensions: tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.gif', '.webp')) -> bool:
    """
    Check if a filename has a supported image extension.

    Args:
        filename: The filename to check
        extensions: Tuple of supported extensions

    Returns:
        True if the file has a supported image extension
    """
    if not filename:
        return False
    return filename.lower().endswith(extensions)


def extract_email(text: str) -> str | None:
    """
    Extract the first email address found in text.

    Args:
        text: Text to search for email addresses

    Returns:
        The first email found, or None
    """
    if not text:
        return None
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0) if match else None


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing/replacing unsafe characters.

    Args:
        filename: The filename to sanitize

    Returns:
        Safe filename
    """
    if not filename:
        return "unnamed"
    # Replace unsafe characters with underscores
    safe = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove leading/trailing whitespace and dots
    safe = safe.strip('. ')
    return safe or "unnamed"
