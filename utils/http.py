"""
HTTP utilities with proper async session management.
"""
from __future__ import annotations

import logging
import aiohttp
from typing import Any
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


class SharedHTTPClient:
    """
    Shared HTTP client that manages aiohttp sessions efficiently.
    Reuses sessions instead of creating new ones for each request.
    """
    _session: aiohttp.ClientSession | None = None
    _connector: aiohttp.TCPConnector | None = None

    @classmethod
    async def get_session(cls) -> aiohttp.ClientSession:
        """Get or create the shared aiohttp session."""
        if cls._session is None or cls._session.closed:
            # Configure connector with reasonable limits
            cls._connector = aiohttp.TCPConnector(
                limit=100,  # Total connection limit
                limit_per_host=30,  # Per-host limit
                ttl_dns_cache=300,  # DNS cache TTL in seconds
                enable_cleanup_closed=True,
            )
            cls._session = aiohttp.ClientSession(
                connector=cls._connector,
                timeout=aiohttp.ClientTimeout(total=60, connect=10),
            )
        return cls._session

    @classmethod
    async def close(cls) -> None:
        """Close the shared session."""
        if cls._session and not cls._session.closed:
            await cls._session.close()
            cls._session = None
        if cls._connector:
            await cls._connector.close()
            cls._connector = None


@asynccontextmanager
async def get_http_session():
    """
    Context manager for getting an HTTP session.
    Prefer using SharedHTTPClient.get_session() directly for long-lived operations.
    This is provided for backwards compatibility.
    """
    session = await SharedHTTPClient.get_session()
    try:
        yield session
    finally:
        # Don't close the shared session - it's managed by SharedHTTPClient
        pass


async def fetch_messages(
    channel_id: int,
    bot_token: str,
    total_limit: int = 50,
    exclude_last: bool = False
) -> list[dict[str, Any]]:
    """
    Fetch recent messages from a given channel or thread.

    Args:
        channel_id: Discord channel ID
        bot_token: Bot authorization token
        total_limit: Maximum number of messages to fetch
        exclude_last: Whether to exclude the most recent message

    Returns:
        List of formatted message dictionaries
    """
    url = f'https://discord.com/api/v9/channels/{channel_id}/messages'
    headers = {'Authorization': f'Bot {bot_token}'}

    session = await SharedHTTPClient.get_session()

    # Check if this is a thread (limit messages for threads)
    try:
        async with session.get(
            f'https://discord.com/api/v9/channels/{channel_id}',
            headers=headers
        ) as response:
            if response.status == 200:
                channel_data = await response.json()
                if channel_data.get('type') == 11:  # Thread type
                    total_limit = min(total_limit, 50)
    except Exception as e:
        logger.warning("Failed to check channel type: %s", e)

    messages = []
    last_message_id = None

    while len(messages) < total_limit:
        params = {'limit': min(50, total_limit - len(messages))}
        if last_message_id:
            params['before'] = last_message_id

        try:
            async with session.get(url, headers=headers, params=params) as response:
                if response.status != 200:
                    logger.error("Failed to fetch messages: %s", response.status)
                    break

                batch = await response.json()
                if not batch:
                    logger.debug("No more messages to fetch.")
                    break

                messages.extend(batch)
                last_message_id = batch[-1]['id']
                logger.debug("Fetched %d messages. Total: %d", len(batch), len(messages))

        except aiohttp.ClientError as e:
            logger.error("HTTP error fetching messages: %s", e)
            break

    # Remove the last message (usually the triggering message) and reverse to chronological order
    if messages:
        messages = list(reversed(messages[:-1] if len(messages) > 1 else messages))

    # Optionally exclude the last message
    if exclude_last and messages:
        messages = messages[:-1]

    logger.info("Total messages fetched: %d", len(messages))

    # Format messages
    formatted_messages = []
    for msg in messages:
        attachments = msg.get('attachments', [])
        attachment_urls = []
        attachment_details = []

        for index, attachment in enumerate(attachments):
            url = attachment.get('url')
            if url:
                attachment_urls.append(url)
                attachment_details.append({
                    'attachment_id': f"{msg.get('id')}-{index}",
                    'url': url,
                    'filename': attachment.get('filename'),
                    'content_type': attachment.get('content_type'),
                    'size': attachment.get('size'),
                })

        formatted_messages.append({
            'message_id': msg.get('id'),
            'content': msg.get('content', ''),
            'timestamp': msg.get('timestamp', ''),
            'username': msg['author']['username'],
            'user_id': msg['author']['id'],
            'attachments': attachment_urls,
            'attachment_details': attachment_details,
        })

    return formatted_messages


async def download_file(url: str, timeout: float = 30.0) -> bytes | None:
    """
    Download a file from a URL.

    Args:
        url: The URL to download from
        timeout: Request timeout in seconds

    Returns:
        File contents as bytes, or None on failure
    """
    session = await SharedHTTPClient.get_session()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
            if response.status != 200:
                logger.error("Failed to download file from %s: %s", url, response.status)
                return None
            return await response.read()
    except aiohttp.ClientError as e:
        logger.error("HTTP error downloading file from %s: %s", url, e)
        return None
    except Exception as e:
        logger.error("Unexpected error downloading file from %s: %s", url, e)
        return None


async def download_file_chunked(url: str, chunk_size: int = 8192) -> bytes | None:
    """
    Download a file from a URL in chunks (for larger files).

    Args:
        url: The URL to download from
        chunk_size: Size of each chunk to read

    Returns:
        File contents as bytes, or None on failure
    """
    session = await SharedHTTPClient.get_session()
    try:
        async with session.get(url) as response:
            if response.status != 200:
                logger.error("Failed to download file from %s: %s", url, response.status)
                return None

            chunks = []
            async for chunk in response.content.iter_chunked(chunk_size):
                chunks.append(chunk)
            return b''.join(chunks)

    except aiohttp.ClientError as e:
        logger.error("HTTP error downloading file from %s: %s", url, e)
        return None
    except Exception as e:
        logger.error("Unexpected error downloading file from %s: %s", url, e)
        return None
