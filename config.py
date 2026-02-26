"""
Centralized configuration using pydantic-settings.

This module provides type-safe configuration with validation,
environment variable loading, and sensible defaults.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class APISettings(BaseSettings):
    """API keys and tokens for external services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Anthropic
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # XAI (Grok)
    xai_api_key: str = Field(default="", alias="XAI_API_KEY")

    # Google Gemini
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Ideogram
    ideogram_api_key: str = Field(default="", alias="IDEAOGRAM_API_KEY")

    # OpenRouter
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")


class DiscordSettings(BaseSettings):
    """Discord bot tokens and channel configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Bot tokens
    claude_bot_token: str = Field(default="", alias="CLAUDE_BOT_TOKEN")
    tommy_bot_token: str = Field(default="", alias="TOMMY_BOT_TOKEN")
    bob_bot_token: str = Field(default="", alias="BOB_BOT_TOKEN")
    george_bot_token: str = Field(default="", alias="GEORGE_BOT_TOKEN")
    sybil_bot_token: str = Field(default="", alias="SYBIL_BOT_TOKEN")

    # Channel IDs
    bob_announcement_channel_id: int = Field(default=772954142075387914)
    bob_announcer_user_id: int = Field(default=373957009617453057)
    bot_arena_channel_id: int = Field(default=1099070370671243384)
    image_dm_channel_id: int = Field(default=1019641944181329941)

    # Bot user IDs (for inter-bot communication filtering)
    tommy_user_id: int = Field(default=1170147847719616542)
    bob_user_id: int = Field(default=1128960694172258344)
    claude_user_id: int = Field(default=1215201664974331904)
    george_user_id: int = Field(default=1317683969847988295)
    sybil_user_id: int = Field(default=1321179670649114714)

    @property
    def ai_users(self) -> dict[int, str]:
        """Map of AI bot user IDs to names."""
        return {
            self.tommy_user_id: "Tommy",
            self.bob_user_id: "Bob",
            self.claude_user_id: "Claude",
            self.george_user_id: "George",
            self.sybil_user_id: "Sybil",
        }


class ServerSettings(BaseSettings):
    """Web server configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    port: int = Field(default=80, alias="PORT")
    download_base_url: str = Field(
        default="http://discorddownloads.atlas3dss.com",
        alias="DOWNLOAD_BASE_URL"
    )
    download_ttl_seconds: int = Field(default=1800)


class ModelSettings(BaseSettings):
    """LLM model configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Claude models
    claude_model: str = Field(default="claude-opus-4-6")

    # OpenAI models (Bob)
    bob_model: str = Field(default="gpt-5.1-2025-11-13")
    bob_image_model: str = Field(default="gpt-image-1")

    # Sora video settings
    sora_model: str = Field(default="sora-2")
    sora_default_size: str = Field(default="720x1280")
    sora_supported_sizes: set[str] = Field(
        default={"720x1280", "1280x720", "1024x1792", "1792x1024"}
    )

    # Tommy models
    tommy_model: str = Field(default="gpt-4o")

    # Gemini models (George)
    george_text_model: str = Field(default="gemini-3.1-flash-image-preview")
    george_image_model: str = Field(default="gemini-3.1-flash-image-preview")

    # Sybil models
    sybil_model: str = Field(default="qwen/qwq-32b")


class Settings(BaseSettings):
    """Main settings class combining all configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sub-settings
    api: APISettings = Field(default_factory=APISettings)
    discord: DiscordSettings = Field(default_factory=DiscordSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)

    # Paths
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent)

    @property
    def download_storage_dir(self) -> Path:
        """Directory for temporary download storage."""
        path = self.base_dir / "downloads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def campaign_dir(self) -> Path:
        """Directory for campaign data storage."""
        path = self.base_dir / "campaign_data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_required_keys(self, bot_name: str | None = None) -> list[str]:
        """
        Validate that required API keys are present.

        Args:
            bot_name: Optional bot name to check specific requirements.

        Returns:
            List of missing key names.
        """
        missing = []

        # Common requirements
        if bot_name in (None, "Claude") and not self.api.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY")

        if bot_name in (None, "Bob", "Tommy", "Sybil") and not self.api.openai_api_key:
            missing.append("OPENAI_API_KEY")

        if bot_name in (None, "George") and not self.api.gemini_api_key:
            missing.append("GEMINI_API_KEY")

        if bot_name in (None, "Tommy") and not self.api.xai_api_key:
            missing.append("XAI_API_KEY")

        if bot_name in (None, "Sybil") and not self.api.openrouter_api_key:
            missing.append("OPENROUTER_API_KEY")

        # Discord tokens
        token_map = {
            "Claude": self.discord.claude_bot_token,
            "Tommy": self.discord.tommy_bot_token,
            "Bob": self.discord.bob_bot_token,
            "George": self.discord.george_bot_token,
            "Sybil": self.discord.sybil_bot_token,
        }

        if bot_name:
            if bot_name in token_map and not token_map[bot_name]:
                missing.append(f"{bot_name.upper()}_BOT_TOKEN")
        else:
            for name, token in token_map.items():
                if not token:
                    missing.append(f"{name.upper()}_BOT_TOKEN")

        return missing


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Uses lru_cache to ensure settings are only loaded once.
    """
    return Settings()


# Convenience function for quick access
def settings() -> Settings:
    """Get the global settings instance."""
    return get_settings()
