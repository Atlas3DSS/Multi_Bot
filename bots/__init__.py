"""
Bot framework module providing base classes and specialized bot implementations.

This module provides:
- BaseBot: Abstract base class with common bot functionality
- BobBot: Bob persona with campaign tracking
- ClaudeBot: Claude persona with file processing
- TommyBot: Tommy persona with image generation
- GeorgeBot: George persona with Gemini integration
- SybilBot: Sybil persona with thinking workflow
"""

from bots.base import BaseBot
from bots.bob import BobBot
from bots.claude import ClaudeBot
from bots.george import GeorgeBot
from bots.sybil import SybilBot
from bots.tommy import TommyBot

__all__ = [
    "BaseBot",
    "BobBot",
    "ClaudeBot",
    "GeorgeBot",
    "SybilBot",
    "TommyBot",
]
