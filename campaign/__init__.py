"""
Campaign management module for Bob's announcement tracking.

This module handles:
- Campaign registration and persistence
- Reaction tracking and DM sending
- Contact information extraction and storage
- CSV export of campaign participants
"""

from campaign.manager import CampaignManager
from campaign.database import CampaignDatabase
from campaign.extraction import ContactExtractor

__all__ = ["CampaignManager", "CampaignDatabase", "ContactExtractor"]
