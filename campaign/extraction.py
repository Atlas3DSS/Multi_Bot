"""
Contact information extraction from user messages.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Callable, Awaitable, Any

logger = logging.getLogger(__name__)


class ContactExtractor:
    """Extracts email and MMF username from user messages."""

    # Tokens that should not be considered valid MMF usernames
    DISALLOWED_TOKENS = {
        "thanks",
        "thankyou",
        "thank",
        "cheers",
        "email",
        "gmail",
        "hotmail",
        "outlook",
        "address",
        "mmf",
        "username",
        "handle"
    }

    def __init__(
        self,
        llm_call: Callable[[str, str, str], Awaitable[Any]] | None = None
    ):
        """
        Initialize the extractor.

        Args:
            llm_call: Optional async function to call LLM for extraction.
                      Signature: (user_input, history_text, system_prompt) -> response
        """
        self.llm_call = llm_call

    def extract_email(self, text: str) -> str | None:
        """Return the first email address found in the text, if any."""
        if not text:
            return None
        match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        return match.group(0) if match else None

    def extract_mmf_username(self, text: str) -> str | None:
        """Extract a plausible MyMiniFactory username from the supplied text."""
        if not text:
            return None

        # Try explicit patterns first
        patterns = [
            r"(?:myminifactory|mmf)\s*(?:username|handle)?\s*(?:is|=)?\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,31})",
            r"(?:username|handle)\s*(?:is|=)\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,31})"
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1)

        # Try single token (the whole message is just the username)
        stripped = text.strip()
        if stripped and not re.search(r"\s", stripped):
            token_candidate = re.sub(r"[^\w\-]", "", stripped)
            token_lower = token_candidate.lower()
            if (
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,31}", token_candidate)
                and token_lower not in self.DISALLOWED_TOKENS
            ):
                return token_candidate

        # Try to find any valid token in the message
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,31}", stripped)
        for candidate in tokens:
            candidate_lower = candidate.lower()
            if candidate_lower not in self.DISALLOWED_TOKENS:
                return candidate

        return None

    async def extract_contact_details(self, text: str) -> tuple[str | None, str | None]:
        """
        Extract email and MMF username from free-form text.

        Uses LLM if available, falls back to regex patterns.

        Returns:
            Tuple of (email, mmf_username), either may be None.
        """
        if not text:
            return None, None

        # Try LLM extraction first if available
        if self.llm_call:
            try:
                email, mmf_username = await self._llm_extract(text)
                if email or mmf_username:
                    return email, mmf_username
            except Exception as exc:
                logger.warning("LLM contact extraction failed: %s", exc)

        # Fallback to regex extraction
        return self._regex_extract(text)

    async def _llm_extract(self, text: str) -> tuple[str | None, str | None]:
        """Use the LLM to extract contact details."""
        extraction_system_prompt = (
            "You extract contact details from a single Discord DM message.\n"
            "Respond with a JSON object using exactly this shape:\n"
            '{"email": "<email or empty string>", "mmf_username": "<username or empty string>"}\n'
            "If a field is missing, return an empty string for it. Do not include any other text."
        )

        response = await self.llm_call(text, "", extraction_system_prompt)

        if isinstance(response, tuple):
            raw_text = response[1] if len(response) > 1 else ""
        elif isinstance(response, dict):
            raw_text = response.get("content") or ""
        else:
            raw_text = str(response)

        raw_text = raw_text.strip().strip("`")
        if not raw_text:
            raise ValueError("Empty extraction response")

        data = json.loads(raw_text)
        email = (data.get("email") or "").strip() or None
        mmf_username = (data.get("mmf_username") or "").strip() or None
        return email, mmf_username

    def _regex_extract(self, text: str) -> tuple[str | None, str | None]:
        """Extract contact details using regex patterns."""
        fallback_email = self.extract_email(text)
        fallback_mmf = self.extract_mmf_username(text)

        # Avoid returning email-derived username
        if fallback_email and fallback_mmf:
            email_local = fallback_email.split("@")[0]
            sanitized_email = re.sub(r"[^A-Za-z0-9_\-]", "", fallback_email)
            sanitized_local = re.sub(r"[^A-Za-z0-9_\-]", "", email_local)
            lowered_mmf = fallback_mmf.lower()
            if lowered_mmf in {sanitized_email.lower(), sanitized_local.lower()}:
                fallback_mmf = None

        return fallback_email, fallback_mmf
