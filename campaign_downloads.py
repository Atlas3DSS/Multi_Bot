"""Fail-closed publisher for dev-box-backed campaign download links."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")
FILENAME_PATTERN = re.compile(r"[^/\\\x00-\x1f]{1,255}")


@dataclass(frozen=True)
class CampaignDownloadResult:
    status: str
    filename: str | None = None
    url: str | None = None
    size: int | None = None
    package_kind: str | None = None
    reason: str | None = None


def _is_loopback_http_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "::1"}
        and port is not None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
        and not parsed.username
        and not parsed.password
    )


def _is_public_https_base(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "discorddownloads.atlas3dss.com"
        and port in {None, 443}
        and parsed.path.rstrip("/") == "/campaign-files"
        and not parsed.query
        and not parsed.fragment
        and not parsed.username
        and not parsed.password
    )


class CampaignDownloadPublisher:
    """Copy one allowlisted Box/drop source and publish the shuttle copy."""

    def __init__(
        self,
        *,
        origin_url: str,
        public_base_url: str,
        admin_token: str,
        logger: logging.Logger,
    ):
        self.origin_url = origin_url.rstrip("/")
        self.public_base_url = public_base_url.rstrip("/")
        self.admin_token = admin_token
        self.logger = logger

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "CampaignDownloadPublisher":
        return cls(
            origin_url=os.environ.get("CAMPAIGN_DOWNLOAD_ORIGIN", "").strip(),
            public_base_url=os.environ.get(
                "CAMPAIGN_DOWNLOAD_PUBLIC_BASE_URL",
                "https://discorddownloads.atlas3dss.com/campaign-files",
            ).strip(),
            admin_token=os.environ.get("CAMPAIGN_DOWNLOAD_ADMIN_TOKEN", "").strip(),
            logger=logger,
        )

    def is_configured(self) -> bool:
        return bool(
            _is_loopback_http_url(self.origin_url)
            and _is_public_https_base(self.public_base_url)
            and len(self.admin_token) >= 43
        )

    def _publish_sync(
        self,
        source_path: str,
        campaign_id: int,
        created_by: int,
    ) -> CampaignDownloadResult:
        payload = json.dumps(
            {
                "source": source_path,
                "campaign_id": str(campaign_id),
                "created_by": str(created_by),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            f"{self.origin_url}/admin/copy-publish",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.admin_token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        try:
            with urlopen(request, timeout=1800) as response:
                raw = response.read(65537)
                status_code = response.status
        except HTTPError as exc:
            self.logger.warning(
                "Campaign download origin rejected publish with HTTP %s.",
                exc.code,
            )
            reason = None
            try:
                error_value = json.loads(exc.read(4097).decode("utf-8"))
                candidate = error_value.get("reason")
                if isinstance(candidate, str) and re.fullmatch(
                    r"[a-z][a-z0-9_]{0,63}", candidate
                ):
                    reason = candidate
            except (UnicodeDecodeError, json.JSONDecodeError, OSError):
                pass
            return CampaignDownloadResult("rejected", reason=reason)
        except (URLError, TimeoutError, OSError):
            self.logger.warning("Campaign download origin is unavailable.")
            return CampaignDownloadResult("unavailable")

        if status_code != 201 or len(raw) > 65536:
            return CampaignDownloadResult("unavailable")
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return CampaignDownloadResult("unavailable")

        token = value.get("token")
        filename = value.get("filename")
        size = value.get("size")
        package_kind = value.get("package_kind")
        if (
            not isinstance(token, str)
            or not TOKEN_PATTERN.fullmatch(token)
            or not isinstance(filename, str)
            or not FILENAME_PATTERN.fullmatch(filename)
            or not isinstance(size, int)
            or size < 0
            or package_kind not in {"file", "folder_zip"}
        ):
            return CampaignDownloadResult("unavailable")

        url = f"{self.public_base_url}/{token}/{quote(filename)}"
        return CampaignDownloadResult(
            "published",
            filename,
            url,
            size,
            package_kind,
        )

    async def publish(
        self,
        source_path: str,
        *,
        campaign_id: int,
        created_by: int,
    ) -> CampaignDownloadResult:
        if not self.is_configured():
            self.logger.warning("Campaign download publishing is not configured.")
            return CampaignDownloadResult("unavailable")
        return await asyncio.to_thread(
            self._publish_sync,
            source_path,
            campaign_id,
            created_by,
        )
