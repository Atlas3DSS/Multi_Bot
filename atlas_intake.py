"""Authenticated Atlas website support-intake relay for the Discord MultiBot.

The public browser never calls this endpoint directly. WordPress validates and
stores the contact request, then signs the exact JSON bytes with a shared secret.
This module verifies that signature, posts to one configured Discord channel,
and retains only a content-free idempotency record after confirmed delivery.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Callable
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, request
import requests


logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 8192
MAX_CLOCK_SKEW_SECONDS = 300
DISCORD_API_ROOT = "https://discord.com/api/v10"
DEFAULT_DATABASE = Path("/var/lib/multibot/atlas-intake.sqlite3")

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,80}$")
VISITOR_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
SIGNATURE_RE = re.compile(r"^v1=([0-9a-f]{64})$")
EMAIL_RE = re.compile(
    r"^[A-Z0-9!#$%&'*+/=?^_`{|}~-]+"
    r"(?:\.[A-Z0-9!#$%&'*+/=?^_`{|}~-]+)*@"
    r"(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+"
    r"[A-Z]{2,63}$",
    re.IGNORECASE,
)
PROJECT_TYPES = frozenset(
    {
        "ongoing_monthly_support",
        "single_release",
        "crowdfunding_campaign",
        "repair_or_consulting",
        "not_sure",
    }
)
ENVIRONMENTS = frozenset({"staging", "production"})
EXPECTED_FIELDS = frozenset(
    {
        "request_id",
        "visitor_key",
        "environment",
        "name",
        "email",
        "company",
        "discord",
        "website",
        "project_type",
        "monthly_volume",
        "timeline",
        "message",
        "source_url",
    }
)


class IntakeValidationError(ValueError):
    """A website intake field is malformed."""


class IntakeAuthenticationError(ValueError):
    """A relay request is unsigned, stale, or has an invalid signature."""


class IntakeRateLimitExceeded(RuntimeError):
    """A relay rate limit was exceeded."""

    def __init__(self, retry_after: int):
        super().__init__("intake rate limit exceeded")
        self.retry_after = max(1, retry_after)


class IntakeRelayUnavailable(RuntimeError):
    """The durable store or Discord delivery is unavailable."""


@dataclass(frozen=True)
class ValidatedIntake:
    request_id: str
    visitor_key: str
    environment: str
    name: str
    email: str
    company: str
    discord: str
    website: str
    project_type: str
    monthly_volume: str
    timeline: str
    message: str
    source_url: str


@dataclass(frozen=True)
class SubmissionResult:
    reference: str
    duplicate: bool


@dataclass(frozen=True)
class IntakeClaim:
    reference: str
    discord_message_id: str | None
    created: bool


def _text(
    value: object,
    *,
    field: str,
    maximum: int,
    required: bool = False,
    minimum: int = 0,
) -> str:
    if not isinstance(value, str):
        raise IntakeValidationError(f"{field} must be text")
    normalized = " ".join(value.strip().split())
    if required and not normalized:
        raise IntakeValidationError(f"{field} is required")
    if normalized and len(normalized) < minimum:
        raise IntakeValidationError(f"{field} is too short")
    if len(normalized) > maximum:
        raise IntakeValidationError(f"{field} is too long")
    return normalized


def _multiline_text(
    value: object,
    *,
    field: str,
    maximum: int,
    minimum: int,
) -> str:
    if not isinstance(value, str):
        raise IntakeValidationError(f"{field} must be text")
    normalized = "\n".join(
        line.rstrip()
        for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ).strip()
    if len(normalized) < minimum or len(normalized) > maximum:
        raise IntakeValidationError(f"{field} length is invalid")
    return normalized


def _email(value: object) -> str:
    email = _text(value, field="email", maximum=254, required=True).lower()
    try:
        email.encode("ascii")
    except UnicodeEncodeError as exc:
        raise IntakeValidationError("email must use ASCII characters") from exc
    if len(email.partition("@")[0]) > 64 or not EMAIL_RE.fullmatch(email):
        raise IntakeValidationError("email is invalid")
    return email


def _optional_public_url(value: object, *, field: str) -> str:
    url = _text(value, field=field, maximum=300)
    if not url:
        return ""
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise IntakeValidationError(f"{field} is invalid") from exc
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise IntakeValidationError(f"{field} is invalid")
    return url


def validate_intake(payload: object) -> ValidatedIntake:
    """Validate and normalize one authenticated WordPress submission."""
    if not isinstance(payload, dict):
        raise IntakeValidationError("payload must be an object")
    if set(payload) != EXPECTED_FIELDS:
        raise IntakeValidationError("payload fields do not match the contract")

    request_id = _text(
        payload.get("request_id"),
        field="request_id",
        maximum=80,
        required=True,
    )
    if not REQUEST_ID_RE.fullmatch(request_id):
        raise IntakeValidationError("request_id is invalid")

    visitor_key = _text(
        payload.get("visitor_key"),
        field="visitor_key",
        maximum=64,
        required=True,
    ).lower()
    if not VISITOR_KEY_RE.fullmatch(visitor_key):
        raise IntakeValidationError("visitor_key is invalid")

    environment = _text(
        payload.get("environment"),
        field="environment",
        maximum=16,
        required=True,
    ).lower()
    if environment not in ENVIRONMENTS:
        raise IntakeValidationError("environment is invalid")

    project_type = _text(
        payload.get("project_type"),
        field="project_type",
        maximum=40,
        required=True,
    )
    if project_type not in PROJECT_TYPES:
        raise IntakeValidationError("project_type is invalid")

    return ValidatedIntake(
        request_id=request_id,
        visitor_key=visitor_key,
        environment=environment,
        name=_text(payload.get("name"), field="name", maximum=100, required=True),
        email=_email(payload.get("email")),
        company=_text(payload.get("company"), field="company", maximum=120),
        discord=_text(payload.get("discord"), field="discord", maximum=100),
        website=_optional_public_url(payload.get("website"), field="website"),
        project_type=project_type,
        monthly_volume=_text(
            payload.get("monthly_volume"),
            field="monthly_volume",
            maximum=120,
        ),
        timeline=_text(payload.get("timeline"), field="timeline", maximum=120),
        message=_multiline_text(
            payload.get("message"),
            field="message",
            maximum=900,
            minimum=10,
        ),
        source_url=_optional_public_url(payload.get("source_url"), field="source_url"),
    )


def signature_for(
    secret: str,
    timestamp: str,
    request_id: str,
    raw_body: bytes,
) -> str:
    """Return the versioned HMAC signature for the exact HTTP body."""
    if len(secret) < 32:
        raise IntakeAuthenticationError("relay secret is not configured")
    message = (
        timestamp.encode("ascii") + b"." + request_id.encode("ascii") + b"." + raw_body
    )
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_signature(
    *,
    secret: str,
    timestamp: str,
    request_id: str,
    supplied_signature: str,
    raw_body: bytes,
    now: Callable[[], float] = time.time,
) -> None:
    """Fail closed unless the request is recent and exactly HMAC-authenticated."""
    if not timestamp.isdigit() or len(timestamp) not in {10, 11}:
        raise IntakeAuthenticationError("timestamp is invalid")
    if not REQUEST_ID_RE.fullmatch(request_id):
        raise IntakeAuthenticationError("request ID is invalid")
    if abs(int(now()) - int(timestamp)) > MAX_CLOCK_SKEW_SECONDS:
        raise IntakeAuthenticationError("request is stale")
    if not SIGNATURE_RE.fullmatch(supplied_signature):
        raise IntakeAuthenticationError("signature is invalid")
    expected = signature_for(secret, timestamp, request_id, raw_body)
    if not hmac.compare_digest(expected, supplied_signature):
        raise IntakeAuthenticationError("signature is invalid")


class SlidingWindowLimiter:
    """Bound authenticated website relay volume without retaining raw IPs."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._global_events: deque[float] = deque()
        self._visitor_events: dict[str, deque[float]] = defaultdict(deque)
        self._email_events: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _prune(bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    @staticmethod
    def _retry_after(bucket: deque[float], window: int, now: float) -> int:
        return max(1, math.ceil(window - (now - bucket[0])))

    def check_and_record(self, visitor_key: str, email: str) -> None:
        now = self._clock()
        email_key = hashlib.sha256(email.encode("ascii")).hexdigest()
        with self._lock:
            global_window = 3600
            visitor_window = 3600
            email_window = 86400
            global_bucket = self._global_events
            visitor_bucket = self._visitor_events[visitor_key]
            email_bucket = self._email_events[email_key]
            self._prune(global_bucket, now - global_window)
            self._prune(visitor_bucket, now - visitor_window)
            self._prune(email_bucket, now - email_window)
            if len(global_bucket) >= 60:
                raise IntakeRateLimitExceeded(
                    self._retry_after(global_bucket, global_window, now)
                )
            if len(visitor_bucket) >= 10:
                raise IntakeRateLimitExceeded(
                    self._retry_after(visitor_bucket, visitor_window, now)
                )
            if len(email_bucket) >= 10:
                raise IntakeRateLimitExceeded(
                    self._retry_after(email_bucket, email_window, now)
                )
            global_bucket.append(now)
            visitor_bucket.append(now)
            email_bucket.append(now)


class IntakeStore:
    """Durable idempotency and recovery store for Discord relay submissions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    reference TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    payload_hash TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    company TEXT NOT NULL,
                    discord_handle TEXT NOT NULL,
                    website TEXT NOT NULL,
                    project_type TEXT NOT NULL,
                    monthly_volume TEXT NOT NULL,
                    timeline TEXT NOT NULL,
                    message TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    discord_message_id TEXT,
                    delivered_at TEXT,
                    minimized_at TEXT
                )
                """
            )
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(submissions)")
            }
            if "minimized_at" not in columns:
                connection.execute(
                    "ALTER TABLE submissions ADD COLUMN minimized_at TEXT"
                )
            connection.execute(
                """
                UPDATE submissions
                SET name = '', email = '', company = '', discord_handle = '',
                    website = '', project_type = '', monthly_volume = '',
                    timeline = '', message = '', source_url = '',
                    minimized_at = COALESCE(delivered_at, submitted_at)
                WHERE discord_message_id IS NOT NULL AND minimized_at IS NULL
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS submissions_submitted_at "
                "ON submissions(submitted_at)"
            )

    def claim(
        self,
        *,
        reference: str,
        intake: ValidatedIntake,
        payload_hash: str,
        submitted_at: datetime,
    ) -> IntakeClaim:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT reference, payload_hash, discord_message_id "
                    "FROM submissions WHERE request_id = ?",
                    (intake.request_id,),
                ).fetchone()
                if existing is not None:
                    if not hmac.compare_digest(
                        str(existing["payload_hash"]), payload_hash
                    ):
                        raise IntakeRelayUnavailable(
                            "request ID was reused with a different payload"
                        )
                    connection.commit()
                    return IntakeClaim(
                        reference=str(existing["reference"]),
                        discord_message_id=(
                            str(existing["discord_message_id"])
                            if existing["discord_message_id"] is not None
                            else None
                        ),
                        created=False,
                    )
                connection.execute(
                    """
                    INSERT INTO submissions (
                        reference, request_id, payload_hash, submitted_at,
                        environment, name, email, company, discord_handle,
                        website, project_type, monthly_volume, timeline,
                        message, source_url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reference,
                        intake.request_id,
                        payload_hash,
                        submitted_at.isoformat(),
                        intake.environment,
                        intake.name,
                        intake.email,
                        intake.company,
                        intake.discord,
                        intake.website,
                        intake.project_type,
                        intake.monthly_volume,
                        intake.timeline,
                        intake.message,
                        intake.source_url,
                    ),
                )
                connection.commit()
                return IntakeClaim(
                    reference=reference,
                    discord_message_id=None,
                    created=True,
                )
        except IntakeRelayUnavailable:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise IntakeRelayUnavailable("intake could not be preserved") from exc

    def mark_delivered(
        self,
        reference: str,
        message_id: str,
        delivered_at: datetime,
    ) -> None:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    UPDATE submissions
                    SET discord_message_id = ?, delivered_at = ?, minimized_at = ?,
                        name = '', email = '', company = '', discord_handle = '',
                        website = '', project_type = '', monthly_volume = '',
                        timeline = '', message = '', source_url = ''
                    WHERE reference = ? AND discord_message_id IS NULL
                    """,
                    (
                        message_id,
                        delivered_at.isoformat(),
                        delivered_at.isoformat(),
                        reference,
                    ),
                )
                if cursor.rowcount != 1:
                    existing = connection.execute(
                        "SELECT discord_message_id FROM submissions WHERE reference = ?",
                        (reference,),
                    ).fetchone()
                    if (
                        existing is None
                        or str(existing["discord_message_id"] or "") != message_id
                    ):
                        raise IntakeRelayUnavailable(
                            "Discord delivery could not be committed"
                        )
        except IntakeRelayUnavailable:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise IntakeRelayUnavailable(
                "Discord delivery could not be committed"
            ) from exc


def _discord_plain(value: str, maximum: int = 1024) -> str:
    """Neutralize user-controlled Discord markdown and mention syntax."""
    escaped = value.replace("\\", "\\\\")
    for marker in ("`", "*", "_", "~", "|", ">", "["):
        escaped = escaped.replace(marker, "\\" + marker)
    escaped = escaped.replace("@", "@\u200b")
    return escaped[:maximum] or "Not provided"


def _project_label(value: str) -> str:
    return {
        "ongoing_monthly_support": "Ongoing monthly support",
        "single_release": "Single release",
        "crowdfunding_campaign": "Crowdfunding campaign",
        "repair_or_consulting": "Repair / consulting",
        "not_sure": "Not sure yet",
    }[value]


class IntakeRelay:
    """Persist and deliver one authenticated support inquiry through Bob."""

    def __init__(
        self,
        *,
        channel_id: int,
        mention_user_id: int,
        bot_token: str,
        store: IntakeStore,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] | None = None,
    ):
        if channel_id <= 0 or mention_user_id <= 0 or not bot_token:
            raise IntakeRelayUnavailable("intake relay is not configured")
        self.channel_id = channel_id
        self.mention_user_id = mention_user_id
        self.bot_token = bot_token
        self.store = store
        self.session = session or requests.Session()
        self._limiter = SlidingWindowLimiter(clock)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._delivery_lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "IntakeRelay":
        return cls(
            channel_id=int(os.environ.get("ATLAS_INTAKE_CHANNEL_ID", "0")),
            mention_user_id=int(os.environ.get("ATLAS_INTAKE_MENTION_USER_ID", "0")),
            bot_token=os.environ.get("BOB_BOT_TOKEN", ""),
            store=IntakeStore(
                os.environ.get("ATLAS_INTAKE_DB_PATH", str(DEFAULT_DATABASE))
            ),
        )

    def submit(
        self,
        intake: ValidatedIntake,
        *,
        payload_hash: str,
    ) -> SubmissionResult:
        self._limiter.check_and_record(intake.visitor_key, intake.email)
        with self._delivery_lock:
            submitted_at = self._now().astimezone(timezone.utc)
            suffix = (
                hashlib.sha256(intake.request_id.encode("ascii"))
                .hexdigest()[:10]
                .upper()
            )
            reference = f"ATS-{submitted_at:%Y%m%d}-{suffix}"
            claim = self.store.claim(
                reference=reference,
                intake=intake,
                payload_hash=payload_hash,
                submitted_at=submitted_at,
            )
            if claim.discord_message_id is not None:
                return SubmissionResult(reference=claim.reference, duplicate=True)
            message_id = self._deliver(intake, claim.reference, submitted_at)
            self.store.mark_delivered(claim.reference, message_id, self._now())
            logger.info(
                "Relayed Atlas support intake %s to Discord message %s.",
                claim.reference,
                message_id,
            )
            return SubmissionResult(reference=claim.reference, duplicate=False)

    def _deliver(
        self,
        intake: ValidatedIntake,
        reference: str,
        submitted_at: datetime,
    ) -> str:
        endpoint = f"{DISCORD_API_ROOT}/channels/{self.channel_id}/messages"
        nonce = str(
            int.from_bytes(
                hashlib.sha256(reference.encode("ascii")).digest()[:8],
                "big",
            )
        )
        staging = intake.environment == "staging"
        content = (
            f"<@{self.mention_user_id}> "
            + ("[STAGING TEST] " if staging else "")
            + "New support-work inquiry"
        )
        fields = [
            {"name": "Name", "value": _discord_plain(intake.name), "inline": True},
            {"name": "Email", "value": _discord_plain(intake.email), "inline": True},
            {
                "name": "Company / creator",
                "value": _discord_plain(intake.company),
                "inline": True,
            },
            {
                "name": "Discord",
                "value": _discord_plain(intake.discord),
                "inline": True,
            },
            {
                "name": "Project type",
                "value": _project_label(intake.project_type),
                "inline": True,
            },
            {
                "name": "Monthly volume",
                "value": _discord_plain(intake.monthly_volume),
                "inline": True,
            },
            {
                "name": "Timeline",
                "value": _discord_plain(intake.timeline),
                "inline": True,
            },
            {
                "name": "Website / portfolio",
                "value": _discord_plain(intake.website),
                "inline": False,
            },
            {
                "name": "What they need",
                "value": _discord_plain(intake.message, 1024),
                "inline": False,
            },
            {
                "name": "Reference",
                "value": reference,
                "inline": True,
            },
        ]
        payload = {
            "content": content,
            "allowed_mentions": {
                "parse": [],
                "users": [str(self.mention_user_id)],
            },
            "nonce": nonce,
            "enforce_nonce": True,
            "embeds": [
                {
                    "color": 0x83C232,
                    "title": (
                        "Staging support-work inquiry"
                        if staging
                        else "New support-work inquiry"
                    ),
                    "description": (
                        "A visitor used the Atlas website's support-first intake. "
                        "Contact details are shown below."
                    ),
                    "fields": fields,
                    "footer": {
                        "text": "Atlas website intake · support work comes first"
                    },
                    "timestamp": submitted_at.isoformat(),
                }
            ],
        }
        headers = {
            "Authorization": f"Bot {self.bot_token}",
            "Content-Type": "application/json",
            "User-Agent": "Atlas-Support-Intake/1.0",
        }
        for attempt in range(3):
            try:
                response = self.session.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(3.05, 10),
                )
            except requests.RequestException as exc:
                if attempt < 2:
                    time.sleep(0.4 * (2**attempt))
                    continue
                raise IntakeRelayUnavailable("Discord delivery failed") from exc
            if response.status_code in {200, 201}:
                try:
                    return str(response.json()["id"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise IntakeRelayUnavailable(
                        "Discord returned an invalid response"
                    ) from exc
            if response.status_code == 429 and attempt < 2:
                try:
                    retry_after = float(response.json().get("retry_after", 1))
                except (TypeError, ValueError):
                    retry_after = 1
                time.sleep(min(3, max(0.1, retry_after)))
                continue
            if 500 <= response.status_code < 600 and attempt < 2:
                time.sleep(0.4 * (2**attempt))
                continue
            logger.error(
                "Discord Atlas intake relay returned HTTP %s for %s.",
                response.status_code,
                reference,
            )
            raise IntakeRelayUnavailable("Discord delivery was rejected")
        raise IntakeRelayUnavailable("Discord delivery failed")


class DisabledIntakeRelay:
    """Fail closed without preventing the existing Discord bots from starting."""

    def submit(
        self,
        intake: ValidatedIntake,
        *,
        payload_hash: str,
    ) -> SubmissionResult:
        del intake, payload_hash
        raise IntakeRelayUnavailable("intake relay is disabled")


def _json_response(payload: dict[str, object], status: int) -> Response:
    response = jsonify(payload)
    response.status_code = status
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def register_atlas_intake_routes(
    app: Flask,
    *,
    relay: IntakeRelay | DisabledIntakeRelay | None = None,
    secret: str | None = None,
    now: Callable[[], float] = time.time,
) -> None:
    """Register the HMAC-authenticated server-to-server intake endpoint."""
    configured_secret = (
        secret
        if secret is not None
        else os.environ.get("ATLAS_INTAKE_SHARED_SECRET", "")
    )
    if relay is None:
        try:
            relay = IntakeRelay.from_environment()
        except (IntakeRelayUnavailable, OSError, TypeError, ValueError) as exc:
            logger.warning("Atlas support intake relay disabled: %s", exc)
            relay = DisabledIntakeRelay()
    app.extensions["atlas_intake_relay"] = relay

    @app.post("/api/atlas-support-intake")
    def atlas_support_intake() -> Response:
        if request.content_length and request.content_length > MAX_BODY_BYTES:
            return _json_response({"ok": False, "error": "payload_too_large"}, 413)
        if request.mimetype != "application/json":
            return _json_response({"ok": False, "error": "json_required"}, 415)
        raw_body = request.get_data(cache=True, as_text=False)
        timestamp = request.headers.get("X-Atlas-Intake-Timestamp", "")
        request_id = request.headers.get("X-Atlas-Intake-ID", "")
        supplied_signature = request.headers.get("X-Atlas-Intake-Signature", "")
        try:
            verify_signature(
                secret=configured_secret,
                timestamp=timestamp,
                request_id=request_id,
                supplied_signature=supplied_signature,
                raw_body=raw_body,
                now=now,
            )
        except IntakeAuthenticationError:
            return _json_response({"ok": False, "error": "unauthorized"}, 401)
        try:
            payload = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return _json_response({"ok": False, "error": "invalid_json"}, 400)
        if not isinstance(payload, dict):
            return _json_response({"ok": False, "error": "invalid_json"}, 400)
        if payload.get("request_id") != request_id:
            return _json_response({"ok": False, "error": "unauthorized"}, 401)
        try:
            intake = validate_intake(payload)
            result = relay.submit(
                intake,
                payload_hash=hashlib.sha256(raw_body).hexdigest(),
            )
        except IntakeValidationError:
            return _json_response({"ok": False, "error": "invalid_intake"}, 422)
        except IntakeRateLimitExceeded as exc:
            response = _json_response({"ok": False, "error": "rate_limited"}, 429)
            response.headers["Retry-After"] = str(exc.retry_after)
            return response
        except IntakeRelayUnavailable:
            logger.exception("Atlas support intake relay is unavailable.")
            return _json_response({"ok": False, "error": "relay_unavailable"}, 503)
        return _json_response(
            {
                "ok": True,
                "reference": result.reference,
                "duplicate": result.duplicate,
            },
            202,
        )
