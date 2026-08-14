"""Durable, fail-closed coordination for Bob's MMF User Group automation.

The Discord host intentionally never receives the MyMiniFactory browser
session.  It stores idempotent jobs and forwards one strictly validated job at
a time to a loopback-only service tunneled from the authenticated dev box.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid


ARC_DISCORD_ID = 373957009617453057
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43,256}")
MAX_ATTEMPTS = 6
SERVICE_RESPONSE_LIMIT = 64 * 1024
VALID_ACTIONS = frozenset({"ensure_item", "add_member"})
TERMINAL_STATUSES = frozenset({"completed", "manual_required", "failed"})
SERVICE_RESULTS = frozenset(
    {
        "completed",
        "already_present",
        "auth_required",
        "endpoint_changed",
        "ambiguous",
        "not_found",
        "validation_failed",
        "busy",
        "unavailable",
        "source_ambiguous",
        "source_not_found",
        "source_unavailable",
    }
)
MANUAL_RESULTS = frozenset(
    {
        "auth_required",
        "endpoint_changed",
        "ambiguous",
        "not_found",
        "validation_failed",
        "source_ambiguous",
        "source_not_found",
    }
)


@dataclass(frozen=True)
class MMFCommand:
    action: str
    argument: str = ""


@dataclass(frozen=True)
class MMFGroup:
    group_id: int
    canonical_url: str


@dataclass(frozen=True)
class MMFBinding:
    parent_group_id: int
    group_id: int
    canonical_url: str


@dataclass(frozen=True)
class MMFJob:
    job_id: str
    action: str
    campaign_id: int
    parent_group_id: int
    group_id: int | None
    group_name: str | None
    source_ref: str | None
    object_ref: str | None
    email: str | None
    mmf_username: str | None
    discord_user_id: int | None
    notify: bool
    created_by: int
    attempt_count: int

    def service_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("attempt_count", None)
        return payload


@dataclass(frozen=True)
class ServiceResult:
    status: str
    code: str = ""
    group_id: int | None = None


@dataclass(frozen=True)
class CoordinatorResult:
    status: str
    code: str = ""
    job_id: str = ""
    count: int = 0
    counts: dict[str, int] | None = None
    group_id: int | None = None
    canonical_url: str | None = None
    executor_configured: bool = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_mmf_command(raw_content: str | None, *, bot_user_id: int) -> MMFCommand | None:
    """Parse Bob's intentionally small Arc-only MMF command grammar."""
    content = raw_content or ""
    for mention in (f"<@{bot_user_id}>", f"<@!{bot_user_id}>"):
        content = content.replace(mention, " ")
    content = re.sub(r"\s+", " ", content).strip()
    if not content:
        return None

    prefix = re.match(r"!(?:campaign\s+)?mmf(?:\s+|$)", content, re.IGNORECASE)
    if not prefix:
        return None
    remainder = content[prefix.end() :].strip()
    if not remainder:
        return MMFCommand("status")

    simple = remainder.lower()
    if simple in {"help", "status", "retry"}:
        return MMFCommand(simple)

    match = re.fullmatch(
        r"(existing|new|bind|share|setup|group)\s+(.+)", remainder, re.IGNORECASE
    )
    if not match:
        return MMFCommand("invalid")
    return MMFCommand(match.group(1).lower(), match.group(2).strip())


def parse_group(value: str) -> MMFGroup | None:
    """Accept a bare ID or an exact MMF settings-group URL."""
    candidate = value.strip().strip("<>")
    if candidate.isdigit():
        group_id = int(candidate)
    else:
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            return None
        if (
            parsed.scheme != "https"
            or parsed.hostname not in {"myminifactory.com", "www.myminifactory.com"}
            or parsed.port not in {None, 443}
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            return None
        match = re.fullmatch(r"/settings/groups/(\d+)/?", parsed.path)
        if not match:
            return None
        group_id = int(match.group(1))
    if not 1 <= group_id <= 2**63 - 1:
        return None
    return MMFGroup(
        group_id=group_id,
        canonical_url=f"https://www.myminifactory.com/settings/groups/{group_id}",
    )


def parse_setup_argument(value: str) -> tuple[MMFGroup, str] | None:
    """Parse ``GROUP | OBJECT`` without guessing at ambiguous whitespace."""
    if "|" not in value:
        return None
    raw_group, object_ref = value.split("|", 1)
    group = parse_group(raw_group)
    object_ref = normalize_object_ref(object_ref)
    if group is None or object_ref is None:
        return None
    return group, object_ref


def normalize_object_ref(value: str) -> str | None:
    candidate = value.strip().strip('"\'')
    if not candidate or len(candidate) > 500 or any(ord(ch) < 32 for ch in candidate):
        return None
    if candidate.startswith(("http://", "https://")):
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            return None
        if (
            parsed.scheme != "https"
            or parsed.hostname not in {"myminifactory.com", "www.myminifactory.com"}
            or parsed.port not in {None, 443}
            or parsed.username
            or parsed.password
        ):
            return None
    return candidate


def normalize_source_ref(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip().strip('"\'')
    if (
        not candidate
        or len(candidate) > 4096
        or "\x00" in candidate
        or any(ord(char) < 32 for char in candidate)
    ):
        return None
    if candidate.casefold().startswith(("http://", "https://")):
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            return None
        host = (parsed.hostname or "").casefold()
        if (
            parsed.scheme != "https"
            or not (host == "box.com" or host.endswith(".box.com"))
            or parsed.port not in {None, 443}
            or parsed.username
            or parsed.password
            or parsed.fragment
        ):
            return None
    return candidate


def parse_source_setup_argument(value: str) -> tuple[MMFGroup, str] | None:
    """Parse ``SUBGROUP | BOX SOURCE`` for an existing subgroup."""
    if "|" not in value:
        return None
    raw_group, raw_source = value.split("|", 1)
    group = parse_group(raw_group)
    source_ref = normalize_source_ref(raw_source)
    if group is None or source_ref is None:
        return None
    return group, source_ref


def normalize_group_name(value: str | None) -> str | None:
    if not value:
        return None
    candidate = re.sub(r"\s+", " ", value).strip().strip('"\'')
    if not candidate or len(candidate) > 120 or any(ord(ch) < 32 for ch in candidate):
        return None
    return candidate


def normalize_email(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip().lower()
    if len(candidate) > 254 or not re.fullmatch(
        r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+",
        candidate,
        re.IGNORECASE,
    ):
        return None
    return candidate


def normalize_username(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip().lstrip("@").casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,63}", candidate):
        return None
    return candidate


def _dedupe_key(action: str, group_id: int, target: str) -> str:
    material = f"v1\0{action}\0{group_id}\0{target.casefold()}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


class MMFJobStore:
    """SQLite-backed bindings, jobs, leases, and audit-safe results."""

    def __init__(self, database_path: Path):
        self.database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            database_path.parent.chmod(0o700)
        except OSError:
            pass
        self._initialize()
        try:
            database_path.chmod(0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as database:
            database.executescript(
                """
                CREATE TABLE IF NOT EXISTS bindings (
                    campaign_id INTEGER PRIMARY KEY,
                    parent_group_id INTEGER NOT NULL,
                    group_id INTEGER NOT NULL,
                    canonical_url TEXT NOT NULL,
                    bound_by INTEGER NOT NULL,
                    bound_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    dedupe_key TEXT NOT NULL UNIQUE,
                    action TEXT NOT NULL CHECK(action IN ('ensure_item','add_member')),
                    campaign_id INTEGER NOT NULL,
                    parent_group_id INTEGER NOT NULL,
                    group_id INTEGER,
                    group_name TEXT,
                    source_ref TEXT,
                    object_ref TEXT,
                    email TEXT,
                    mmf_username TEXT,
                    discord_user_id INTEGER,
                    notify INTEGER NOT NULL DEFAULT 0 CHECK(notify IN (0,1)),
                    created_by INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN (
                        'waiting_binding','queued','running','retry','completed',
                        'manual_required','failed'
                    )),
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at INTEGER NOT NULL DEFAULT 0,
                    lease_until INTEGER NOT NULL DEFAULT 0,
                    result_code TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_dispatch_idx
                    ON jobs(status, next_attempt_at, created_at);
                """
            )
            try:
                database.execute("ALTER TABLE jobs ADD COLUMN source_ref TEXT")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).casefold():
                    raise

    def bind_campaign(
        self,
        campaign_id: int,
        *,
        parent_group_id: int,
        group: MMFGroup,
        bound_by: int,
    ) -> None:
        if (
            min(campaign_id, parent_group_id, group.group_id, bound_by) <= 0
            or group.group_id == parent_group_id
            or bound_by != ARC_DISCORD_ID
        ):
            raise ValueError("invalid campaign binding")
        with self._connect() as database:
            database.execute(
                """
                INSERT INTO bindings(
                    campaign_id,parent_group_id,group_id,canonical_url,bound_by,bound_at
                ) VALUES(?,?,?,?,?,?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    parent_group_id=excluded.parent_group_id,
                    group_id=excluded.group_id,
                    canonical_url=excluded.canonical_url,
                    bound_by=excluded.bound_by,
                    bound_at=excluded.bound_at
                """,
                (
                    campaign_id,
                    parent_group_id,
                    group.group_id,
                    group.canonical_url,
                    bound_by,
                    utc_now(),
                ),
            )
            database.execute(
                """
                UPDATE jobs SET group_id=?,status='queued',updated_at=?
                WHERE action='add_member' AND campaign_id=?
                    AND parent_group_id=? AND status='waiting_binding'
                """,
                (group.group_id, utc_now(), campaign_id, parent_group_id),
            )

    def binding(self, campaign_id: int) -> MMFBinding | None:
        with self._connect() as database:
            row = database.execute(
                """
                SELECT parent_group_id, group_id, canonical_url
                FROM bindings WHERE campaign_id=?
                """,
                (campaign_id,),
            ).fetchone()
        return (
            MMFBinding(
                int(row["parent_group_id"]),
                int(row["group_id"]),
                str(row["canonical_url"]),
            )
            if row
            else None
        )

    def enqueue_item(
        self,
        *,
        campaign_id: int,
        parent_group_id: int,
        group_id: int | None,
        group_name: str | None,
        object_ref: str | None,
        created_by: int,
        source_ref: str | None = None,
    ) -> tuple[str, bool]:
        normalized = normalize_object_ref(object_ref) if object_ref else None
        clean_source_ref = normalize_source_ref(source_ref)
        clean_group_name = normalize_group_name(group_name)
        if (
            (normalized is None and clean_source_ref is None)
            or parent_group_id <= 0
            or (group_id is not None and clean_group_name is not None)
            or (group_id is None and clean_group_name is None and clean_source_ref is None)
            or (group_id is not None and group_id == parent_group_id)
        ):
            raise ValueError("invalid item job")
        group_target = (
            str(group_id)
            if group_id is not None
            else clean_group_name or clean_source_ref
        )
        return self._enqueue(
            action="ensure_item",
            campaign_id=campaign_id,
            parent_group_id=parent_group_id,
            group_id=group_id,
            group_name=clean_group_name,
            source_ref=clean_source_ref,
            object_ref=normalized,
            email=None,
            mmf_username=None,
            discord_user_id=None,
            notify=False,
            created_by=created_by,
            target=(
                f"{campaign_id}\0{group_target}\0{clean_source_ref or ''}"
                f"\0{normalized or ''}"
            ),
        )

    def enqueue_member(
        self,
        *,
        campaign_id: int,
        parent_group_id: int,
        group_id: int | None,
        email: str | None,
        mmf_username: str | None,
        discord_user_id: int,
        created_by: int,
        notify: bool = True,
    ) -> tuple[str, bool]:
        clean_email = normalize_email(email)
        clean_username = normalize_username(mmf_username)
        if not clean_email and not clean_username:
            raise ValueError("missing valid MMF contact")
        if (
            parent_group_id <= 0
            or (group_id is not None and group_id <= 0)
            or group_id == parent_group_id
        ):
            raise ValueError("invalid subgroup target")
        target = clean_email or f"@{clean_username}"
        return self._enqueue(
            action="add_member",
            campaign_id=campaign_id,
            parent_group_id=parent_group_id,
            group_id=group_id,
            group_name=None,
            source_ref=None,
            object_ref=None,
            email=clean_email,
            mmf_username=clean_username,
            discord_user_id=discord_user_id,
            notify=notify,
            created_by=created_by,
            target=(target if group_id is not None else f"{campaign_id}\0{target}"),
            initial_status=("queued" if group_id is not None else "waiting_binding"),
        )

    def _enqueue(
        self,
        *,
        action: str,
        campaign_id: int,
        parent_group_id: int,
        group_id: int | None,
        group_name: str | None,
        source_ref: str | None,
        object_ref: str | None,
        email: str | None,
        mmf_username: str | None,
        discord_user_id: int | None,
        notify: bool,
        created_by: int,
        target: str,
        initial_status: str = "queued",
    ) -> tuple[str, bool]:
        if (
            action not in VALID_ACTIONS
            or initial_status not in {"queued", "waiting_binding"}
            or (initial_status == "waiting_binding" and action != "add_member")
            or min(campaign_id, parent_group_id, created_by) <= 0
            or (group_id is not None and group_id <= 0)
            or group_id == parent_group_id
            or created_by != ARC_DISCORD_ID
        ):
            raise ValueError("invalid MMF job")
        job_id = uuid.uuid4().hex
        now = utc_now()
        key = _dedupe_key(action, group_id or parent_group_id, target)
        with self._connect() as database:
            cursor = database.execute(
                """
                INSERT OR IGNORE INTO jobs(
                    job_id,dedupe_key,action,campaign_id,parent_group_id,group_id,
                    group_name,source_ref,object_ref,email,mmf_username,discord_user_id,notify,
                    created_by,status,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    job_id,
                    key,
                    action,
                    campaign_id,
                    parent_group_id,
                    group_id,
                    group_name,
                    source_ref,
                    object_ref,
                    email,
                    mmf_username,
                    discord_user_id,
                    int(notify),
                    created_by,
                    initial_status,
                    now,
                    now,
                ),
            )
            inserted = cursor.rowcount == 1
            if not inserted:
                row = database.execute(
                    "SELECT job_id FROM jobs WHERE dedupe_key=?", (key,)
                ).fetchone()
                job_id = str(row["job_id"])
        return job_id, inserted

    def claim_next(self, now_epoch: int | None = None, lease_seconds: int = 180) -> MMFJob | None:
        now_epoch = int(time.time()) if now_epoch is None else now_epoch
        with self._connect() as database:
            database.execute("BEGIN IMMEDIATE")
            row = database.execute(
                """
                SELECT * FROM jobs
                WHERE (
                    status IN ('queued','retry') AND next_attempt_at <= ?
                ) OR (
                    status='running' AND lease_until <= ?
                )
                ORDER BY created_at, job_id LIMIT 1
                """,
                (now_epoch, now_epoch),
            ).fetchone()
            if row is None:
                database.commit()
                return None
            database.execute(
                """
                UPDATE jobs SET status='running', attempt_count=attempt_count+1,
                    lease_until=?, updated_at=? WHERE job_id=?
                """,
                (now_epoch + lease_seconds, utc_now(), row["job_id"]),
            )
            database.commit()
        return MMFJob(
            job_id=str(row["job_id"]),
            action=str(row["action"]),
            campaign_id=int(row["campaign_id"]),
            parent_group_id=int(row["parent_group_id"]),
            group_id=(int(row["group_id"]) if row["group_id"] is not None else None),
            group_name=row["group_name"],
            source_ref=row["source_ref"],
            object_ref=row["object_ref"],
            email=row["email"],
            mmf_username=row["mmf_username"],
            discord_user_id=(
                int(row["discord_user_id"]) if row["discord_user_id"] is not None else None
            ),
            notify=bool(row["notify"]),
            created_by=int(row["created_by"]),
            attempt_count=int(row["attempt_count"]) + 1,
        )

    def finish_success(self, job: MMFJob, result: ServiceResult) -> None:
        """Atomically finish a job and bind a newly validated item subgroup."""
        if result.status not in {"completed", "already_present"}:
            raise ValueError("invalid successful result")
        now = utc_now()
        with self._connect() as database:
            database.execute("BEGIN IMMEDIATE")
            if job.action == "ensure_item":
                group_id = result.group_id
                if (
                    group_id is None
                    or group_id <= 0
                    or group_id == job.parent_group_id
                ):
                    database.rollback()
                    raise ValueError("item result missing safe subgroup")
                canonical_url = (
                    f"https://www.myminifactory.com/settings/groups/{group_id}"
                )
                database.execute(
                    """
                    INSERT INTO bindings(
                        campaign_id,parent_group_id,group_id,canonical_url,
                        bound_by,bound_at
                    ) VALUES(?,?,?,?,?,?)
                    ON CONFLICT(campaign_id) DO UPDATE SET
                        parent_group_id=excluded.parent_group_id,
                        group_id=excluded.group_id,
                        canonical_url=excluded.canonical_url,
                        bound_by=excluded.bound_by,
                        bound_at=excluded.bound_at
                    """,
                    (
                        job.campaign_id,
                        job.parent_group_id,
                        group_id,
                        canonical_url,
                        job.created_by,
                        now,
                    ),
                )
                database.execute(
                    "UPDATE jobs SET group_id=? WHERE job_id=?",
                    (group_id, job.job_id),
                )
                database.execute(
                    """
                    UPDATE jobs SET group_id=?,status='queued',updated_at=?
                    WHERE action='add_member' AND campaign_id=?
                        AND parent_group_id=? AND status='waiting_binding'
                    """,
                    (group_id, now, job.campaign_id, job.parent_group_id),
                )
            database.execute(
                """
                UPDATE jobs SET status='completed', result_code=?, lease_until=0,
                    email=CASE WHEN action='add_member' THEN NULL ELSE email END,
                    mmf_username=CASE WHEN action='add_member' THEN NULL ELSE mmf_username END,
                    discord_user_id=CASE WHEN action='add_member' THEN NULL ELSE discord_user_id END,
                    updated_at=? WHERE job_id=?
                """,
                (result.status, now, job.job_id),
            )
            database.commit()

    def finish(self, job_id: str, *, status: str, result_code: str) -> None:
        if status not in TERMINAL_STATUSES:
            raise ValueError("invalid terminal status")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", result_code):
            raise ValueError("invalid result code")
        with self._connect() as database:
            database.execute(
                """
                UPDATE jobs SET status=?, result_code=?, lease_until=0, updated_at=?
                WHERE job_id=?
                """,
                (status, result_code, utc_now(), job_id),
            )

    def retry(self, job: MMFJob, result_code: str) -> None:
        if job.attempt_count >= MAX_ATTEMPTS:
            self.finish(job.job_id, status="failed", result_code="retry_exhausted")
            return
        delay = min(3600, 30 * (2 ** max(0, job.attempt_count - 1)))
        with self._connect() as database:
            database.execute(
                """
                UPDATE jobs SET status='retry', result_code=?, next_attempt_at=?,
                    lease_until=0, updated_at=? WHERE job_id=?
                """,
                (result_code, int(time.time()) + delay, utc_now(), job.job_id),
            )

    def retry_manual(self) -> int:
        with self._connect() as database:
            cursor = database.execute(
                """
                UPDATE jobs SET status='queued', attempt_count=0, next_attempt_at=0,
                    lease_until=0, result_code='', updated_at=?
                WHERE status IN ('manual_required','failed')
                """,
                (utc_now(),),
            )
            return cursor.rowcount

    def summary(self, campaign_id: int | None = None) -> dict[str, int]:
        query = "SELECT status, COUNT(*) AS count FROM jobs"
        parameters: tuple[Any, ...] = ()
        if campaign_id is not None:
            query += " WHERE campaign_id=?"
            parameters = (campaign_id,)
        query += " GROUP BY status"
        with self._connect() as database:
            rows = database.execute(query, parameters).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    def job_result(self, job_id: str) -> tuple[str, str] | None:
        """Return only one job's safe state and result code."""
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            return None
        with self._connect() as database:
            row = database.execute(
                "SELECT status,result_code FROM jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return str(row["status"]), str(row["result_code"])


def _is_loopback_service_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return bool(
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "::1"}
        and parsed.port is not None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
        and not parsed.username
        and not parsed.password
    )


class MMFServiceClient:
    """Strict client for the tunneled, dev-box-owned MMF executor."""

    def __init__(self, *, service_url: str, token: str, logger: logging.Logger):
        self.service_url = service_url.rstrip("/")
        self.token = token
        self.logger = logger

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "MMFServiceClient":
        token_path = Path(
            os.environ.get(
                "MMF_AUTOMATION_TOKEN_FILE", "/etc/multibot/mmf-automation.token"
            )
        )
        try:
            token = token_path.read_text(encoding="ascii").strip()
        except OSError:
            token = ""
        return cls(
            service_url=os.environ.get(
                "MMF_AUTOMATION_SERVICE_URL", "http://127.0.0.1:18096"
            ).strip(),
            token=token,
            logger=logger,
        )

    @property
    def configured(self) -> bool:
        return bool(
            _is_loopback_service_url(self.service_url)
            and re.fullmatch(r"[A-Za-z0-9_-]{43,256}", self.token)
        )

    def _execute_sync(self, job: MMFJob) -> ServiceResult:
        payload = json.dumps(job.service_payload(), separators=(",", ":")).encode()
        request = Request(
            f"{self.service_url}/v1/execute",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        try:
            with urlopen(request, timeout=90) as response:
                raw = response.read(SERVICE_RESPONSE_LIMIT + 1)
                status_code = response.status
        except HTTPError as exc:
            self.logger.warning("MMF dev-box executor returned HTTP %s.", exc.code)
            return ServiceResult("unavailable", "http_error")
        except (OSError, TimeoutError, URLError):
            self.logger.warning("MMF dev-box executor is unavailable.")
            return ServiceResult("unavailable", "transport_error")
        if status_code != 200 or len(raw) > SERVICE_RESPONSE_LIMIT:
            return ServiceResult("unavailable", "invalid_response")
        try:
            decoded = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return ServiceResult("unavailable", "invalid_response")
        if not isinstance(decoded, dict) or set(decoded) - {"status", "code", "group_id"}:
            return ServiceResult("unavailable", "invalid_response")
        status = decoded.get("status")
        code = decoded.get("code", "")
        raw_group_id = decoded.get("group_id")
        if status not in SERVICE_RESULTS or not isinstance(code, str) or not re.fullmatch(
            r"(?:|[a-z][a-z0-9_]{0,63})", code
        ):
            return ServiceResult("unavailable", "invalid_response")
        if raw_group_id is not None and (
            isinstance(raw_group_id, bool)
            or not isinstance(raw_group_id, int)
            or raw_group_id <= 0
        ):
            return ServiceResult("unavailable", "invalid_response")
        if job.action in {"ensure_item", "delete_group"} and status in {
            "completed",
            "already_present",
        } and raw_group_id is None:
            return ServiceResult("unavailable", "invalid_response")
        return ServiceResult(status, code, raw_group_id)

    def execute_sync(self, job: MMFJob) -> ServiceResult:
        """Execute one validated job without exposing the executor transport."""
        if not self.configured:
            return ServiceResult("unavailable", "not_configured")
        return self._execute_sync(job)

    async def execute(self, job: MMFJob) -> ServiceResult:
        if not self.configured:
            return ServiceResult("unavailable", "not_configured")
        return await asyncio.to_thread(self._execute_sync, job)


class MMFCoordinatorClient:
    """Stateless Droplet client for the Devbox-owned MMF coordinator."""

    def __init__(self, *, service_url: str, token: str, logger: logging.Logger):
        self.service_url = service_url.rstrip("/")
        self.token = token
        self.logger = logger

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "MMFCoordinatorClient":
        token_path = Path(
            os.environ.get(
                "MMF_COORDINATOR_TOKEN_FILE",
                "/etc/multibot/mmf-coordinator.token",
            )
        )
        try:
            token = token_path.read_text(encoding="ascii").strip()
        except OSError:
            token = ""
        return cls(
            service_url=os.environ.get(
                "MMF_COORDINATOR_URL", "http://127.0.0.1:18097"
            ).strip(),
            token=token,
            logger=logger,
        )

    @property
    def configured(self) -> bool:
        return bool(
            _is_loopback_service_url(self.service_url)
            and TOKEN_PATTERN.fullmatch(self.token)
        )

    def _post_sync(self, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        if path not in {
            "/v1/item",
            "/v1/contact",
            "/v1/status",
            "/v1/retry",
            "/v1/delete",
            "/v1/job",
        }:
            return None
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = Request(
            f"{self.service_url}{path}",
            data=encoded,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(encoded)),
            },
        )
        try:
            timeout = 120 if path == "/v1/delete" else 15
            with urlopen(request, timeout=timeout) as response:
                raw = response.read(SERVICE_RESPONSE_LIMIT + 1)
                status_code = response.status
        except HTTPError as exc:
            self.logger.warning("MMF coordinator rejected a request with HTTP %s.", exc.code)
            return None
        except (OSError, TimeoutError, URLError):
            self.logger.warning("MMF coordinator is unavailable.")
            return None
        if status_code != 200 or len(raw) > SERVICE_RESPONSE_LIMIT:
            return None
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    async def submit_item(
        self,
        *,
        campaign_id: int,
        parent_group_id: int,
        group_id: int | None,
        group_name: str | None,
        source_ref: str | None,
        object_ref: str | None,
        created_by: int,
    ) -> CoordinatorResult:
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/item",
            {
                "campaign_id": campaign_id,
                "parent_group_id": parent_group_id,
                "group_id": group_id,
                "group_name": group_name,
                "source_ref": source_ref,
                "object_ref": object_ref,
                "created_by": created_by,
            },
        )
        if value is None or set(value) != {"status", "job_id"}:
            return CoordinatorResult("unavailable")
        status = value.get("status")
        job_id = value.get("job_id")
        if status not in {"queued", "already_known"} or not isinstance(
            job_id, str
        ) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            return CoordinatorResult("unavailable")
        return CoordinatorResult(status, job_id=job_id)

    async def submit_contact(
        self,
        *,
        campaign_id: int,
        parent_group_id: int,
        email: str | None,
        mmf_username: str | None,
        discord_user_id: int,
        created_by: int,
    ) -> CoordinatorResult:
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/contact",
            {
                "campaign_id": campaign_id,
                "parent_group_id": parent_group_id,
                "email": email,
                "mmf_username": mmf_username,
                "discord_user_id": discord_user_id,
                "consent": True,
                "created_by": created_by,
            },
        )
        if value is None or set(value) != {"status", "job_id"}:
            return CoordinatorResult("unavailable")
        status = value.get("status")
        job_id = value.get("job_id")
        if status not in {
            "queued",
            "waiting_binding",
            "already_known",
        } or not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            return CoordinatorResult("unavailable")
        return CoordinatorResult(status, job_id=job_id)

    async def delete_group(
        self,
        *,
        operation_id: int,
        parent_group_id: int,
        group_name: str,
        created_by: int,
    ) -> CoordinatorResult:
        """Back up and delete one human-named child through the private executor."""
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/delete",
            {
                "operation_id": operation_id,
                "parent_group_id": parent_group_id,
                "group_name": group_name,
                "created_by": created_by,
            },
        )
        if value is None or set(value) != {"status", "code"}:
            return CoordinatorResult("unavailable")
        status = value.get("status")
        code = value.get("code")
        if (
            status not in SERVICE_RESULTS
            or not isinstance(code, str)
            or not re.fullmatch(r"(?:|[a-z][a-z0-9_]{0,63})", code)
        ):
            return CoordinatorResult("unavailable")
        return CoordinatorResult(status, code=code)

    async def job_result(
        self, *, job_id: str, created_by: int
    ) -> CoordinatorResult:
        """Fetch one safe queue result without exposing job inputs."""
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/job",
            {"job_id": job_id, "created_by": created_by},
        )
        if value is None or set(value) != {"status", "code"}:
            return CoordinatorResult("unavailable")
        status = value.get("status")
        code = value.get("code")
        if (
            status
            not in {
                "waiting_binding",
                "queued",
                "running",
                "retry",
                "completed",
                "manual_required",
                "failed",
                "not_found",
            }
            or not isinstance(code, str)
            or not re.fullmatch(r"(?:|[a-z][a-z0-9_]{0,63})", code)
        ):
            return CoordinatorResult("unavailable")
        return CoordinatorResult(status, code=code)

    async def status(self, *, campaign_id: int, created_by: int) -> CoordinatorResult:
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/status",
            {"campaign_id": campaign_id, "created_by": created_by},
        )
        expected = {
            "status",
            "counts",
            "group_id",
            "canonical_url",
            "executor_configured",
        }
        if value is None or set(value) != expected or value.get("status") != "ok":
            return CoordinatorResult("unavailable")
        counts = value.get("counts")
        group_id = value.get("group_id")
        canonical_url = value.get("canonical_url")
        executor_configured = value.get("executor_configured")
        if (
            not isinstance(counts, dict)
            or any(
                not isinstance(key, str)
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                for key, count in counts.items()
            )
            or (group_id is not None and (isinstance(group_id, bool) or not isinstance(group_id, int) or group_id <= 0))
            or (canonical_url is not None and not isinstance(canonical_url, str))
            or not isinstance(executor_configured, bool)
        ):
            return CoordinatorResult("unavailable")
        return CoordinatorResult(
            "ok",
            counts=counts,
            group_id=group_id,
            canonical_url=canonical_url,
            executor_configured=executor_configured,
        )

    async def retry(self, *, created_by: int) -> CoordinatorResult:
        if not self.configured:
            return CoordinatorResult("unavailable")
        value = await asyncio.to_thread(
            self._post_sync,
            "/v1/retry",
            {"created_by": created_by},
        )
        if (
            value is None
            or set(value) != {"status", "count"}
            or value.get("status") != "ok"
            or isinstance(value.get("count"), bool)
            or not isinstance(value.get("count"), int)
            or value["count"] < 0
        ):
            return CoordinatorResult("unavailable")
        return CoordinatorResult("ok", count=value["count"])


class MMFDispatcher:
    """Serialize queued mutations and classify every result fail closed."""

    def __init__(
        self,
        *,
        store: MMFJobStore,
        client: MMFServiceClient,
        logger: logging.Logger,
    ):
        self.store = store
        self.client = client
        self.logger = logger
        self._lock = asyncio.Lock()

    async def dispatch_one(self) -> ServiceResult | None:
        async with self._lock:
            job = await asyncio.to_thread(self.store.claim_next)
            if job is None:
                return None
            result = await self.client.execute(job)
            code = result.code or result.status
            if result.status in {"completed", "already_present"}:
                await asyncio.to_thread(
                    self.store.finish_success,
                    job,
                    result,
                )
            elif result.status in MANUAL_RESULTS:
                await asyncio.to_thread(
                    self.store.finish,
                    job.job_id,
                    status="manual_required",
                    result_code=code,
                )
            else:
                await asyncio.to_thread(self.store.retry, job, code)
            self.logger.info(
                "MMF job %s action=%s parent=%s group=%s result=%s attempt=%s",
                job.job_id[:12],
                job.action,
                job.parent_group_id,
                job.group_id,
                result.status,
                job.attempt_count,
            )
            return result
