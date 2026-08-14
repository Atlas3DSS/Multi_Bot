#!/usr/bin/env python3
"""Loopback-only, token-authenticated MMF User Group executor service."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable

from .box_source import BoxSourceError, BoxSourceResolver
from .mmf_api import MMFAPI, MMFAPIError, cdp_auth_provider
from .scoped_delete import ScopedDeleteError, backup_and_delete_child


ARC_DISCORD_ID = 373957009617453057
MAX_REQUEST_BYTES = 16 * 1024
MAX_RESPONSE_BYTES = 4 * 1024
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43,256}")
JOB_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
REQUEST_FIELDS = frozenset(
    {
        "job_id",
        "action",
        "campaign_id",
        "parent_group_id",
        "group_id",
        "group_name",
        "source_ref",
        "object_ref",
        "email",
        "mmf_username",
        "discord_user_id",
        "notify",
        "created_by",
    }
)
RESULT_STATUSES = frozenset(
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def positive_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MMFAPIError("validation_failed")
    return value


def canonical_request(value: dict[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    code: str = ""
    group_id: int | None = None

    def payload(self) -> dict[str, Any]:
        value: dict[str, Any] = {"status": self.status, "code": self.code}
        if self.group_id is not None:
            value["group_id"] = self.group_id
        return value


@dataclass(frozen=True)
class JobRequest:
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
    digest: str


def validate_job(value: object, *, configured_parent_group_id: int) -> JobRequest:
    if not isinstance(value, dict) or set(value) != REQUEST_FIELDS:
        raise MMFAPIError("validation_failed")
    raw_job_id = value["job_id"]
    if not isinstance(raw_job_id, str) or not JOB_ID_PATTERN.fullmatch(raw_job_id):
        raise MMFAPIError("validation_failed")
    action = value["action"]
    if action not in {"ensure_item", "add_member", "delete_group"}:
        raise MMFAPIError("validation_failed")
    campaign_id = positive_int(value["campaign_id"])
    parent_group_id = positive_int(value["parent_group_id"])
    created_by = positive_int(value["created_by"])
    if parent_group_id != configured_parent_group_id or created_by != ARC_DISCORD_ID:
        raise MMFAPIError("validation_failed")
    raw_group_id = value["group_id"]
    group_id = positive_int(raw_group_id) if raw_group_id is not None else None
    if group_id == parent_group_id:
        raise MMFAPIError("validation_failed")
    group_name = value["group_name"]
    source_ref = value["source_ref"]
    object_ref = value["object_ref"]
    email = value["email"]
    mmf_username = value["mmf_username"]
    raw_discord_user_id = value["discord_user_id"]
    discord_user_id = (
        positive_int(raw_discord_user_id) if raw_discord_user_id is not None else None
    )
    notify = value["notify"]
    if not isinstance(notify, bool):
        raise MMFAPIError("validation_failed")

    optional_text = (group_name, source_ref, object_ref, email, mmf_username)
    if any(item is not None and not isinstance(item, str) for item in optional_text):
        raise MMFAPIError("validation_failed")
    if any(
        isinstance(item, str)
        and (
            not item.strip()
            or len(item) > 4096
            or any(ord(char) < 32 for char in item)
        )
        for item in (source_ref,)
    ):
        raise MMFAPIError("validation_failed")
    if action == "ensure_item":
        if (
            (group_id is not None and group_name is not None)
            or (group_id is None and not (group_name or source_ref))
            or not (object_ref or source_ref)
            or email is not None
            or mmf_username is not None
            or discord_user_id is not None
            or notify
        ):
            raise MMFAPIError("validation_failed")
    elif action == "add_member":
        if (
            group_id is None
            or group_name is not None
            or source_ref is not None
            or object_ref is not None
            or (not email and not mmf_username)
            or discord_user_id is None
            or not notify
        ):
            raise MMFAPIError("validation_failed")
    else:
        if (
            group_id is not None
            or not group_name
            or source_ref is not None
            or object_ref is not None
            or email is not None
            or mmf_username is not None
            or discord_user_id is not None
            or notify
        ):
            raise MMFAPIError("validation_failed")
        normalized_group_name = re.sub(r"\s+", " ", group_name).strip()
        if (
            not 1 <= len(normalized_group_name) <= 120
            or any(ord(char) < 32 for char in normalized_group_name)
        ):
            raise MMFAPIError("validation_failed")
        group_name = normalized_group_name

    digest = hashlib.sha256(canonical_request(value)).hexdigest()
    return JobRequest(
        job_id=raw_job_id,
        action=action,
        campaign_id=campaign_id,
        parent_group_id=parent_group_id,
        group_id=group_id,
        group_name=group_name,
        source_ref=source_ref,
        object_ref=object_ref,
        email=email,
        mmf_username=mmf_username,
        discord_user_id=discord_user_id,
        notify=notify,
        created_by=created_by,
        digest=digest,
    )


class ExecutionStore:
    """Persist only request digests and safe result codes, never PII."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            path.parent.chmod(0o700)
        except OSError:
            pass
        with closing(self._connect()) as database, database:
            database.executescript(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    job_id TEXT PRIMARY KEY,
                    request_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    code TEXT NOT NULL DEFAULT '',
                    group_id INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
        try:
            path.chmod(0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def begin(self, job: JobRequest) -> ExecutionResult | None:
        now = utc_now()
        with closing(self._connect()) as database, database:
            database.execute("BEGIN IMMEDIATE")
            row = database.execute(
                "SELECT * FROM executions WHERE job_id=?", (job.job_id,)
            ).fetchone()
            if row and row["request_digest"] != job.digest:
                database.rollback()
                raise MMFAPIError("validation_failed")
            if row and row["status"] in {"completed", "already_present"}:
                database.commit()
                return ExecutionResult(
                    str(row["status"]),
                    str(row["code"]),
                    int(row["group_id"]) if row["group_id"] is not None else None,
                )
            if row:
                database.execute(
                    """
                    UPDATE executions SET status='running', attempts=attempts+1,
                        updated_at=? WHERE job_id=?
                    """,
                    (now, job.job_id),
                )
            else:
                database.execute(
                    """
                    INSERT INTO executions(
                        job_id,request_digest,status,attempts,created_at,updated_at
                    ) VALUES(?,?,'running',1,?,?)
                    """,
                    (job.job_id, job.digest, now, now),
                )
            database.commit()
        return None

    def finish(self, job: JobRequest, result: ExecutionResult) -> None:
        if result.status not in RESULT_STATUSES:
            raise ValueError("invalid result")
        with closing(self._connect()) as database, database:
            database.execute(
                """
                UPDATE executions SET status=?,code=?,group_id=?,updated_at=?
                WHERE job_id=? AND request_digest=?
                """,
                (
                    result.status,
                    result.code,
                    result.group_id,
                    utc_now(),
                    job.job_id,
                    job.digest,
                ),
            )


APIFactory = Callable[[], MMFAPI]


class MMFExecutor:
    def __init__(
        self,
        *,
        parent_group_id: int,
        store: ExecutionStore,
        api_factory: APIFactory,
        source_resolver: BoxSourceResolver | None = None,
        backup_dir: Path | None = None,
    ):
        self.parent_group_id = positive_int(parent_group_id)
        self.store = store
        self.api_factory = api_factory
        self.source_resolver = source_resolver
        self.backup_dir = backup_dir or store.path.parent / "group-backups"
        self._lock = threading.Lock()

    def execute(self, raw: object) -> ExecutionResult:
        try:
            job = validate_job(
                raw, configured_parent_group_id=self.parent_group_id
            )
        except MMFAPIError as exc:
            return ExecutionResult(exc.code, exc.code)
        if not self._lock.acquire(blocking=False):
            return ExecutionResult("busy", "busy")
        try:
            try:
                cached = self.store.begin(job)
            except MMFAPIError as exc:
                return ExecutionResult(exc.code, exc.code)
            if cached is not None:
                return cached
            try:
                api = self.api_factory()
                if job.action == "ensure_item":
                    group_name = job.group_name
                    object_refs: str | tuple[str, ...] = job.object_ref or ""
                    if job.source_ref:
                        if self.source_resolver is None:
                            raise BoxSourceError("source_unavailable")
                        identity = self.source_resolver.resolve(job.source_ref)
                        if job.group_id is None and not group_name:
                            group_name = identity.group_name
                        if not job.object_ref:
                            object_refs = identity.object_refs
                    item = api.ensure_item(
                        parent_group_id=job.parent_group_id,
                        group_id=job.group_id,
                        group_name=group_name,
                        object_ref=object_refs,
                    )
                    changed = item.group_created or item.object_added
                    result = ExecutionResult(
                        "completed" if changed else "already_present",
                        "",
                        item.group_id,
                    )
                elif job.action == "add_member":
                    member = api.ensure_member(
                        parent_group_id=job.parent_group_id,
                        group_id=job.group_id or 0,
                        email=job.email,
                        username=job.mmf_username,
                        notify=job.notify,
                    )
                    changed = member.member_added or member.notification_sent
                    result = ExecutionResult(
                        "completed" if changed else "already_present",
                        "",
                        member.group_id,
                    )
                else:
                    deleted = backup_and_delete_child(
                        api=api,
                        parent_group_id=job.parent_group_id,
                        group_name=job.group_name or "",
                        backup_root=self.backup_dir,
                        operation_id=job.job_id,
                    )
                    result = ExecutionResult(
                        "completed",
                        "scoped_backup_created",
                        deleted.group_id,
                    )
            except ScopedDeleteError as exc:
                result = ExecutionResult(exc.status, exc.code, exc.group_id)
            except (MMFAPIError, BoxSourceError) as exc:
                result = ExecutionResult(exc.code, exc.code, job.group_id)
            except Exception:
                result = ExecutionResult("unavailable", "unavailable", job.group_id)
            self.store.finish(job, result)
            return result
        finally:
            self._lock.release()


class MMFHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, *, token: str, executor: MMFExecutor):
        super().__init__(address, handler)
        self.token = token
        self.executor = executor


class Handler(BaseHTTPRequestHandler):
    server: MMFHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        logging.info("MMF executor HTTP %s", format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_RESPONSE_BYTES:
            status = 500
            encoded = b'{"status":"unavailable","code":"invalid_response"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"status": "not_found"})
            return
        self._send_json(200, {"status": "ok"})

    def do_POST(self) -> None:
        if self.path != "/v1/execute":
            self._send_json(404, {"status": "not_found"})
            return
        supplied = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.token}"
        if not hmac.compare_digest(supplied, expected):
            self._send_json(401, {"status": "unauthorized"})
            return
        raw_length = self.headers.get("Content-Length", "")
        try:
            length = int(raw_length)
        except ValueError:
            length = -1
        if not 1 <= length <= MAX_REQUEST_BYTES:
            self._send_json(400, {"status": "validation_failed"})
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"status": "validation_failed"})
            return
        result = self.server.executor.execute(payload)
        self._send_json(200, result.payload())


def load_token(path: Path) -> str:
    try:
        token = path.read_text(encoding="ascii").strip()
    except OSError as exc:
        raise RuntimeError("token_unavailable") from exc
    if not TOKEN_PATTERN.fullmatch(token):
        raise RuntimeError("token_invalid")
    return token


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--parent-group-id", type=int, default=40725)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--state-db", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--cdp-url", default="http://127.0.0.1:9223")
    parser.add_argument("--box-root", type=Path)
    parser.add_argument("--incoming-root", type=Path)
    parser.add_argument("--box-sync-db", type=Path)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "::1"} or not 1 <= args.port <= 65535:
        raise RuntimeError("unsafe_listener")
    token = load_token(args.token_file)
    store = ExecutionStore(args.state_db)
    provider = cdp_auth_provider(args.cdp_url)
    source_paths = (args.box_root, args.incoming_root, args.box_sync_db)
    if any(source_paths) and not all(source_paths):
        raise RuntimeError("source_configuration_incomplete")
    source_resolver = (
        BoxSourceResolver(
            box_root=args.box_root,
            incoming_root=args.incoming_root,
            box_sync_db=args.box_sync_db,
        )
        if all(source_paths)
        else None
    )

    def api_factory() -> MMFAPI:
        # Exactly one CDP export per job; all HTTP calls share the in-memory
        # snapshot, which is discarded when this function returns.
        auth = provider()
        return MMFAPI(auth_provider=lambda: auth)

    executor = MMFExecutor(
        parent_group_id=args.parent_group_id,
        store=store,
        api_factory=api_factory,
        source_resolver=source_resolver,
        backup_dir=args.backup_dir,
    )
    server = MMFHTTPServer(
        (args.host, args.port), Handler, token=token, executor=executor
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server.serve_forever(poll_interval=0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
