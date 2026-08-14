"""Private file delivery with durable Discord notice state."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from typing import Iterator
from urllib.parse import quote

from flask import Response, abort, request, stream_with_context


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")
FILENAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")
DISCORD_ID_PATTERN = re.compile(r"[1-9][0-9]{5,24}")
STATE_VERSION = 1
CHUNK_BYTES = 1024 * 1024
NOTICE_RECLAIM_SECONDS = 5 * 60
TRANSFER_RECLAIM_SECONDS = 60 * 60
DELETE_AFTER_DOWNLOAD = "delete_after_download"
MANUAL_CONFIRMATION = "manual_confirmation"
RETENTION_POLICIES = {DELETE_AFTER_DOWNLOAD, MANUAL_CONFIRMATION}


class OneShotError(ValueError):
    """A safe configuration or state error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class DownloadClaim:
    token: str
    filename: str
    path: Path
    size: int
    sha256: str


@dataclass(frozen=True)
class DownloadNotice:
    token: str
    kind: str
    recipient_id: int
    message: str


class OneShotDownloadStore:
    """Store one-download records beneath one private state directory."""

    def __init__(self, root: Path):
        if not root.is_absolute():
            raise OneShotError("state_root_not_absolute")
        self.root = root
        self.records_dir = root / "records"
        self.payloads_dir = root / "payloads"
        self.lock_path = root / ".lock"

    @classmethod
    def from_environment(cls) -> "OneShotDownloadStore | None":
        value = os.environ.get("ONE_SHOT_DOWNLOAD_DIR", "").strip()
        return cls(Path(value)) if value else None

    def initialize(self) -> None:
        self.records_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.payloads_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self.initialize()
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _record_path(self, token: str) -> Path:
        if not TOKEN_PATTERN.fullmatch(token):
            raise OneShotError("token_invalid")
        return self.records_dir / f"{token}.json"

    def _load_unlocked(self, token: str) -> dict:
        path = self._record_path(token)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OneShotError("record_unavailable") from exc
        self._validate_record(record, token)
        return record

    def _write_unlocked(self, record: dict) -> None:
        token = record["token"]
        self._validate_record(record, token)
        payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
        descriptor, temp_name = tempfile.mkstemp(
            prefix=".record.",
            suffix=".tmp",
            dir=self.records_dir,
        )
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                target.write(payload)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_name, self._record_path(token))
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def _payload_path(self, token: str, filename: str) -> Path:
        if not FILENAME_PATTERN.fullmatch(filename):
            raise OneShotError("filename_invalid")
        expected_parent = (self.payloads_dir / token).resolve(strict=False)
        path = (expected_parent / filename).resolve(strict=False)
        try:
            path.relative_to(expected_parent)
        except ValueError as exc:
            raise OneShotError("payload_path_invalid") from exc
        return path

    def _validate_record(self, record: object, token: str) -> None:
        if not isinstance(record, dict) or record.get("version") != STATE_VERSION:
            raise OneShotError("record_invalid")
        filename = record.get("filename")
        payload_path = record.get("payload_path")
        recipient_id = str(record.get("recipient_id", ""))
        retention_policy = record.get("retention_policy", DELETE_AFTER_DOWNLOAD)
        if (
            record.get("token") != token
            or not isinstance(filename, str)
            or not FILENAME_PATTERN.fullmatch(filename)
            or not isinstance(payload_path, str)
            or Path(payload_path) != self._payload_path(token, filename)
            or not DISCORD_ID_PATTERN.fullmatch(recipient_id)
            or record.get("state") not in {"ready", "transferring", "consumed"}
            or not isinstance(record.get("size"), int)
            or record["size"] < 0
            or not isinstance(record.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or retention_policy not in RETENTION_POLICIES
            or not isinstance(record.get("completed_downloads", 0), int)
            or record.get("completed_downloads", 0) < 0
        ):
            raise OneShotError("record_invalid")
        for key in ("initial_notice", "completion_notice"):
            notice = record.get(key)
            if (
                not isinstance(notice, dict)
                or notice.get("status")
                not in {"held", "waiting", "pending", "delivering", "sent"}
                or not isinstance(notice.get("message"), str)
                or not 1 <= len(notice["message"]) <= 2000
                or not isinstance(notice.get("attempts"), int)
                or notice["attempts"] < 0
            ):
                raise OneShotError("record_invalid")

    def provision(
        self,
        *,
        token: str,
        source: Path,
        filename: str,
        recipient_id: int,
        recipient_label: str,
        initial_message: str,
        completion_message: str,
        initial_status: str = "held",
        retention_policy: str = DELETE_AFTER_DOWNLOAD,
    ) -> dict:
        if initial_status not in {"held", "pending"}:
            raise OneShotError("initial_notice_status_invalid")
        if retention_policy not in RETENTION_POLICIES:
            raise OneShotError("retention_policy_invalid")
        if not source.is_file() or source.is_symlink():
            raise OneShotError("source_not_regular")
        payload_path = self._payload_path(token, filename)
        with self._lock():
            if self._record_path(token).exists() or payload_path.exists():
                raise OneShotError("token_exists")
            payload_path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
            shutil.copyfile(source, payload_path)
            os.chmod(payload_path, 0o600)
            metadata = payload_path.stat()
            record = {
                "version": STATE_VERSION,
                "token": token,
                "filename": filename,
                "payload_path": str(payload_path),
                "size": metadata.st_size,
                "sha256": sha256_file(payload_path),
                "recipient_id": int(recipient_id),
                "recipient_label": str(recipient_label),
                "state": "ready",
                "retention_policy": retention_policy,
                "completed_downloads": 0,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "transfer_started_epoch": 0,
                "downloaded_at": None,
                "initial_notice": {
                    "status": initial_status,
                    "message": initial_message,
                    "attempts": 0,
                    "claim_epoch": 0,
                    "next_attempt_epoch": 0,
                    "sent_at": None,
                },
                "completion_notice": {
                    "status": "waiting",
                    "message": completion_message,
                    "attempts": 0,
                    "claim_epoch": 0,
                    "next_attempt_epoch": 0,
                    "sent_at": None,
                },
            }
            try:
                self._write_unlocked(record)
            except Exception:
                payload_path.unlink(missing_ok=True)
                payload_path.parent.rmdir()
                raise
        return record

    def arm_initial_notice(self, token: str) -> None:
        with self._lock():
            record = self._load_unlocked(token)
            notice = record["initial_notice"]
            if notice["status"] != "held":
                raise OneShotError("initial_notice_not_held")
            notice["status"] = "pending"
            record["updated_at"] = utc_now()
            self._write_unlocked(record)

    def inspect(self, token: str, filename: str) -> DownloadClaim | None:
        with self._lock():
            try:
                record = self._load_unlocked(token)
            except OneShotError:
                return None
            if record["filename"] != filename or record["state"] != "ready":
                return None
            path = Path(record["payload_path"])
            try:
                metadata = path.stat()
            except OSError:
                return None
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != record["size"]:
                return None
            return DownloadClaim(
                token,
                filename,
                path,
                record["size"],
                record["sha256"],
            )

    def claim_download(self, token: str, filename: str) -> DownloadClaim | None:
        now = int(time.time())
        with self._lock():
            try:
                record = self._load_unlocked(token)
            except OneShotError:
                return None
            if (
                record["state"] == "transferring"
                and now - int(record.get("transfer_started_epoch", 0))
                >= TRANSFER_RECLAIM_SECONDS
            ):
                record["state"] = "ready"
            if record["filename"] != filename or record["state"] != "ready":
                return None
            path = Path(record["payload_path"])
            try:
                metadata = path.stat()
            except OSError:
                return None
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != record["size"]:
                return None
            record["state"] = "transferring"
            record["transfer_started_epoch"] = now
            record["updated_at"] = utc_now()
            self._write_unlocked(record)
            return DownloadClaim(
                token,
                filename,
                path,
                record["size"],
                record["sha256"],
            )

    def finish_download(self, token: str, *, complete: bool) -> None:
        payload_path = None
        with self._lock():
            record = self._load_unlocked(token)
            if record["state"] != "transferring":
                return
            if complete:
                record["downloaded_at"] = utc_now()
                record["completed_downloads"] = (
                    int(record.get("completed_downloads", 0)) + 1
                )
                if (
                    record.get("retention_policy", DELETE_AFTER_DOWNLOAD)
                    == MANUAL_CONFIRMATION
                ):
                    record["state"] = "ready"
                else:
                    record["state"] = "consumed"
                    record["completion_notice"]["status"] = "pending"
                    payload_path = Path(record["payload_path"])
            else:
                record["state"] = "ready"
            record["transfer_started_epoch"] = 0
            record["updated_at"] = utc_now()
            self._write_unlocked(record)
        if payload_path is not None:
            payload_path.unlink(missing_ok=True)
            try:
                payload_path.parent.rmdir()
            except OSError:
                pass

    def retire(self, token: str) -> None:
        """Delete a retained payload after the recipient confirms receipt."""

        payload_path = None
        with self._lock():
            record = self._load_unlocked(token)
            if record["state"] == "transferring":
                raise OneShotError("download_in_progress")
            if record["state"] == "consumed":
                return
            record["state"] = "consumed"
            record["retired_at"] = utc_now()
            record["completion_notice"]["status"] = "pending"
            record["transfer_started_epoch"] = 0
            record["updated_at"] = utc_now()
            payload_path = Path(record["payload_path"])
            self._write_unlocked(record)
        payload_path.unlink(missing_ok=True)
        try:
            payload_path.parent.rmdir()
        except OSError:
            pass

    def claim_notice(self) -> DownloadNotice | None:
        now = int(time.time())
        with self._lock():
            for record_path in sorted(self.records_dir.glob("*.json")):
                token = record_path.stem
                try:
                    record = self._load_unlocked(token)
                except OneShotError:
                    continue
                for kind, key in (
                    ("initial", "initial_notice"),
                    ("completion", "completion_notice"),
                ):
                    notice = record[key]
                    if (
                        notice["status"] == "delivering"
                        and now - int(notice.get("claim_epoch", 0))
                        >= NOTICE_RECLAIM_SECONDS
                    ):
                        notice["status"] = "pending"
                    if (
                        notice["status"] == "pending"
                        and now >= int(notice.get("next_attempt_epoch", 0))
                    ):
                        notice["status"] = "delivering"
                        notice["claim_epoch"] = now
                        notice["attempts"] += 1
                        record["updated_at"] = utc_now()
                        self._write_unlocked(record)
                        return DownloadNotice(
                            token,
                            kind,
                            int(record["recipient_id"]),
                            notice["message"],
                        )
        return None

    def finish_notice(self, notice: DownloadNotice, *, sent: bool) -> None:
        key = f"{notice.kind}_notice"
        with self._lock():
            record = self._load_unlocked(notice.token)
            state = record[key]
            if state["status"] != "delivering":
                return
            if sent:
                state["status"] = "sent"
                state["sent_at"] = utc_now()
                state["next_attempt_epoch"] = 0
            else:
                state["status"] = "pending"
                state["next_attempt_epoch"] = int(time.time()) + min(
                    15 * 60,
                    30 * (2 ** min(state["attempts"], 5)),
                )
            state["claim_epoch"] = 0
            record["updated_at"] = utc_now()
            self._write_unlocked(record)


def register_one_shot_download_routes(app, store: OneShotDownloadStore | None) -> None:
    """Register the public one-download route when state is configured."""

    if store is None:
        return
    store.initialize()

    @app.route(
        "/downloads/once/<token>/<filename>",
        methods=["GET", "HEAD"],
    )
    def one_shot_download(token: str, filename: str):
        if request.headers.get("Range"):
            return Response(status=416, headers={"Accept-Ranges": "none"})
        if request.method == "HEAD":
            claim = store.inspect(token, filename)
            if claim is None:
                abort(404)
            return Response(
                status=200,
                headers=_download_headers(claim),
            )

        claim = store.claim_download(token, filename)
        if claim is None:
            abort(404)

        @stream_with_context
        def stream():
            sent = 0
            complete = False
            try:
                with claim.path.open("rb") as source:
                    while block := source.read(CHUNK_BYTES):
                        sent += len(block)
                        yield block
                complete = sent == claim.size
            finally:
                store.finish_download(token, complete=complete)

        return Response(
            stream(),
            status=200,
            headers=_download_headers(claim),
            direct_passthrough=True,
        )


def _download_headers(claim: DownloadClaim) -> dict[str, str]:
    encoded = quote(claim.filename, safe="")
    return {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(claim.size),
        "Content-Disposition": f"attachment; filename*=UTF-8''{encoded}",
        "Cache-Control": "private, no-store",
        "Accept-Ranges": "none",
        "X-Content-Type-Options": "nosniff",
        "X-Robots-Tag": "noindex, nofollow, noarchive",
        "X-Checksum-SHA256": claim.sha256,
    }
