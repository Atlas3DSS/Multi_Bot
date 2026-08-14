"""Privacy-preserving Bob intake and approved outbox delivery for worker tax records.

The bridge deliberately has no Box client and no LLM integration.  While a
campaign is active it intercepts enrolled participants' Bob DMs before the
general message database, content-preview logging, history fetch, attachment
handling, and model dispatch.  Only three validated, non-sensitive values are
retained.

Outbound candidates are immutable products of the separate payroll builder.
This module will send one only when a private control file independently binds
the stage manifest and dry-run approval hashes and sets ``send_allowed`` to
true.  A write-ahead receipt makes reconnects idempotent and fail-closed when a
process dies at an ambiguous point in Discord delivery.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import unicodedata
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit


CONTROL_SCHEMA = "atlas_worker_tax_bob_control_v1"
RESPONSE_SCHEMA = "atlas_worker_tax_bob_responses_v2"
RECEIPT_SCHEMA = "atlas_worker_tax_bob_receipts_v2"
QUARANTINE_SCHEMA = "atlas_worker_tax_bob_quarantine_v1"
UPLOAD_STATE_SCHEMA = "atlas_worker_tax_document_private_state_v2"
STAGE_SCHEMA = "atlas_worker_tax_document_dm_stage_v1"
EVENT_SCHEMA = "atlas_worker_tax_document_bob_candidate_v2"
TAX_YEAR = 2025

STATE_DIR_ENV = "BOB_WORKER_TAX_STATE_DIR"
REQUIRED_ENV = "BOB_WORKER_TAX_REQUIRED"
PRODUCTION_STATE_ROOT = Path("/var/lib/multibot")
CONTROL_FILENAME = "campaign-control.private.json"
RESPONSES_FILENAME = "responses.private.json"
RECEIPTS_FILENAME = "delivery-receipts.private.json"
QUARANTINE_FILENAME = "quarantine.private.json"
PROCESS_LOCK_FILENAME = ".worker-tax-state.lock"

MAX_PRIVATE_JSON_BYTES = 2 * 1024 * 1024
MAX_REPLY_CHARACTERS = 512
MAX_DISCORD_MESSAGE_CHARACTERS = 2_000
MAX_OUTBOX_EVENTS = 64

CAMPAIGN_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._:-]{2,95}$")
DISCORD_ID_PATTERN = re.compile(r"^[0-9]{15,22}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EVENT_ID_PATTERN = re.compile(r"^worker-tax-doc:(intake|upload):[0-9a-f]{24}$")
CANDIDATE_FILENAME_PATTERN = re.compile(r"^[0-9a-f]{24}\.candidate\.json$")
SAFE_PATH_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
URL_PATTERN = re.compile(
    r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s<>{}\[\]]+",
    flags=re.IGNORECASE,
)
BOX_UPLOAD_PATH_PATTERN = re.compile(r"^/f/[A-Za-z0-9_-]{20,}$")
LIKELY_TAX_IDENTIFIER_PATTERNS = (
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    re.compile(r"(?<!\d)\d{2}-\d{7}(?!\d)"),
    re.compile(r"(?<!\d)\d{9}(?!\d)"),
)
TAX_SAFETY_KEYWORD_PATTERN = re.compile(
    r"\b(?:tax(?:es)?|w\s*-?\s*9|w\s*-?\s*8ben(?:\s*-?\s*e)?|tin|ssn|"
    r"social\s+security|ein|passport|date\s+of\s+birth|bank\s+information|"
    r"signature)\b",
    flags=re.IGNORECASE,
)

CLASSIFICATIONS = frozenset(
    {"us_person", "foreign_individual", "foreign_entity", "unsure"}
)
SAFE_RESPONSE_FIELDS = frozenset(
    {
        "preferred_language",
        "classification",
        "all_2025_services_physically_outside_us",
    }
)
COMPLETION_TOKEN = "upload_complete: yes"
TAX_COMMAND = "!taxes"
UPLOAD_COMPLETION_FIELD = "upload_complete"
OFFICIAL_FORM_URLS = {
    "w9": [
        "https://www.irs.gov/pub/irs-pdf/fw9.pdf",
        "https://www.irs.gov/instructions/iw9",
    ],
    "w8ben": [
        "https://www.irs.gov/pub/irs-pdf/fw8ben.pdf",
        "https://www.irs.gov/instructions/iw8ben",
    ],
}
# A foreign individual also needs Atlas's blank service-location
# certification. Keep W-8BEN delivery fail-closed until a reviewed public,
# read-only static URL is provisioned and pinned here.
SERVICE_LOCATION_CERTIFICATION_URL: str | None = (
    "https://apps.atlas3dss.com/"
    "atlas-foreign-contractor-service-location-certification-2025-v1.pdf"
)

# Canonical English names keep the builder and runtime state deterministic;
# workers may reply using either the English name or the native-language alias.
LANGUAGE_ALIASES = {
    "english": "English",
    "spanish": "Spanish",
    "español": "Spanish",
    "portuguese": "Portuguese",
    "português": "Portuguese",
    "french": "French",
    "français": "French",
    "german": "German",
    "deutsch": "German",
    "italian": "Italian",
    "italiano": "Italian",
    "polish": "Polish",
    "polski": "Polish",
    "turkish": "Turkish",
    "türkçe": "Turkish",
    "greek": "Greek",
    "ελληνικά": "Greek",
    "chinese": "Chinese",
    "中文": "Chinese",
    "japanese": "Japanese",
    "日本語": "Japanese",
    "korean": "Korean",
    "한국어": "Korean",
    "russian": "Russian",
    "русский": "Russian",
    "ukrainian": "Ukrainian",
    "українська": "Ukrainian",
    "czech": "Czech",
    "čeština": "Czech",
    "romanian": "Romanian",
    "română": "Romanian",
    "hungarian": "Hungarian",
    "magyar": "Hungarian",
    "dutch": "Dutch",
    "nederlands": "Dutch",
}

STRICT_REPLY_TEMPLATE = (
    "language: English\n"
    "classification: unsure\n"
    "outside_us: no"
)
TAX_COMMAND_REPLY_TEMPLATE = f"{TAX_COMMAND}\n{STRICT_REPLY_TEMPLATE}"

ATTACHMENT_REMINDER = (
    "For your privacy, Bob's secure tax intake does not open or retain Discord "
    "attachments. Please delete the attachment and never send a completed form, "
    "tax ID/TIN, Social Security number, EIN, passport, address, date of birth, "
    "bank information, signature, or photo here. For tax intake, reply only "
    "with this command and these three non-sensitive lines:\n\n"
    f"{TAX_COMMAND_REPLY_TEMPLATE}"
)

MALFORMED_REMINDER = (
    "Bob's secure tax intake can read only the exact four-line command format "
    "below. "
    "Use one classification token: us_person, foreign_individual, "
    "foreign_entity, or unsure; and answer outside_us with yes or no. Do not "
    "include anything else or attach a file.\n\n"
    f"{TAX_COMMAND_REPLY_TEMPLATE}"
)

POST_CLASSIFICATION_ESCALATION = (
    "Your three non-sensitive classification answers are already recorded. Bob "
    "does not retain free-text tax messages. Send !taxes for safe tax-intake "
    "status; ordinary work messages without that prefix continue to Bob's normal "
    "workflow. A human Atlas reviewer will handle tax follow-up. Do not send a "
    "form, attachment, tax ID/TIN, Social Security number, EIN, passport, address, "
    "date of birth, bank information, signature, or photo in Discord."
)

TAX_COMMAND_HELP = (
    "Bob's secure tax intake is available only through !taxes. To submit the "
    "three safe classification answers, send exactly:\n\n"
    f"{TAX_COMMAND_REPLY_TEMPLATE}\n\n"
    "Never send a completed form or sensitive personal information in Discord."
)

TAX_COMMAND_STATUS_RECORDED = (
    "Your three non-sensitive tax classification answers are already recorded. "
    "If Atlas sent you a private upload request and you completed it, reply "
    f"exactly: {TAX_COMMAND} {COMPLETION_TOKEN}. Never send the form or sensitive "
    "personal information in Discord."
)

TAX_COMMAND_REQUIRED_REMINDER = (
    "For privacy, tax-intake messages must begin with !taxes. Bob did not send "
    "this message to the normal workflow. Send !taxes by itself for safe syntax "
    "and status. Never send a form, attachment, tax ID/TIN, Social Security "
    "number, EIN, passport, address, date of birth, bank information, signature, "
    "or photo in Discord."
)

UPLOAD_COMPLETION_ACKNOWLEDGEMENT = (
    "Thank you. Bob recorded only the safe boolean that your private upload is "
    "complete. The form itself remains in the private upload destination; never "
    "send it or any sensitive information in Discord."
)

TEMPORARILY_UNAVAILABLE = (
    "Bob's secure tax intake is temporarily unavailable, so this message was not "
    "saved or sent to an AI. Please do not resend it or include any tax ID, form, "
    "attachment, address, bank information, signature, or identity document. "
    "Atlas will follow up after the private intake is restored."
)


class WorkerTaxIntakeError(RuntimeError):
    """A stable, content-free safety failure."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class SafeReply:
    """The only worker-authored fields this bridge is permitted to retain."""

    preferred_language: str
    classification: str
    all_2025_services_physically_outside_us: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "preferred_language": self.preferred_language,
            "classification": self.classification,
            "all_2025_services_physically_outside_us": (
                self.all_2025_services_physically_outside_us
            ),
        }


@dataclass(frozen=True)
class TaxRoute:
    form: str | None
    requires_manual_review: bool


@dataclass(frozen=True)
class OutboxSummary:
    enabled: bool
    authorized: bool
    sent: int = 0
    skipped: int = 0
    blocked: int = 0


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _assert_private_directory(path: Path) -> None:
    try:
        path_stat = path.lstat()
    except OSError as error:
        raise WorkerTaxIntakeError("state_directory_unavailable") from error
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(path_stat.st_mode):
        raise WorkerTaxIntakeError("state_directory_not_private_directory")
    if path_stat.st_uid != os.geteuid():
        raise WorkerTaxIntakeError("state_directory_owner")
    if stat.S_IMODE(path_stat.st_mode) & 0o077:
        raise WorkerTaxIntakeError("state_directory_permissions")


def _read_private_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise WorkerTaxIntakeError("private_json_unavailable") from error
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise WorkerTaxIntakeError("private_json_not_regular")
        if file_stat.st_uid != os.geteuid() or file_stat.st_nlink != 1:
            raise WorkerTaxIntakeError("private_json_owner_or_links")
        if stat.S_IMODE(file_stat.st_mode) & 0o077:
            raise WorkerTaxIntakeError("private_json_permissions")
        if file_stat.st_size > MAX_PRIVATE_JSON_BYTES:
            raise WorkerTaxIntakeError("private_json_too_large")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            raw = handle.read(MAX_PRIVATE_JSON_BYTES + 1)
        if len(raw) > MAX_PRIVATE_JSON_BYTES:
            raise WorkerTaxIntakeError("private_json_too_large")
    finally:
        os.close(descriptor)
    return raw


def _decode_private_json(raw: bytes) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise WorkerTaxIntakeError("private_json_duplicate_key")
            result[key] = value
        return result

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except WorkerTaxIntakeError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkerTaxIntakeError("private_json_invalid") from error


def _read_private_json(path: Path) -> Any:
    return _decode_private_json(_read_private_bytes(path))


def _read_private_json_with_sha256(path: Path) -> tuple[Any, str]:
    raw = _read_private_bytes(path)
    return _decode_private_json(raw), _sha256_bytes(raw)


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_private_json(path: Path, value: Any) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        path.chmod(0o600)
        _fsync_directory(path.parent)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _valid_discord_id(value: Any) -> str:
    result = str(value or "").strip()
    if not DISCORD_ID_PATTERN.fullmatch(result):
        raise WorkerTaxIntakeError("discord_id_invalid")
    return result


def _valid_sha256(value: Any) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise WorkerTaxIntakeError("sha256_invalid")
    return value


def _valid_campaign_id(value: Any) -> str:
    if not isinstance(value, str) or not CAMPAIGN_ID_PATTERN.fullmatch(value):
        raise WorkerTaxIntakeError("campaign_id_invalid")
    return value


def _normalize_language(value: str) -> str:
    normalized = unicodedata.normalize("NFC", " ".join(value.strip().split()))
    if not normalized or len(normalized) > 64:
        raise WorkerTaxIntakeError("preferred_language_invalid")
    canonical = LANGUAGE_ALIASES.get(normalized.casefold())
    if canonical is None:
        raise WorkerTaxIntakeError("preferred_language_invalid")
    return canonical


def parse_upload_completion(raw_content: Any) -> bool:
    """Accept the sole post-classification completion token."""

    if not isinstance(raw_content, str):
        raise WorkerTaxIntakeError("completion_invalid")
    if len(raw_content.splitlines()) != 1:
        raise WorkerTaxIntakeError("completion_invalid")
    normalized = raw_content.strip().casefold()
    if normalized != COMPLETION_TOKEN:
        raise WorkerTaxIntakeError("completion_invalid")
    return True


def parse_tax_command(raw_content: Any) -> str | None:
    """Return the tax-command payload, or None for ordinary messages."""

    if not isinstance(raw_content, str):
        return None
    stripped = raw_content.strip()
    if not stripped:
        return None
    first_line, separator, remainder = stripped.partition("\n")
    if first_line.strip().casefold() == TAX_COMMAND:
        return remainder.strip() if separator else ""
    prefix = f"{TAX_COMMAND} "
    if stripped.casefold().startswith(prefix):
        return stripped[len(prefix) :].strip()
    return None


def looks_like_sensitive_tax_text(raw_content: Any) -> bool:
    """Conservatively retain likely tax or identifier text at the privacy edge."""

    if not isinstance(raw_content, str):
        return False
    return bool(
        TAX_SAFETY_KEYWORD_PATTERN.search(raw_content)
        or any(
            pattern.search(raw_content)
            for pattern in LIKELY_TAX_IDENTIFIER_PATTERNS
        )
    )


def parse_strict_reply(raw_content: Any) -> SafeReply:
    """Parse exactly three labelled lines without retaining the source text."""

    if not isinstance(raw_content, str) or len(raw_content) > MAX_REPLY_CHARACTERS:
        raise WorkerTaxIntakeError("reply_invalid")
    lines = raw_content.splitlines()
    if len(lines) != 3 or any(not line.strip() for line in lines):
        raise WorkerTaxIntakeError("reply_invalid")

    expected = ("language", "classification", "outside_us")
    values: dict[str, str] = {}
    for line, expected_key in zip(lines, expected, strict=True):
        if line.count(":") != 1:
            raise WorkerTaxIntakeError("reply_invalid")
        key, value = line.split(":", 1)
        if key.strip().casefold() != expected_key or not value.strip():
            raise WorkerTaxIntakeError("reply_invalid")
        values[expected_key] = value.strip()

    language = _normalize_language(values["language"])
    classification = values["classification"].casefold()
    if classification not in CLASSIFICATIONS:
        raise WorkerTaxIntakeError("classification_invalid")
    outside_token = values["outside_us"].casefold()
    if outside_token not in {"yes", "no"}:
        raise WorkerTaxIntakeError("outside_us_invalid")

    return SafeReply(
        preferred_language=language,
        classification=classification,
        all_2025_services_physically_outside_us=outside_token == "yes",
    )


def route_for_reply(reply: SafeReply) -> TaxRoute:
    """Apply the reviewed form-selection boundary without guessing entity forms."""

    if reply.classification == "us_person":
        return TaxRoute(form="w9", requires_manual_review=False)
    if (
        reply.classification == "foreign_individual"
        and reply.all_2025_services_physically_outside_us
    ):
        return TaxRoute(form="w8ben", requires_manual_review=False)
    return TaxRoute(form=None, requires_manual_review=True)


def _expected_event_id(
    campaign_id: str,
    phase: str,
    worker: str,
    discord_id: str,
    event_revision: int,
) -> str:
    identity = {
        "campaign_id": campaign_id,
        "phase": phase,
        "worker": worker,
        "discord_user_id": discord_id,
        "event_revision": event_revision,
    }
    suffix = _sha256_bytes(_canonical_bytes(identity))[:24]
    return f"worker-tax-doc:{phase}:{suffix}"


def _validate_control(value: Any) -> dict[str, Any]:
    required = {
        "schema",
        "campaign_id",
        "tax_year",
        "active",
        "participants",
        "outbox",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise WorkerTaxIntakeError("control_schema_invalid")
    if value.get("schema") != CONTROL_SCHEMA:
        raise WorkerTaxIntakeError("control_schema_invalid")
    campaign_id = _valid_campaign_id(value.get("campaign_id"))
    if value.get("tax_year") != TAX_YEAR:
        raise WorkerTaxIntakeError("control_tax_year_invalid")
    if not isinstance(value.get("active"), bool):
        raise WorkerTaxIntakeError("control_active_invalid")

    participants = value.get("participants")
    if not isinstance(participants, list) or len(participants) > MAX_OUTBOX_EVENTS:
        raise WorkerTaxIntakeError("control_participants_invalid")
    normalized_participants: dict[str, bool] = {}
    for participant in participants:
        if not isinstance(participant, dict) or set(participant) != {
            "discord_user_id",
            "active",
        }:
            raise WorkerTaxIntakeError("control_participant_invalid")
        discord_id = _valid_discord_id(participant.get("discord_user_id"))
        if discord_id in normalized_participants:
            raise WorkerTaxIntakeError("control_participant_duplicate")
        if not isinstance(participant.get("active"), bool):
            raise WorkerTaxIntakeError("control_participant_invalid")
        normalized_participants[discord_id] = participant["active"]

    outbox = value.get("outbox")
    normalized_outbox: dict[str, Any] | None = None
    if outbox is not None:
        if not isinstance(outbox, dict) or set(outbox) != {
            "stage_relpath",
            "upload_state_relpath",
            "stage_manifest_sha256",
            "approved_dry_run_sha256",
            "send_allowed",
        }:
            raise WorkerTaxIntakeError("control_outbox_invalid")
        stage_relpath = outbox.get("stage_relpath")
        if not isinstance(stage_relpath, str):
            raise WorkerTaxIntakeError("control_outbox_path_invalid")
        path_parts = PurePosixPath(stage_relpath).parts
        if (
            not path_parts
            or PurePosixPath(stage_relpath).is_absolute()
            or any(
                part in {"", ".", ".."}
                or not SAFE_PATH_COMPONENT_PATTERN.fullmatch(part)
                for part in path_parts
            )
        ):
            raise WorkerTaxIntakeError("control_outbox_path_invalid")
        upload_state_relpath = outbox.get("upload_state_relpath")
        if upload_state_relpath is not None:
            if not isinstance(upload_state_relpath, str):
                raise WorkerTaxIntakeError("control_upload_state_path_invalid")
            upload_path_parts = PurePosixPath(upload_state_relpath).parts
            if (
                not upload_path_parts
                or PurePosixPath(upload_state_relpath).is_absolute()
                or any(
                    part in {"", ".", ".."}
                    or not SAFE_PATH_COMPONENT_PATTERN.fullmatch(part)
                    for part in upload_path_parts
                )
            ):
                raise WorkerTaxIntakeError("control_upload_state_path_invalid")
        if not isinstance(outbox.get("send_allowed"), bool):
            raise WorkerTaxIntakeError("control_outbox_send_gate_invalid")
        normalized_outbox = {
            "stage_relpath": stage_relpath,
            "upload_state_relpath": upload_state_relpath,
            "stage_manifest_sha256": _valid_sha256(
                outbox.get("stage_manifest_sha256")
            ),
            "approved_dry_run_sha256": _valid_sha256(
                outbox.get("approved_dry_run_sha256")
            ),
            "send_allowed": outbox["send_allowed"],
        }

    return {
        "schema": CONTROL_SCHEMA,
        "campaign_id": campaign_id,
        "tax_year": TAX_YEAR,
        "active": value["active"],
        "participants": normalized_participants,
        "outbox": normalized_outbox,
    }


def _validate_saved_responses(
    value: Any,
    *,
    campaign_id: str,
) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict) or set(value) != {
        "schema",
        "campaign_id",
        "tax_year",
        "responses",
        "upload_completed",
    }:
        raise WorkerTaxIntakeError("responses_schema_invalid")
    if (
        value.get("schema") != RESPONSE_SCHEMA
        or value.get("campaign_id") != campaign_id
        or value.get("tax_year") != TAX_YEAR
        or not isinstance(value.get("responses"), dict)
        or not isinstance(value.get("upload_completed"), dict)
    ):
        raise WorkerTaxIntakeError("responses_schema_invalid")
    result: dict[str, dict[str, Any]] = {}
    for raw_discord_id, raw_reply in value["responses"].items():
        discord_id = _valid_discord_id(raw_discord_id)
        if not isinstance(raw_reply, dict) or set(raw_reply) != SAFE_RESPONSE_FIELDS:
            raise WorkerTaxIntakeError("saved_response_invalid")
        language = raw_reply.get("preferred_language")
        classification = raw_reply.get("classification")
        outside = raw_reply.get("all_2025_services_physically_outside_us")
        if not isinstance(language, str) or _normalize_language(language) != language:
            raise WorkerTaxIntakeError("saved_response_invalid")
        if (
            not isinstance(classification, str)
            or classification not in CLASSIFICATIONS
            or not isinstance(outside, bool)
        ):
            raise WorkerTaxIntakeError("saved_response_invalid")
        result[discord_id] = {
            "preferred_language": language,
            "classification": classification,
            "all_2025_services_physically_outside_us": outside,
        }
    for raw_discord_id, completed in value["upload_completed"].items():
        discord_id = _valid_discord_id(raw_discord_id)
        if completed is not True or discord_id not in result:
            raise WorkerTaxIntakeError("saved_completion_invalid")
    return result


def _empty_responses(campaign_id: str) -> dict[str, Any]:
    return {
        "schema": RESPONSE_SCHEMA,
        "campaign_id": campaign_id,
        "tax_year": TAX_YEAR,
        "responses": {},
        "upload_completed": {},
    }


def _empty_receipts() -> dict[str, Any]:
    return {"schema": RECEIPT_SCHEMA, "batches": {}}


def _empty_quarantine(campaign_id: str) -> dict[str, Any]:
    return {
        "schema": QUARANTINE_SCHEMA,
        "campaign_id": campaign_id,
        "tax_year": TAX_YEAR,
        "discord_user_ids": [],
    }


def _validate_quarantine(value: Any, *, campaign_id: str) -> set[str]:
    if not isinstance(value, dict) or set(value) != {
        "schema",
        "campaign_id",
        "tax_year",
        "discord_user_ids",
    }:
        raise WorkerTaxIntakeError("quarantine_schema_invalid")
    raw_ids = value.get("discord_user_ids")
    if (
        value.get("schema") != QUARANTINE_SCHEMA
        or value.get("campaign_id") != campaign_id
        or value.get("tax_year") != TAX_YEAR
        or not isinstance(raw_ids, list)
    ):
        raise WorkerTaxIntakeError("quarantine_schema_invalid")
    ids = [_valid_discord_id(value) for value in raw_ids]
    if ids != sorted(set(ids)):
        raise WorkerTaxIntakeError("quarantine_ids_invalid")
    return set(ids)


def _validate_receipts(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema", "batches"}:
        raise WorkerTaxIntakeError("receipts_schema_invalid")
    if value.get("schema") != RECEIPT_SCHEMA or not isinstance(value.get("batches"), dict):
        raise WorkerTaxIntakeError("receipts_schema_invalid")
    seen_event_ids: set[str] = set()
    for batch_sha, batch in value["batches"].items():
        _valid_sha256(batch_sha)
        if not isinstance(batch, dict) or set(batch) != {
            "approved_dry_run_sha256",
            "events",
        }:
            raise WorkerTaxIntakeError("receipt_batch_invalid")
        _valid_sha256(batch.get("approved_dry_run_sha256"))
        if not isinstance(batch.get("events"), dict):
            raise WorkerTaxIntakeError("receipt_events_invalid")
        for event_id, receipt in batch["events"].items():
            if not EVENT_ID_PATTERN.fullmatch(event_id) or not isinstance(receipt, dict):
                raise WorkerTaxIntakeError("receipt_event_invalid")
            if event_id in seen_event_ids:
                raise WorkerTaxIntakeError("receipt_event_duplicate_across_batches")
            seen_event_ids.add(event_id)
            required = {
                "status",
                "recipient_discord_id",
                "candidate_sha256",
                "message_sha256",
                "response_sha256",
                "discord_message_id",
            }
            if set(receipt) != required:
                raise WorkerTaxIntakeError("receipt_event_invalid")
            receipt_status = receipt.get("status")
            if not isinstance(receipt_status, str) or receipt_status not in {
                "claimed",
                "sent",
                "delivery_unknown",
                "not_sent_forbidden",
                "not_sent_gate_revoked",
                "not_sent_recipient_unavailable",
            }:
                raise WorkerTaxIntakeError("receipt_status_invalid")
            _valid_discord_id(receipt.get("recipient_discord_id"))
            _valid_sha256(receipt.get("candidate_sha256"))
            _valid_sha256(receipt.get("message_sha256"))
            response_sha256 = receipt.get("response_sha256")
            if response_sha256 is not None:
                _valid_sha256(response_sha256)
            message_id = receipt.get("discord_message_id")
            if message_id is not None:
                _valid_discord_id(message_id)
            event_phase = event_id.split(":", 2)[1]
            if (
                (receipt_status == "sent") != (message_id is not None)
                or (event_phase == "upload") != (response_sha256 is not None)
            ):
                raise WorkerTaxIntakeError("receipt_proof_invalid")
    return value


def _required_from_environment() -> bool:
    raw = os.environ.get(REQUIRED_ENV, "").strip().casefold()
    if raw in {"", "0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    raise WorkerTaxIntakeError("required_environment_flag_invalid")


def _allowed_mentions_none() -> Any:
    # Imported lazily so the privacy/parser unit tests do not require discord.py.
    from discord import AllowedMentions

    return AllowedMentions.none()


class WorkerTaxIntakeBridge:
    """Intercept enrolled Bob DMs and deliver explicitly approved candidates."""

    def __init__(
        self,
        *,
        state_dir: Path | None,
        logger: logging.Logger,
        allowed_mentions_factory: Callable[[], Any] = _allowed_mentions_none,
    ):
        self.state_dir = state_dir.resolve() if state_dir is not None else None
        self.logger = logger
        self.allowed_mentions_factory = allowed_mentions_factory
        self._state_lock = asyncio.Lock()
        self._outbox_lock = asyncio.Lock()

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "WorkerTaxIntakeBridge":
        required = _required_from_environment()
        configured = os.environ.get(STATE_DIR_ENV, "").strip()
        if not configured:
            if required:
                raise WorkerTaxIntakeError("required_state_directory_missing")
            return cls(state_dir=None, logger=logger)
        candidate = Path(configured)
        if not candidate.is_absolute():
            raise WorkerTaxIntakeError("state_directory_must_be_absolute")
        resolved = candidate.resolve()
        production_root = PRODUCTION_STATE_ROOT.resolve()
        if resolved == production_root or production_root not in resolved.parents:
            raise WorkerTaxIntakeError("state_directory_outside_private_root")
        return cls(state_dir=resolved, logger=logger)

    @property
    def enabled(self) -> bool:
        return self.state_dir is not None

    @property
    def control_path(self) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        return self.state_dir / CONTROL_FILENAME

    @property
    def responses_path(self) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        return self.state_dir / RESPONSES_FILENAME

    @property
    def receipts_path(self) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        return self.state_dir / RECEIPTS_FILENAME

    @property
    def quarantine_path(self) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        return self.state_dir / QUARANTINE_FILENAME

    @property
    def process_lock_path(self) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        return self.state_dir / PROCESS_LOCK_FILENAME

    @contextmanager
    def _exclusive_process_lock(self):
        """Serialize state/control operations across accidental second processes."""

        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        _assert_private_directory(self.state_dir)
        flags = (
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            descriptor = os.open(self.process_lock_path, flags, 0o600)
        except OSError as error:
            raise WorkerTaxIntakeError("process_lock_unavailable") from error
        try:
            lock_stat = os.fstat(descriptor)
            if (
                not stat.S_ISREG(lock_stat.st_mode)
                or lock_stat.st_uid != os.geteuid()
                or lock_stat.st_nlink != 1
            ):
                raise WorkerTaxIntakeError("process_lock_invalid")
            os.fchmod(descriptor, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise WorkerTaxIntakeError("process_lock_busy") from error
            yield
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def _load_control(self) -> tuple[dict[str, Any], str]:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        _assert_private_directory(self.state_dir)
        raw, control_sha256 = _read_private_json_with_sha256(self.control_path)
        control = _validate_control(raw)
        return control, control_sha256

    def _load_quarantine(self, campaign_id: str) -> set[str]:
        if self.quarantine_path.exists():
            return _validate_quarantine(
                _read_private_json(self.quarantine_path),
                campaign_id=campaign_id,
            )
        return set()

    def _enroll_quarantine(
        self,
        campaign_id: str,
        discord_ids: set[str],
    ) -> set[str]:
        enrolled = self._load_quarantine(campaign_id)
        updated = enrolled | {_valid_discord_id(value) for value in discord_ids}
        if updated != enrolled or not self.quarantine_path.exists():
            payload = _empty_quarantine(campaign_id)
            payload["discord_user_ids"] = sorted(updated)
            _atomic_private_json(self.quarantine_path, payload)
        return updated

    def _load_response_state(
        self,
        campaign_id: str,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        if self.responses_path.exists():
            raw_state = _read_private_json(self.responses_path)
            responses = _validate_saved_responses(
                raw_state,
                campaign_id=campaign_id,
            )
            return raw_state, responses
        state = _empty_responses(campaign_id)
        return state, {}

    def _durable_quarantine_ids(
        self,
        control: Mapping[str, Any],
    ) -> set[str]:
        """Union immutable enrollment evidence without retaining message content."""

        ids = set(control["participants"])
        ids.update(self._load_quarantine(control["campaign_id"]))
        if self.responses_path.exists():
            _state, responses = self._load_response_state(control["campaign_id"])
            ids.update(responses)
        if self.receipts_path.exists():
            receipts = self._load_receipts()
            for batch in receipts["batches"].values():
                ids.update(
                    receipt["recipient_discord_id"]
                    for receipt in batch["events"].values()
                )
        return ids

    async def _safe_channel_send(self, channel: Any, content: str) -> None:
        try:
            result = channel.send(
                content,
                allowed_mentions=self.allowed_mentions_factory(),
            )
            if inspect.isawaitable(result):
                await result
        except Exception:
            self.logger.warning("Bob worker-tax safe response delivery failed.")

    def _recipient_has_sent_upload_event(
        self,
        discord_id: str,
        response: Mapping[str, Any],
    ) -> bool:
        if not self.receipts_path.exists():
            return False
        expected_response_sha256 = _sha256_bytes(_canonical_bytes(response))
        receipts = self._load_receipts()
        for batch in receipts["batches"].values():
            for event_id, receipt in batch["events"].items():
                if (
                    event_id.startswith("worker-tax-doc:upload:")
                    and receipt["recipient_discord_id"] == discord_id
                    and receipt["status"] == "sent"
                    and receipt["response_sha256"] == expected_response_sha256
                ):
                    return True
        return False

    async def handle_dm(self, message: Any) -> bool:
        """Return true when this DM must never reach Bob's general pipeline."""

        if not self.enabled:
            return False
        try:
            discord_id = _valid_discord_id(getattr(message.author, "id", None))
        except WorkerTaxIntakeError:
            return False

        outgoing: str | None = None
        log_outcome = ""
        route_name: str | None = None
        async with self._state_lock:
            try:
                with self._exclusive_process_lock():
                    control, _control_sha = self._load_control()
                    quarantine = self._durable_quarantine_ids(control)
                    quarantine = self._enroll_quarantine(
                        control["campaign_id"], quarantine
                    )
                    if discord_id not in quarantine:
                        return False

                    # Inspect presence only. Never inspect attachment names, URLs,
                    # or bytes. Enrollment was persisted before this event.
                    if bool(getattr(message, "attachments", ())):
                        outgoing = ATTACHMENT_REMINDER
                        log_outcome = "attachment_rejected"
                    else:
                        state, responses = self._load_response_state(
                            control["campaign_id"]
                        )
                        raw_content = getattr(message, "content", None)
                        command_payload = parse_tax_command(raw_content)
                        command_used = command_payload is not None
                        candidate_content = (
                            command_payload if command_used else raw_content
                        )
                        completion_accepted = False
                        reply: SafeReply | None = None

                        if command_used and not candidate_content:
                            if discord_id in responses:
                                outgoing = TAX_COMMAND_STATUS_RECORDED
                                log_outcome = "tax_command_status"
                            else:
                                outgoing = TAX_COMMAND_HELP
                                log_outcome = "tax_command_help"
                        else:
                            try:
                                completion_accepted = parse_upload_completion(
                                    candidate_content
                                )
                            except WorkerTaxIntakeError:
                                completion_accepted = False
                            if completion_accepted and discord_id not in responses:
                                outgoing = MALFORMED_REMINDER
                                log_outcome = "completion_without_response_discarded"

                        if outgoing is None and not completion_accepted:
                            try:
                                reply = parse_strict_reply(candidate_content)
                            except WorkerTaxIntakeError:
                                reply = None

                        if outgoing is not None:
                            pass
                        elif completion_accepted:
                            current_response = responses[discord_id]
                            current_route = route_for_reply(
                                SafeReply(
                                    current_response["preferred_language"],
                                    current_response["classification"],
                                    current_response[
                                        "all_2025_services_physically_outside_us"
                                    ],
                                )
                            )
                            if current_route.requires_manual_review:
                                outgoing = POST_CLASSIFICATION_ESCALATION
                                log_outcome = "manual_completion_discarded"
                            elif not self._recipient_has_sent_upload_event(
                                discord_id,
                                current_response,
                            ):
                                outgoing = POST_CLASSIFICATION_ESCALATION
                                log_outcome = "premature_completion_discarded"
                            else:
                                state["upload_completed"][discord_id] = True
                                _atomic_private_json(self.responses_path, state)
                                outgoing = UPLOAD_COMPLETION_ACKNOWLEDGEMENT
                                log_outcome = "completion_stored"
                        elif reply is None:
                            if command_used:
                                outgoing = MALFORMED_REMINDER
                                log_outcome = "malformed_tax_command_discarded"
                            elif looks_like_sensitive_tax_text(raw_content):
                                outgoing = TAX_COMMAND_REQUIRED_REMINDER
                                log_outcome = "likely_tax_text_discarded"
                            else:
                                self.logger.info(
                                    "Bob worker-tax boundary released ordinary DM "
                                    "user_id=%s.",
                                    discord_id,
                                )
                                return False
                        else:
                                responses[discord_id] = reply.as_dict()
                                state["responses"] = responses
                                state["upload_completed"].pop(discord_id, None)
                                _atomic_private_json(self.responses_path, state)
                                route = route_for_reply(reply)
                                route_name = route.form or "manual_review"
                                log_outcome = "structured_reply_stored"
                                if route.form == "w9":
                                    outgoing = (
                                        "Thank you. Your three non-sensitive answers "
                                        "were recorded. A U.S. person is routed to Form "
                                        "W-9 regardless of service location. Do not send "
                                        "the form or any sensitive information in "
                                        "Discord; Atlas will provide the private upload "
                                        "step separately."
                                    )
                                elif route.form == "w8ben":
                                    outgoing = (
                                        "Thank you. Your three non-sensitive answers "
                                        "were recorded. A foreign individual whose 2025 "
                                        "Atlas services were all performed outside the "
                                        "United States is routed to Form W-8BEN. Do not "
                                        "send the form or any sensitive information in "
                                        "Discord; Atlas will provide the private upload "
                                        "step separately."
                                    )
                                else:
                                    outgoing = (
                                        "Thank you. Your three non-sensitive answers "
                                        "were recorded and routed for human review before "
                                        "Atlas chooses any form. Bob will not select "
                                        "W-8BEN-E automatically. Do not send a form or "
                                        "sensitive information in Discord."
                                    )
            except (WorkerTaxIntakeError, OSError):
                # The enabled privacy state cannot be trusted. Never fall through.
                self.logger.error("Bob worker-tax intake blocked: state_invalid.")
                outgoing = TEMPORARILY_UNAVAILABLE
                log_outcome = "state_invalid"

        if log_outcome == "structured_reply_stored":
            self.logger.info(
                "Bob worker-tax structured reply stored user_id=%s route=%s.",
                discord_id,
                route_name,
            )
        else:
            self.logger.info(
                "Bob worker-tax DM quarantined user_id=%s outcome=%s.",
                discord_id,
                log_outcome,
            )
        if outgoing is not None:
            await self._safe_channel_send(message.channel, outgoing)
        return True

    @staticmethod
    def _validate_box_upload_url(value: Any) -> str:
        if not isinstance(value, str):
            raise WorkerTaxIntakeError("box_upload_url_invalid")
        url = value.strip()
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as error:
            raise WorkerTaxIntakeError("box_upload_url_invalid") from error
        if (
            parts.scheme.casefold() != "https"
            or (parts.hostname or "").casefold() != "atlas3dss.app.box.com"
            or parts.username
            or parts.password
            or port
            or parts.query
            or parts.fragment
            or not BOX_UPLOAD_PATH_PATTERN.fullmatch(parts.path)
        ):
            raise WorkerTaxIntakeError("box_upload_url_invalid")
        return f"https://atlas3dss.app.box.com{parts.path}"

    @staticmethod
    def _extract_candidate_urls(message: str) -> list[str]:
        return [
            match.group(0).rstrip(".,;:!?)]}'\"")
            for match in URL_PATTERN.finditer(message)
        ]

    @staticmethod
    def _normalized_official_url(value: str) -> str:
        try:
            parts = urlsplit(value)
            port = parts.port
        except ValueError as error:
            raise WorkerTaxIntakeError("official_url_invalid") from error
        if (
            parts.scheme.casefold() != "https"
            or (parts.hostname or "").casefold() != "www.irs.gov"
            or parts.username
            or parts.password
            or port
            or parts.query
            or parts.fragment
        ):
            raise WorkerTaxIntakeError("official_url_invalid")
        return f"https://www.irs.gov{parts.path}"

    def _resolve_private_file(
        self,
        relpath: str,
    ) -> Path:
        if self.state_dir is None:
            raise WorkerTaxIntakeError("bridge_disabled")
        path = self.state_dir.joinpath(*PurePosixPath(relpath).parts).resolve()
        if self.state_dir not in path.parents:
            raise WorkerTaxIntakeError("private_file_outside_state_directory")
        current = path.parent
        while True:
            _assert_private_directory(current)
            if current == self.state_dir:
                break
            current = current.parent
        return path

    def _load_upload_state(
        self,
        control: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        outbox = control.get("outbox")
        relpath = outbox.get("upload_state_relpath") if outbox else None
        if not isinstance(relpath, str):
            raise WorkerTaxIntakeError("upload_state_not_configured")
        state = _read_private_json(self._resolve_private_file(relpath))
        if not isinstance(state, dict) or set(state) != {
            "schema",
            "campaign_id",
            "tax_year",
            "workers",
        }:
            raise WorkerTaxIntakeError("upload_state_schema_invalid")
        if (
            state.get("schema") != UPLOAD_STATE_SCHEMA
            or state.get("campaign_id") != control["campaign_id"]
            or state.get("tax_year") != TAX_YEAR
            or not isinstance(state.get("workers"), list)
        ):
            raise WorkerTaxIntakeError("upload_state_schema_invalid")
        result: dict[str, dict[str, Any]] = {}
        seen_urls: set[str] = set()
        allowed_worker_fields = {
            "worker",
            "discord_user_id",
            "preferred_language",
            "classification",
            "all_2025_services_physically_outside_us",
            "provisioned_form",
            "box_upload_url",
        }
        for worker in state["workers"]:
            if not isinstance(worker, dict) or set(worker) != allowed_worker_fields:
                raise WorkerTaxIntakeError("upload_state_worker_invalid")
            discord_id = _valid_discord_id(worker.get("discord_user_id"))
            if discord_id in result:
                raise WorkerTaxIntakeError("upload_state_worker_duplicate")
            worker_name = worker.get("worker")
            if (
                not isinstance(worker_name, str)
                or not worker_name.strip()
                or len(worker_name) > 128
                or any(ord(character) < 32 for character in worker_name)
            ):
                raise WorkerTaxIntakeError("upload_state_worker_name_invalid")
            language = worker.get("preferred_language")
            classification = worker.get("classification")
            outside = worker.get("all_2025_services_physically_outside_us")
            if not isinstance(language, str):
                raise WorkerTaxIntakeError("upload_state_response_invalid")
            canonical_language = _normalize_language(language)
            if (
                not isinstance(classification, str)
                or classification not in CLASSIFICATIONS
                or not isinstance(outside, bool)
            ):
                raise WorkerTaxIntakeError("upload_state_response_invalid")
            route = route_for_reply(
                SafeReply(canonical_language, classification, outside)
            )
            provisioned_form = worker.get("provisioned_form")
            box_url: str | None = None
            if route.requires_manual_review:
                if (
                    provisioned_form not in (None, "")
                    or worker.get("box_upload_url") not in (None, "")
                ):
                    raise WorkerTaxIntakeError("upload_state_manual_url_forbidden")
            else:
                if provisioned_form != route.form:
                    raise WorkerTaxIntakeError(
                        "upload_state_provisioned_form_mismatch"
                    )
                box_url = self._validate_box_upload_url(worker.get("box_upload_url"))
                if box_url in seen_urls:
                    raise WorkerTaxIntakeError("upload_state_box_url_duplicate")
                seen_urls.add(box_url)
            result[discord_id] = {
                "worker": worker_name,
                "preferred_language": canonical_language,
                "classification": classification,
                "all_2025_services_physically_outside_us": outside,
                "provisioned_form": provisioned_form or None,
                "box_upload_url": box_url,
                "box_upload_url_sha256": (
                    _sha256_bytes(box_url.encode("utf-8")) if box_url else None
                ),
            }
        return result

    def _validate_message_urls(
        self,
        message: str,
        *,
        route: TaxRoute | None,
        upload_state: Mapping[str, Any] | None,
    ) -> None:
        urls = self._extract_candidate_urls(message)
        if route is None or route.requires_manual_review:
            if urls:
                raise WorkerTaxIntakeError("candidate_urls_forbidden")
            return
        expected_url_count = 3
        expected_certificate: str | None = None
        if route.form == "w8ben":
            if SERVICE_LOCATION_CERTIFICATION_URL is None:
                raise WorkerTaxIntakeError(
                    "service_location_certification_not_configured"
                )
            expected_certificate = SERVICE_LOCATION_CERTIFICATION_URL
            expected_url_count = 4
        if upload_state is None or len(urls) != expected_url_count:
            raise WorkerTaxIntakeError("candidate_url_count_invalid")
        expected_official = {
            self._normalized_official_url(value)
            for value in OFFICIAL_FORM_URLS[route.form]
        }
        observed_official: list[str] = []
        observed_box: list[str] = []
        observed_certificate: list[str] = []
        for url in urls:
            try:
                parts = urlsplit(url)
                _port = parts.port
            except ValueError as error:
                raise WorkerTaxIntakeError("candidate_url_invalid") from error
            hostname = (parts.hostname or "").casefold()
            if hostname == "www.irs.gov":
                observed_official.append(self._normalized_official_url(url))
            elif hostname == "atlas3dss.app.box.com":
                observed_box.append(self._validate_box_upload_url(url))
            elif expected_certificate is not None and url == expected_certificate:
                observed_certificate.append(url)
            else:
                raise WorkerTaxIntakeError("candidate_unapproved_url")
        if (
            len(observed_official) != 2
            or set(observed_official) != expected_official
            or len(observed_box) != 1
            or len(observed_certificate) != (1 if expected_certificate else 0)
        ):
            raise WorkerTaxIntakeError("candidate_route_urls_invalid")
        box_url = observed_box[0]
        if (
            box_url != upload_state.get("box_upload_url")
            or _sha256_bytes(box_url.encode("utf-8"))
            != upload_state.get("box_upload_url_sha256")
        ):
            raise WorkerTaxIntakeError("candidate_box_url_binding_invalid")

    def _resolve_stage_directory(self, control: Mapping[str, Any]) -> Path:
        if self.state_dir is None or control.get("outbox") is None:
            raise WorkerTaxIntakeError("outbox_not_configured")
        stage = self.state_dir.joinpath(*PurePosixPath(
            control["outbox"]["stage_relpath"]
        ).parts)
        resolved = stage.resolve()
        if self.state_dir != resolved and self.state_dir not in resolved.parents:
            raise WorkerTaxIntakeError("outbox_outside_state_directory")
        current = resolved
        while True:
            _assert_private_directory(current)
            if current == self.state_dir:
                break
            current = current.parent
        return resolved

    def _load_stage(self, control: Mapping[str, Any]) -> list[dict[str, Any]]:
        outbox = control.get("outbox")
        if outbox is None:
            return []
        stage_dir = self._resolve_stage_directory(control)
        manifest_path = stage_dir / "stage.manifest.json"
        manifest, manifest_sha256 = _read_private_json_with_sha256(manifest_path)
        if manifest_sha256 != outbox["stage_manifest_sha256"]:
            raise WorkerTaxIntakeError("stage_manifest_digest_mismatch")
        required_manifest_fields = {
            "schema",
            "status",
            "send_allowed",
            "delivery_performed",
            "approved_dry_run_sha256",
            "campaign_id",
            "tax_year",
            "phase",
            "events",
            "next_gate",
        }
        if not isinstance(manifest, dict) or set(manifest) != required_manifest_fields:
            raise WorkerTaxIntakeError("stage_manifest_invalid")
        if (
            manifest.get("schema") != STAGE_SCHEMA
            or manifest.get("status") != "local_candidates_only"
            or manifest.get("send_allowed") is not False
            or manifest.get("delivery_performed") is not False
            or manifest.get("campaign_id") != control["campaign_id"]
            or manifest.get("tax_year") != TAX_YEAR
            or not isinstance(manifest.get("phase"), str)
            or manifest.get("phase") not in {"intake", "upload"}
            or manifest.get("approved_dry_run_sha256")
            != outbox["approved_dry_run_sha256"]
            or not isinstance(manifest.get("events"), list)
            or not 1 <= len(manifest["events"]) <= MAX_OUTBOX_EVENTS
        ):
            raise WorkerTaxIntakeError("stage_manifest_invalid")

        responses: dict[str, dict[str, Any]] = {}
        upload_state: dict[str, dict[str, Any]] = {}
        if manifest["phase"] == "upload":
            if not self.responses_path.exists():
                raise WorkerTaxIntakeError("upload_responses_missing")
            _response_state, responses = self._load_response_state(
                control["campaign_id"]
            )
            upload_state = self._load_upload_state(control)
        elif outbox.get("upload_state_relpath") is not None:
            raise WorkerTaxIntakeError("intake_upload_state_forbidden")

        candidates: list[dict[str, Any]] = []
        seen_event_ids: set[str] = set()
        seen_recipients: set[str] = set()
        for manifest_event in manifest["events"]:
            if not isinstance(manifest_event, dict) or set(manifest_event) != {
                "event_id",
                "file",
                "sha256",
            }:
                raise WorkerTaxIntakeError("stage_event_invalid")
            event_id = manifest_event.get("event_id")
            filename = manifest_event.get("file")
            candidate_sha = _valid_sha256(manifest_event.get("sha256"))
            if (
                not isinstance(event_id, str)
                or not EVENT_ID_PATTERN.fullmatch(event_id)
                or not isinstance(filename, str)
                or not CANDIDATE_FILENAME_PATTERN.fullmatch(filename)
                or filename != f"{event_id.rsplit(':', 1)[-1]}.candidate.json"
                or event_id in seen_event_ids
            ):
                raise WorkerTaxIntakeError("stage_event_invalid")
            candidate_path = stage_dir / filename
            candidate, observed_candidate_sha = _read_private_json_with_sha256(
                candidate_path
            )
            if observed_candidate_sha != candidate_sha:
                raise WorkerTaxIntakeError("candidate_digest_mismatch")
            normalized = self._validate_candidate(
                candidate,
                control=control,
                manifest_phase=manifest["phase"],
                approved_dry_run_sha256=outbox["approved_dry_run_sha256"],
                candidate_sha256=candidate_sha,
                responses=responses,
                upload_state_by_recipient=upload_state,
            )
            if normalized["event_id"] != event_id:
                raise WorkerTaxIntakeError("candidate_event_id_mismatch")
            recipient = normalized["recipient_discord_id"]
            if recipient in seen_recipients:
                raise WorkerTaxIntakeError("stage_recipient_duplicate")
            seen_event_ids.add(event_id)
            seen_recipients.add(recipient)
            candidates.append(normalized)
        return sorted(candidates, key=lambda item: item["event_id"])

    def _validate_candidate(
        self,
        value: Any,
        *,
        control: Mapping[str, Any],
        manifest_phase: str,
        approved_dry_run_sha256: str,
        candidate_sha256: str,
        responses: Mapping[str, Mapping[str, Any]],
        upload_state_by_recipient: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        allowed_fields = {
            "schema",
            "event_id",
            "event_revision",
            "status",
            "send_allowed",
            "delivery_performed",
            "purpose",
            "campaign_id",
            "tax_year",
            "phase",
            "worker",
            "recipient_discord_id",
            "preferred_language",
            "classification",
            "all_services_physically_outside_us",
            "requires_manual_tax_review",
            "message",
            "message_sha256",
            "official_form_urls",
            "discord_reply_contract",
            "approved_dry_run_sha256",
        }
        if not isinstance(value, dict) or set(value) != allowed_fields:
            raise WorkerTaxIntakeError("candidate_schema_invalid")
        event_id = value.get("event_id")
        event_revision = value.get("event_revision")
        phase = value.get("phase")
        if (
            value.get("schema") != EVENT_SCHEMA
            or not isinstance(event_id, str)
            or not EVENT_ID_PATTERN.fullmatch(event_id)
            or isinstance(event_revision, bool)
            or not isinstance(event_revision, int)
            or not 1 <= event_revision <= 999
            or phase != manifest_phase
            or event_id.split(":", 2)[1] != phase
            or value.get("status") != "candidate_not_authorized"
            or value.get("send_allowed") is not False
            or value.get("delivery_performed") is not False
            or value.get("campaign_id") != control["campaign_id"]
            or value.get("tax_year") != TAX_YEAR
            or value.get("approved_dry_run_sha256") != approved_dry_run_sha256
        ):
            raise WorkerTaxIntakeError("candidate_invalid")
        expected_purpose = (
            "worker_tax_document_intake"
            if phase == "intake"
            else "worker_tax_document_upload"
        )
        if value.get("purpose") != expected_purpose:
            raise WorkerTaxIntakeError("candidate_purpose_invalid")
        worker = value.get("worker")
        if (
            not isinstance(worker, str)
            or not worker.strip()
            or len(worker) > 128
            or any(ord(character) < 32 for character in worker)
        ):
            raise WorkerTaxIntakeError("candidate_worker_invalid")
        recipient = _valid_discord_id(value.get("recipient_discord_id"))
        if event_id != _expected_event_id(
            control["campaign_id"],
            phase,
            worker,
            recipient,
            event_revision,
        ):
            raise WorkerTaxIntakeError("candidate_event_identity_invalid")
        if not control["participants"].get(recipient, False):
            raise WorkerTaxIntakeError("candidate_recipient_not_active")
        message = value.get("message")
        if (
            not isinstance(message, str)
            or not message
            or len(message) > MAX_DISCORD_MESSAGE_CHARACTERS
            or _sha256_bytes(message.encode("utf-8")) != value.get("message_sha256")
            or any(pattern.search(message) for pattern in LIKELY_TAX_IDENTIFIER_PATTERNS)
        ):
            raise WorkerTaxIntakeError("candidate_message_invalid")
        _valid_sha256(value.get("message_sha256"))

        preferred_language = value.get("preferred_language")
        classification = value.get("classification")
        outside = value.get("all_services_physically_outside_us")
        manual_review = value.get("requires_manual_tax_review")
        official_urls = value.get("official_form_urls")
        if not isinstance(manual_review, bool) or not isinstance(official_urls, list):
            raise WorkerTaxIntakeError("candidate_route_invalid")

        if phase == "intake":
            if (
                preferred_language is not None
                or classification is not None
                or outside is not None
                or manual_review
                or official_urls
            ):
                raise WorkerTaxIntakeError("candidate_intake_route_invalid")
            self._validate_message_urls(message, route=None, upload_state=None)
            expected_completion_reply = False
            response_sha256 = None
        else:
            if (
                not isinstance(preferred_language, str)
                or _normalize_language(preferred_language) != preferred_language
                or not isinstance(classification, str)
                or classification not in CLASSIFICATIONS
                or not isinstance(outside, bool)
            ):
                raise WorkerTaxIntakeError("candidate_upload_route_invalid")
            route = route_for_reply(
                SafeReply(preferred_language, classification, outside)
            )
            expected_response = responses.get(recipient)
            if expected_response != {
                "preferred_language": preferred_language,
                "classification": classification,
                "all_2025_services_physically_outside_us": outside,
            }:
                raise WorkerTaxIntakeError("candidate_response_binding_invalid")
            response_sha256 = _sha256_bytes(_canonical_bytes(expected_response))
            recipient_upload_state = upload_state_by_recipient.get(recipient)
            if recipient_upload_state is None or any(
                recipient_upload_state.get(field) != expected_response[field]
                for field in SAFE_RESPONSE_FIELDS
            ):
                raise WorkerTaxIntakeError("candidate_upload_state_binding_invalid")
            if recipient_upload_state.get("worker") != worker:
                raise WorkerTaxIntakeError("candidate_worker_binding_invalid")
            if recipient_upload_state.get("provisioned_form") != route.form:
                raise WorkerTaxIntakeError(
                    "candidate_provisioned_form_binding_invalid"
                )
            if manual_review != route.requires_manual_review:
                raise WorkerTaxIntakeError("candidate_upload_route_invalid")
            expected_urls = OFFICIAL_FORM_URLS.get(route.form, [])
            if official_urls != expected_urls:
                raise WorkerTaxIntakeError("candidate_official_form_invalid")
            self._validate_message_urls(
                message,
                route=route,
                upload_state=recipient_upload_state,
            )
            expected_completion_reply = not manual_review

        reply_contract = value.get("discord_reply_contract")
        if phase == "intake":
            expected_fields = sorted(SAFE_RESPONSE_FIELDS)
        elif expected_completion_reply:
            expected_fields = [UPLOAD_COMPLETION_FIELD]
        else:
            expected_fields = []
        if reply_contract != {
            "attachments_allowed": False,
            "raw_message_storage_allowed": False,
            "sensitive_data_allowed": False,
            "accepted_structured_fields": expected_fields,
            "allowed_upload_completion_reply": expected_completion_reply,
        }:
            raise WorkerTaxIntakeError("candidate_reply_contract_invalid")

        return {
            "event_id": event_id,
            "recipient_discord_id": recipient,
            "message": message,
            "message_sha256": value["message_sha256"],
            "candidate_sha256": candidate_sha256,
            "response_sha256": response_sha256,
        }

    def _load_receipts(self) -> dict[str, Any]:
        if self.receipts_path.exists():
            return _validate_receipts(_read_private_json(self.receipts_path))
        return _empty_receipts()

    @staticmethod
    def _find_receipt(
        receipts: Mapping[str, Any],
        event_id: str,
    ) -> tuple[str, Mapping[str, Any]] | None:
        found: tuple[str, Mapping[str, Any]] | None = None
        for batch_sha, batch in receipts["batches"].items():
            receipt = batch["events"].get(event_id)
            if receipt is None:
                continue
            if found is not None:
                raise WorkerTaxIntakeError(
                    "receipt_event_duplicate_across_batches"
                )
            found = (batch_sha, receipt)
        return found

    async def _write_receipt_status(
        self,
        *,
        manifest_sha256: str,
        approved_sha256: str,
        candidate: Mapping[str, Any],
        status: str,
        discord_message_id: str | None,
    ) -> None:
        async with self._state_lock:
            receipts = await asyncio.to_thread(self._load_receipts)
            batch = receipts["batches"].setdefault(
                manifest_sha256,
                {
                    "approved_dry_run_sha256": approved_sha256,
                    "events": {},
                },
            )
            if batch["approved_dry_run_sha256"] != approved_sha256:
                raise WorkerTaxIntakeError("receipt_approval_mismatch")
            existing = self._find_receipt(receipts, candidate["event_id"])
            if existing is not None and existing[0] != manifest_sha256:
                raise WorkerTaxIntakeError("logical_event_already_receipted")
            batch["events"][candidate["event_id"]] = {
                "status": status,
                "recipient_discord_id": candidate["recipient_discord_id"],
                "candidate_sha256": candidate["candidate_sha256"],
                "message_sha256": candidate["message_sha256"],
                "response_sha256": candidate["response_sha256"],
                "discord_message_id": discord_message_id,
            }
            await asyncio.to_thread(_atomic_private_json, self.receipts_path, receipts)

    async def _receipt_status(
        self,
        event_id: str,
    ) -> str | None:
        async with self._state_lock:
            receipts = await asyncio.to_thread(self._load_receipts)
            found = self._find_receipt(receipts, event_id)
            return found[1].get("status") if found else None

    async def _reclassify_abandoned_claims(
        self,
    ) -> int:
        async with self._state_lock:
            receipts = await asyncio.to_thread(self._load_receipts)
            changed = 0
            for batch in receipts["batches"].values():
                for receipt in batch["events"].values():
                    if receipt["status"] == "claimed":
                        receipt["status"] = "delivery_unknown"
                        changed += 1
            if changed:
                await asyncio.to_thread(
                    _atomic_private_json, self.receipts_path, receipts
                )
            return changed

    async def send_approved_outbox(self, bob_client: Any) -> OutboxSummary:
        """Deliver an explicitly approved immutable stage exactly once or fail closed."""

        if not self.enabled:
            return OutboxSummary(enabled=False, authorized=False)
        async with self._outbox_lock:
            try:
                with self._exclusive_process_lock():
                    return await self._send_approved_outbox_locked(bob_client)
            except (WorkerTaxIntakeError, OSError):
                self.logger.error("Bob worker-tax outbox blocked: validation_failed.")
                return OutboxSummary(enabled=True, authorized=False, blocked=1)

    async def _control_still_authorizes(
        self,
        *,
        expected_control_sha256: str,
        expected_outbox: Mapping[str, Any],
    ) -> bool:
        try:
            current_control, current_sha = await asyncio.to_thread(
                self._load_control
            )
        except WorkerTaxIntakeError:
            return False
        return bool(
            current_sha == expected_control_sha256
            and current_control.get("outbox") == expected_outbox
            and current_control.get("active") is True
            and current_control["outbox"].get("send_allowed") is True
        )

    async def _send_approved_outbox_locked(self, bob_client: Any) -> OutboxSummary:
        control, control_sha256 = await asyncio.to_thread(self._load_control)
        # Seeing a participant in a campaign is itself durable enrollment. This
        # happens before either activation gate so a later control rollback,
        # participant removal, or disabled send gate can never route that
        # participant back through Bob's general history/LLM pipeline.
        await asyncio.to_thread(
            self._enroll_quarantine,
            control["campaign_id"],
            set(control["participants"]),
        )
        # Recovery is independent of the current send gate. A crash-left claim
        # becomes terminal/ambiguous on the very next ready event even when the
        # operator has already revoked or disabled delivery.
        recovered_claims = await self._reclassify_abandoned_claims()
        if recovered_claims:
            self.logger.warning(
                "Bob worker-tax recovered ambiguous claims count=%s.",
                recovered_claims,
            )
        outbox = control.get("outbox")
        if (
            not control["active"]
            or outbox is None
            or outbox.get("send_allowed") is not True
        ):
            return OutboxSummary(enabled=True, authorized=False)
        candidates = await asyncio.to_thread(self._load_stage, control)
        intake_recipients = {
            candidate["recipient_discord_id"]
            for candidate in candidates
            if candidate["event_id"].startswith("worker-tax-doc:intake:")
        }
        if intake_recipients:
            await asyncio.to_thread(
                self._enroll_quarantine,
                control["campaign_id"],
                intake_recipients,
            )
        sent = 0
        skipped = 0
        blocked = 0
        for candidate in candidates:
            status = await self._receipt_status(candidate["event_id"])
            if status is not None:
                skipped += 1
                continue

            # Re-read the separately provisioned gate immediately before each
            # provider-side operation so revocation stops the batch.
            if not await self._control_still_authorizes(
                expected_control_sha256=control_sha256,
                expected_outbox=outbox,
            ):
                blocked += 1
                break

            try:
                user = bob_client.get_user(int(candidate["recipient_discord_id"]))
                if user is None:
                    user = await bob_client.fetch_user(
                        int(candidate["recipient_discord_id"])
                    )
            except Exception:
                await self._write_receipt_status(
                    manifest_sha256=outbox["stage_manifest_sha256"],
                    approved_sha256=outbox["approved_dry_run_sha256"],
                    candidate=candidate,
                    status="not_sent_recipient_unavailable",
                    discord_message_id=None,
                )
                blocked += 1
                self.logger.warning(
                    "Bob worker-tax recipient unavailable event_id=%s.",
                    candidate["event_id"],
                )
                continue

            # Fetching a user may yield control long enough for an operator to
            # revoke the independently provisioned gate. Recheck after lookup
            # before writing any delivery claim.
            if not await self._control_still_authorizes(
                expected_control_sha256=control_sha256,
                expected_outbox=outbox,
            ):
                blocked += 1
                break

            # The durable claim happens before Discord. If the process dies
            # after delivery but before the success receipt, startup changes it
            # to delivery_unknown and never sends a duplicate.
            await self._write_receipt_status(
                manifest_sha256=outbox["stage_manifest_sha256"],
                approved_sha256=outbox["approved_dry_run_sha256"],
                candidate=candidate,
                status="claimed",
                discord_message_id=None,
            )
            # The write-ahead claim also yields to disk I/O. Check a final time
            # immediately before Discord delivery; a revoked event becomes a
            # terminal non-send receipt and requires explicit manual review.
            if not await self._control_still_authorizes(
                expected_control_sha256=control_sha256,
                expected_outbox=outbox,
            ):
                await self._write_receipt_status(
                    manifest_sha256=outbox["stage_manifest_sha256"],
                    approved_sha256=outbox["approved_dry_run_sha256"],
                    candidate=candidate,
                    status="not_sent_gate_revoked",
                    discord_message_id=None,
                )
                blocked += 1
                break
            try:
                sent_message = await user.send(
                    candidate["message"],
                    allowed_mentions=self.allowed_mentions_factory(),
                )
            except Exception as error:
                outcome = (
                    "not_sent_forbidden"
                    if getattr(error, "status", None) == 403
                    else "delivery_unknown"
                )
                await self._write_receipt_status(
                    manifest_sha256=outbox["stage_manifest_sha256"],
                    approved_sha256=outbox["approved_dry_run_sha256"],
                    candidate=candidate,
                    status=outcome,
                    discord_message_id=None,
                )
                blocked += 1
                self.logger.warning(
                    "Bob worker-tax delivery blocked event_id=%s outcome=%s.",
                    candidate["event_id"],
                    outcome,
                )
                continue

            try:
                discord_message_id = _valid_discord_id(
                    getattr(sent_message, "id", None)
                )
            except WorkerTaxIntakeError:
                await self._write_receipt_status(
                    manifest_sha256=outbox["stage_manifest_sha256"],
                    approved_sha256=outbox["approved_dry_run_sha256"],
                    candidate=candidate,
                    status="delivery_unknown",
                    discord_message_id=None,
                )
                blocked += 1
                continue
            await self._write_receipt_status(
                manifest_sha256=outbox["stage_manifest_sha256"],
                approved_sha256=outbox["approved_dry_run_sha256"],
                candidate=candidate,
                status="sent",
                discord_message_id=discord_message_id,
            )
            sent += 1
            self.logger.info(
                "Bob worker-tax delivery receipt stored event_id=%s.",
                candidate["event_id"],
            )

        self.logger.info(
            "Bob worker-tax outbox finished sent=%s skipped=%s blocked=%s.",
            sent,
            skipped,
            blocked,
        )
        return OutboxSummary(
            enabled=True,
            authorized=True,
            sent=sent,
            skipped=skipped,
            blocked=blocked,
        )
