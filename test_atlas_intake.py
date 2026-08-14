from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from flask import Flask

from atlas_intake import (
    IntakeAuthenticationError,
    IntakeRelay,
    IntakeStore,
    IntakeValidationError,
    SubmissionResult,
    register_atlas_intake_routes,
    signature_for,
    validate_intake,
    verify_signature,
)


SECRET = "test-secret-with-at-least-thirty-two-characters"
NOW = 1_800_000_000


def valid_payload() -> dict[str, object]:
    return {
        "request_id": "19f566a1-15c1-4cb0-9e91-d222d2991000",
        "visitor_key": "a" * 64,
        "environment": "staging",
        "name": "Test Creator",
        "email": "creator@example.com",
        "company": "Example Miniatures",
        "discord": "creator_handle",
        "website": "https://example.com/portfolio",
        "project_type": "ongoing_monthly_support",
        "monthly_volume": "50 to 100 parts",
        "timeline": "Next month",
        "message": "We need reliable supports and recurring test prints.",
        "source_url": "https://atlas3dss.com/support/",
    }


def encoded(payload: dict[str, object]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


class FakeResponse:
    status_code = 200

    def json(self):
        return {"id": "1533000000000000000"}


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, endpoint, *, headers, json, timeout):
        self.calls.append(
            {
                "endpoint": endpoint,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return FakeResponse()


class FakeRelay:
    def __init__(self):
        self.calls = []

    def submit(self, intake, *, payload_hash):
        self.calls.append((intake, payload_hash))
        return SubmissionResult("ATS-TEST-000001", False)


class ValidationTests(unittest.TestCase):
    def test_valid_payload_normalizes(self):
        intake = validate_intake(valid_payload())
        self.assertEqual("creator@example.com", intake.email)
        self.assertEqual("staging", intake.environment)

    def test_unexpected_field_fails_closed(self):
        payload = valid_payload()
        payload["channel_id"] = "attacker-selected"
        with self.assertRaises(IntakeValidationError):
            validate_intake(payload)

    def test_bad_project_type_fails_closed(self):
        payload = valid_payload()
        payload["project_type"] = "buy_models"
        with self.assertRaises(IntakeValidationError):
            validate_intake(payload)


class SignatureTests(unittest.TestCase):
    def test_exact_body_signature_passes(self):
        body = encoded(valid_payload())
        timestamp = str(NOW)
        request_id = str(valid_payload()["request_id"])
        signature = signature_for(SECRET, timestamp, request_id, body)
        verify_signature(
            secret=SECRET,
            timestamp=timestamp,
            request_id=request_id,
            supplied_signature=signature,
            raw_body=body,
            now=lambda: NOW,
        )

    def test_changed_body_fails(self):
        body = encoded(valid_payload())
        timestamp = str(NOW)
        request_id = str(valid_payload()["request_id"])
        signature = signature_for(SECRET, timestamp, request_id, body)
        with self.assertRaises(IntakeAuthenticationError):
            verify_signature(
                secret=SECRET,
                timestamp=timestamp,
                request_id=request_id,
                supplied_signature=signature,
                raw_body=body + b" ",
                now=lambda: NOW,
            )

    def test_stale_signature_fails(self):
        body = encoded(valid_payload())
        timestamp = str(NOW - 301)
        request_id = str(valid_payload()["request_id"])
        signature = signature_for(SECRET, timestamp, request_id, body)
        with self.assertRaises(IntakeAuthenticationError):
            verify_signature(
                secret=SECRET,
                timestamp=timestamp,
                request_id=request_id,
                supplied_signature=signature,
                raw_body=body,
                now=lambda: NOW,
            )


class RelayTests(unittest.TestCase):
    def test_delivery_is_idempotent_and_mentions_only_support_monkey(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = FakeSession()
            database_path = Path(temporary) / "intake.sqlite3"
            relay = IntakeRelay(
                channel_id=1532840153083547759,
                mention_user_id=450847938156167168,
                bot_token="test-token",
                store=IntakeStore(database_path),
                session=session,
                now=lambda: datetime(2026, 7, 31, 20, 0, tzinfo=timezone.utc),
            )
            intake = validate_intake(valid_payload())
            payload_hash = hashlib.sha256(encoded(valid_payload())).hexdigest()
            first = relay.submit(intake, payload_hash=payload_hash)
            second = relay.submit(intake, payload_hash=payload_hash)
            self.assertFalse(first.duplicate)
            self.assertTrue(second.duplicate)
            self.assertEqual(first.reference, second.reference)
            self.assertEqual(1, len(session.calls))
            message = session.calls[0]["json"]
            self.assertEqual(
                {"parse": [], "users": ["450847938156167168"]},
                message["allowed_mentions"],
            )
            self.assertIn("<@450847938156167168>", message["content"])
            self.assertNotIn("1532840153083547759", json.dumps(message))
            with sqlite3.connect(database_path) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute("SELECT * FROM submissions").fetchone()
            self.assertIsNotNone(row)
            for field in (
                "name",
                "email",
                "company",
                "discord_handle",
                "website",
                "project_type",
                "monthly_volume",
                "timeline",
                "message",
                "source_url",
            ):
                self.assertEqual("", row[field])
            self.assertEqual("1533000000000000000", row["discord_message_id"])
            self.assertIsNotNone(row["minimized_at"])


class StoreMigrationTests(unittest.TestCase):
    def test_existing_delivered_content_is_minimized_but_pending_content_remains(self):
        with tempfile.TemporaryDirectory() as temporary:
            database_path = Path(temporary) / "legacy-intake.sqlite3"
            with sqlite3.connect(database_path) as connection:
                connection.execute(
                    """
                    CREATE TABLE submissions (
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
                        delivered_at TEXT
                    )
                    """
                )
                base = (
                    "f" * 64,
                    "2026-08-13T06:00:00+00:00",
                    "staging",
                    "Stored Name",
                    "stored@example.com",
                    "Stored Company",
                    "stored_handle",
                    "https://example.com",
                    "not_sure",
                    "one project",
                    "soon",
                    "A stored message that needs delivery.",
                    "https://atlas3dss.com/",
                )
                connection.execute(
                    """
                    INSERT INTO submissions VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        "ATS-DELIVERED",
                        "delivered-request-id",
                        *base,
                        "1533000000000000000",
                        "2026-08-13T06:01:00+00:00",
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO submissions VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        "ATS-PENDING",
                        "pending-request-id",
                        *base,
                        None,
                        None,
                    ),
                )

            IntakeStore(database_path)
            with sqlite3.connect(database_path) as connection:
                connection.row_factory = sqlite3.Row
                delivered = connection.execute(
                    "SELECT * FROM submissions WHERE reference = 'ATS-DELIVERED'"
                ).fetchone()
                pending = connection.execute(
                    "SELECT * FROM submissions WHERE reference = 'ATS-PENDING'"
                ).fetchone()
            self.assertEqual("", delivered["email"])
            self.assertEqual("", delivered["message"])
            self.assertIsNotNone(delivered["minimized_at"])
            self.assertEqual("stored@example.com", pending["email"])
            self.assertEqual(
                "A stored message that needs delivery.", pending["message"]
            )
            self.assertIsNone(pending["minimized_at"])


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.relay = FakeRelay()
        app = Flask(__name__)
        register_atlas_intake_routes(
            app,
            relay=self.relay,
            secret=SECRET,
            now=lambda: NOW,
        )
        self.client = app.test_client()

    def headers(self, body: bytes, request_id: str | None = None):
        identifier = request_id or str(valid_payload()["request_id"])
        timestamp = str(NOW)
        return {
            "Content-Type": "application/json",
            "X-Atlas-Intake-ID": identifier,
            "X-Atlas-Intake-Timestamp": timestamp,
            "X-Atlas-Intake-Signature": signature_for(
                SECRET,
                timestamp,
                identifier,
                body,
            ),
        }

    def test_authenticated_request_is_accepted(self):
        body = encoded(valid_payload())
        response = self.client.post(
            "/api/atlas-support-intake",
            data=body,
            headers=self.headers(body),
        )
        self.assertEqual(202, response.status_code)
        self.assertEqual("ATS-TEST-000001", response.get_json()["reference"])
        self.assertEqual(1, len(self.relay.calls))

    def test_unsigned_request_is_denied(self):
        response = self.client.post(
            "/api/atlas-support-intake",
            data=encoded(valid_payload()),
            content_type="application/json",
        )
        self.assertEqual(401, response.status_code)
        self.assertEqual("unauthorized", response.get_json()["error"])

    def test_body_and_header_request_ids_must_match(self):
        body = encoded(valid_payload())
        response = self.client.post(
            "/api/atlas-support-intake",
            data=body,
            headers=self.headers(
                body,
                request_id="19f566a1-15c1-4cb0-9e91-d222d2999999",
            ),
        )
        self.assertEqual(401, response.status_code)


if __name__ == "__main__":
    unittest.main()
