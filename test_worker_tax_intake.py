from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

import worker_tax_intake as target


DISCORD_ID = "123456789012345678"
SECOND_DISCORD_ID = "223456789012345678"
THIRD_DISCORD_ID = "423456789012345678"
MESSAGE_ID = "323456789012345678"
APPROVAL_SHA = "a" * 64
NO_MENTIONS = object()


def payroll_builder_path() -> Path:
    override = os.environ.get("ATLAS_WORKER_TAX_BUILDER_PATH")
    if override:
        return Path(override).resolve()
    home = Path.home()
    candidates = (
        home
        / "dev_genius"
        / "experiments"
        / "payroll"
        / "build_worker_tax_document_dms.py",
        home / "experiments" / "payroll" / "build_worker_tax_document_dms.py",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])


class FakeAuthor:
    def __init__(self, user_id: str):
        self.id = int(user_id)


class FakeChannel:
    def __init__(self):
        self.sent: list[tuple[str, object]] = []

    async def send(self, content: str, *, allowed_mentions: object):
        self.sent.append((content, allowed_mentions))
        return FakeSentMessage(MESSAGE_ID)


class FakeMessage:
    def __init__(
        self,
        content: str,
        *,
        user_id: str = DISCORD_ID,
        attachments: tuple[object, ...] = (),
    ):
        self.author = FakeAuthor(user_id)
        self.channel = FakeChannel()
        self.attachments = attachments
        self._content = content

    @property
    def content(self) -> str:
        return self._content


class ContentBombMessage(FakeMessage):
    @property
    def content(self) -> str:
        raise AssertionError("privacy path inspected content")


class FakeSentMessage:
    def __init__(self, message_id: str):
        self.id = int(message_id)


class FakeUser:
    def __init__(self, *, failure: Exception | None = None):
        self.failure = failure
        self.sent: list[tuple[str, object]] = []

    async def send(self, content: str, *, allowed_mentions: object):
        self.sent.append((content, allowed_mentions))
        if self.failure:
            raise self.failure
        return FakeSentMessage(MESSAGE_ID)


class FakeClient:
    def __init__(self, user: FakeUser | None):
        self.user = user
        self.fetch_count = 0

    def get_user(self, _user_id: int):
        return self.user

    async def fetch_user(self, _user_id: int):
        self.fetch_count += 1
        if self.user is None:
            raise LookupError("not found")
        return self.user


class WorkerTaxIntakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "worker-tax"
        self.root.mkdir(mode=0o700)
        self.logger = logging.getLogger(f"worker-tax-test-{id(self)}")
        self.bridge = target.WorkerTaxIntakeBridge(
            state_dir=self.root,
            logger=self.logger,
            allowed_mentions_factory=lambda: NO_MENTIONS,
        )
        self.write_control()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_private_json(self, path: Path, value: object, mode: int = 0o600) -> None:
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        path.chmod(mode)

    def control_value(
        self,
        *,
        active: bool = True,
        send_allowed: bool | None = None,
        manifest_sha: str = "0" * 64,
        upload_state_relpath: str | None = None,
        participants: list[dict] | None = None,
        stage_relpath: str = "outbox/stage-one",
        approval_sha: str = APPROVAL_SHA,
    ) -> dict:
        outbox = None
        if send_allowed is not None:
            outbox = {
                "stage_relpath": stage_relpath,
                "upload_state_relpath": upload_state_relpath,
                "stage_manifest_sha256": manifest_sha,
                "approved_dry_run_sha256": approval_sha,
                "send_allowed": send_allowed,
            }
        return {
            "schema": target.CONTROL_SCHEMA,
            "campaign_id": "atlas-2025-contractor-docs",
            "tax_year": 2025,
            "active": active,
            "participants": participants
            if participants is not None
            else [
                    {"discord_user_id": DISCORD_ID, "active": True},
                    {"discord_user_id": SECOND_DISCORD_ID, "active": False},
                ],
            "outbox": outbox,
        }

    def write_control(self, **kwargs) -> None:
        self.write_private_json(
            self.root / target.CONTROL_FILENAME,
            self.control_value(**kwargs),
        )

    def create_stage(
        self,
        *,
        phase: str = "intake",
        classification: str | None = None,
        outside: bool | None = None,
        manual_review: bool = False,
        official_urls: list[str] | None = None,
    ) -> tuple[Path, str, dict]:
        stage = self.root / "outbox" / "stage-one"
        stage.mkdir(parents=True, mode=0o700)
        (self.root / "outbox").chmod(0o700)
        stage.chmod(0o700)
        event_id = target._expected_event_id(
            "atlas-2025-contractor-docs",
            phase,
            "Alpha Worker",
            DISCORD_ID,
            1,
        )
        suffix = event_id.rsplit(":", 1)[-1]
        box_url = (
            "https://atlas3dss.app.box.com/f/"
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        )
        message = "Please provide only language, classification, and outside_us."
        preferred_language = None if phase == "intake" else "English"
        if phase == "upload" and classification is None:
            classification = "us_person"
        if phase == "upload" and outside is None:
            outside = False
        if official_urls is None:
            official_urls = (
                []
                if phase == "intake" or manual_review
                else list(target.OFFICIAL_FORM_URLS["w9"])
            )
        if phase == "upload":
            safe_response = {
                "preferred_language": preferred_language,
                "classification": classification,
                "all_2025_services_physically_outside_us": outside,
            }
            self.write_private_json(
                self.root / target.RESPONSES_FILENAME,
                {
                    "schema": target.RESPONSE_SCHEMA,
                    "campaign_id": "atlas-2025-contractor-docs",
                    "tax_year": 2025,
                    "responses": {DISCORD_ID: safe_response},
                    "upload_completed": {},
                },
            )
            private_dir = self.root / "private"
            private_dir.mkdir(mode=0o700)
            self.write_private_json(
                private_dir / "upload-state.json",
                {
                    "schema": target.UPLOAD_STATE_SCHEMA,
                    "campaign_id": "atlas-2025-contractor-docs",
                    "tax_year": 2025,
                    "workers": [
                        {
                            "worker": "Alpha Worker",
                            "discord_user_id": DISCORD_ID,
                            **safe_response,
                            "provisioned_form": (
                                None
                                if manual_review
                                else target.route_for_reply(
                                    target.SafeReply(
                                        preferred_language,
                                        classification,
                                        outside,
                                    )
                                ).form
                            ),
                            "box_upload_url": None if manual_review else box_url,
                        }
                    ],
                },
            )
            if manual_review:
                message = "Atlas must manually review your tax form route."
            else:
                message = (
                    "Use only these official resources:\n"
                    + "\n".join(official_urls)
                    + "\nUpload only here:\n"
                    + box_url
                    + "\nReply exactly: upload_complete: yes"
                )
        event = {
            "schema": target.EVENT_SCHEMA,
            "event_id": event_id,
            "event_revision": 1,
            "status": "candidate_not_authorized",
            "send_allowed": False,
            "delivery_performed": False,
            "purpose": (
                "worker_tax_document_intake"
                if phase == "intake"
                else "worker_tax_document_upload"
            ),
            "campaign_id": "atlas-2025-contractor-docs",
            "tax_year": 2025,
            "phase": phase,
            "worker": "Alpha Worker",
            "recipient_discord_id": DISCORD_ID,
            "preferred_language": preferred_language,
            "classification": classification,
            "all_services_physically_outside_us": outside,
            "requires_manual_tax_review": manual_review,
            "message": message,
            "message_sha256": hashlib.sha256(message.encode()).hexdigest(),
            "official_form_urls": official_urls,
            "discord_reply_contract": {
                "attachments_allowed": False,
                "raw_message_storage_allowed": False,
                "sensitive_data_allowed": False,
                "accepted_structured_fields": (
                    sorted(target.SAFE_RESPONSE_FIELDS)
                    if phase == "intake"
                    else [target.UPLOAD_COMPLETION_FIELD]
                    if not manual_review
                    else []
                ),
                "allowed_upload_completion_reply": (
                    phase == "upload" and not manual_review
                ),
            },
            "approved_dry_run_sha256": APPROVAL_SHA,
        }
        candidate_path = stage / f"{suffix}.candidate.json"
        self.write_private_json(candidate_path, event)
        candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        manifest = {
            "schema": target.STAGE_SCHEMA,
            "status": "local_candidates_only",
            "send_allowed": False,
            "delivery_performed": False,
            "approved_dry_run_sha256": APPROVAL_SHA,
            "campaign_id": "atlas-2025-contractor-docs",
            "tax_year": 2025,
            "phase": phase,
            "events": [
                {
                    "event_id": event_id,
                    "file": candidate_path.name,
                    "sha256": candidate_sha,
                }
            ],
            "next_gate": "separate production review",
        }
        manifest_path = stage / "stage.manifest.json"
        self.write_private_json(manifest_path, manifest)
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        return stage, manifest_sha, event

    def rehash_stage(self, stage: Path) -> str:
        candidate_path = next(stage.glob("*.candidate.json"))
        manifest_path = stage / "stage.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["events"][0]["sha256"] = hashlib.sha256(
            candidate_path.read_bytes()
        ).hexdigest()
        self.write_private_json(manifest_path, manifest)
        return hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    def write_sent_upload_receipt(
        self,
        response: dict | None = None,
    ) -> None:
        if response is None:
            response = {
                "preferred_language": "English",
                "classification": "us_person",
                "all_2025_services_physically_outside_us": False,
            }
        self.write_private_json(
            self.root / target.RECEIPTS_FILENAME,
            {
                "schema": target.RECEIPT_SCHEMA,
                "batches": {
                    "c" * 64: {
                        "approved_dry_run_sha256": APPROVAL_SHA,
                        "events": {
                            "worker-tax-doc:upload:" + "d" * 24: {
                                "status": "sent",
                                "recipient_discord_id": DISCORD_ID,
                                "candidate_sha256": "e" * 64,
                                "message_sha256": "f" * 64,
                                "response_sha256": hashlib.sha256(
                                    target._canonical_bytes(response)
                                ).hexdigest(),
                                "discord_message_id": MESSAGE_ID,
                            }
                        },
                    }
                },
            },
        )

    def test_strict_reply_accepts_unicode_language_and_exact_tokens(self) -> None:
        reply = target.parse_strict_reply(
            "language: Español\n"
            "classification: foreign_individual\n"
            "outside_us: yes"
        )
        self.assertEqual(reply.preferred_language, "Spanish")
        self.assertEqual(reply.classification, "foreign_individual")
        self.assertTrue(reply.all_2025_services_physically_outside_us)
        with self.assertRaises(target.WorkerTaxIntakeError):
            target.parse_strict_reply(
                "language: N'Ko\nclassification: foreign_individual\noutside_us: yes"
            )

    def test_displayed_template_uses_conservative_unselected_defaults(self) -> None:
        expected = (
            "language: English\n"
            "classification: unsure\n"
            "outside_us: no"
        )
        self.assertEqual(target.STRICT_REPLY_TEMPLATE, expected)
        self.assertEqual(
            target.TAX_COMMAND_REPLY_TEMPLATE,
            f"!taxes\n{expected}",
        )
        self.assertIn(expected, target.ATTACHMENT_REMINDER)
        self.assertIn("!taxes", target.ATTACHMENT_REMINDER)
        self.assertIn(expected, target.MALFORMED_REMINDER)

    def test_tax_command_parser_is_explicit_and_case_insensitive(self) -> None:
        self.assertEqual(target.parse_tax_command("!taxes"), "")
        self.assertEqual(
            target.parse_tax_command("  !TAXES\nlanguage: English  "),
            "language: English",
        )
        self.assertEqual(
            target.parse_tax_command("!taxes upload_complete: yes"),
            "upload_complete: yes",
        )
        self.assertIsNone(target.parse_tax_command("DONE"))
        self.assertIsNone(target.parse_tax_command("!taxeslater"))

    def test_strict_reply_rejects_extra_fields_order_and_sensitive_language(self) -> None:
        invalid = (
            "classification: us_person\nlanguage: English\noutside_us: no",
            "language: English\nclassification: us_person\noutside_us: no\nextra: x",
            "language: 123-45-6789\nclassification: us_person\noutside_us: no",
            "language: English\nclassification: W-9\noutside_us: no",
        )
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(target.WorkerTaxIntakeError):
                target.parse_strict_reply(raw)

    def test_route_rules_never_choose_w8bene(self) -> None:
        us = target.SafeReply("English", "us_person", False)
        foreign = target.SafeReply("English", "foreign_individual", True)
        foreign_us_work = target.SafeReply("English", "foreign_individual", False)
        entity = target.SafeReply("English", "foreign_entity", True)
        unsure = target.SafeReply("English", "unsure", True)
        self.assertEqual(target.route_for_reply(us).form, "w9")
        self.assertEqual(target.route_for_reply(foreign).form, "w8ben")
        self.assertTrue(target.route_for_reply(foreign_us_work).requires_manual_review)
        self.assertTrue(target.route_for_reply(entity).requires_manual_review)
        self.assertTrue(target.route_for_reply(unsure).requires_manual_review)
        self.assertNotIn("w8bene", target.OFFICIAL_FORM_URLS)

    def test_active_participant_reply_persists_only_three_structured_fields(self) -> None:
        secret = "this raw phrase must never be retained"
        message = FakeMessage(
            "language: Português\n"
            "classification: foreign_individual\n"
            "outside_us: yes"
        )
        handled = asyncio.run(self.bridge.handle_dm(message))
        self.assertTrue(handled)
        state_path = self.root / target.RESPONSES_FILENAME
        self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)
        raw = state_path.read_text()
        self.assertNotIn(secret, raw)
        state = json.loads(raw)
        stored = state["responses"][DISCORD_ID]
        self.assertEqual(set(stored), target.SAFE_RESPONSE_FIELDS)
        self.assertEqual(stored["preferred_language"], "Portuguese")
        self.assertEqual(message.channel.sent[0][1], NO_MENTIONS)

    def test_attachment_is_rejected_before_content_is_inspected(self) -> None:
        message = ContentBombMessage("", attachments=(object(),))
        handled = asyncio.run(self.bridge.handle_dm(message))
        self.assertTrue(handled)
        self.assertFalse((self.root / target.RESPONSES_FILENAME).exists())
        self.assertIn("does not open or retain", message.channel.sent[0][0])

    def test_malformed_reply_is_not_persisted(self) -> None:
        message = FakeMessage("!taxes English, foreign, yes")
        handled = asyncio.run(self.bridge.handle_dm(message))
        self.assertTrue(handled)
        self.assertFalse((self.root / target.RESPONSES_FILENAME).exists())
        self.assertIn("exact four-line command format", message.channel.sent[0][0])

    def test_later_done_is_released_without_tax_state_change(self) -> None:
        first = FakeMessage(
            "language: English\nclassification: us_person\noutside_us: no"
        )
        asyncio.run(self.bridge.handle_dm(first))
        state_path = self.root / target.RESPONSES_FILENAME
        before = state_path.read_bytes()
        followup = FakeMessage("DONE -- text file appended with explanations")
        handled = asyncio.run(self.bridge.handle_dm(followup))
        self.assertFalse(handled)
        self.assertEqual(before, state_path.read_bytes())
        self.assertEqual(followup.channel.sent, [])

    def test_later_question_is_released_to_normal_pipeline(self) -> None:
        first = FakeMessage(
            "language: English\nclassification: us_person\noutside_us: no"
        )
        asyncio.run(self.bridge.handle_dm(first))
        followup = FakeMessage("QUESTION can you clarify the support repair?")
        self.assertFalse(asyncio.run(self.bridge.handle_dm(followup)))
        self.assertEqual(followup.channel.sent, [])

    def test_tax_command_help_structured_reply_and_status_are_isolated(self) -> None:
        help_message = FakeMessage("!taxes")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(help_message)))
        self.assertIn("available only through !taxes", help_message.channel.sent[0][0])

        structured = FakeMessage(
            "!taxes\n"
            "language: English\n"
            "classification: us_person\n"
            "outside_us: no"
        )
        self.assertTrue(asyncio.run(self.bridge.handle_dm(structured)))
        state = json.loads((self.root / target.RESPONSES_FILENAME).read_text())
        self.assertEqual(state["responses"][DISCORD_ID]["classification"], "us_person")

        status_message = FakeMessage("!TAXES")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(status_message)))
        self.assertIn("already recorded", status_message.channel.sent[0][0])

    def test_likely_sensitive_tax_text_remains_quarantined(self) -> None:
        message = FakeMessage("My SSN is 123-45-6789")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(message)))
        self.assertFalse((self.root / target.RESPONSES_FILENAME).exists())
        self.assertIn("must begin with !taxes", message.channel.sent[0][0])

    def test_legacy_completion_without_response_stays_in_tax_boundary(self) -> None:
        message = FakeMessage("upload_complete: yes")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(message)))
        self.assertFalse((self.root / target.RESPONSES_FILENAME).exists())
        self.assertIn("exact four-line command format", message.channel.sent[0][0])

    def test_nonparticipant_continues_to_general_pipeline_without_content_read(self) -> None:
        message = ContentBombMessage("", user_id=THIRD_DISCORD_ID)
        handled = asyncio.run(self.bridge.handle_dm(message))
        self.assertFalse(handled)
        self.assertEqual(message.channel.sent, [])

    def test_invalid_control_fails_closed_before_content_read(self) -> None:
        (self.root / target.CONTROL_FILENAME).chmod(0o644)
        message = ContentBombMessage("", user_id=SECOND_DISCORD_ID)
        handled = asyncio.run(self.bridge.handle_dm(message))
        self.assertTrue(handled)
        self.assertIn("was not saved or sent to an AI", message.channel.sent[0][0])

    def test_inactive_enrolled_participant_retains_tax_boundary_only(self) -> None:
        first = FakeMessage("!taxes", user_id=SECOND_DISCORD_ID)
        self.assertTrue(asyncio.run(self.bridge.handle_dm(first)))
        self.write_control(active=False, participants=[])
        later = FakeMessage("!taxes", user_id=SECOND_DISCORD_ID)
        self.assertTrue(asyncio.run(self.bridge.handle_dm(later)))
        self.assertIn("available only through !taxes", later.channel.sent[0][0])
        ordinary = FakeMessage("DONE", user_id=SECOND_DISCORD_ID)
        self.assertFalse(asyncio.run(self.bridge.handle_dm(ordinary)))
        self.assertEqual(ordinary.channel.sent, [])

    def test_required_mode_without_state_environment_fails_startup(self) -> None:
        with mock.patch.dict(
            os.environ,
            {target.REQUIRED_ENV: "true"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                target.WorkerTaxIntakeError,
                "required_state_directory_missing",
            ):
                target.WorkerTaxIntakeBridge.from_environment(self.logger)

    def test_outbox_never_sends_without_separate_true_gate(self) -> None:
        _stage, manifest_sha, _event = self.create_stage()
        self.write_control(send_allowed=False, manifest_sha=manifest_sha)
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])
        self.assertFalse((self.root / target.RECEIPTS_FILENAME).exists())

    def test_approved_outbox_sends_once_with_no_mentions_and_receipt(self) -> None:
        _stage, manifest_sha, event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        user = FakeUser()
        client = FakeClient(user)
        first = asyncio.run(self.bridge.send_approved_outbox(client))
        second = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertEqual(first.sent, 1)
        self.assertEqual(second.sent, 0)
        self.assertEqual(second.skipped, 1)
        self.assertEqual(len(user.sent), 1)
        self.assertEqual(user.sent[0][0], event["message"])
        self.assertEqual(user.sent[0][1], NO_MENTIONS)
        receipt_path = self.root / target.RECEIPTS_FILENAME
        self.assertEqual(stat.S_IMODE(receipt_path.stat().st_mode), 0o600)
        receipts = json.loads(receipt_path.read_text())
        receipt = receipts["batches"][manifest_sha]["events"][event["event_id"]]
        self.assertEqual(receipt["status"], "sent")
        self.assertNotIn("message", receipt)
        self.assertNotIn("url", json.dumps(receipts).lower())

    def test_on_ready_outbox_enrolls_control_roster_even_with_send_gate_off(self) -> None:
        self.write_control(active=False)
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(None)))
        self.assertFalse(summary.authorized)
        quarantine = json.loads((self.root / target.QUARANTINE_FILENAME).read_text())
        self.assertEqual(
            quarantine["discord_user_ids"],
            sorted([DISCORD_ID, SECOND_DISCORD_ID]),
        )

    def test_on_ready_recovers_claim_even_with_send_gate_off(self) -> None:
        event_id = "worker-tax-doc:intake:" + "a" * 24
        self.write_private_json(
            self.root / target.RECEIPTS_FILENAME,
            {
                "schema": target.RECEIPT_SCHEMA,
                "batches": {
                    "b" * 64: {
                        "approved_dry_run_sha256": APPROVAL_SHA,
                        "events": {
                            event_id: {
                                "status": "claimed",
                                "recipient_discord_id": DISCORD_ID,
                                "candidate_sha256": "c" * 64,
                                "message_sha256": "d" * 64,
                                "response_sha256": None,
                                "discord_message_id": None,
                            }
                        },
                    }
                },
            },
        )
        self.write_control(active=False)
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(None)))
        self.assertFalse(summary.authorized)
        receipts = json.loads((self.root / target.RECEIPTS_FILENAME).read_text())
        self.assertEqual(
            receipts["batches"]["b" * 64]["events"][event_id]["status"],
            "delivery_unknown",
        )

    def test_process_lock_contention_fails_closed_without_send(self) -> None:
        _stage, manifest_sha, _event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        user = FakeUser()
        with self.bridge._exclusive_process_lock():
            summary = asyncio.run(
                self.bridge.send_approved_outbox(FakeClient(user))
            )
        self.assertFalse(summary.authorized)
        self.assertEqual(summary.blocked, 1)
        self.assertEqual(user.sent, [])

    def test_stage_digest_mismatch_blocks_before_fetch_or_send(self) -> None:
        self.create_stage()
        self.write_control(send_allowed=True, manifest_sha="f" * 64)
        user = FakeUser()
        client = FakeClient(user)
        summary = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertFalse(summary.authorized)
        self.assertEqual(summary.blocked, 1)
        self.assertEqual(user.sent, [])
        self.assertEqual(client.fetch_count, 0)

    def test_candidate_revision_must_match_canonical_event_id(self) -> None:
        stage, _manifest_sha, _event = self.create_stage()
        candidate_path = next(stage.glob("*.candidate.json"))
        candidate = json.loads(candidate_path.read_text())
        candidate["event_revision"] = 2
        self.write_private_json(candidate_path, candidate)
        manifest_sha = self.rehash_stage(stage)
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        client = FakeClient(FakeUser())
        summary = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertFalse(summary.authorized)
        self.assertEqual(client.fetch_count, 0)
        self.assertEqual(client.user.sent, [])

    def test_outbox_parent_permissions_fail_closed(self) -> None:
        stage, manifest_sha, _event = self.create_stage()
        stage.parent.chmod(0o755)
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(summary.blocked, 1)
        self.assertEqual(user.sent, [])

    def test_ambiguous_delivery_is_receipted_and_never_retried(self) -> None:
        _stage, manifest_sha, event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        user = FakeUser(failure=TimeoutError("ambiguous"))
        client = FakeClient(user)
        first = asyncio.run(self.bridge.send_approved_outbox(client))
        second = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertEqual(first.blocked, 1)
        self.assertEqual(second.skipped, 1)
        self.assertEqual(len(user.sent), 1)
        receipts = json.loads((self.root / target.RECEIPTS_FILENAME).read_text())
        receipt = receipts["batches"][manifest_sha]["events"][event["event_id"]]
        self.assertEqual(receipt["status"], "delivery_unknown")

    def test_logical_event_id_is_deduplicated_across_manifest_hashes(self) -> None:
        stage, first_sha, event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=first_sha)
        user = FakeUser()
        client = FakeClient(user)
        self.assertEqual(
            asyncio.run(self.bridge.send_approved_outbox(client)).sent,
            1,
        )
        manifest_path = stage / "stage.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["next_gate"] = "second independently reviewed control"
        self.write_private_json(manifest_path, manifest)
        second_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.assertNotEqual(first_sha, second_sha)
        self.write_control(send_allowed=True, manifest_sha=second_sha)
        second = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertEqual(second.sent, 0)
        self.assertEqual(second.skipped, 1)
        self.assertEqual(len(user.sent), 1)
        receipts = json.loads((self.root / target.RECEIPTS_FILENAME).read_text())
        self.assertEqual(
            sum(
                event["event_id"] in batch["events"]
                for batch in receipts["batches"].values()
            ),
            1,
        )

    def test_duplicate_logical_event_across_receipt_batches_fails_closed(self) -> None:
        event_id = "worker-tax-doc:intake:" + "b" * 24
        receipt = {
            "status": "sent",
            "recipient_discord_id": DISCORD_ID,
            "candidate_sha256": "c" * 64,
            "message_sha256": "d" * 64,
            "response_sha256": None,
            "discord_message_id": MESSAGE_ID,
        }
        self.write_private_json(
            self.root / target.RECEIPTS_FILENAME,
            {
                "schema": target.RECEIPT_SCHEMA,
                "batches": {
                    "e" * 64: {
                        "approved_dry_run_sha256": APPROVAL_SHA,
                        "events": {event_id: receipt},
                    },
                    "f" * 64: {
                        "approved_dry_run_sha256": APPROVAL_SHA,
                        "events": {event_id: receipt},
                    },
                },
            },
        )
        with self.assertRaisesRegex(
            target.WorkerTaxIntakeError,
            "receipt_event_duplicate_across_batches",
        ):
            self.bridge._load_receipts()

    def test_receipt_proof_invariants_fail_closed(self) -> None:
        base = {
            "status": "sent",
            "recipient_discord_id": DISCORD_ID,
            "candidate_sha256": "a" * 64,
            "message_sha256": "b" * 64,
            "response_sha256": None,
            "discord_message_id": MESSAGE_ID,
        }
        cases = [
            (
                "worker-tax-doc:intake:" + "c" * 24,
                {**base, "discord_message_id": None},
            ),
            (
                "worker-tax-doc:intake:" + "d" * 24,
                {**base, "response_sha256": "e" * 64},
            ),
            (
                "worker-tax-doc:upload:" + "f" * 24,
                {**base, "response_sha256": None},
            ),
            (
                "worker-tax-doc:intake:" + "1" * 24,
                {
                    **base,
                    "status": "delivery_unknown",
                    "discord_message_id": MESSAGE_ID,
                },
            ),
        ]
        for event_id, receipt in cases:
            with self.subTest(event_id=event_id), self.assertRaisesRegex(
                target.WorkerTaxIntakeError,
                "receipt_proof_invalid",
            ):
                target._validate_receipts(
                    {
                        "schema": target.RECEIPT_SCHEMA,
                        "batches": {
                            "2" * 64: {
                                "approved_dry_run_sha256": APPROVAL_SHA,
                                "events": {event_id: receipt},
                            }
                        },
                    }
                )

    def test_completion_is_only_stored_after_sent_upload_receipt(self) -> None:
        first = FakeMessage(
            "language: English\nclassification: us_person\noutside_us: no"
        )
        asyncio.run(self.bridge.handle_dm(first))
        state_path = self.root / target.RESPONSES_FILENAME
        before = state_path.read_bytes()
        premature = FakeMessage("upload_complete: yes")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(premature)))
        self.assertEqual(before, state_path.read_bytes())
        self.write_sent_upload_receipt()
        completion = FakeMessage("UPLOAD_COMPLETE: YES")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(completion)))
        state = json.loads(state_path.read_text())
        self.assertIs(state["upload_completed"][DISCORD_ID], True)
        self.assertIn("safe boolean", completion.channel.sent[0][0])

    def test_old_upload_receipt_cannot_complete_a_changed_response(self) -> None:
        initial = FakeMessage(
            "language: English\nclassification: us_person\noutside_us: no"
        )
        asyncio.run(self.bridge.handle_dm(initial))
        self.write_sent_upload_receipt()
        changed = FakeMessage(
            "language: Español\n"
            "classification: foreign_individual\n"
            "outside_us: yes"
        )
        asyncio.run(self.bridge.handle_dm(changed))
        state_path = self.root / target.RESPONSES_FILENAME
        before = state_path.read_bytes()
        completion = FakeMessage("upload_complete: yes")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(completion)))
        self.assertEqual(before, state_path.read_bytes())
        self.assertIn("human Atlas reviewer", completion.channel.sent[0][0])

    def test_manual_review_upload_receipt_never_authorizes_completion(self) -> None:
        response = {
            "preferred_language": "English",
            "classification": "foreign_entity",
            "all_2025_services_physically_outside_us": True,
        }
        initial = FakeMessage(
            "language: English\nclassification: foreign_entity\noutside_us: yes"
        )
        asyncio.run(self.bridge.handle_dm(initial))
        self.write_sent_upload_receipt(response)
        state_path = self.root / target.RESPONSES_FILENAME
        before = state_path.read_bytes()
        completion = FakeMessage("upload_complete: yes")
        self.assertTrue(asyncio.run(self.bridge.handle_dm(completion)))
        self.assertEqual(before, state_path.read_bytes())
        self.assertIn("human Atlas reviewer", completion.channel.sent[0][0])

    def test_valid_upload_candidate_requires_response_and_private_url_binding(self) -> None:
        _stage, manifest_sha, event = self.create_stage(phase="upload")
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertEqual(summary.sent, 1)
        self.assertEqual(user.sent[0][0], event["message"])

    def test_upload_candidate_response_mismatch_blocks_before_provider(self) -> None:
        _stage, manifest_sha, _event = self.create_stage(phase="upload")
        response_path = self.root / target.RESPONSES_FILENAME
        state = json.loads(response_path.read_text())
        state["responses"][DISCORD_ID]["classification"] = "foreign_individual"
        self.write_private_json(response_path, state)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        client = FakeClient(FakeUser())
        summary = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertFalse(summary.authorized)
        self.assertEqual(client.fetch_count, 0)
        self.assertEqual(client.user.sent, [])

    def test_upload_candidate_extra_mixed_case_url_blocks(self) -> None:
        stage, _manifest_sha, _event = self.create_stage(phase="upload")
        candidate_path = next(stage.glob("*.candidate.json"))
        candidate = json.loads(candidate_path.read_text())
        candidate["message"] += "\nHTTPS://evil.example/path"
        candidate["message_sha256"] = hashlib.sha256(
            candidate["message"].encode()
        ).hexdigest()
        self.write_private_json(candidate_path, candidate)
        manifest_sha = self.rehash_stage(stage)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_upload_candidate_box_state_mismatch_blocks(self) -> None:
        _stage, manifest_sha, _event = self.create_stage(phase="upload")
        upload_path = self.root / "private" / "upload-state.json"
        state = json.loads(upload_path.read_text())
        state["workers"][0]["box_upload_url"] = (
            "https://atlas3dss.app.box.com/f/"
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        )
        self.write_private_json(upload_path, state)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_upload_candidate_preprovisioned_wrong_form_blocks(self) -> None:
        _stage, manifest_sha, _event = self.create_stage(phase="upload")
        upload_path = self.root / "private" / "upload-state.json"
        state = json.loads(upload_path.read_text())
        state["workers"][0]["provisioned_form"] = "w8ben"
        self.write_private_json(upload_path, state)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_upload_candidate_worker_name_mismatch_blocks(self) -> None:
        _stage, manifest_sha, _event = self.create_stage(phase="upload")
        upload_path = self.root / "private" / "upload-state.json"
        state = json.loads(upload_path.read_text())
        state["workers"][0]["worker"] = "Different Worker"
        self.write_private_json(upload_path, state)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_case_variant_duplicate_box_request_blocks_runtime(self) -> None:
        _stage, manifest_sha, _event = self.create_stage(phase="upload")
        upload_path = self.root / "private" / "upload-state.json"
        state = json.loads(upload_path.read_text())
        duplicate = dict(state["workers"][0])
        duplicate["worker"] = "Second Worker"
        duplicate["discord_user_id"] = THIRD_DISCORD_ID
        duplicate["box_upload_url"] = duplicate["box_upload_url"].replace(
            "https://atlas3dss.app.box.com",
            "HTTPS://ATLAS3DSS.APP.BOX.COM",
        )
        state["workers"].append(duplicate)
        self.write_private_json(upload_path, state)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_uppercase_irs_path_is_not_treated_as_exact_reviewed_url(self) -> None:
        stage, _manifest_sha, _event = self.create_stage(phase="upload")
        candidate_path = next(stage.glob("*.candidate.json"))
        candidate = json.loads(candidate_path.read_text())
        reviewed = target.OFFICIAL_FORM_URLS["w9"][0]
        candidate["message"] = candidate["message"].replace(
            reviewed,
            "HTTPS://WWW.IRS.GOV/PUB/IRS-PDF/FW9.PDF",
        )
        candidate["message_sha256"] = hashlib.sha256(
            candidate["message"].encode()
        ).hexdigest()
        self.write_private_json(candidate_path, candidate)
        manifest_sha = self.rehash_stage(stage)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_malformed_port_url_blocks_without_provider_access(self) -> None:
        stage, _manifest_sha, _event = self.create_stage(phase="upload")
        candidate_path = next(stage.glob("*.candidate.json"))
        candidate = json.loads(candidate_path.read_text())
        candidate["message"] += (
            "\nhttps://atlas3dss.app.box.com:bad/f/"
            "cccccccccccccccccccccccccccccccc"
        )
        candidate["message_sha256"] = hashlib.sha256(
            candidate["message"].encode()
        ).hexdigest()
        self.write_private_json(candidate_path, candidate)
        manifest_sha = self.rehash_stage(stage)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        client = FakeClient(FakeUser())
        summary = asyncio.run(self.bridge.send_approved_outbox(client))
        self.assertFalse(summary.authorized)
        self.assertEqual(client.fetch_count, 0)
        self.assertEqual(client.user.sent, [])

    def test_gate_revoked_during_user_lookup_blocks_send(self) -> None:
        _stage, manifest_sha, _event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        user = FakeUser()
        bridge_test = self

        class RevokingClient:
            def get_user(self, _user_id: int):
                return None

            async def fetch_user(self, _user_id: int):
                bridge_test.write_control(
                    send_allowed=False,
                    manifest_sha=manifest_sha,
                )
                return user

        summary = asyncio.run(
            self.bridge.send_approved_outbox(RevokingClient())
        )
        self.assertEqual(summary.sent, 0)
        self.assertEqual(summary.blocked, 1)
        self.assertEqual(user.sent, [])

    def test_gate_revoked_after_claim_blocks_send_and_is_terminal(self) -> None:
        _stage, manifest_sha, event = self.create_stage()
        self.write_control(send_allowed=True, manifest_sha=manifest_sha)
        original_write = self.bridge._write_receipt_status

        async def write_then_revoke(**kwargs):
            await original_write(**kwargs)
            if kwargs["status"] == "claimed":
                self.write_control(
                    send_allowed=False,
                    manifest_sha=manifest_sha,
                )

        self.bridge._write_receipt_status = write_then_revoke
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertEqual(summary.sent, 0)
        self.assertEqual(summary.blocked, 1)
        self.assertEqual(user.sent, [])
        receipts = json.loads((self.root / target.RECEIPTS_FILENAME).read_text())
        receipt = receipts["batches"][manifest_sha]["events"][event["event_id"]]
        self.assertEqual(receipt["status"], "not_sent_gate_revoked")

    def test_manual_route_candidate_cannot_smuggle_form_or_url(self) -> None:
        stage, manifest_sha, _event = self.create_stage(
            phase="upload",
            classification="foreign_entity",
            outside=True,
            manual_review=True,
            official_urls=[],
        )
        candidate_path = next(stage.glob("*.candidate.json"))
        candidate = json.loads(candidate_path.read_text())
        candidate["message"] = "Manual review: https://example.invalid/private"
        candidate["message_sha256"] = hashlib.sha256(
            candidate["message"].encode()
        ).hexdigest()
        self.write_private_json(candidate_path, candidate)
        manifest_sha = self.rehash_stage(stage)
        self.write_control(
            send_allowed=True,
            manifest_sha=manifest_sha,
            upload_state_relpath="private/upload-state.json",
        )
        user = FakeUser()
        summary = asyncio.run(self.bridge.send_approved_outbox(FakeClient(user)))
        self.assertFalse(summary.authorized)
        self.assertEqual(user.sent, [])

    def test_main_interception_is_textually_before_general_storage_and_preview(self) -> None:
        source = (Path(__file__).parent / "main.py").read_text()
        start = source.index("    async def on_message(self, message):")
        end = source.index("    async def on_raw_reaction_add", start)
        on_message = source[start:end]
        intercept = on_message.index("worker_tax_intake.handle_dm")
        storage = on_message.index("get_message_db().store_message")
        preview = on_message.index("preview_text(message.content")
        self.assertLess(intercept, storage)
        self.assertLess(storage, preview)

    def test_outbox_activation_exists_only_in_on_ready(self) -> None:
        source = (Path(__file__).parent / "main.py").read_text()
        self.assertEqual(source.count("worker_tax_intake.send_approved_outbox"), 1)
        ready_start = source.index("    async def on_ready(self):")
        ready_end = source.index("    async def _send_typing_once", ready_start)
        self.assertIn(
            "worker_tax_intake.send_approved_outbox",
            source[ready_start:ready_end],
        )

    def test_duplicate_json_keys_fail_closed_before_content_or_provider(self) -> None:
        control_path = self.root / target.CONTROL_FILENAME
        raw = control_path.read_text()
        raw = raw.replace(
            '"active": true,',
            '"active": true, "active": false,',
            1,
        )
        control_path.write_text(raw)
        control_path.chmod(0o600)
        message = ContentBombMessage("", user_id=THIRD_DISCORD_ID)
        self.assertTrue(asyncio.run(self.bridge.handle_dm(message)))
        self.assertIn("was not saved or sent to an AI", message.channel.sent[0][0])
        with self.assertRaisesRegex(
            target.WorkerTaxIntakeError,
            "private_json_duplicate_key",
        ):
            target._decode_private_json(b'{"outer":{"x":1,"x":2}}')

    def test_language_alias_contract_matches_real_payroll_builder(self) -> None:
        builder_path = payroll_builder_path()
        spec = importlib.util.spec_from_file_location(
            "worker_tax_payroll_builder_contract",
            builder_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        self.assertEqual(target.LANGUAGE_ALIASES, builder.LANGUAGE_ALIASES)
        for alias, canonical in target.LANGUAGE_ALIASES.items():
            with self.subTest(alias=alias):
                reply = target.parse_strict_reply(
                    f"language: {alias}\n"
                    "classification: foreign_individual\n"
                    "outside_us: yes"
                )
                self.assertEqual(reply.preferred_language, canonical)

    def test_real_builder_stage_round_trips_through_runtime(self) -> None:
        builder_path = payroll_builder_path()
        spec = importlib.util.spec_from_file_location(
            "worker_tax_payroll_builder_e2e",
            builder_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        routing = Path(self.temporary.name) / "routing.jsonl"
        routing.write_text(
            json.dumps(
                {
                    "worker": "Alpha Worker",
                    "discord_id": DISCORD_ID,
                    "mapping_status": "READY",
                    "active": True,
                    "dm_invoice_errors": True,
                }
            )
            + "\n"
        )

        intake_plan, intake_private = builder.build_plan(
            routing_path=routing,
            campaign_id="atlas-2025-contractor-docs",
            tax_year=2025,
            phase="intake",
            targets=["Alpha Worker"],
            all_eligible=False,
            private_state_path=None,
        )
        intake_stage = self.root / "outbox" / "real-intake"
        builder.stage_candidates(
            intake_stage,
            intake_plan,
            intake_private,
            intake_plan["plan_approval_sha256"],
        )
        intake_stage.parent.chmod(0o700)
        intake_manifest_sha = hashlib.sha256(
            (intake_stage / "stage.manifest.json").read_bytes()
        ).hexdigest()
        self.write_control(
            send_allowed=True,
            manifest_sha=intake_manifest_sha,
            stage_relpath="outbox/real-intake",
            approval_sha=intake_plan["plan_approval_sha256"],
        )
        user = FakeUser()
        client = FakeClient(user)
        self.assertEqual(
            asyncio.run(self.bridge.send_approved_outbox(client)).sent,
            1,
        )
        asyncio.run(
            self.bridge.handle_dm(
                FakeMessage(
                    "language: English\n"
                    "classification: us_person\n"
                    "outside_us: no"
                )
            )
        )

        private_dir = self.root / "private"
        private_dir.mkdir(mode=0o700)
        private_state_path = private_dir / "real-upload-state.json"
        self.write_private_json(
            private_state_path,
            {
                "schema": builder.PRIVATE_STATE_SCHEMA,
                "campaign_id": "atlas-2025-contractor-docs",
                "tax_year": 2025,
                "workers": [
                    {
                        "worker": "Alpha Worker",
                        "discord_user_id": DISCORD_ID,
                        "preferred_language": "English",
                        "classification": "us_person",
                        "all_2025_services_physically_outside_us": False,
                        "provisioned_form": "w9",
                        "box_upload_url": (
                            "https://atlas3dss.app.box.com/f/"
                            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"
                        ),
                    }
                ],
            },
        )
        upload_plan, upload_private = builder.build_plan(
            routing_path=routing,
            campaign_id="atlas-2025-contractor-docs",
            tax_year=2025,
            phase="upload",
            targets=["Alpha Worker"],
            all_eligible=False,
            private_state_path=private_state_path,
        )
        upload_stage = self.root / "outbox" / "real-upload"
        builder.stage_candidates(
            upload_stage,
            upload_plan,
            upload_private,
            upload_plan["plan_approval_sha256"],
        )
        upload_manifest_sha = hashlib.sha256(
            (upload_stage / "stage.manifest.json").read_bytes()
        ).hexdigest()
        self.write_control(
            send_allowed=True,
            manifest_sha=upload_manifest_sha,
            stage_relpath="outbox/real-upload",
            upload_state_relpath="private/real-upload-state.json",
            approval_sha=upload_plan["plan_approval_sha256"],
        )
        self.assertEqual(
            asyncio.run(self.bridge.send_approved_outbox(client)).sent,
            1,
        )
        self.assertEqual(len(user.sent), 2)

        asyncio.run(
            self.bridge.handle_dm(
                FakeMessage(
                    "language: Español\n"
                    "classification: foreign_individual\n"
                    "outside_us: yes"
                )
            )
        )
        foreign_state_path = private_dir / "real-foreign-upload-state.json"
        self.write_private_json(
            foreign_state_path,
            {
                "schema": builder.PRIVATE_STATE_SCHEMA,
                "campaign_id": "atlas-2025-contractor-docs",
                "tax_year": 2025,
                "workers": [
                    {
                        "worker": "Alpha Worker",
                        "discord_user_id": DISCORD_ID,
                        "preferred_language": "Spanish",
                        "classification": "foreign_individual",
                        "all_2025_services_physically_outside_us": True,
                        "provisioned_form": "w8ben",
                        "box_upload_url": (
                            "https://atlas3dss.app.box.com/f/"
                            "yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy"
                        ),
                    }
                ],
            },
        )
        foreign_plan, foreign_private = builder.build_plan(
            routing_path=routing,
            campaign_id="atlas-2025-contractor-docs",
            tax_year=2025,
            phase="upload",
            targets=["Alpha Worker"],
            all_eligible=False,
            private_state_path=foreign_state_path,
            event_revision=2,
        )
        foreign_stage = self.root / "outbox" / "real-foreign-upload"
        builder.stage_candidates(
            foreign_stage,
            foreign_plan,
            foreign_private,
            foreign_plan["plan_approval_sha256"],
        )
        foreign_manifest_sha = hashlib.sha256(
            (foreign_stage / "stage.manifest.json").read_bytes()
        ).hexdigest()
        self.write_control(
            send_allowed=True,
            manifest_sha=foreign_manifest_sha,
            stage_relpath="outbox/real-foreign-upload",
            upload_state_relpath="private/real-foreign-upload-state.json",
            approval_sha=foreign_plan["plan_approval_sha256"],
        )
        self.assertEqual(
            asyncio.run(self.bridge.send_approved_outbox(client)).sent,
            1,
        )
        self.assertEqual(len(user.sent), 3)
        foreign_message = user.sent[-1][0]
        self.assertEqual(foreign_message.count("https://"), 4)
        self.assertIn(target.SERVICE_LOCATION_CERTIFICATION_URL, foreign_message)


if __name__ == "__main__":
    unittest.main()
