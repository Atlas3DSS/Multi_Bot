import json
import logging
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mmf_user_groups import (
    ARC_DISCORD_ID,
    MMFBinding,
    MMFDispatcher,
    MMFGroup,
    MMFJobStore,
    MMFServiceClient,
    ServiceResult,
    normalize_email,
    normalize_username,
    parse_group,
    parse_mmf_command,
    parse_source_setup_argument,
    parse_setup_argument,
)


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.jobs = []

    async def execute(self, job):
        self.jobs.append(job)
        return self.result


class MMFParsingTests(unittest.TestCase):
    def test_command_alias_and_mentions(self):
        self.assertEqual(
            parse_mmf_command("<@42> !campaign mmf status", bot_user_id=42).action,
            "status",
        )
        command = parse_mmf_command("!mmf bind 109386", bot_user_id=42)
        self.assertEqual((command.action, command.argument), ("bind", "109386"))
        self.assertEqual(
            parse_mmf_command("!mmf nonsense", bot_user_id=42).action, "invalid"
        )
        self.assertIsNone(parse_mmf_command("!campaign status", bot_user_id=42))

    def test_group_parser_is_exact_and_https_only(self):
        expected = MMFGroup(
            109386, "https://www.myminifactory.com/settings/groups/109386"
        )
        self.assertEqual(parse_group("109386"), expected)
        self.assertEqual(
            parse_group("https://www.myminifactory.com/settings/groups/109386"),
            expected,
        )
        self.assertIsNone(parse_group("http://www.myminifactory.com/settings/groups/109386"))
        self.assertIsNone(parse_group("https://evil.invalid/settings/groups/109386"))

    def test_setup_requires_visible_separator(self):
        parsed = parse_setup_argument(
            "https://www.myminifactory.com/settings/groups/109386 | Test Object"
        )
        self.assertEqual(parsed, (parse_group("109386"), "Test Object"))
        self.assertIsNone(parse_setup_argument("109386 Test Object"))

    def test_box_source_setup_requires_child_and_visible_separator(self):
        parsed = parse_source_setup_argument(
            "40727 | https://app.box.com/folder/123"
        )
        self.assertEqual(
            parsed,
            (parse_group("40727"), "https://app.box.com/folder/123"),
        )
        self.assertIsNone(
            parse_source_setup_argument("40727 | https://evil.invalid/folder/123")
        )

    def test_contact_normalization(self):
        self.assertEqual(normalize_email(" USER@Example.COM "), "user@example.com")
        self.assertIsNone(normalize_email("not an email"))
        self.assertEqual(normalize_username("@Example_User"), "example_user")
        self.assertIsNone(normalize_username("x"))


class MMFStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MMFJobStore(Path(self.temp.name) / "jobs.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_binding_and_idempotent_item_job(self):
        group = parse_group("109386")
        self.store.bind_campaign(
            123,
            parent_group_id=40725,
            group=group,
            bound_by=ARC_DISCORD_ID,
        )
        self.assertEqual(
            self.store.binding(123),
            MMFBinding(40725, 109386, group.canonical_url),
        )
        first, inserted = self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=group.group_id,
            group_name=None,
            object_ref="Test Object",
            created_by=ARC_DISCORD_ID,
        )
        second, inserted_again = self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=group.group_id,
            group_name=None,
            object_ref=" test object ",
            created_by=ARC_DISCORD_ID,
        )
        self.assertTrue(inserted)
        self.assertFalse(inserted_again)
        self.assertEqual(first, second)

    def test_member_job_is_normalized_and_deduplicated(self):
        first, inserted = self.store.enqueue_member(
            campaign_id=123,
            parent_group_id=40725,
            group_id=109386,
            email=" Person@Example.com ",
            mmf_username="@Person_Name",
            discord_user_id=789,
            created_by=ARC_DISCORD_ID,
        )
        second, inserted_again = self.store.enqueue_member(
            campaign_id=123,
            parent_group_id=40725,
            group_id=109386,
            email="person@example.com",
            mmf_username=None,
            discord_user_id=789,
            created_by=ARC_DISCORD_ID,
        )
        self.assertTrue(inserted)
        self.assertFalse(inserted_again)
        self.assertEqual(first, second)
        job = self.store.claim_next(now_epoch=100)
        self.assertEqual(job.email, "person@example.com")
        self.assertEqual(job.mmf_username, "person_name")
        self.assertNotIn("Person", job.job_id)

    def test_source_item_job_preserves_only_selector_not_a_resolved_path(self):
        _, inserted = self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=None,
            group_name=None,
            source_ref="https://app.box.com/folder/123",
            object_ref=None,
            created_by=ARC_DISCORD_ID,
        )
        self.assertTrue(inserted)
        job = self.store.claim_next(now_epoch=100)
        self.assertEqual(job.source_ref, "https://app.box.com/folder/123")
        self.assertIsNone(job.group_id)
        self.assertIsNone(job.object_ref)

    def test_contact_waits_for_arc_verified_binding_then_becomes_runnable(self):
        _, inserted = self.store.enqueue_member(
            campaign_id=456,
            parent_group_id=40725,
            group_id=None,
            email="person@example.com",
            mmf_username=None,
            discord_user_id=789,
            created_by=ARC_DISCORD_ID,
        )
        self.assertTrue(inserted)
        self.assertEqual(self.store.summary(456), {"waiting_binding": 1})
        self.assertIsNone(self.store.claim_next(now_epoch=100))
        self.store.bind_campaign(
            456,
            parent_group_id=40725,
            group=parse_group("40727"),
            bound_by=ARC_DISCORD_ID,
        )
        job = self.store.claim_next(now_epoch=100)
        self.assertEqual(job.group_id, 40727)
        self.assertTrue(job.notify)

    async def test_dispatch_completed_and_manual_results(self):
        self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=109386,
            group_name=None,
            object_ref="Test Object",
            created_by=ARC_DISCORD_ID,
        )
        dispatcher = MMFDispatcher(
            store=self.store,
            client=FakeClient(ServiceResult("completed", group_id=109386)),
            logger=logging.getLogger("test"),
        )
        self.assertEqual((await dispatcher.dispatch_one()).status, "completed")
        self.assertEqual(self.store.summary(), {"completed": 1})
        self.assertEqual(
            self.store.binding(123).group_id,
            109386,
        )

        self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=109386,
            group_name=None,
            object_ref="Missing Object",
            created_by=ARC_DISCORD_ID,
        )
        dispatcher.client = FakeClient(ServiceResult("not_found"))
        self.assertEqual((await dispatcher.dispatch_one()).status, "not_found")
        self.assertEqual(
            self.store.summary(), {"completed": 1, "manual_required": 1}
        )

    async def test_transport_failures_back_off_and_exhaust(self):
        self.store.enqueue_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=109386,
            group_name=None,
            object_ref="Test Object",
            created_by=ARC_DISCORD_ID,
        )
        dispatcher = MMFDispatcher(
            store=self.store,
            client=FakeClient(ServiceResult("unavailable", "transport_error")),
            logger=logging.getLogger("test"),
        )
        await dispatcher.dispatch_one()
        self.assertEqual(self.store.summary(), {"retry": 1})

    async def test_completed_member_job_erases_contact_from_coordinator_state(self):
        self.store.enqueue_member(
            campaign_id=123,
            parent_group_id=40725,
            group_id=40727,
            email="person@example.com",
            mmf_username="person_name",
            discord_user_id=789,
            created_by=ARC_DISCORD_ID,
        )
        dispatcher = MMFDispatcher(
            store=self.store,
            client=FakeClient(ServiceResult("completed", group_id=40727)),
            logger=logging.getLogger("test"),
        )
        await dispatcher.dispatch_one()
        with sqlite3.connect(self.store.database_path) as database:
            row = database.execute(
                "SELECT email,mmf_username,discord_user_id FROM jobs"
            ).fetchone()
        self.assertEqual(row, (None, None, None))


class MMFClientValidationTests(unittest.TestCase):
    def test_client_requires_loopback_and_strong_token(self):
        logger = logging.getLogger("test")
        self.assertTrue(
            MMFServiceClient(
                service_url="http://127.0.0.1:18096",
                token="x" * 43,
                logger=logger,
            ).configured
        )
        self.assertFalse(
            MMFServiceClient(
                service_url="https://example.com",
                token="x" * 43,
                logger=logger,
            ).configured
        )
        self.assertFalse(
            MMFServiceClient(
                service_url="http://127.0.0.1:18096",
                token="short",
                logger=logger,
            ).configured
        )


if __name__ == "__main__":
    unittest.main()
