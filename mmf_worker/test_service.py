import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mmf_worker.box_source import SourceIdentity
from mmf_worker.mmf_api import ItemResult, MemberResult
from mmf_worker.service import (
    ARC_DISCORD_ID,
    ExecutionStore,
    MMFExecutor,
    validate_job,
)
from mmf_worker.scoped_delete import ScopedDeleteResult


def item_job(**overrides):
    value = {
        "job_id": "a" * 32,
        "action": "ensure_item",
        "campaign_id": 123,
        "parent_group_id": 40725,
        "group_id": 40727,
        "group_name": None,
        "source_ref": None,
        "object_ref": "Exact Object",
        "email": None,
        "mmf_username": None,
        "discord_user_id": None,
        "notify": False,
        "created_by": ARC_DISCORD_ID,
    }
    value.update(overrides)
    return value


def member_job(**overrides):
    value = {
        "job_id": "b" * 32,
        "action": "add_member",
        "campaign_id": 123,
        "parent_group_id": 40725,
        "group_id": 40727,
        "group_name": None,
        "source_ref": None,
        "object_ref": None,
        "email": "person@example.com",
        "mmf_username": None,
        "discord_user_id": 999,
        "notify": True,
        "created_by": ARC_DISCORD_ID,
    }
    value.update(overrides)
    return value


def delete_job(**overrides):
    value = {
        "job_id": "d" * 32,
        "action": "delete_group",
        "campaign_id": 123,
        "parent_group_id": 40725,
        "group_id": None,
        "group_name": "Giveaway Test",
        "source_ref": None,
        "object_ref": None,
        "email": None,
        "mmf_username": None,
        "discord_user_id": None,
        "notify": False,
        "created_by": ARC_DISCORD_ID,
    }
    value.update(overrides)
    return value


class FakeAPI:
    def __init__(self):
        self.item_calls = 0
        self.member_calls = 0

    def ensure_item(self, **kwargs):
        self.item_calls += 1
        return ItemResult(40727, False, True)

    def ensure_member(self, **kwargs):
        self.member_calls += 1
        return MemberResult(40727, 55, True, True)


class FakeSourceResolver:
    def __init__(self):
        self.selectors = []

    def resolve(self, selector):
        self.selectors.append(selector)
        return SourceIdentity("Box Item", ("Box Item.zip", "Box Item"), "file")


class JobValidationTests(unittest.TestCase):
    def test_main_container_and_wrong_parent_are_rejected(self):
        for value in (
            member_job(group_id=40725),
            member_job(parent_group_id=999),
            item_job(group_id=40725),
        ):
            with self.assertRaisesRegex(Exception, "validation_failed"):
                validate_job(value, configured_parent_group_id=40725)

    def test_only_arc_can_authorize(self):
        with self.assertRaisesRegex(Exception, "validation_failed"):
            validate_job(item_job(created_by=1), configured_parent_group_id=40725)

    def test_member_notification_is_mandatory(self):
        with self.assertRaisesRegex(Exception, "validation_failed"):
            validate_job(member_job(notify=False), configured_parent_group_id=40725)

    def test_new_group_uses_name_instead_of_id(self):
        parsed = validate_job(
            item_job(group_id=None, group_name="New Item"),
            configured_parent_group_id=40725,
        )
        self.assertIsNone(parsed.group_id)
        self.assertEqual(parsed.group_name, "New Item")

    def test_box_source_can_supply_new_group_and_object_identity(self):
        parsed = validate_job(
            item_job(
                group_id=None,
                group_name=None,
                source_ref="https://app.box.com/file/123",
                object_ref=None,
            ),
            configured_parent_group_id=40725,
        )
        self.assertEqual(parsed.source_ref, "https://app.box.com/file/123")

    def test_delete_requires_one_human_child_name(self):
        parsed = validate_job(
            delete_job(), configured_parent_group_id=40725
        )
        self.assertEqual(parsed.group_name, "Giveaway Test")
        for value in (
            delete_job(group_name=None),
            delete_job(group_id=40727),
            delete_job(object_ref="Model"),
            delete_job(created_by=1),
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(Exception, "validation_failed"):
                    validate_job(value, configured_parent_group_id=40725)


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.api = FakeAPI()
        self.executor = MMFExecutor(
            parent_group_id=40725,
            store=ExecutionStore(Path(self.temp.name) / "executions.sqlite3"),
            api_factory=lambda: self.api,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_success_is_cached_by_job_id(self):
        first = self.executor.execute(item_job())
        second = self.executor.execute(item_job())
        self.assertEqual(first.status, "completed")
        self.assertEqual(second.status, "completed")
        self.assertEqual(first.group_id, 40727)
        self.assertEqual(self.api.item_calls, 1)

    def test_same_job_id_with_different_payload_is_rejected(self):
        self.executor.execute(item_job())
        changed = self.executor.execute(item_job(object_ref="Other Object"))
        self.assertEqual(changed.status, "validation_failed")
        self.assertEqual(self.api.item_calls, 1)

    def test_member_result_contains_no_contact(self):
        result = self.executor.execute(member_job())
        serialized = json.dumps(result.payload())
        self.assertEqual(result.status, "completed")
        self.assertNotIn("person", serialized)
        self.assertNotIn("example", serialized)

    def test_source_identity_is_resolved_without_returning_a_path(self):
        resolver = FakeSourceResolver()
        executor = MMFExecutor(
            parent_group_id=40725,
            store=ExecutionStore(Path(self.temp.name) / "source.sqlite3"),
            api_factory=lambda: self.api,
            source_resolver=resolver,
        )
        result = executor.execute(
            item_job(
                job_id="c" * 32,
                group_id=None,
                group_name=None,
                source_ref="Box Item.zip",
                object_ref=None,
            )
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(resolver.selectors, ["Box Item.zip"])

    def test_delete_calls_scoped_backup_before_reporting_success(self):
        backup_dir = Path(self.temp.name) / "backups"
        executor = MMFExecutor(
            parent_group_id=40725,
            store=ExecutionStore(Path(self.temp.name) / "delete.sqlite3"),
            api_factory=lambda: self.api,
            backup_dir=backup_dir,
        )
        outcome = ScopedDeleteResult(
            group_id=40727,
            group_name="Giveaway Test",
            backup_path=backup_dir / "receipt" / "groups.json",
            backup_sha256="f" * 64,
        )
        with patch(
            "mmf_worker.service.backup_and_delete_child", return_value=outcome
        ) as delete:
            result = executor.execute(delete_job())

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.code, "scoped_backup_created")
        delete.assert_called_once_with(
            api=self.api,
            parent_group_id=40725,
            group_name="Giveaway Test",
            backup_root=backup_dir,
            operation_id="d" * 32,
        )


if __name__ == "__main__":
    unittest.main()
