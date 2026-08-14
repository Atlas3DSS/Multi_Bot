import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from mmf_worker.group_backup import validate_snapshot
from mmf_worker.mmf_api import GroupState, HTTPResult, MMFAPIError
from mmf_worker.scoped_delete import (
    ScopedDeleteError,
    backup_and_delete_child,
)


def group_state(
    group_id,
    name,
    parent_id,
    *,
    children=(),
    objects=(),
    users=(),
):
    return GroupState(
        group_id=group_id,
        name=name,
        parent_id=parent_id,
        children=tuple(children),
        objects=tuple(objects),
        users=tuple(users),
        html="",
        json_values=(),
    )


class FakeDeleteAPI:
    def __init__(self, *, delete_status=204):
        self.delete_status = delete_status
        self.deleted = []
        self.states = {
            40725: group_state(
                40725,
                "Atlas Coin Network",
                None,
                children=(
                    {"id": 100, "name": "Delete Me"},
                    {"id": 200, "name": "Keep Me"},
                ),
            ),
            100: group_state(
                100,
                "Delete Me",
                40725,
                children=({"id": 101, "name": "Nested"},),
                objects=({"id": 7, "name": "Model", "price": 0},),
                users=({"id": 8, "username": "person", "email": "p@example.com"},),
            ),
            101: group_state(101, "Nested", 100),
            200: group_state(200, "Keep Me", 40725),
        }

    def group(self, group_id):
        try:
            return self.states[group_id]
        except KeyError as exc:
            raise MMFAPIError("not_found") from exc

    def validate_child(self, parent_group_id, child_group_id):
        child = self.group(child_group_id)
        if child.parent_id != parent_group_id:
            raise MMFAPIError("validation_failed")
        return child

    def _request(self, method, path, payload=None):
        self.assert_delete_request(method, path, payload)
        if self.delete_status >= 500:
            raise MMFAPIError("unavailable")
        target_id = int(path.rsplit("/", 1)[1])
        self.deleted.append(target_id)
        parent = self.states[40725]
        self.states[40725] = group_state(
            parent.group_id,
            parent.name,
            parent.parent_id,
            children=tuple(
                child for child in parent.children if int(child["id"]) != target_id
            ),
            objects=parent.objects,
            users=parent.users,
        )
        self.states.pop(target_id, None)
        self.states.pop(101, None)
        return HTTPResult(self.delete_status, "application/json", b"")

    def assert_delete_request(self, method, path, payload):
        if (method, path, payload) != ("DELETE", "/group/100", None):
            raise AssertionError((method, path, payload))


class ScopedDeleteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.backup_root = Path(self.temp.name) / "backups"
        self.now = lambda: datetime(2026, 8, 14, 20, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.temp.cleanup()

    def test_backup_contains_only_the_deletion_blast_radius(self):
        api = FakeDeleteAPI()
        result = backup_and_delete_child(
            api=api,
            parent_group_id=40725,
            group_name="Delete Me",
            backup_root=self.backup_root,
            operation_id="a" * 32,
            now=self.now,
        )

        snapshot = json.loads(result.backup_path.read_text(encoding="utf-8"))
        validate_snapshot(snapshot)
        self.assertEqual(snapshot["scope"], {"kind": "subtree", "root_group_ids": [100]})
        self.assertEqual({group["id"] for group in snapshot["groups"]}, {100, 101})
        self.assertNotIn(40725, {group["id"] for group in snapshot["groups"]})
        self.assertNotIn(200, {group["id"] for group in snapshot["groups"]})
        self.assertEqual(api.deleted, [100])
        self.assertEqual({child["name"] for child in api.group(40725).children}, {"Keep Me"})

    def test_upstream_delete_failure_keeps_verified_scoped_backup(self):
        api = FakeDeleteAPI(delete_status=500)
        with self.assertRaises(ScopedDeleteError) as caught:
            backup_and_delete_child(
                api=api,
                parent_group_id=40725,
                group_name="Delete Me",
                backup_root=self.backup_root,
                operation_id="b" * 32,
                now=self.now,
            )

        self.assertEqual(caught.exception.status, "endpoint_changed")
        self.assertEqual(caught.exception.code, "backup_created_delete_failed")
        self.assertTrue(caught.exception.backup_created)
        backups = list(self.backup_root.glob("*/groups.json"))
        self.assertEqual(len(backups), 1)
        validate_snapshot(json.loads(backups[0].read_text(encoding="utf-8")))
        self.assertEqual(api.deleted, [])
        self.assertIn(100, api.states)

    def test_parent_name_is_not_a_child_target(self):
        api = FakeDeleteAPI()
        with self.assertRaisesRegex(MMFAPIError, "not_found"):
            backup_and_delete_child(
                api=api,
                parent_group_id=40725,
                group_name="Atlas Coin Network",
                backup_root=self.backup_root,
                operation_id="c" * 32,
                now=self.now,
            )
        self.assertEqual(list(self.backup_root.glob("**/*")), [])
        self.assertEqual(api.deleted, [])


if __name__ == "__main__":
    unittest.main()
