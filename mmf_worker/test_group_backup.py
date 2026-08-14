import json
import os
from pathlib import Path
import tempfile
import unittest

from mmf_worker.group_backup import (
    build_snapshot,
    discover_index_group_ids,
    read_only_transport,
    validate_snapshot,
    write_snapshot,
)
from mmf_worker.mmf_api import AuthSnapshot, MMFAPIError


class GroupBackupTests(unittest.TestCase):
    def groups(self):
        return [
            {
                "id": 10,
                "name": "Parent",
                "parent_id": None,
                "children": [{"id": 11, "name": "Child"}],
                "objects": [],
                "members": [],
            },
            {
                "id": 11,
                "name": "Child",
                "parent_id": 10,
                "children": [],
                "objects": [{"id": 20, "name": "Item"}],
                "members": [
                    {
                        "id": 30,
                        "username": "person",
                        "email": "person@example.com",
                        "email_sent": True,
                    }
                ],
            },
        ]

    def test_discovers_only_group_index_records(self):
        value = {
            "groups": [
                {"createdAt": "now", "id": 10, "name": "Parent", "parentId": None},
                {"createdAt": "now", "id": 11, "name": "Child", "parentId": 10},
            ],
            "user": {"id": 99, "name": "Owner", "username": "owner"},
        }
        html = '<script type="application/json">' + json.dumps(value) + "</script>"
        self.assertEqual(discover_index_group_ids(html), (10, 11))

    def test_snapshot_round_trip_and_private_mode(self):
        snapshot = build_snapshot(
            self.groups(), "2026-08-14T00:00:00+00:00", (10,)
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "groups.json"
            write_snapshot(path, snapshot)
            validate_snapshot(json.loads(path.read_text()))
            if os.name == "posix":
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_subtree_root_can_reference_an_external_parent(self):
        child = self.groups()[1]
        snapshot = build_snapshot(
            [child], "2026-08-14T00:00:00+00:00", (11,)
        )
        validate_snapshot(snapshot)

    def test_read_only_transport_rejects_mutation(self):
        with self.assertRaisesRegex(MMFAPIError, "read_only_violation"):
            read_only_transport(
                AuthSnapshot("session=test", "browser"),
                "POST",
                "/group",
                {"name": "unsafe"},
            )


if __name__ == "__main__":
    unittest.main()
