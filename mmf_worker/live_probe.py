#!/usr/bin/env python3
"""Read-only live proof for MMF group hierarchy and embedded state parsing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmf_worker.mmf_api import MMFAPI, cdp_auth_provider, object_candidates


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--children", type=int, nargs="+", required=True)
    parser.add_argument("--expected-object-id", type=int)
    args = parser.parse_args()

    # One browser attachment per job; all HTTP calls reuse the in-memory
    # snapshot and the snapshot is discarded when this process exits.
    auth = cdp_auth_provider()()
    api = MMFAPI(auth_provider=lambda: auth)
    parent = api.group(args.parent)
    parent_child_ids = {
        int(child["id"])
        for child in parent.children
        if isinstance(child, dict) and child.get("id") is not None
    }
    children = [api.validate_child(args.parent, child_id) for child_id in args.children]
    available_ids = {
        int(item["id"])
        for child in children
        for item in object_candidates(child)
        if item.get("id") is not None
    }
    print(
        json.dumps(
            {
                "parent_id": parent.group_id,
                "parent_has_no_parent": parent.parent_id is None,
                "parent_child_count": len(parent.children),
                "requested_children_listed": all(
                    child_id in parent_child_ids for child_id in args.children
                ),
                "validated_child_ids": [child.group_id for child in children],
                "validated_parent_ids": [child.parent_id for child in children],
                "child_object_counts": [len(child.objects) for child in children],
                "child_user_counts": [len(child.users) for child in children],
                "child_notified_counts": [
                    sum(bool(user.get("email_sent")) for user in child.users)
                    for child in children
                ],
                "expected_object_available": (
                    args.expected_object_id in available_ids
                    if args.expected_object_id is not None
                    else None
                ),
            },
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
