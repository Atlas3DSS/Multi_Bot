#!/usr/bin/env python3
"""Create a private, read-only snapshot of MMF user groups."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Iterable

from mmf_worker.mmf_api import (
    AuthSnapshot,
    GroupState,
    HTTPResult,
    MMFAPI,
    MMFAPIError,
    _plain_http_transport,
    _walk_json,
    cdp_auth_provider,
    extract_json_values,
)


SCHEMA = "atlas.mmf-group-snapshot.v1"
MAX_GROUPS = 10_000
MAX_WORKERS = 4
INDEX_GROUP_FIELDS = frozenset({"createdAt", "id", "name", "parentId"})
OBJECT_FIELDS = ("id", "name", "price", "visibility", "date_added")
MEMBER_FIELDS = ("id", "username", "email", "email_sent")
FORBIDDEN_KEYS = re.compile(r"(?:cookie|authorization|token|user[_-]?agent)", re.I)


def read_only_transport(
    auth: AuthSnapshot,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
) -> HTTPResult:
    """Permit only non-mutating requests during a backup."""
    if method != "GET" or payload is not None:
        raise MMFAPIError("read_only_violation")
    return _plain_http_transport(auth, method, path, payload)


def discover_index_group_ids(html: str) -> tuple[int, ...]:
    """Find group identifiers in the authenticated settings index."""
    discovered: set[int] = set()
    for root in extract_json_values(html):
        for value in _walk_json(root):
            if not isinstance(value, dict) or not INDEX_GROUP_FIELDS.issubset(value):
                continue
            try:
                group_id = int(value["id"])
            except (TypeError, ValueError):
                continue
            if 1 <= group_id <= 2**63 - 1 and isinstance(value.get("name"), str):
                discovered.add(group_id)
    return tuple(sorted(discovered))


def _selected(record: dict[str, Any], fields: Iterable[str]) -> dict[str, Any]:
    return {field: record[field] for field in fields if field in record}


def serialize_group(state: GroupState) -> dict[str, Any]:
    """Keep only fields required to reconstruct group assignments."""
    children = [
        _selected(child, ("id", "name"))
        for child in state.children
        if child.get("id") is not None and isinstance(child.get("name"), str)
    ]
    objects = [
        _selected(item, OBJECT_FIELDS)
        for item in state.objects
        if item.get("id") is not None and isinstance(item.get("name"), str)
    ]
    members = [
        _selected(member, MEMBER_FIELDS)
        for member in state.users
        if member.get("id") is not None
    ]
    children.sort(key=lambda item: int(item["id"]))
    objects.sort(key=lambda item: int(item["id"]))
    members.sort(key=lambda item: int(item["id"]))
    return {
        "id": state.group_id,
        "name": state.name,
        "parent_id": state.parent_id,
        "children": children,
        "objects": objects,
        "members": members,
    }


def _assert_no_auth_material(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if FORBIDDEN_KEYS.search(str(key)):
                raise RuntimeError("snapshot_contains_auth_material")
            _assert_no_auth_material(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_auth_material(child)


def validate_groups(
    groups: list[dict[str, Any]], scope_root_ids: Iterable[int] = ()
) -> None:
    """Verify that the captured hierarchy is complete and internally consistent."""
    if not groups or len(groups) > MAX_GROUPS:
        raise RuntimeError("invalid_group_count")
    by_id = {int(group["id"]): group for group in groups}
    scope_roots = {int(value) for value in scope_root_ids}
    if len(by_id) != len(groups):
        raise RuntimeError("duplicate_group_id")
    for group_id, group in by_id.items():
        child_ids = [int(child["id"]) for child in group["children"]]
        if len(child_ids) != len(set(child_ids)):
            raise RuntimeError("duplicate_child_id")
        for child_id in child_ids:
            child = by_id.get(child_id)
            if child is None or child.get("parent_id") != group_id:
                raise RuntimeError("invalid_child_relationship")
        parent_id = group.get("parent_id")
        if parent_id is not None:
            parent = by_id.get(int(parent_id))
            if parent is None and group_id not in scope_roots:
                raise RuntimeError("missing_parent")
            if parent is not None:
                listed = {int(child["id"]) for child in parent["children"]}
                if group_id not in listed:
                    raise RuntimeError("missing_parent_relationship")
        object_ids = [int(item["id"]) for item in group["objects"]]
        member_ids = [int(member["id"]) for member in group["members"]]
        if len(object_ids) != len(set(object_ids)):
            raise RuntimeError("duplicate_object_assignment")
        if len(member_ids) != len(set(member_ids)):
            raise RuntimeError("duplicate_member_assignment")
    _assert_no_auth_material(groups)


def capture_groups(
    api: MMFAPI,
    scope_root_ids: Iterable[int] = (),
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Capture the full account or only the requested group subtrees."""
    scope_roots = {int(value) for value in scope_root_ids}
    if scope_roots:
        pending = set(scope_roots)
        follow_parents = False
    else:
        result = api._request("GET", "/settings/groups")
        if result.status != 200 or "html" not in result.content_type.casefold():
            raise MMFAPIError("endpoint_changed")
        pending = set(
            discover_index_group_ids(result.body.decode("utf-8", errors="replace"))
        )
        follow_parents = True
    states: dict[int, GroupState] = {}
    if not pending:
        raise RuntimeError("group_index_empty")
    if progress:
        progress(0, len(pending))

    while pending:
        if len(states) + len(pending) > MAX_GROUPS:
            raise RuntimeError("group_limit_exceeded")
        batch = sorted(pending)
        pending.clear()
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(batch))) as pool:
            for state in pool.map(api.group, batch):
                states[state.group_id] = state
                related = {
                    int(child["id"])
                    for child in state.children
                    if child.get("id") is not None
                }
                if follow_parents and state.parent_id is not None:
                    related.add(state.parent_id)
                pending.update(related - states.keys())
                if progress and (len(states) % 25 == 0 or len(states) == len(batch)):
                    progress(len(states), len(pending))

    groups = [serialize_group(state) for state in states.values()]
    groups.sort(key=lambda group: int(group["id"]))
    validate_groups(groups, scope_roots)
    return groups


def build_snapshot(
    groups: list[dict[str, Any]],
    captured_at: str,
    scope_root_ids: Iterable[int] = (),
) -> dict[str, Any]:
    scope_roots = sorted({int(value) for value in scope_root_ids})
    validate_groups(groups, scope_roots)
    payload = {
        "schema": SCHEMA,
        "captured_at": captured_at,
        "source": "https://www.myminifactory.com/settings/groups",
        "read_only_capture": True,
        "scope": {
            "kind": "subtree" if scope_roots else "account",
            "root_group_ids": scope_roots,
        },
        "summary": {
            "groups": len(groups),
            "root_groups": sum(group["parent_id"] is None for group in groups),
            "child_groups": sum(group["parent_id"] is not None for group in groups),
            "object_assignments": sum(len(group["objects"]) for group in groups),
            "member_assignments": sum(len(group["members"]) for group in groups),
            "notified_assignments": sum(
                bool(member.get("email_sent"))
                for group in groups
                for member in group["members"]
            ),
        },
        "groups": groups,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["integrity"] = {
        "algorithm": "sha256",
        "payload_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    return payload


def validate_snapshot(snapshot: dict[str, Any]) -> None:
    if snapshot.get("schema") != SCHEMA or snapshot.get("read_only_capture") is not True:
        raise RuntimeError("invalid_snapshot")
    integrity = snapshot.get("integrity")
    if not isinstance(integrity, dict) or integrity.get("algorithm") != "sha256":
        raise RuntimeError("invalid_snapshot_integrity")
    payload = dict(snapshot)
    payload.pop("integrity", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != integrity.get("payload_sha256"):
        raise RuntimeError("snapshot_hash_mismatch")
    groups = snapshot.get("groups")
    if not isinstance(groups, list):
        raise RuntimeError("invalid_snapshot_groups")
    scope = snapshot.get("scope")
    if not isinstance(scope, dict) or set(scope) != {"kind", "root_group_ids"}:
        raise RuntimeError("invalid_snapshot_scope")
    roots = scope.get("root_group_ids")
    if not isinstance(roots, list):
        raise RuntimeError("invalid_snapshot_scope")
    validate_groups(groups, roots)


def write_snapshot(path: Path, snapshot: dict[str, Any]) -> None:
    """Write one new snapshot atomically and refuse to overwrite an older one."""
    if path.exists():
        raise RuntimeError("snapshot_exists")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".groups-", suffix=".tmp", dir=path.parent)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            json.dump(snapshot, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    validate_snapshot(reloaded)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope-root", type=int, action="append", default=[])
    parser.add_argument("--cdp-url", default="http://127.0.0.1:9223")
    args = parser.parse_args()

    try:
        auth = cdp_auth_provider(args.cdp_url)()
        api = MMFAPI(auth_provider=lambda: auth, transport=read_only_transport)
        groups = capture_groups(
            api,
            args.scope_root,
            progress=lambda complete, queued: print(
                f"progress_groups={complete} queued_relationships={queued}",
                flush=True,
            ),
        )
        captured_at = datetime.now(timezone.utc).isoformat()
        snapshot = build_snapshot(groups, captured_at, args.scope_root)
        write_snapshot(args.output, snapshot)
    except MMFAPIError as exc:
        print(f"backup_failed={exc.code}", flush=True)
        return 1
    except RuntimeError as exc:
        code = str(exc)
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            code = "unexpected_failure"
        print(f"backup_failed={code}", flush=True)
        return 1
    except Exception:
        print("backup_failed=unexpected_failure", flush=True)
        return 1
    summary = snapshot["summary"]
    print("snapshot_valid=true")
    for key in (
        "groups",
        "root_groups",
        "child_groups",
        "object_assignments",
        "member_assignments",
        "notified_assignments",
    ):
        print(f"{key}={summary[key]}")
    print(f"payload_sha256={snapshot['integrity']['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
