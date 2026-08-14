"""Back up one MMF child subtree before deleting only that child."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable

from .group_backup import (
    build_snapshot,
    capture_groups,
    serialize_group,
    validate_snapshot,
    write_snapshot,
)
from .mmf_api import MMFAPI, MMFAPIError, _valid_id


@dataclass(frozen=True)
class ScopedDeleteResult:
    """Verified result for one child-scoped backup and deletion."""

    group_id: int
    group_name: str
    backup_path: Path
    backup_sha256: str


class ScopedDeleteError(MMFAPIError):
    """Report whether a verified backup exists after a blocked deletion."""

    def __init__(
        self,
        status: str,
        code: str,
        *,
        group_id: int | None = None,
        backup_created: bool = False,
    ):
        super().__init__(code)
        self.status = status
        self.group_id = group_id
        self.backup_created = backup_created


def _normalize_group_name(value: str) -> str:
    candidate = re.sub(r"\s+", " ", value).strip()
    if not 1 <= len(candidate) <= 120 or any(ord(char) < 32 for char in candidate):
        raise MMFAPIError("validation_failed")
    return candidate


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return (slug or "group")[:48]


def resolve_named_child(api: MMFAPI, parent_group_id: int, group_name: str):
    """Resolve exactly one direct child by its human name."""
    parent_group_id = _valid_id(parent_group_id)
    group_name = _normalize_group_name(group_name)
    parent = api.group(parent_group_id)
    matches = [
        child
        for child in parent.children
        if str(child.get("name", "")).strip().casefold() == group_name.casefold()
    ]
    if not matches:
        raise MMFAPIError("not_found")
    if len(matches) != 1:
        raise MMFAPIError("ambiguous")
    child_id = _valid_id(matches[0].get("id"))
    if child_id == parent_group_id:
        raise MMFAPIError("validation_failed")
    child = api.validate_child(parent_group_id, child_id)
    if child.name.strip().casefold() != group_name.casefold():
        raise MMFAPIError("endpoint_changed")
    return parent, child


def backup_and_delete_child(
    *,
    api: MMFAPI,
    parent_group_id: int,
    group_name: str,
    backup_root: Path,
    operation_id: str,
    now: Callable[[], datetime] | None = None,
) -> ScopedDeleteResult:
    """Back up the named child's blast radius, then delete that child only."""
    if not re.fullmatch(r"[0-9a-f]{32}", operation_id):
        raise MMFAPIError("validation_failed")
    parent_group_id = _valid_id(parent_group_id)
    group_name = _normalize_group_name(group_name)
    clock = now or (lambda: datetime.now(timezone.utc))

    parent_before, target = resolve_named_child(api, parent_group_id, group_name)
    target_id = target.group_id
    groups = capture_groups(api, scope_root_ids=(target_id,))
    captured_at = clock().astimezone(timezone.utc)
    snapshot = build_snapshot(
        groups,
        captured_at.isoformat(),
        scope_root_ids=(target_id,),
    )
    stamp = captured_at.strftime("%Y%m%dT%H%M%SZ")
    backup_path = (
        backup_root
        / f"{stamp}-delete-{_slug(group_name)}-{operation_id[:12]}"
        / "groups.json"
    )
    try:
        write_snapshot(backup_path, snapshot)
        reloaded = json.loads(backup_path.read_text(encoding="utf-8"))
        validate_snapshot(reloaded)
    except Exception as exc:
        raise ScopedDeleteError(
            "unavailable",
            "backup_failed",
            group_id=target_id,
        ) from exc

    # Re-read the exact subtree after the durable snapshot. Any intervening
    # change stops the destructive step and leaves the backup intact.
    try:
        current_groups = capture_groups(api, scope_root_ids=(target_id,))
    except MMFAPIError as exc:
        raise ScopedDeleteError(
            exc.code,
            "backup_created_recheck_failed",
            group_id=target_id,
            backup_created=True,
        ) from exc
    if current_groups != groups:
        raise ScopedDeleteError(
            "validation_failed",
            "backup_created_target_changed",
            group_id=target_id,
            backup_created=True,
        )

    try:
        response = api._request("DELETE", f"/group/{target_id}")
    except MMFAPIError as exc:
        raise ScopedDeleteError(
            "endpoint_changed",
            "backup_created_delete_failed",
            group_id=target_id,
            backup_created=True,
        ) from exc
    if response.status not in range(200, 300):
        raise ScopedDeleteError(
            "endpoint_changed",
            "backup_created_delete_failed",
            group_id=target_id,
            backup_created=True,
        )

    try:
        parent_after = api.group(parent_group_id)
    except MMFAPIError as exc:
        raise ScopedDeleteError(
            "endpoint_changed",
            "backup_created_postcheck_failed",
            group_id=target_id,
            backup_created=True,
        ) from exc
    expected_parent = serialize_group(parent_before)
    expected_parent["children"] = [
        child
        for child in expected_parent["children"]
        if int(child["id"]) != target_id
    ]
    if serialize_group(parent_after) != expected_parent:
        raise ScopedDeleteError(
            "endpoint_changed",
            "backup_created_postcheck_failed",
            group_id=target_id,
            backup_created=True,
        )

    return ScopedDeleteResult(
        group_id=target_id,
        group_name=target.name,
        backup_path=backup_path,
        backup_sha256=str(snapshot["integrity"]["payload_sha256"]),
    )
