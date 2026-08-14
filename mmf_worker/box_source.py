"""Read-only Box/drop source resolution for MMF item identity.

The resolver returns bounded display metadata only.  It never copies, opens,
uploads, or exposes the selected source path.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Iterator
from urllib.parse import unquote, urlsplit


BOX_ITEM_TYPES = {"file": 0, "folder": 1}
MAX_SELECTOR_LENGTH = 4096


class BoxSourceError(RuntimeError):
    """A deliberately small source-resolution failure code."""

    def __init__(self, code: str):
        if code not in {
            "source_ambiguous",
            "source_invalid",
            "source_not_allowed",
            "source_not_found",
            "source_unavailable",
        }:
            code = "source_unavailable"
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class SourceIdentity:
    group_name: str
    object_refs: tuple[str, ...]
    kind: str


def _validate_selector(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > MAX_SELECTOR_LENGTH
        or "\x00" in value
        or any(ord(char) < 32 for char in value)
    ):
        raise BoxSourceError("source_invalid")
    return value.strip().strip('"\'')


def _parse_box_item_url(value: str) -> tuple[str, int]:
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").casefold()
        port = parsed.port
    except ValueError as exc:
        raise BoxSourceError("source_invalid") from exc
    if (
        parsed.scheme.casefold() != "https"
        or not (host == "box.com" or host.endswith(".box.com"))
        or port not in {None, 443}
        or parsed.username
        or parsed.password
        or parsed.fragment
    ):
        raise BoxSourceError("source_invalid")
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    for index, part in enumerate(parts[:-1]):
        normalized = part.casefold()
        if normalized not in {"file", "files", "folder", "folders"}:
            continue
        item_id = parts[index + 1]
        if item_id.isdigit() and item_id:
            item_type = "folder" if normalized.startswith("folder") else "file"
            return item_id, BOX_ITEM_TYPES[item_type]
    raise BoxSourceError("source_invalid")


def _confined_existing_path(candidate: Path, root: Path) -> Path:
    try:
        resolved_root = root.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise BoxSourceError("source_not_allowed") from exc
    if not (resolved.is_file() or resolved.is_dir()):
        raise BoxSourceError("source_not_allowed")
    return resolved


class BoxSourceResolver:
    """Resolve one exact local Box/drop selector without hydrating its content."""

    def __init__(self, *, box_root: Path, incoming_root: Path, box_sync_db: Path):
        self.box_root = box_root
        self.incoming_root = incoming_root
        self.box_sync_db = box_sync_db

    @contextmanager
    def _box_database(self) -> Iterator[sqlite3.Connection]:
        if not self.box_sync_db.is_file():
            raise BoxSourceError("source_unavailable")
        with tempfile.TemporaryDirectory(prefix="atlas-mmf-box-catalog-") as name:
            snapshot = Path(name) / self.box_sync_db.name
            try:
                for suffix in ("", "-wal", "-shm"):
                    source = Path(str(self.box_sync_db) + suffix)
                    if source.exists():
                        shutil.copy2(source, Path(str(snapshot) + suffix))
                database = sqlite3.connect(
                    f"file:{snapshot}?mode=ro", uri=True, timeout=2
                )
                database.execute("PRAGMA query_only=ON")
                if database.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise BoxSourceError("source_unavailable")
            except BoxSourceError:
                raise
            except (OSError, sqlite3.Error) as exc:
                raise BoxSourceError("source_unavailable") from exc
            try:
                yield database
            finally:
                database.close()

    @staticmethod
    def _relative_path_for_row(
        database: sqlite3.Connection,
        item_id: str,
        item_type: int | None = None,
    ) -> tuple[Path, int]:
        if item_type is None:
            rows = database.execute(
                "SELECT box_id,item_type,parent_item_id,name FROM box_item "
                "WHERE box_id=?",
                (item_id,),
            ).fetchall()
        else:
            rows = database.execute(
                "SELECT box_id,item_type,parent_item_id,name FROM box_item "
                "WHERE box_id=? AND item_type=?",
                (item_id, item_type),
            ).fetchall()
        if len(rows) != 1:
            raise BoxSourceError("source_not_found")
        current_id, current_type, parent_id, name = rows[0]
        parts: list[str] = []
        seen: set[str] = set()
        while True:
            current_key = str(current_id)
            if current_key in seen or len(seen) >= 128:
                raise BoxSourceError("source_unavailable")
            seen.add(current_key)
            if isinstance(name, str) and name:
                parts.append(name)
            if not isinstance(parent_id, str) or not parent_id or parent_id == "0":
                break
            parents = database.execute(
                "SELECT box_id,item_type,parent_item_id,name FROM box_item "
                "WHERE box_id=? AND item_type=?",
                (parent_id, BOX_ITEM_TYPES["folder"]),
            ).fetchall()
            if len(parents) != 1:
                break
            current_id, _, parent_id, name = parents[0]
        if not parts:
            raise BoxSourceError("source_not_found")
        return Path(*reversed(parts)), int(current_type)

    def _resolve_box_id(self, item_id: str, item_type: int) -> Path:
        with self._box_database() as database:
            relative, actual_type = self._relative_path_for_row(
                database, item_id, item_type
            )
        path = _confined_existing_path(self.box_root / relative, self.box_root)
        if (actual_type == BOX_ITEM_TYPES["file"]) != path.is_file():
            raise BoxSourceError("source_unavailable")
        return path

    def _find_box_name(self, name: str) -> list[Path]:
        with self._box_database() as database:
            rows = database.execute(
                "SELECT box_id,item_type FROM box_item WHERE name=? COLLATE NOCASE",
                (name,),
            ).fetchall()
            relative_paths = [
                self._relative_path_for_row(database, str(item_id), int(item_type))[0]
                for item_id, item_type in rows
            ]
        matches: list[Path] = []
        for relative in relative_paths:
            try:
                matches.append(
                    _confined_existing_path(self.box_root / relative, self.box_root)
                )
            except BoxSourceError:
                continue
        return matches

    def _resolve_path(self, selector_value: object) -> Path:
        selector = _validate_selector(selector_value)
        if selector.casefold().startswith(("http://", "https://")):
            item_id, item_type = _parse_box_item_url(selector)
            return self._resolve_box_id(item_id, item_type)

        normalized_selector = selector if os.name == "nt" else selector.replace("\\", os.sep)
        selector_path = Path(normalized_selector)
        if selector_path.is_absolute():
            for root in (self.incoming_root, self.box_root):
                try:
                    return _confined_existing_path(selector_path, root)
                except BoxSourceError:
                    continue
            raise BoxSourceError("source_not_allowed")

        direct: list[Path] = []
        for root in (self.incoming_root, self.box_root):
            candidate = root / selector_path
            if candidate.exists():
                direct.append(_confined_existing_path(candidate, root))
        if direct and len(selector_path.parts) != 1:
            unique = {str(path).casefold(): path for path in direct}
            if len(unique) != 1:
                raise BoxSourceError("source_ambiguous")
            return next(iter(unique.values()))
        if len(selector_path.parts) != 1:
            raise BoxSourceError("source_not_found")

        matches = list(direct)
        try:
            matches.extend(
                path
                for path in self.incoming_root.rglob(selector_path.name)
                if path.name.casefold() == selector_path.name.casefold()
                and (path.is_file() or path.is_dir())
            )
        except OSError as exc:
            raise BoxSourceError("source_unavailable") from exc
        matches.extend(self._find_box_name(selector_path.name))
        unique = {str(path).casefold(): path for path in matches}
        if not unique:
            raise BoxSourceError("source_not_found")
        if len(unique) != 1:
            raise BoxSourceError("source_ambiguous")
        return next(iter(unique.values()))

    def resolve(self, selector_value: object) -> SourceIdentity:
        path = self._resolve_path(selector_value)
        kind = "file" if path.is_file() else "folder"
        group_name = path.stem if kind == "file" and path.suffix else path.name
        refs = [path.name]
        if kind == "file" and path.stem.casefold() != path.name.casefold():
            refs.append(path.stem)
        refs = list(dict.fromkeys(ref.strip() for ref in refs if ref.strip()))
        if (
            not group_name
            or len(group_name) > 120
            or not refs
            or any(len(ref) > 500 for ref in refs)
        ):
            raise BoxSourceError("source_invalid")
        return SourceIdentity(group_name, tuple(refs), kind)
