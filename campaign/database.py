"""
Campaign database operations for SQLite storage.
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CampaignDatabase:
    """Handles all SQLite operations for campaign tracking."""

    def __init__(self, db_path: Path):
        self.db_path = db_path

    async def ensure_schema(self) -> None:
        """Create the campaign database and schema if needed."""
        def _ensure():
            with sqlite3.connect(self.db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS participants (
                        user_id TEXT PRIMARY KEY,
                        username TEXT,
                        global_name TEXT,
                        discriminator TEXT,
                        reacted_emoji TEXT,
                        dm_status TEXT,
                        dm_sent_at TEXT,
                        email TEXT,
                        email_captured_at TEXT,
                        mmf_username TEXT,
                        mmf_username_captured_at TEXT
                    )
                    """
                )
                # Add columns if they don't exist (for migration)
                for column_definition in (
                    ("mmf_username", "TEXT"),
                    ("mmf_username_captured_at", "TEXT")
                ):
                    column_name, column_type = column_definition
                    try:
                        cursor.execute(
                            f"ALTER TABLE participants ADD COLUMN {column_name} {column_type}"
                        )
                    except sqlite3.OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                    """
                )
                connection.commit()

        await asyncio.to_thread(_ensure)

    async def write_metadata(self, metadata: dict[str, str]) -> None:
        """Store campaign metadata within the SQLite file."""
        def _write():
            with sqlite3.connect(self.db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                    """
                )
                cursor.executemany(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                    [(key, value) for key, value in metadata.items()]
                )
                connection.commit()

        await asyncio.to_thread(_write)

    async def load_participants(self) -> list[dict[str, Any]]:
        """Fetch existing participants from the campaign database."""
        def _load():
            with sqlite3.connect(self.db_path) as connection:
                connection.row_factory = sqlite3.Row
                cursor = connection.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS participants (
                        user_id TEXT PRIMARY KEY,
                        username TEXT,
                        global_name TEXT,
                        discriminator TEXT,
                        reacted_emoji TEXT,
                        dm_status TEXT,
                        dm_sent_at TEXT,
                        email TEXT,
                        email_captured_at TEXT,
                        mmf_username TEXT,
                        mmf_username_captured_at TEXT
                    )
                    """
                )
                rows = cursor.execute(
                    "SELECT user_id, email, mmf_username FROM participants"
                ).fetchall()
                return [
                    {
                        "user_id": int(row["user_id"]),
                        "email": row["email"],
                        "mmf_username": row["mmf_username"]
                    }
                    for row in rows
                ]

        return await asyncio.to_thread(_load)

    async def record_dm_status(
        self,
        user_id: int,
        username: str | None,
        global_name: str | None,
        discriminator: str | None,
        reacted_emoji: str,
        dm_status: str
    ) -> None:
        """Insert or update a participant entry for the campaign."""
        timestamp = datetime.now(timezone.utc).isoformat()

        def _record():
            with sqlite3.connect(self.db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO participants (
                        user_id,
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        dm_sent_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(user_id),
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        timestamp
                    )
                )
                cursor.execute(
                    """
                    UPDATE participants
                    SET
                        username = ?,
                        global_name = ?,
                        discriminator = ?,
                        reacted_emoji = ?,
                        dm_status = ?,
                        dm_sent_at = ?
                    WHERE user_id = ?
                    """,
                    (
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        timestamp,
                        str(user_id)
                    )
                )
                connection.commit()

        await asyncio.to_thread(_record)

    async def update_contact(
        self,
        user_id: int,
        email: str | None = None,
        mmf_username: str | None = None
    ) -> None:
        """Persist the contact details provided by the participant."""
        if not email and not mmf_username:
            return

        timestamp = datetime.now(timezone.utc).isoformat()

        def _update():
            with sqlite3.connect(self.db_path) as connection:
                cursor = connection.cursor()
                updates = []
                params = []
                if email:
                    updates.append("email = ?")
                    updates.append("email_captured_at = ?")
                    params.extend([email, timestamp])
                if mmf_username:
                    updates.append("mmf_username = ?")
                    updates.append("mmf_username_captured_at = ?")
                    params.extend([mmf_username, timestamp])
                if not updates:
                    return
                update_clause = ", ".join(updates)
                params.append(str(user_id))
                cursor.execute(
                    f"""
                    UPDATE participants
                    SET {update_clause}
                    WHERE user_id = ?
                    """,
                    params
                )
                connection.commit()

        await asyncio.to_thread(_update)

    async def export_to_csv(self, campaign_message_id: int) -> tuple[Path, int] | None:
        """Dump campaign participants to a temporary CSV file."""
        def _export():
            with sqlite3.connect(self.db_path) as connection:
                connection.row_factory = sqlite3.Row
                cursor = connection.cursor()
                rows = cursor.execute(
                    """
                    SELECT
                        user_id,
                        username,
                        global_name,
                        discriminator,
                        reacted_emoji,
                        dm_status,
                        dm_sent_at,
                        email,
                        email_captured_at,
                        mmf_username,
                        mmf_username_captured_at
                    FROM participants
                    ORDER BY
                        COALESCE(dm_sent_at, '') ASC
                    """
                ).fetchall()
                row_count = len(rows)

            fd, temp_path = tempfile.mkstemp(
                suffix=".csv",
                prefix=f"campaign_{campaign_message_id}_"
            )
            os.close(fd)

            with open(temp_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    "user_id",
                    "username",
                    "global_name",
                    "discriminator",
                    "reacted_emoji",
                    "dm_status",
                    "dm_sent_at",
                    "email",
                    "email_captured_at",
                    "mmf_username",
                    "mmf_username_captured_at"
                ])
                for row in rows:
                    writer.writerow([
                        row["user_id"],
                        row["username"] or "",
                        row["global_name"] or "",
                        row["discriminator"] or "",
                        row["reacted_emoji"] or "",
                        row["dm_status"] or "",
                        row["dm_sent_at"] or "",
                        row["email"] or "",
                        row["email_captured_at"] or "",
                        row["mmf_username"] or "",
                        row["mmf_username_captured_at"] or ""
                    ])

            return temp_path, row_count

        try:
            export_path = await asyncio.to_thread(_export)
        except Exception as exc:
            logger.error("Error exporting campaign CSV: %s", exc, exc_info=True)
            return None

        path_str, row_count = export_path
        return Path(path_str), row_count
