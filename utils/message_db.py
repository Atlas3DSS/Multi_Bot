"""
Local SQLite message history database.

Stores Discord messages locally for fast retrieval and flexible querying,
reducing Discord API calls and enabling history search/grep.
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "message_data" / "messages.db"


class MessageDB:
    """SQLite-backed message history store."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), timeout=10, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                message_id  TEXT PRIMARY KEY,
                channel_id  TEXT NOT NULL,
                user_id     TEXT NOT NULL,
                username    TEXT NOT NULL,
                content     TEXT NOT NULL DEFAULT '',
                timestamp   TEXT NOT NULL,
                attachments TEXT NOT NULL DEFAULT '[]',
                attachment_details TEXT NOT NULL DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_channel_ts
                ON messages (channel_id, timestamp);

            CREATE INDEX IF NOT EXISTS idx_user
                ON messages (user_id);

            CREATE TABLE IF NOT EXISTS context_markers (
                channel_id           TEXT PRIMARY KEY,
                cutoff_message_id    TEXT NOT NULL,
                cutoff_timestamp     TEXT NOT NULL,
                updated_at           TEXT NOT NULL,
                updated_by_user_id   TEXT NOT NULL,
                updated_by_username  TEXT NOT NULL
            );
        """)
        self._ensure_context_marker_columns()
        conn.commit()
        logger.info("MessageDB initialized at %s", self.db_path)

    def _ensure_context_marker_columns(self) -> None:
        """Add newer context marker columns when upgrading an existing DB."""
        conn = self._get_conn()
        existing_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(context_markers)").fetchall()
        }
        desired_columns = {
            "scope_channel_id": "TEXT NOT NULL DEFAULT ''",
            "bot_name": "TEXT NOT NULL DEFAULT ''",
            "mode": "TEXT NOT NULL DEFAULT 'cutoff'",
            "forced_start_message_id": "TEXT",
            "forced_start_timestamp": "TEXT",
            "forced_end_message_id": "TEXT",
            "forced_end_timestamp": "TEXT",
        }
        for column_name, ddl in desired_columns.items():
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE context_markers ADD COLUMN {column_name} {ddl}"
                )

    # ── Storage ──────────────────────────────────────────────────────

    def store_message(self, message) -> bool:
        """
        Store a discord.Message object. Returns True if inserted (not a dupe).
        Safe to call from multiple bots — uses INSERT OR IGNORE on message_id.
        """
        try:
            attachment_urls = []
            attachment_details = []
            for idx, att in enumerate(message.attachments):
                url = att.url
                attachment_urls.append(url)
                attachment_details.append({
                    "attachment_id": f"{message.id}-{idx}",
                    "url": url,
                    "filename": att.filename,
                    "content_type": att.content_type,
                    "size": att.size,
                })

            conn = self._get_conn()
            cursor = conn.execute(
                """INSERT OR IGNORE INTO messages
                   (message_id, channel_id, user_id, username, content,
                    timestamp, attachments, attachment_details)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(message.id),
                    str(message.channel.id),
                    str(message.author.id),
                    message.author.name,
                    message.content or "",
                    message.created_at.isoformat(),
                    json.dumps(attachment_urls),
                    json.dumps(attachment_details),
                ),
            )
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            logger.error("Failed to store message %s: %s", message.id, e)
            return False

    def store_from_api(self, formatted_msg: dict[str, Any]) -> bool:
        """
        Store a message dict in the format returned by fetch_messages().
        Useful for backfilling from Discord API results.
        """
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                """INSERT OR IGNORE INTO messages
                   (message_id, channel_id, user_id, username, content,
                    timestamp, attachments, attachment_details)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(formatted_msg["message_id"]),
                    str(formatted_msg.get("channel_id", "")),
                    str(formatted_msg["user_id"]),
                    formatted_msg["username"],
                    formatted_msg.get("content", ""),
                    formatted_msg.get("timestamp", ""),
                    json.dumps(formatted_msg.get("attachments", [])),
                    json.dumps(formatted_msg.get("attachment_details", [])),
                ),
            )
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            logger.error("Failed to store API message: %s", e)
            return False

    def bulk_store_from_api(self, channel_id: int | str, messages: list[dict[str, Any]]) -> int:
        """
        Bulk-store messages from fetch_messages() results. Returns count of new inserts.
        """
        conn = self._get_conn()
        inserted = 0
        try:
            for msg in messages:
                cursor = conn.execute(
                    """INSERT OR IGNORE INTO messages
                       (message_id, channel_id, user_id, username, content,
                        timestamp, attachments, attachment_details)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(msg["message_id"]),
                        str(channel_id),
                        str(msg["user_id"]),
                        msg["username"],
                        msg.get("content", ""),
                        msg.get("timestamp", ""),
                        json.dumps(msg.get("attachments", [])),
                        json.dumps(msg.get("attachment_details", [])),
                    ),
                )
                inserted += cursor.rowcount
            conn.commit()
        except Exception as e:
            logger.error("Bulk store failed: %s", e)
            conn.rollback()
        if inserted:
            logger.info("Stored %d new messages for channel %s", inserted, channel_id)
        return inserted

    # ── Queries ──────────────────────────────────────────────────────

    def get_history(
        self,
        channel_id: int | str,
        limit: int = 50,
        before_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Get recent messages for a channel, returned in chronological order.
        Format matches fetch_messages() output for drop-in compatibility.
        """
        conn = self._get_conn()
        if before_id:
            rows = conn.execute(
                """SELECT * FROM messages
                   WHERE channel_id = ? AND message_id < ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (str(channel_id), str(before_id), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM messages
                   WHERE channel_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (str(channel_id), limit),
            ).fetchall()

        return [self._row_to_dict(r) for r in reversed(rows)]

    def count_messages(self, channel_id: int | str) -> int:
        """Count stored messages for a channel."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
        return row[0] if row else 0

    def search(
        self,
        query: str,
        channel_id: Optional[int | str] = None,
        user_id: Optional[int | str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Search message content. Supports basic LIKE patterns.
        """
        conditions = ["content LIKE ?"]
        params: list[Any] = [f"%{query}%"]

        if channel_id:
            conditions.append("channel_id = ?")
            params.append(str(channel_id))
        if user_id:
            conditions.append("user_id = ?")
            params.append(str(user_id))

        params.append(limit)
        where = " AND ".join(conditions)

        conn = self._get_conn()
        rows = conn.execute(
            f"SELECT * FROM messages WHERE {where} ORDER BY timestamp DESC LIMIT ?",
            params,
        ).fetchall()

        return [self._row_to_dict(r) for r in reversed(rows)]

    def get_stats(self) -> dict[str, Any]:
        """Get DB statistics."""
        conn = self._get_conn()
        total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        channels = conn.execute("SELECT COUNT(DISTINCT channel_id) FROM messages").fetchone()[0]
        users = conn.execute("SELECT COUNT(DISTINCT user_id) FROM messages").fetchone()[0]
        oldest = conn.execute("SELECT MIN(timestamp) FROM messages").fetchone()[0]
        newest = conn.execute("SELECT MAX(timestamp) FROM messages").fetchone()[0]
        return {
            "total_messages": total,
            "channels": channels,
            "unique_users": users,
            "oldest": oldest,
            "newest": newest,
        }

    def get_messages_between(
        self,
        channel_id: int | str,
        start_message_id: int | str,
        end_message_id: int | str,
    ) -> list[dict[str, Any]]:
        """Return messages in chronological order between two IDs, inclusive."""
        lower_bound = min(int(start_message_id), int(end_message_id))
        upper_bound = max(int(start_message_id), int(end_message_id))
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT * FROM messages
               WHERE channel_id = ?
                 AND CAST(message_id AS INTEGER) >= ?
                 AND CAST(message_id AS INTEGER) <= ?
               ORDER BY CAST(message_id AS INTEGER) ASC""",
            (str(channel_id), lower_bound, upper_bound),
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    # ── Context Markers ─────────────────────────────────────────────

    def set_context_marker(
        self,
        channel_id: int | str,
        message,
        *,
        cutoff_message=None,
        updated_by_user_id: int | str | None = None,
        updated_by_username: str | None = None,
        scope_channel_id: int | str | None = None,
        bot_name: str = "",
        mode: str = "cutoff",
        forced_start_message_id: int | str | None = None,
        forced_start_timestamp: str | None = None,
        forced_end_message_id: int | str | None = None,
        forced_end_timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Set a per-channel cutoff for future active context without deleting history."""
        cutoff_source = cutoff_message or message
        marker = {
            "channel_id": str(channel_id),
            "scope_channel_id": str(scope_channel_id or channel_id),
            "bot_name": bot_name,
            "mode": mode,
            "cutoff_message_id": str(cutoff_source.id),
            "cutoff_timestamp": cutoff_source.created_at.isoformat(),
            "forced_start_message_id": str(forced_start_message_id) if forced_start_message_id else None,
            "forced_start_timestamp": forced_start_timestamp,
            "forced_end_message_id": str(forced_end_message_id) if forced_end_message_id else None,
            "forced_end_timestamp": forced_end_timestamp,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_by_user_id": str(updated_by_user_id or message.author.id),
            "updated_by_username": updated_by_username or message.author.name,
        }
        conn = self._get_conn()
        conn.execute(
            """INSERT INTO context_markers
               (channel_id, scope_channel_id, bot_name, mode,
                cutoff_message_id, cutoff_timestamp,
                forced_start_message_id, forced_start_timestamp,
                forced_end_message_id, forced_end_timestamp,
                updated_at, updated_by_user_id, updated_by_username)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(channel_id) DO UPDATE SET
                   scope_channel_id = excluded.scope_channel_id,
                   bot_name = excluded.bot_name,
                   mode = excluded.mode,
                   cutoff_message_id = excluded.cutoff_message_id,
                   cutoff_timestamp = excluded.cutoff_timestamp,
                   forced_start_message_id = excluded.forced_start_message_id,
                   forced_start_timestamp = excluded.forced_start_timestamp,
                   forced_end_message_id = excluded.forced_end_message_id,
                   forced_end_timestamp = excluded.forced_end_timestamp,
                   updated_at = excluded.updated_at,
                   updated_by_user_id = excluded.updated_by_user_id,
                   updated_by_username = excluded.updated_by_username""",
            (
                marker["channel_id"],
                marker["scope_channel_id"],
                marker["bot_name"],
                marker["mode"],
                marker["cutoff_message_id"],
                marker["cutoff_timestamp"],
                marker["forced_start_message_id"],
                marker["forced_start_timestamp"],
                marker["forced_end_message_id"],
                marker["forced_end_timestamp"],
                marker["updated_at"],
                marker["updated_by_user_id"],
                marker["updated_by_username"],
            ),
        )
        conn.commit()
        return marker

    def update_context_marker_range(
        self,
        channel_id: int | str,
        *,
        start_message=None,
        end_message=None,
        clear_start: bool = False,
        clear_end: bool = False,
        updated_by_user_id: int | str,
        updated_by_username: str,
    ) -> Optional[dict[str, Any]]:
        """Update the constrained context range markers for an existing context state."""
        conn = self._get_conn()
        assignments = [
            "updated_at = ?",
            "updated_by_user_id = ?",
            "updated_by_username = ?",
        ]
        params: list[Any] = [
            datetime.now(timezone.utc).isoformat(),
            str(updated_by_user_id),
            updated_by_username,
        ]

        if clear_start:
            assignments.extend(
                ["forced_start_message_id = ?", "forced_start_timestamp = ?"]
            )
            params.extend([None, None])
        elif start_message is not None:
            assignments.extend(
                ["forced_start_message_id = ?", "forced_start_timestamp = ?"]
            )
            params.extend(
                [str(start_message.id), start_message.created_at.isoformat()]
            )

        if clear_end:
            assignments.extend(
                ["forced_end_message_id = ?", "forced_end_timestamp = ?"]
            )
            params.extend([None, None])
        elif end_message is not None:
            assignments.extend(
                ["forced_end_message_id = ?", "forced_end_timestamp = ?"]
            )
            params.extend(
                [str(end_message.id), end_message.created_at.isoformat()]
            )

        params.append(str(channel_id))
        conn.execute(
            f"UPDATE context_markers SET {', '.join(assignments)} WHERE channel_id = ?",
            params,
        )
        conn.commit()
        return self.get_context_marker(channel_id)

    def clear_context_marker(self, channel_id: int | str) -> bool:
        """Remove a channel's active-context cutoff marker."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM context_markers WHERE channel_id = ?",
            (str(channel_id),),
        )
        conn.commit()
        return cursor.rowcount > 0

    def get_context_marker(self, channel_id: int | str) -> Optional[dict[str, Any]]:
        """Return the stored active-context cutoff marker for a channel, if any."""
        conn = self._get_conn()
        row = conn.execute(
            """SELECT channel_id, scope_channel_id, bot_name, mode,
                      cutoff_message_id, cutoff_timestamp,
                      forced_start_message_id, forced_start_timestamp,
                      forced_end_message_id, forced_end_timestamp,
                      updated_at, updated_by_user_id, updated_by_username
               FROM context_markers
               WHERE channel_id = ?""",
            (str(channel_id),),
        ).fetchone()
        if not row:
            return None
        return dict(row)

    # ── Internal ─────────────────────────────────────────────────────

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        """Convert a DB row to the same format as fetch_messages()."""
        return {
            "message_id": row["message_id"],
            "content": row["content"],
            "timestamp": row["timestamp"],
            "username": row["username"],
            "user_id": row["user_id"],
            "attachments": json.loads(row["attachments"]),
            "attachment_details": json.loads(row["attachment_details"]),
        }

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None


# Singleton instance
_instance: Optional[MessageDB] = None


def get_message_db() -> MessageDB:
    global _instance
    if _instance is None:
        _instance = MessageDB()
    return _instance
